"""Offline Cloud fault rehearsal. Only generated PDFs and new temporary ledgers are used."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier

from rag_lab.copilot.admission import Authority, Blocked
from rag_lab.copilot.answers import body_for
from rag_lab.copilot.bundles import active_root
from rag_lab.copilot.commands import search
from rag_lab.copilot.contracts import FLASH, HYDROGEN
from rag_lab.copilot.dispatch import Dispatcher
from rag_lab.copilot.fixture import install_fixture
from rag_lab.copilot.search import Search
from rag_lab.copilot.simulation import (Clock, Reply, Simulated, enqueue, fixture_call, mock_policy,
                                        success, temporary_authority)
from rag_lab.evaluation.experiment import digest
from scripts.copilot.runs import fresh, write


def blocked(fn):
    try:
        fn()
    except (Blocked, ValueError):
        return True
    raise RuntimeError('Expected an admission refusal')


def run(out):
    fresh(out, inputs='synthetic only', policy='copilot-admission-v1', prompt='quoted evidence')
    store = out / 'synthetic'
    install_fixture(store)
    engine = Search(active_root(store)[0])
    question = 'How many sampling points did the cavity experiment in Alder use?'
    base = search(engine, question)
    request = body_for(base)
    checks = {}
    with TemporaryDirectory(dir=out) as tmp:
        for kind in ('race', 'cooldown', 'shared_quota', 'model_quota', 'timeout', 'crash', 'truncation',
                     'invalid_usage', 'stale', 'disconnect', 'disabled'):
            path = Path(tmp) / kind
            path.mkdir()
            clock = Clock()
            policy = mock_policy(clock, hydrogen=True)
            authority = temporary_authority(path, policy, clock,
                carried=30_000_000 - 29184 if kind == 'race' else 0)
            fake = Simulated()
            gateway = Dispatcher(authority, fake)

            def submit(n, phase='generation'):
                call = fixture_call(policy, f'{kind}-{n}', request, phase=phase)
                enqueue(authority, [call])
                return call

            def send(call):
                return gateway.send(call, authorize=lambda: True)

            call = submit(1)
            if kind == 'race':
                fake.replies.append(success())
                barrier = Barrier(5)

                def compete(i):
                    barrier.wait(timeout=15)
                    try:
                        return send(call).state == 'received'
                    except Blocked:
                        return False

                with ThreadPoolExecutor(max_workers=5) as pool:
                    if sum(pool.map(compete, range(5))) != 1:
                        raise RuntimeError('Concurrent admission failure')
                clock.advance(11)
                blocked(lambda: send(submit(2)))
            elif kind == 'cooldown':
                fake.replies.extend([Reply(429, retry_after=122), Reply(429), Reply(429), success()])
                send(call)
                authority = Authority(authority.ledger, policy, clock=clock, jitter=lambda: .25)
                gateway = Dispatcher(authority, fake)
                for n, delay in enumerate((122, 40, 300), 2):
                    current = submit(n)
                    authority.review(FLASH, evidence=digest('simulated-review'))
                    clock.advance(delay - 1)
                    blocked(lambda: send(current))
                    clock.advance(1)
                    final = send(current)
                if final.state != 'received':
                    raise RuntimeError('Expected recovery on a fresh eligible identity')
            elif kind in ('shared_quota', 'model_quota'):
                dims = {} if kind == 'shared_quota' else {'model': FLASH}
                detail = {'@type': 'type.googleapis.com/google.rpc.QuotaFailure',
                          'violations': [{'quotaDimensions': dims}]}
                fake.replies.extend([Reply(429, {'error': {'details': [detail]}}), success(model=HYDROGEN)])
                send(call)
                different = submit(2, 'hydrogen-trial')
                if kind == 'shared_quota':
                    blocked(lambda: send(different))
                elif send(different).state != 'received':
                    raise RuntimeError('Unexpected model-wide suspension')
                blocked(lambda: send(submit(3)))
            elif kind == 'stale':
                clock.advance(86401)
                blocked(lambda: send(call))
            elif kind == 'disabled':
                authority.disable(digest('simulation stop'))
                blocked(lambda: send(call))
            elif kind == 'crash':
                authority.start(call, lambda: True)
                authority.interrupt(call, digest('simulated worker loss'))
            else:
                invalid = success().json()
                invalid['usageMetadata']['totalTokenCount'] += 1
                fake.replies.append(dict(timeout=Reply(408), disconnect=ConnectionError(),
                    truncation=success(finish='MAX_TOKENS', outputs=0, thoughts=3072),
                    invalid_usage=Reply(200, invalid))[kind])
                send(call)
            status = authority.status(call)
            blocked(lambda: send(call))
            if len(set(fake.sent)) != len(fake.sent) or search(engine, question).context != base.context:
                raise RuntimeError('Duplicate request or interrupted search')
            if kind not in ('disabled', 'stale') and status['reserved'] != 29184:
                raise RuntimeError('Disputed liability was lost')
            if kind == 'race':
                authority.ledger.reconcile(call.identity, 345, evidence=digest('synthetic gross bill'))
                if authority.status(call)['reserved'] or authority.status(call)['settled'] != 345:
                    raise RuntimeError('Incorrect reconciliation')
            checks[kind] = dict(state=status['state'], mock_sends=len(fake.sent), admission=authority.metrics())
    result = dict(simulation=True, provider_calls=0, spend_micro_usd=0, duplicate_sends=0,
                  local_search_preserved=len(checks), scenarios=checks)
    write(out / 'failures.json', result)
    print({k: v for k, v in result.items() if k != 'scenarios'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    run(parser.parse_args().output)
