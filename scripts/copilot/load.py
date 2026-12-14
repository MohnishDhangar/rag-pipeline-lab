"""Five independent private readers. No model generation or listening sockets."""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack
from math import ceil
import os
from pathlib import Path
import random
import re
import resource
import secrets
from statistics import median
from threading import Barrier
from time import perf_counter

from rag_lab.application.research_access import Research, SearchBusy, token_digest
from rag_lab.copilot import BACKENDS
from rag_lab.copilot.bundles import active_root, read
from rag_lab.copilot.local_modes import LOCAL_BACKENDS, index_options
from rag_lab.copilot.scope import Query, resolve
from scripts.copilot.controls import cohort
from scripts.copilot.runs import CORPORA, fresh, write

SEED = 20261213


def positions(index, size, count):
    order = list(range(size))
    random.Random(SEED + index).shuffle(order)
    return [order[i % size] for i in range(count)]


def observation(access, turn, question, elapsed_ms):
    if (access.turn(turn.trace_id) is not turn or turn.result.request.question != question
            or any(p.paper_id not in access.allowed for p in turn.result.passages)
            or not turn.result.trace['lookups']):
        raise AssertionError('Access, scope or query mismatch')
    return dict(elapsed_ms=elapsed_ms, trace=turn.trace_id,
                context=turn.result.trace['context_sha256'], comparisons=turn.result.request.comparison,
                candidates=turn.result.trace['candidate_ids'],
                missing=len(turn.result.missing), backend_ms=turn.result.trace['elapsed_ms'],
                queue_ms=turn.result.trace.get('queue_ms', 0))


async def asgi_requests(service, tokens, cases, per_user):
    """Exercise the real forms, cookies, authorization and HTML in one ASGI lifespan."""
    import httpx
    from rag_lab.application.research import create_app

    app = create_app(service.store, service=service)
    origin = service.origin(service.state()[1])
    clients = []
    async with AsyncExitStack() as stack:
        # On restricted offline hosts the event loop's socketpair may not wake
        # for thread-pool completions. Bound select while this harness is active.
        loop = asyncio.get_running_loop()
        timer = None

        def tick():
            nonlocal timer
            timer = loop.call_later(.005, tick)

        tick()
        stack.callback(lambda: timer.cancel())
        await stack.enter_async_context(app.router.lifespan_context(app))
        for token in tokens:
            client = await stack.enter_async_context(httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url=origin,
                headers={'Origin': origin}, trust_env=False))
            response = await client.post('/login', data={'credential': token})
            if response.status_code != 303 or response.headers.get('location') != '/':
                raise AssertionError('Private login failed')
            home = await client.get('/')
            csrf = re.search(r'name="csrf" value="([^"]+)"', home.text)
            if home.status_code != 200 or not csrf:
                raise AssertionError('Missing authenticated search form')
            clients.append((client, client.cookies['__Host-rag'], csrf[1]))

        async def one(index, question):
            client, sid, csrf = clients[index]
            session = service.session(sid)
            prior = tuple(session.history)
            started = perf_counter()
            response = await client.post('/search', data=dict(question=question, csrf=csrf, replace='1'))
            elapsed_ms = 1000 * (perf_counter() - started)
            if 'no-store' not in response.headers.get('cache-control', ''):
                raise AssertionError('Search response unavailable or cacheable')
            html = response.text
            with session.lock:
                access = service.authorize(sid)
                if access.session is not session or session.credential != token_digest(tokens[index]):
                    raise AssertionError('Rendered session mismatch')
                if response.status_code == 503 and 'The search worker is busy.' in html:
                    if tuple(session.history) != prior:
                        raise AssertionError('A refused search changed session history')
                    return dict(elapsed_ms=elapsed_ms, refused=True)
                if response.status_code != 200:
                    raise AssertionError('Search response unavailable')
                turn = session.history[0]
                if (f'Trace {turn.trace_id}' not in html
                        or re.findall(r'href="/turn/([^"]+)"', html) != [t.trace_id for t in session.history]
                        or html.count('<article>') != len(turn.result.passages)):
                    raise AssertionError('Rendered session or result mismatch')
                expected = {f'/excerpt/{turn.trace_id}/{session.passage_ref(turn.trace_id, p.id)}'
                            for p in turn.result.passages}
                if set(re.findall(r'href="(/excerpt/[^"]+)"', html)) != expected:
                    raise AssertionError('Rendered passage references differ from the authorized turn')
                return observation(access, turn, question, elapsed_ms)

        async def reader(index):
            results = []
            for pos in positions(index, len(cases), per_user):
                row = await one(index, cases[pos])
                results.append(dict(user=index, position=pos, **row))
            return results

        cold = await one(0, cases[0])
        start = perf_counter()
        batches = await asyncio.gather(*(reader(i) for i in range(len(tokens))))
        seconds = perf_counter() - start
        return [sid for _, sid, _ in clients], cold, [row for batch in batches for row in batch], seconds


def service_requests(service, tokens, cases, per_user):
    sessions = [service.login(t) for t in tokens]
    barrier = Barrier(len(tokens), timeout=90)

    def one(sid, question):
        started = perf_counter()
        with service.session(sid).lock:
            access = service.authorize(sid)
            try:
                turn = service.search(sid, access, question, [], replace=True)
            except SearchBusy:
                service.recheck(sid, access)
                return dict(elapsed_ms=1000 * (perf_counter() - started), refused=True)
            checked = service.recheck(sid, access)
            return observation(checked, turn, question, 1000 * (perf_counter() - started))

    def reader(index):
        results = []
        barrier.wait()
        for pos in positions(index, len(cases), per_user):
            row = one(sessions[index], cases[pos])
            results.append(dict(user=index, position=pos, **row))
        return results

    cold = one(sessions[0], cases[0])
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=len(tokens)) as executor:
        results = [r for group in executor.map(reader, range(len(tokens))) for r in group]
    return sessions, cold, results, perf_counter() - start


def run(store, backend, output, per_user, workload='mixed', *, neural_threads=None, compare=None, asgi=False,
        probes=None, options=None, queue_wait_ms=3000):
    active, identity = active_root(store)
    record = read(active / 'bundle.manifest.json')
    if record['fixture'] or per_user < 100:
        raise ValueError('Use the staged corpus and at least 100 requests per reader')
    source = None
    if probes:
        from scripts.copilot.window_study import serving_probes

        data = read(probes)
        pool = [q for _, _, q in serving_probes(record, data)]
        source = data['identity']
    else:
        pool = [ref.question for name in CORPORA for ref, *_ in cohort(name)]
    if compare:
        spec = read(compare / 'run.json')
        if (spec['inputs'], spec['policy'], spec['workload'], spec['seed'], spec.get('probes')) != (
                identity, backend, workload, SEED, source):
            raise ValueError('Incomparable workload or collection')
        if options and spec.get('vector_index') != options.identity:
            raise ValueError('Incomparable compact index')
    allocator = 'tcmalloc_minimal' if os.getenv('LD_PRELOAD') == '/usr/lib/libtcmalloc_minimal.so.4' else 'default'
    fresh(output, inputs=record['identity'], seed=SEED, policy=backend, prompt=None,
          workload=workload, allocator=allocator, neural_threads=neural_threads, asgi=asgi, probes=source,
          cpus=sorted(os.sched_getaffinity(0)), wait_policy=os.getenv('OMP_WAIT_POLICY'),
          compare=str(compare) if compare else None, queue_wait_ms=queue_wait_ms,
          vector_index=options.identity if options else None)
    # Transient synthetic identities grant this in-process harness only. No listener or raw token file.
    tokens = [secrets.token_urlsafe(32) for _ in range(5)]
    users = {f'load-{i}': dict(token_sha256=token_digest(t), editions=record['editions'])
             for i, t in enumerate(tokens)}
    policy = output / 'load.json'
    write(policy, dict(schema_version='private-search-v1', origin='https://localhost.invalid',
                       users=users, bundles=[identity], backend=backend, ttl_seconds=7200,
                       neural_threads=neural_threads, queue_wait_ms=queue_wait_ms))
    if backend in BACKENDS:
        t = perf_counter()
        service = Research(store, policy)
    else:
        from rag_lab.application.local_reader import OfflineResearch

        t = perf_counter()
        service = OfflineResearch(store, policy, options=options)
    startup = perf_counter() - t
    engine = service.engine
    cases = [q for q in pool if not resolve(Query(question=q), engine.registry).unresolved_scope]
    unresolved = len(pool) - len(cases)
    if len(cases) < (32 if probes else 80):
        raise ValueError('Insufficient representative questions')
    if workload == 'comparisons':
        cases = [q for q in cases if resolve(Query(question=q), engine.registry).comparison]
        if len(cases) < 10:
            raise ValueError('Insufficient resolved comparisons')
    if asgi:
        sessions, cold, results, seconds = asyncio.run(asgi_requests(service, tokens, cases, per_user))
        method = 'five authenticated ASGI clients, full collection, rendered HTML, no network'
    else:
        try:
            sessions, cold, results, seconds = service_requests(service, tokens, cases, per_user)
        finally:
            service.close()
        method = 'five-thread authenticated service, full collection, no HTTP'
    completed = [row for row in results if not row.get('refused')]
    refused = len(results) - len(completed)
    if (len(results) != len(tokens) * per_user or len({r['trace'] for r in completed}) != len(completed)
            or len(set(sessions)) != len(tokens)):
        raise AssertionError('Duplicate session or search trace')
    if not completed or cold.get('refused'):
        raise AssertionError('No completed search or unexpected cold refusal')
    times = sorted(r['elapsed_ms'] for r in completed)
    queue_times = sorted(r['queue_ms'] for r in completed)
    by_question = {}
    for row in completed:
        signature = (row['candidates'], row['context'])
        if by_question.setdefault(row['position'], signature) != signature:
            raise AssertionError('Concurrent ranking or context mismatch')
    for index, sid in enumerate(sessions):
        own = {r['trace'] for r in completed if r['user'] == index}
        if index == 0:
            own.add(cold['trace'])
        if any(item.trace_id not in own for item in service.session(sid).history):
            raise AssertionError('Session crossover')
    target = 500 if backend in ('bm25', 'bm25-windows', 'terms') else 2000
    summary = dict(backend=backend, method=method, probes=source, unresolved_excluded=unresolved,
                   workload=workload, allocator=allocator, neural_threads=neural_threads,
                   queries=len(results), completed=len(completed), refused=refused, distinct=len(by_question),
                   comparisons=sum(r['comparisons'] for r in completed),
                   peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, startup_seconds=startup,
                   first_search_ms=cold['elapsed_ms'], users=5, seconds=seconds, p50_ms=median(times),
                   p95_ms=times[ceil(.95*len(times))-1], max_ms=max(times), context_mismatches=0,
                   queue_wait_ms=queue_wait_ms, queue_p95_ms=queue_times[ceil(.95*len(queue_times))-1],
                   queue_max_ms=max(queue_times), unauthorized=0, wrong_session=0, requested_target_ms=target)
    if refused:
        summary['refused_max_ms'] = max(row['elapsed_ms'] for row in results if row.get('refused'))
    summary['meets_latency'] = not refused and summary['p95_ms'] <= target
    for label, flag in [('comparison_questions', True), ('other_questions', False)]:
        durations = sorted(r['elapsed_ms'] for r in completed if r['comparisons'] is flag)
        if durations:
            summary[label] = dict(n=len(durations), p50_ms=median(durations),
                                  p95_ms=durations[ceil(.95*len(durations))-1])
    write(output / 'requests.private.json', results)
    if compare:
        old = read(compare / 'requests.private.json')
        pairs = list(zip(results, old, strict=True))
        if any((row['user'], row['position']) != (previous['user'], previous['position'])
               for row, previous in pairs):
            raise ValueError('Compared request order changed')
        matched = [(row, previous) for row, previous in pairs
                   if not row.get('refused') and not previous.get('refused')]
        keys = ('candidates', 'context', 'missing', 'comparisons')
        summary['ranking_compared'] = len(matched)
        summary['ranking_mismatches'] = sum(
            any(row[k] != previous[k] for k in keys)
            for row, previous in matched)
    write(output / 'summary.json', summary)
    print(summary)
    if summary.get('ranking_mismatches'):
        raise ValueError('Ranking or synthesis context changed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', type=Path, required=True)
    parser.add_argument('--backend', choices=LOCAL_BACKENDS, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--per-user', type=int, default=100)
    parser.add_argument('--workload', choices=['mixed', 'comparisons'], default='mixed')
    parser.add_argument('--neural-threads', type=int, help='Use a single FIFO worker with this many CPU threads')
    parser.add_argument('--queue-wait-ms', type=int, default=3000)
    parser.add_argument('--vector-index', type=Path)
    parser.add_argument('--index-id')
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--compare', type=Path, help='Require identical results to a prior load run')
    parser.add_argument('--probes', type=Path, help='Sealed development probes pinned to the active collection')
    parser.add_argument('--asgi', action='store_true', help='Include form handling and HTML via in-process httpx')
    args = parser.parse_args()
    options = index_options(args.backend, args.vector_index, args.index_id, args.model_dir)
    run(args.store, args.backend, args.output, args.per_user, args.workload,
        neural_threads=args.neural_threads, compare=args.compare, asgi=args.asgi, probes=args.probes,
        options=options, queue_wait_ms=args.queue_wait_ms)
