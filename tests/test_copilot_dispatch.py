"""Every sender and billing record in this file is synthetic and local."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from email.utils import formatdate
import json
import multiprocessing
import os
import sqlite3
from threading import Barrier, Event

import pytest

from rag_lab.copilot.admission import Authority, Blocked
from rag_lab.copilot.answers import INSTRUCTIONS, ProposedAnswer
from rag_lab.copilot.contracts import Approval, FLASH, HYDROGEN, Policy, preflight, quote
from rag_lab.copilot.dispatch import Dispatcher, StandardCloud
from rag_lab.copilot.receipts import classify, retry_seconds
from rag_lab.copilot.simulation import (Clock, Reply, Simulated, enqueue, fixture_call, mock_policy,
                                        success, temporary_authority)
from rag_lab.evaluation.experiment import digest
from rag_lab.evaluation.judge_v2 import build_request, Case, Reference
from rag_lab.llms.cloud import gemini_request


def body():
    request = gemini_request([dict(role='user', content='{"question":"synthetic"}')],
                             INSTRUCTIONS, ProposedAnswer.model_json_schema(), 3072)
    request['generationConfig']['thinkingConfig'] = dict(thinkingLevel='LOW', includeThoughts=False)
    return request


def judge():
    reference = Reference(version='fixture', question_id='q', question='Which paper?', source_family='a',
                          answerability='ambiguous', facets=[], spans=[], criteria=['clarify'],
                          adjudication_sha256=digest('synthetic'), independent_reviewers=['test1', 'test2'])
    case = Case(id='j', generation_sha256=digest('fixture'), outcome='abstained', answer='Select a title.',
                visibility='exact_synthesis', evidence=[], reference=reference)
    return build_request(case, compact=True, verified=True)


def setup(tmp_path, *, funding=None, **kwargs):
    clock = Clock()
    policy = mock_policy(clock, **kwargs)
    return temporary_authority(tmp_path, policy, clock, **(funding or {}))


def submit(a, name='test', phase='generation', user='reader'):
    c = fixture_call(a.policy, name, judge() if phase == 'judge' else body(), phase=phase, principal=user)
    enqueue(a, [c])
    return c


def send(a, c, reply):
    return Dispatcher(a, Simulated(reply)).send(c, authorize=lambda: True)


def test_caps_exact_quote_policy_and_duplicate_binding(tmp_path):
    a = setup(tmp_path)
    generation = [fixture_call(a.policy, str(i), body()) for i in range(64)]
    judging = [fixture_call(a.policy, f'j{i}', judge(), phase='judge') for i in range(64)]
    assert generation[0].adjusted == 19456 and judging[0].adjusted == 32512
    assert quote(a.policy, generation)['gross_micro_usd'] == 1_867_776
    assert quote(a.policy, judging)['gross_micro_usd'] == 3_121_152
    with pytest.raises(ValueError):
        quote(a.policy, generation + [generation[0]])
    with pytest.raises(ValueError):
        quote(a.policy, [generation[0], judging[0]])
    c = generation[0]
    with pytest.raises(Blocked):
        a.enqueue([c], Approval(digest('bad'), digest('fixture'), a.clock()+30, 'simulation'))
    with pytest.raises(Blocked):
        a.enqueue([c], Approval(digest(quote(a.policy, [c])), digest('x'), a.clock()-1, 'simulation'))
    enqueue(a, [c])
    with pytest.raises(sqlite3.IntegrityError):
        enqueue(a, [c])
    for changed in (replace(c, ceiling=1), replace(c, body=c.body+b' '), replace(c, environment=digest('flex')),
                    replace(c, adjusted=1), replace(c, phase='judge'), replace(c, authority=digest('other'))):
        with pytest.raises(ValueError):
            a.start(changed, lambda: True)
    with pytest.raises(ValueError):
        fixture_call(a.policy, 'test', body(), phase='hydrogen-trial')
    with pytest.raises(Blocked):
        StandardCloud(a, permits=lambda *a: True)
    assert a.ledger.totals()['reserved'] == 0


def test_oversized_changed_or_stale_preflight(tmp_path):
    a = setup(tmp_path)
    for kind in ('overflow', 'wrong_hash', 'wrong_mode', 'bool', 'tools', 'sampling', 'instructions'):
        payload = body()

        def counter(raw, model, revision):
            audit = Simulated().count(raw, model, revision)
            if kind == 'overflow':
                audit['tokens'] = 4096
            elif kind == 'wrong_hash':
                audit['sha256'] = digest('wrong')
            elif kind == 'wrong_mode':
                audit['mode'] = 'approved'
            elif kind == 'bool':
                audit['tokens'] = True
            else:
                pytest.fail('Invalid prompt reached token counter')
            return audit

        if kind == 'tools':
            payload['tools'] = []
        if kind == 'sampling':
            payload['generationConfig']['temperature'] = 1.
        if kind == 'instructions':
            payload['systemInstruction']['parts'][0]['text'] = 'Changed'
        with pytest.raises(ValueError):
            preflight(a.policy, 'generation', 'q', payload, principal='a',
                      authorization=a.policy.authorization_sha256, counter=counter)


def test_atomic_last_project_reservation_and_no_duplicate_send(tmp_path):
    a = setup(tmp_path, funding=dict(carried=30_000_000 - 29_184))
    c, next_call = submit(a), submit(a, 'next')
    barrier, mock = Barrier(5), Simulated(success())

    def compete(i):
        worker = Authority(a.ledger, a.policy, clock=a.clock)
        barrier.wait(10)
        try:
            return Dispatcher(worker, mock).send(c, authorize=lambda: True).state
        except Blocked:
            return 'blocked'

    with ThreadPoolExecutor(5) as workers:
        outcomes = list(workers.map(compete, range(5)))
    assert outcomes.count('received') == 1 and mock.sent == [c.identity]
    a.clock.advance(60)
    with pytest.raises(ValueError, match='exceed'):
        send(a, next_call, success())
    assert a.ledger.totals()['reserved'] == 30_000_000
    assert a.status(next_call)['state'] == 'queued'
    a.ledger.reconcile(c.identity, 0, evidence=digest('zero fixture'))
    assert a.status(c)['reconciled'] and a.status(c)['state'] == 'received'
    assert send(a, next_call, success()).state == 'received'
    with pytest.raises(Blocked):
        send(a, c, success())


@pytest.mark.parametrize('constraint', ['per_user', 'per_day', 'per_request', 'activity', 'posts'])
def test_budget_limits(tmp_path, constraint):
    kwargs = {constraint: 29184} if constraint.startswith('per_') else {}
    if constraint == 'activity':
        kwargs['funding'] = dict(allocations={'generation': 29184})
    if constraint == 'posts':
        kwargs['max_interactive_posts'] = 1
    a = setup(tmp_path, **kwargs)
    if constraint == 'per_request':
        with pytest.raises(Blocked):
            submit(a, 'oversize', 'judge')
        return
    phase = 'interactive' if constraint == 'posts' else 'generation'
    c = submit(a, 'one', phase)
    send(a, c, success())
    a.clock.advance(15)
    next_call = submit(a, 'two', phase)
    with pytest.raises((ValueError, Blocked)):
        send(a, next_call, success())
    assert not a.status(next_call)['reserved']
    if constraint == 'per_user':
        a.cancel(next_call)
        assert send(a, submit(a, 'three', user='other'), success()).state == 'received'


def test_rolling_count_shared_priority_deadline_and_adjustment(tmp_path):
    a = setup(tmp_path, adjusted=33_000)
    background = submit(a, 'background', 'judge')
    interactive = submit(a, 'reader', 'interactive')
    with pytest.raises(Blocked, match='priority'):
        send(a, background, success())
    assert send(a, interactive, success(inputs=1000)).adjusted == 1150
    with pytest.raises(Blocked, match='cooling'):
        send(a, background, success())
    a.clock.advance(10)
    with pytest.raises(Blocked, match='Rolling'):
        send(a, background, success())
    a.clock.advance(50)
    assert send(a, background, success()).adjusted == 230
    queued = submit(a, 'gone', 'interactive')
    a.clock.advance(31)
    assert a.status(queued)['state'] == 'cancelled'
    with pytest.raises(Blocked):
        send(a, queued, success())
    assert a.metrics()['activities'][0]['adjusted_last_minute'] == 0


def test_hints_backoff_and_restart_then_gradual_recovery(tmp_path):
    a = setup(tmp_path, hydrogen=True)
    first = submit(a)
    fake = Reply(429, {'error': {'message': 'SENSITIVE', 'details': [
        {'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '120.2s'}]}}, retry_after=100)
    assert retry_seconds(fake, a.clock()) == 121
    assert retry_seconds(Reply(429, retry_after=formatdate(a.clock()+240, usegmt=True)), a.clock()) == 240
    assert retry_seconds(Reply(429, retry_after='hidden'), a.clock()) == 0
    assert send(a, first, fake).state == 'rejected'
    assert 'SENSITIVE' not in str(a.status(first))
    assert a.status(first)['reserved'] == 29184
    a = Authority(a.ledger, a.policy, clock=a.clock, jitter=lambda: 0.)
    assert send(a, submit(a, 'hydrogen', 'hydrogen-trial'), success(model=HYDROGEN)).state == 'received'
    second = submit(a, 'new')
    a.clock.advance(120)
    a.review(FLASH, evidence=digest('review'))
    with pytest.raises(Blocked):
        send(a, second, success())
    a.clock.advance(1)
    send(a, second, Reply(429))
    third = submit(a, 'third')
    a.clock.advance(40)
    with pytest.raises(Blocked):
        send(a, third, success())
    a.review(FLASH, evidence=digest('review'))
    send(a, third, Reply(429))
    a.review(FLASH, evidence=digest('review'))
    a.clock.advance(299)
    fourth = submit(a, 'fourth')
    with pytest.raises(Blocked):
        send(a, fourth, success())
    a.clock.advance(1)
    for i in range(3):
        send(a, fourth if not i else submit(a, f'success-{i}'), success())
        a.clock.advance(80)
    assert a.metrics()['models'][0]['interval'] == 72.
    assert a.metrics()['activities'][0]['rate_limited'] == 3
    assert a.status(first)['state'] == 'rejected'


@pytest.mark.parametrize('shared', [True, False])
def test_quota_scopes_require_reset_evidence(tmp_path, shared):
    a = setup(tmp_path, hydrogen=True)
    limits = {} if shared else {'model': FLASH}
    failure = Reply(429, {'error': {'details': [{'@type': 'type.googleapis.com/google.rpc.QuotaFailure',
                      'violations': [{'quotaDimensions': limits, 'description': 'private limit'}]}]}})
    c = submit(a)
    outcome = send(a, c, failure)
    assert outcome.quota_scope == ('shared' if shared else 'model')
    assert 'private limit' not in str(a.status(c))
    a.clock.advance(900)
    hydrogen = submit(a, 'trial', 'hydrogen-trial')
    if shared:
        with pytest.raises(Blocked):
            send(a, hydrogen, success(model=HYDROGEN))
        a.review(HYDROGEN, evidence=digest('review'), quota_change=digest('reset'))
    assert send(a, hydrogen, success(model=HYDROGEN)).state == 'received'
    with pytest.raises(ValueError):
        a.review(FLASH, evidence=digest('review'))
    a.review(FLASH, evidence=digest('review'), quota_change=digest('reset'))
    assert send(a, submit(a, 'resumed'), success()).state == 'received'


def die_in_worker(ledger, policy, request, instant, boundary, marker):
    authority = Authority(ledger, policy, clock=Clock(instant))
    if boundary == 'before_intent':
        os._exit(21)
    authority.start(request, lambda: True)
    if boundary == 'after_send':
        marker.write_text('one simulated post')
    os._exit(22)


@pytest.mark.parametrize('boundary', ['before_intent', 'after_intent', 'after_send'])
def test_process_death_and_reconciliation(tmp_path, boundary):
    a = setup(tmp_path)
    c = submit(a, 'first')
    marker = tmp_path / 'send'
    worker = multiprocessing.get_context('spawn').Process(
        target=die_in_worker, args=(a.ledger, a.policy, c, a.clock(), boundary, marker))
    worker.start()
    worker.join(20)
    assert worker.exitcode == (21 if boundary == 'before_intent' else 22)
    assert marker.exists() == (boundary == 'after_send')
    other = Authority(a.ledger, a.policy, clock=a.clock)
    if boundary == 'before_intent':
        assert other.status(c)['state'] == 'queued' and not other.status(c)['reserved']
        assert send(other, c, success()).state == 'received'
        return
    assert other.status(c)['state'] == 'in_flight' and other.status(c)['reserved'] == 29184
    other.clock.advance(100)
    next_one = submit(other, 'next')
    with pytest.raises(Blocked):
        send(other, next_one, success())
    other.interrupt(c, digest('confirmed worker exit'))
    assert other.status(c)['state'] == 'uncertain'
    with pytest.raises(Blocked):
        other.review(FLASH, evidence=digest('review'))
    other.ledger.reconcile(c.identity, 125, evidence=digest('posted'))
    assert other.status(c)['reconciled'] and other.status(c)['settled'] == 125
    other.review(FLASH, evidence=digest('review'))
    with pytest.raises(Blocked):
        send(other, c, success())
    assert send(other, next_one, success()).state == 'received'


@pytest.mark.parametrize('failure', [Reply(408), Reply(500), Reply(503), Reply(302), TimeoutError(),
                                     ConnectionError(), Reply(), success(model=HYDROGEN)])
def test_uncertain_never_retried(tmp_path, failure):
    a = setup(tmp_path)
    c = submit(a)
    mock = Simulated(failure)
    service = Dispatcher(a, mock)
    assert service.send(c, authorize=lambda: True).state == 'uncertain'
    assert a.status(c)['reserved'] == c.ceiling
    a.clock.advance(600)
    with pytest.raises(Blocked):
        service.send(c, authorize=lambda: True)
    assert mock.sent == [c.identity]


@pytest.mark.parametrize('field,value', [
    ('thoughtsTokenCount', -1), ('candidatesTokenCount', True), ('totalTokenCount', 1),
    ('promptTokenCount', 4097), ('cachedContentTokenCount', 1), ('toolUsePromptTokenCount', 1),
    ('trafficType', 'PROVISIONED_THROUGHPUT'), ('candidatesTokenCount', 3073),
])
def test_inconsistent_receipt_never_credits_capacity(tmp_path, field, value):
    a = setup(tmp_path)
    c = submit(a)
    raw = success().json()
    raw['usageMetadata'][field] = value
    assert send(a, c, Reply(200, raw)).state == 'uncertain'
    assert a.metrics()['activities'][0]['adjusted_last_minute'] == c.adjusted


def test_truncation_and_duplicate_receipt(tmp_path):
    a = setup(tmp_path)
    c = submit(a)
    result = send(a, c, success(finish='MAX_TOKENS', outputs=0, thoughts=3072, identity='one'))
    assert result.state == 'truncated' and result.text is None
    assert a.status(c)['reserved'] == c.ceiling
    a.clock.advance(10)
    duplicate = send(a, submit(a, 'another'), success(identity='one'))
    assert duplicate.reason == 'duplicate_response_id' and duplicate.text is None
    assert a.metrics()['activities'][0]['missing'] == 2


def test_stale_permissions_expired_credits_and_failure_of_the_ledger(tmp_path):
    a = setup(tmp_path, credit_expires_at=Clock()()+15)
    c = submit(a)
    with pytest.raises(Blocked):
        a.start(c, lambda: False)
    assert a.status(c)['reserved'] == 0
    a.clock.advance(15)
    with pytest.raises(Blocked):
        a.start(c, lambda: True)
    mock = Simulated(success())
    gateway = Dispatcher(a, mock)
    a.ledger.path.rename(tmp_path / 'ledger-offline')
    assert gateway.generate_once(body(), principal='reader', attempt='none', authorize=lambda: True) is None
    assert not mock.sent and not a.ledger.path.exists()


def test_authority_rotation_blocks_old_workers_and_preserves_cooldown(tmp_path):
    a = setup(tmp_path)
    c = submit(a, '1')
    send(a, c, Reply(429, retry_after=102))
    stale = submit(a, '2')
    a.clock.advance(1)
    policy = mock_policy(a.clock, authorization_sha256=digest('new'))
    current = a.renew(policy, digest('renew'))
    assert current.status(stale)['state'] == 'cancelled'
    with pytest.raises(Blocked):
        a.start(stale, lambda: True)
    current.review(FLASH, evidence=digest('review'))
    fresh = submit(current, '3')
    with pytest.raises(Blocked):
        current.start(fresh, lambda: True)
    current.clock.advance(101)
    assert send(current, fresh, success()).state == 'received'
    current.disable(digest('stop now'))
    with pytest.raises(Blocked):
        submit(current, '4')


def test_interactive_deadline_and_late_result_keeps_reservation(tmp_path):
    a = setup(tmp_path)
    c = submit(a, 'late', 'interactive')
    returned, release = Event(), Event()

    class Slow(Simulated):
        def send(self, env, call, timeout):
            assert 0 < timeout <= .1
            release.wait(3)
            returned.set()
            return super().send(env, call, timeout)

    fake = Slow(success())
    service = Dispatcher(a, fake)
    try:
        assert service.send(c, authorize=lambda: True, timeout=.1).reason == 'deadline'
    finally:
        release.set()
    assert returned.wait(2)
    assert a.status(c)['state'] == 'uncertain' and a.status(c)['reserved'] == 29184
    with pytest.raises(Blocked):
        service.send(c, authorize=lambda: True)


def test_expiry_during_auth_and_no_automatic_replacement(tmp_path):
    a = setup(tmp_path, billing_valid_until=Clock()()+2)
    c = submit(a)
    mock = Simulated(success())
    service = Dispatcher(a, mock)

    def changed():
        a.clock.advance(3)
        return True

    with pytest.raises(Blocked):
        service.send(c, authorize=changed)
    assert not mock.sent and not a.status(c)['reserved']
    assert service.generate_once(body(), principal='reader', attempt='blocked', authorize=lambda: True) is None
    assert not mock.sent


def test_deadline_bounds_slow_preflight_and_prevents_late_send(tmp_path):
    a = setup(tmp_path)
    release, returned = Event(), Event()

    class SlowCount(Simulated):
        def count(self, *args):
            release.wait(3)
            returned.set()
            return super().count(*args)

    sender = SlowCount(success())
    gateway = Dispatcher(a, sender)
    try:
        assert gateway.generate_once(body(), principal='reader', attempt='late',
                                     authorize=lambda: True, timeout=.1) is None
        assert not returned.is_set()
    finally:
        release.set()
    assert returned.wait(2)
    assert not sender.sent and not a.metrics()['activities']


def test_permission_revoked_while_counting_cancels_before_spend(tmp_path):
    a = setup(tmp_path)
    permitted = [True]

    class Count(Simulated):
        def count(self, *args):
            permitted[0] = False
            return super().count(*args)

    sender = Count(success())
    gateway = Dispatcher(a, sender)
    assert gateway.generate_once(body(), principal='reader', attempt='revoked', authorize=lambda: permitted[0]) is None
    assert not sender.sent and not a.metrics()['activities']


def test_cloud_adapter_requires_current_authority_even_for_count(tmp_path, monkeypatch):
    """No SDK, credentials or network. Exercise both HTTP boundaries with a local double."""
    from contextlib import contextmanager
    from rag_lab.copilot.contracts import ACTIVITY
    from rag_lab.evaluation.m5 import cloud_environment
    from rag_lab.evaluation.project_budget import ProjectBudget
    from rag_lab.llms import cloud

    posts = []
    clock = Clock()
    permissions = set()
    change_on_open = False

    class Offline:
        def post(self, endpoint, **kwargs):
            assert kwargs['allow_redirects'] is False
            posts.append((endpoint, kwargs))
            if endpoint.endswith(':countTokens'):
                assert set(kwargs['json']) == {'contents', 'systemInstruction'}
                return Reply(data={'totalTokens': 75})
            assert endpoint.endswith(':generateContent')
            return success()

    @contextmanager
    def fake_session(project):
        assert project == 'synthetic-copilot'
        if change_on_open:
            clock.advance(90_000)
        yield Offline()

    monkeypatch.setattr(cloud, 'cloud_session', fake_session)
    # The isolated adapter double is the only implementation of HTTP in this test.
    sample = mock_policy(clock, phases=('generation',))
    config = sample.model_dump()
    config['mode'] = 'approved'
    config['models'][0]['tier_verified'] = True
    policy = Policy(**config)
    ledger = ProjectBudget.initialize(tmp_path / 'fake-adapter-only.sqlite', policy.project,
        ceiling=100_000, activities={ACTIVITY['generation']: 100_000}, carried_settled=0,
        carried_reserved=0, reconciliation=digest('mock record'))
    operator = Authority(ledger, policy, clock=clock)
    operator.install()
    transport = StandardCloud(operator, permits=lambda stage, *args: stage in permissions)

    def count(counter=transport):
        return preflight(policy, 'generation', 'test', body(), principal='test',
                         authorization=policy.authorization_sha256, counter=counter)

    with pytest.raises(ValueError, match='authorized project counter'):
        count(Simulated().count)
    with pytest.raises(Blocked, match='token-count'):
        count()
    assert not posts
    permissions.add('count')
    call = count()
    assert call.prompt_tokens == 75 and len(posts) == 1 and ledger.totals()['reserved'] == 0
    permissions.add('generation')
    with pytest.raises(Blocked, match='Intent missing'):
        transport.send(cloud_environment(policy.project, FLASH, FLASH), call, 20)
    with pytest.raises(Blocked):
        Dispatcher(Authority(ledger, policy, clock=clock), transport)
    operator.enqueue([call], Approval(digest(quote(policy, [call])), digest('mock only'),
                                      clock()+60, policy.mode))
    receipt = Dispatcher(operator, transport).send(call, authorize=lambda: True)
    assert receipt.state == 'received' and len(posts) == 2
    assert posts[1][1]['data'] == call.body and posts[1][1]['headers']['Content-Type'] == 'application/json'
    clock.advance(60)
    change_on_open = True
    with pytest.raises(Blocked, match='stale'):
        count()
    with pytest.raises(Blocked, match='stale'):
        count()
    assert len(posts) == 2
