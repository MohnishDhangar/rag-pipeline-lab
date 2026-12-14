"""End-to-end authorization and recovery on synthetic sources with no external services."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import re
import secrets
import shutil
import threading

import pytest
from starlette.testclient import TestClient as ASGIClient

from rag_lab.application.research import create_app
from rag_lab.application.research_access import Denied, Research, Unavailable, token_digest
from rag_lab.copilot import bundles
from rag_lab.copilot.fixture import install_fixture, make_source
from rag_lab.evaluation.experiment import file_digest

ORIGIN = 'https://lab.invalid'
DEMO = 'http://127.0.0.1:8877'


def client_for(app, **kwargs):
    # Some offline Linux runners cannot use asyncio's socketpair for thread
    # wakeups. A timer also bounds the select wait in these in-process tests.
    def loop_factory():
        loop = asyncio.new_event_loop()

        def tick():
            loop.call_later(.01, tick)

        tick()
        return loop
    return ASGIClient(app, backend_options={'loop_factory': loop_factory}, **kwargs)


def post(client, action, **fields):
    return client.post(action, headers={'Origin': str(client.base_url).rstrip('/')}, data=fields)


def csrf(response):
    return re.search('name="csrf" value="([^"]+)"', response.text).group(1)


def links(page):
    return re.findall('href="(/excerpt/[^"]+)"', page.text)


@pytest.fixture(scope='module')
def source(tmp_path_factory):
    # Test the private policy on an operator bundle with the tiny synthetic tokenizer.
    root = tmp_path_factory.mktemp('private')
    docs = tmp_path_factory.mktemp('synthetic')
    make_source(docs)
    tokenizer = docs / 'fixture-tokenizer.json'
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(bundles, 'BGE_SHA', file_digest(tokenizer))
        for name in ('first', 'second'):
            bundles.stage(root, name, docs, [docs / 'papers'], tokenizer)
            bundles.switch(root, name)
        yield root


@pytest.fixture
def private(source, tmp_path):
    store = tmp_path / 'app'
    shutil.copytree(source, store)
    settings = tmp_path / 'policy.json'
    manifests = [bundles.read(p) for p in (store / 'versions').glob('*/bundle.manifest.json')]
    editions = manifests[0]['editions']
    tokens = [secrets.token_urlsafe(32) for _ in range(2)]
    users = dict(a=dict(token_sha256=token_digest(tokens[0]), editions=editions.copy()),
                 b=dict(token_sha256=token_digest(tokens[1]), editions={'birch': editions['birch']}))
    policy = dict(schema_version='private-search-v1', origin=ORIGIN, backend='bm25',
                  users=users, bundles=[m['identity'] for m in manifests])

    def save():
        path = settings.with_suffix('.next')
        path.touch(mode=0o600, exist_ok=False)
        path.write_text(json.dumps(policy))
        path.replace(settings)

    save()
    return store, settings, tokens, policy, save


def test_fixture_loopback_cookie_and_references(tmp_path, monkeypatch):
    install_fixture(tmp_path)
    app = create_app(tmp_path, fixture=True)
    with client_for(app, base_url=DEMO, client=('127.0.0.1', 123)) as client:
        assert client.get('/ready').status_code == 200
        assert client.get('/', headers={'host': 'elsewhere.invalid'}).status_code == 404
        assert client.get('/', headers={'x-forwarded-for': '127.0.0.1'}).status_code == 404
        assert client.post('/login', data={'credential': 'Ada'}).status_code == 404
        assert client.post('/login', headers={'origin': DEMO}, json={}).status_code == 404
        page = post(client, '/login', credential='Ada')
        assert page.status_code == 200 and 'Open demo' not in page.text
        assert 'no-store' in page.headers['cache-control']
        assert "frame-ancestors 'none'" in page.headers['content-security-policy']
        assert post(client, '/search', question='Alder', csrf='wrong').status_code == 404
        assert post(client, '/search', question='Alder', csrf=csrf(page), paper='alder').status_code == 404
        query = 'Compare sampling points and boundary conditions in Alder and Birch.'
        answer = post(client, '/search', question=query, csrf=csrf(page))
        service = app.state.research
        turn = service.session(client.cookies['rag-demo']).history[0]
        control = service.engine.replay(query)
        assert turn.result.trace['context_ids'] == control.trace['context_ids']
        assert turn.result.context == control.context
        assert links(answer) and 'SOURCE ' not in answer.text
        assert 'Check the units and experimental conditions' in answer.text
        assert 'Invalid' not in answer.text
        assert 'Check your question' in post(client, '/search', question=' ', csrf=csrf(page)).text
        assert post(client, '/logout', csrf=csrf(page)).status_code == 200
        assert client.get(links(answer)[0]).status_code == 404
    with client_for(app, base_url=DEMO, client=('192.0.2.1', 123)) as client:
        assert client.get('/').status_code == 404
    monkeypatch.setattr('rag_lab.copilot.fixture.synthetic_editions', lambda: {})
    with pytest.raises(Unavailable):
        Research(tmp_path, fixture=True)


def test_single_field_gaps_remain_visible_with_related_passages(private):
    store, settings, tokens, _, _ = private
    app = create_app(store, settings)
    with client_for(app, base_url=ORIGIN) as client:
        home = post(client, '/login', credential=tokens[0])
        answer = post(client, '/search', csrf=csrf(home),
                      question='What boundary conditions were used in the Cedar cavity experiment?')
        turn = app.state.research.session(client.cookies['__Host-rag']).history[0]
        assert len(turn.result.cells) == 1 and turn.result.cells[0].status == 'incomplete'
        assert links(answer) and 'No clear match' in answer.text
        assert 'No clear match' in client.get('/turn/' + turn.trace_id).text


def test_rendered_load_reproduces_direct_service_and_separates_readers(private):
    from scripts.copilot.load import asgi_requests, service_requests

    store, settings, tokens, _, _ = private
    cases = ['How many sampling points were used in Birch?', 'What time step did Birch use?']
    direct = Research(store, settings)
    try:
        _, _, expected, _ = service_requests(direct, tokens, cases, 3)
    finally:
        direct.close()
    app = Research(store, settings)
    sessions, _, rows, _ = asyncio.run(asgi_requests(app, tokens, cases, 3))
    assert len(set(sessions)) == 2 and len({r['trace'] for r in rows}) == 6
    for row, control in zip(rows, expected, strict=True):
        for key in ('user', 'position', 'candidates', 'context', 'missing', 'comparisons'):
            assert row[key] == control[key]


def test_private_session_and_link_isolation_revoke_and_rollback(private, caplog):
    store, settings, tokens, policy, save = private
    app = create_app(store, settings)
    with (client_for(app, base_url=ORIGIN) as a, client_for(app, base_url=ORIGIN) as b):
        assert 'demo' not in a.get('/').text
        assert post(a, '/login', credential='Ada').status_code == 404
        home = post(a, '/login', credential=tokens[0])
        cookie = home.history[0].headers['set-cookie'].lower()
        assert all(x in cookie for x in ('__host-rag', 'secure', 'httponly', 'samesite=strict', 'path=/'))
        limited = post(b, '/login', credential=tokens[1])
        assert 'Alder Flow' not in limited.text and 'Cedar Transport' not in limited.text
        page = post(a, '/search', csrf=csrf(home), question='Alder sampling points <script>bad()</script>')
        assert '<script>' not in page.text
        excerpt = links(page)[0]
        trace = excerpt.split('/')[2]
        history, feedback = '/turn/' + trace, '/feedback/' + trace
        pdf = excerpt.replace('excerpt', 'pdf')
        preview = excerpt.replace('excerpt', 'preview')
        assert '<mark' in a.get(excerpt).text
        assert a.get(preview).content.startswith(b'\x89PNG')
        assert sha256(a.get(pdf).content).hexdigest() == policy['users']['a']['editions']['alder']
        assert 'Alder Flow' in a.get(history).text
        for url in (excerpt, history, preview, pdf):
            assert b.get(url).status_code == 404
        assert post(b, feedback, csrf=csrf(limited), reason='helpful').status_code == 404
        assert post(a, feedback, csrf=csrf(page), reason='arbitrary').status_code == 404
        assert post(a, feedback, csrf=csrf(page), reason='wrong_page').status_code == 200
        saved = json.loads((store / 'feedback.jsonl').read_text())
        assert set(saved) == {'trace', 'reason', 'time'} and saved['trace'] == trace
        assert all(t not in caplog.text for t in [*tokens, 'sampling points', 'Alder', 'Cedar'])
        del policy['users']['a']['editions']['alder']
        save()
        for _ in range(2):
            for url in (excerpt, history, preview, pdf):
                assert a.get(url).status_code == 404
            assert post(a, feedback, csrf=csrf(page), reason='wrong_page').status_code == 404
            current = a.get('/')
            assert 'Alder' not in current.text and trace not in current.text
            assert 'Birch Basin' in current.text
            bundles.switch(store)
        assert (store / 'feedback.jsonl').read_text().count('\n') == 1


def test_expires_rejects_changed_credentials_and_denies_disabled_or_misconfigured_service(private):
    store, settings, tokens, policy, save = private
    with pytest.raises(Unavailable):
        Research(store, fixture=True)
    now = [100]
    service = Research(store, settings, clock=lambda: now[0])
    sid = service.login(tokens[0])
    now[0] += 1801
    with pytest.raises(Denied):
        service.authorize(sid)
    sid = service.login(tokens[1])
    policy['users']['b']['token_sha256'] = token_digest(secrets.token_urlsafe(32))
    save()
    with pytest.raises(Denied):
        service.authorize(sid)
    policy['search'] = False
    save()
    with client_for(create_app(store, service=service), base_url=ORIGIN) as client:
        assert client.get('/health').status_code == 200
        assert client.get('/ready').status_code == 503
        assert client.get('/').status_code == 503
    policy['search'] = True
    policy['backend'] = 'colbert'
    save()
    with pytest.raises(Unavailable):
        service.state()
    policy['backend'] = 'bm25'
    save()
    settings.chmod(0o644)
    with pytest.raises(Unavailable):
        service.state()
    settings.chmod(0o600)
    settings.write_text('{"users": {}, "users":{}}')
    with pytest.raises(Unavailable):
        service.state()


def test_single_paper_mode_and_in_flight_revocation(private, monkeypatch):
    store, settings, tokens, policy, save = private
    policy['comparisons'] = False
    save()
    service = Research(store, settings)
    sid = service.login(tokens[0])
    access = service.authorize(sid)
    for q in ('Compare Alder with Birch.', 'Which sampling points?'):
        with pytest.raises(Denied):
            service.search(sid, access, q, [])
    turn = service.search(sid, access, 'Alder says it uses sampling points.', [])
    assert turn.result.request.selected == ('alder',)
    assert {p.paper_id for p in turn.result.passages} == {'alder'}
    engine = service.engine
    search = engine.search

    def revoke_during_ranking(*args, **kwargs):
        response = search(*args, **kwargs)
        policy['users']['a']['editions'].pop('alder')
        save()
        return response

    monkeypatch.setattr(engine, 'search', revoke_during_ranking)
    with pytest.raises(Denied):
        service.search(sid, access, 'Alder points?', [])
    assert not service.session(sid).history
    assert 'alder' not in service.authorize(sid).allowed


def test_provider_outage_and_external_grants(private):
    store, settings, tokens, policy, save = private
    calls = []

    class Offline:
        def answer(self, result, *, authorize, attempt):
            calls.append(authorize().session.principal)
            raise TimeoutError

    service = Research(store, settings, answers=Offline())
    for enabled, permitted in [(False, True), (True, False), (True, True)]:
        policy['generation'] = enabled
        user = policy['users']['a']
        user['cloud_editions'] = user['editions'].copy() if permitted else {}
        save()
        sid = service.login(tokens[0])
        access = service.authorize(sid)
        turn = service.search(sid, access, 'Alder sampling points', [])
        assert turn.result.passages and turn.answer is None
        assert not calls
        if enabled and permitted:
            for _ in range(2):
                page = service.request_quotes(sid, access, turn.trace_id)
                assert page.answer is None and page.requested_answer
        else:
            with pytest.raises(Denied):
                service.request_quotes(sid, access, turn.trace_id)
        assert len(calls) == int(enabled and permitted)
    assert service.search(sid, service.authorize(sid), 'velocimetry', []).result.missing == ('alder',)
    assert len(calls) == 1


def test_explicit_quote_on_private_ui_and_outage_without_retries(private, tmp_path, caplog):
    from rag_lab.copilot.answers import QuotedAnswers
    from rag_lab.copilot.dispatch import Dispatcher
    from rag_lab.copilot.simulation import Clock, Simulated, mock_policy, success, temporary_authority

    store, settings, tokens, policy, save = private
    policy['generation'] = True
    user = policy['users']['a']
    user['cloud_editions'] = user['editions'].copy()
    save()
    clock = Clock()
    authority = temporary_authority(tmp_path, mock_policy(clock), clock)
    fake = Simulated()
    app = create_app(store, settings, answers=QuotedAnswers(Dispatcher(authority, fake)))
    question = 'How many sampling points did the cavity experiment in Alder use?'
    with (client_for(app, base_url=ORIGIN) as a, client_for(app, base_url=ORIGIN) as b):
        home = post(a, '/login', credential=tokens[0])
        other = post(b, '/login', credential=tokens[1])
        page = post(a, '/search', csrf=csrf(home), question=question, replace='1')
        action = re.search('action="(/quote/[^"]+)"', page.text).group(1)
        assert 'Gemini Cloud' in page.text and not fake.sent
        assert post(b, action, csrf=csrf(other)).status_code == 404
        assert post(a, action, csrf='wrong').status_code == 404
        assert not fake.sent
        session = app.state.research.session(a.cookies['__Host-rag'])
        result = session.history[0].result
        cell = result.cells[0]
        quote = 'The cavity experiment used 50 sampling points.'
        data = dict(cells=[dict(paper_id=cell.paper_id, property=cell.property, disposition='quoted',
                                claims=[dict(text=quote, quote=quote, passage_ids=[cell.passage_ids[0]])])])
        fake.replies.extend([success(json.dumps(data)), TimeoutError()])
        response = post(a, action, csrf=csrf(page))
        assert 'Quoted evidence' in response.text and '[SOURCE ' in response.text
        assert quote in a.get(links(response)[0]).text
        assert post(a, action, csrf=csrf(page)).text == response.text
        assert len(fake.sent) == 1
        clock.advance(11)
        page = post(a, '/search', csrf=csrf(home), question=question, replace='1')
        action = re.search('action="(/quote/[^"]+)"', page.text).group(1)
        for _ in range(2):
            fallback = post(a, action, csrf=csrf(home))
            assert 'Quotation unavailable' in fallback.text and links(fallback)
        assert len(fake.sent) == 2 and len(set(fake.sent)) == 2
        assert authority.metrics()['activities'][0]['missing'] == 1
        policy['generation'] = False
        save()
        assert post(a, action, csrf=csrf(page)).status_code == 404
        home = a.get('/')
        local = post(a, '/search', csrf=csrf(home), question=question)
        assert 'Gemini Cloud' not in local.text and links(local) and len(fake.sent) == 2
        assert question not in caplog.text and quote not in caplog.text


def test_corrupt_link_stays_closed_until_recovery(private):
    store, settings, tokens, policy, save = private
    with client_for(create_app(store, settings), base_url=ORIGIN) as c:
        page = post(c, '/login', credential=tokens[0])
        excerpt = links(post(c, '/search', question='Alder sampling points', csrf=csrf(page)))[0]
        root, _ = bundles.active_root(store)
        pdf = root / 'pdf' / (policy['users']['a']['editions']['alder'] + '.pdf')
        pdf.chmod(0o600)
        pdf.write_bytes(b'corrupt')
        assert c.get(excerpt).status_code == 503
        assert c.get('/ready').status_code == 503
        assert c.get('/').status_code == 503
        bundles.switch(store)
        assert c.get('/ready').status_code == 200
        assert c.get(excerpt).status_code == 404


def test_rollback_while_five_searches_in_progress(private, monkeypatch):
    store, settings, tokens, policy, save = private
    service = Research(store, settings)
    sessions = [service.login(tokens[0]) for _ in range(5)]
    entered = threading.Barrier(6, timeout=15)
    released = threading.Event()
    search = service.engine.search

    def hold(*args, **kwargs):
        result = search(*args, **kwargs)
        entered.wait()
        assert released.wait(15)
        return result

    monkeypatch.setattr(service.engine, 'search', hold)

    def run(sid):
        with service.session(sid).lock:
            with pytest.raises(Denied):
                service.search(sid, service.authorize(sid), 'Alder sampling points', [])
            access = service.authorize(sid)
            assert not access.session.history and 'alder' not in access.allowed
            result = service.search(sid, access, 'Birch sampling points', []).result
            assert result.passages and {p.paper_id for p in result.passages} == {'birch'}
            return result.trace['bundle']

    with ThreadPoolExecutor(5) as pool:
        pending = [pool.submit(run, sid) for sid in sessions]
        entered.wait()
        policy['users']['a']['editions'].pop('alder')
        save()
        previous = bundles.switch(store)
        released.set()
        assert all(f.result() == previous['identity'] for f in pending)


def test_cpu_worker_rechecks_queued_permissions_before_ranking(private, monkeypatch):
    """Use a local lexical stand-in and a clocked pause, never load a neural model in CI."""
    from contextlib import nullcontext
    import sys
    from types import SimpleNamespace

    from rag_lab.application.research_access import Settings

    store, settings, tokens, policy, save = private
    service = Research(store, settings)
    with pytest.raises(ValueError, match='neural backend'):
        Settings.model_validate(dict(policy, neural_threads=1))
    for bad in (False, 0, -1, 100_000):
        with pytest.raises(ValueError):
            Settings.model_validate(dict(policy, backend='comparison', neural_threads=bad))

    def state():
        return service.engine, Settings.model_validate(dict(bundles.read(settings),
                                                             backend='comparison', neural_threads=1))

    monkeypatch.setattr(service, 'state', state)
    entered, proceed = threading.Event(), threading.Event()
    calls, threads = [], []

    def configure(n):
        threads.append(n)
        entered.set()
        assert proceed.wait(10)

    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(
        get_num_threads=lambda: 2, set_num_threads=configure, inference_mode=nullcontext))
    original = service.engine.search

    def rank(*args, **kwargs):
        calls.append(threading.get_ident())
        return original(*args, **kwargs)

    monkeypatch.setattr(service.engine, 'search', rank)
    sid = service.login(tokens[0])

    def request(q):
        with service.session(sid).lock:
            return service.search(sid, service.authorize(sid), q, [])

    with ThreadPoolExecutor(1) as caller:
        task = caller.submit(request, 'Alder sampling points')
        try:
            assert entered.wait(10)
            policy['users']['a']['editions'].pop('alder')
            save()
        finally:
            proceed.set()
        with pytest.raises(Denied):
            task.result(timeout=10)
    assert not calls
    turn = request('Birch sampling points')
    assert turn.result.passages and {p.paper_id for p in turn.result.passages} == {'birch'}
    assert len(calls) == 1 and calls[0] != threading.get_ident() and threads == [1, 1]
    service.close()


def test_local_reader_requires_this_machine_origin_and_terminal_password(private):
    from rag_lab.application.local_reader import local_app

    store, _, _, _, _ = private
    with local_app(store, 'bm25', 8877) as (app, password):
        assert len(password) >= 40
        auth = ('reader', password)
        with client_for(app, base_url=DEMO, client=('192.0.2.33', 23)) as remote:
            assert remote.get('/', auth=auth).status_code == 404
        with client_for(app, base_url=DEMO, client=('127.0.0.1', 123)) as client:
            for url in ('/', '/ready', '/health', '/site.css'):
                denied = client.get(url)
                assert denied.status_code == 401 and 'Alder' not in denied.text
                assert 'no-store' in denied.headers['cache-control']
                assert 'Basic' in denied.headers['www-authenticate']
            assert client.get('/', auth=('reader', 'Ada')).status_code == 401
            for header in [{'host': '127.0.0.1:8878'}, {'forwarded': 'host=127.0.0.1'},
                           {'x-forwarded-for': '127.0.0.1'}, {'origin': 'http://other.invalid'},
                           {'sec-fetch-site': 'same-site'}, {'sec-fetch-site': 'cross-site'}]:
                assert client.get('/', auth=auth, headers=header).status_code == 404
            assert client.post('/login', auth=auth, headers={'origin': DEMO},
                               data={'credential': password}).status_code == 404
            client.auth = auth
            page = client.get('/')
            assert 'Alder Flow' in page.text and 'set-cookie' not in page.headers
            assert password not in page.text and '/quote/' not in page.text
            assert client.post('/search', data={'csrf': csrf(page), 'question': 'time step'}).status_code == 404
            assert post(client, '/search', question='time step', csrf='bad').status_code == 404
            response = post(client, '/search', csrf=csrf(page), question='How many sampling points did Alder use?')
            assert response.status_code == 200 and 'Different values or units' in response.text
            assert '/feedback/' not in response.text and '/quote/' not in response.text
            assert not (store / 'feedback.jsonl').exists()
            link = links(response)[0]
            on_page = client.get(link)
            assert 'Page transcript' in on_page.text and 'class="focus"' in on_page.text
            save = re.search('action="(/record/[^"]+)"', response.text).group(1)
            assert client.get(save).status_code == 405
            assert post(client, save, csrf='bad').status_code == 404
            record = post(client, save, csrf=csrf(page))
            assert 'attachment' in record.headers['content-disposition']
            assert record.json()['highlights'] and password not in record.text
            assert all(p['paper_id'] == 'alder' for p in record.json()['passages'])
            assert 'set-cookie' not in record.headers and not client.cookies
            assert client.get(link, auth=None).status_code == 401
            assert post(client, '/logout', csrf=csrf(page)).status_code == 200
            assert client.get(link).status_code == 410


def test_local_reader_pins_one_version_and_never_opens_a_demo_as_private(private, tmp_path):
    from rag_lab.application.local_reader import local_app

    store, _, _, _, _ = private
    demo = tmp_path / 'demo'
    install_fixture(demo)
    with pytest.raises(ValueError):
        with local_app(demo, 'bm25', 8877):
            pytest.fail('demo opened as private')
    with local_app(store, 'bm25', 8877) as (app, password):
        with client_for(app, base_url=DEMO, client=('127.0.0.1', 123)) as client:
            client.auth = ('reader', password)
            assert client.get('/').status_code == 200
            bundles.switch(store, 'first')
            assert client.get('/').status_code == 503


def test_local_reader_requires_a_tty_before_starting(monkeypatch, tmp_path):
    from rag_lab.application.local_reader import serve_local
    import sys

    monkeypatch.setattr(sys.stdout, 'isatty', lambda: False)
    with pytest.raises(ValueError, match='terminal'):
        serve_local(tmp_path, 'bm25', 0)


def test_waiting_search_times_out_cleanly_with_no_late_turn_and_no_cross_session_data(private, monkeypatch):
    """One slow search must not keep every other reader waiting or replace their scope."""
    from rag_lab.application.research_access import Settings, SearchBusy
    from rag_lab.application.research import protected
    store, settings, tokens, policy, save = private
    service = Research(store, settings)
    original = service.engine.search
    pending, release = threading.Event(), threading.Event()
    completed = []

    def state():
        return service.engine, Settings.model_validate(dict(bundles.read(settings), backend='comparison',
                                                           neural_threads=1, queue_wait_ms=40))

    def stall(sid, access, query, previous):
        if query.question == 'Alder sampling points':
            pending.set()
            assert release.wait(timeout=10)
        completed.append(query.question)
        return original(query, allowed=access.allowed, previous=previous)

    monkeypatch.setattr(service, 'state', state)
    monkeypatch.setattr(service, '_rank', stall)
    users = [service.login(t) for t in tokens]
    a, b = [service.authorize(u) for u in users]
    form = dict(csrf=[b.session.csrf], question=['Birch </textarea><script>question'], replace=['1'],
                paper=[next(iter(b.picker()))])
    with ThreadPoolExecutor(1) as caller:
        job = caller.submit(service.search, users[0], a, 'Alder sampling points', [])
        try:
            assert pending.wait(10)
            with pytest.raises(SearchBusy):
                service.search(users[1], b, 'Birch cavity', [])
            response = protected(service, users[1], 'search', {}, form)
            html = response.body.decode()
            assert response.status_code == 503 and 'busy' in html and 'Try again' in html
            assert 'Alder' not in html and 'Birch &lt;/textarea&gt;&lt;script&gt;question' in html
            assert 'value="' + form['paper'][0] + '" form="query" checked' in html
            assert not b.session.history and not b.session.selected
        finally:
            release.set()
        assert job.result(timeout=10).result.passages
    assert not b.session.history and completed == ['Alder sampling points']
    assert service.search(users[1], b, 'How many points did Birch use?', []).result.passages
    assert len(b.session.history) == 1 and len(completed) == 2
    service.close()


def test_cpu_queue_overflow_cancellation_and_recovery_from_failure():
    from rag_lab.application.research_access import CpuQueue, SearchBusy
    queue = CpuQueue(waiting=1)
    started = threading.Event()

    def wait():
        started.set()
        with queue.slot(2000):
            return 'ok'

    with ThreadPoolExecutor(1) as pool:
        with queue.slot(1000):
            next_in_line = pool.submit(wait)
            assert started.wait(1)
            with queue.condition:
                assert queue.condition.wait_for(lambda: len(queue.line) == 2, timeout=1)
            with pytest.raises(SearchBusy):
                with queue.slot(2000):
                    pytest.fail('Unexpected admission')
        assert next_in_line.result(timeout=3) == 'ok'
    with pytest.raises(RuntimeError):
        with queue.slot(1000):
            raise RuntimeError()
    with queue.slot(1000):
        assert len(queue.line) == 1
    assert not queue.line
