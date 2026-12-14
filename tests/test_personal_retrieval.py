"""Personal retrieval runs against synthetic transports only. No credentials or networks."""
import json
from pathlib import Path

import pytest

from rag_lab.copilot.bundles import active_root, read, write
from rag_lab.copilot.fixture import install_fixture
from rag_lab.copilot.scope import Query
from rag_lab.evaluation.experiment import digest


def vector(i):
    return [float(n == i % 384) for n in range(384)]


class Synthetic:
    spec = {'name': 'offline synthetic'}

    def embed_query(self, question):
        from rag_lab.copilot.portable import PROBES
        return vector(PROBES.index(question)) if question in PROBES else vector(3)

    def embed_documents(self, texts):
        return [vector(i + 2) for i in range(len(texts))]


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    from rag_lab.copilot import portable
    store = tmp_path / 'store'
    install_fixture(store)
    monkeypatch.setattr(portable, 'MODEL_SPEC', digest(Synthetic.spec))
    monkeypatch.setattr(portable, 'local_encoder', lambda _: Synthetic())
    folder = tmp_path / 'private-vectors'
    tag = portable.prepare(store, folder, Path('example'))['identity']
    return store, folder, tag


def payload(body):
    from rag_lab.copilot.portable import MODEL
    n = len(json.loads(body)['input'])
    return {'model': MODEL, 'data': [dict(index=i, embedding=vector(i)) for i in reversed(range(n))]}


def reply(body):
    return json.dumps(payload(body)).encode()


def session(prepared, *, approve=None, send=None):
    from rag_lab.copilot.personal import open_personal
    store, folder, tag = prepared
    return open_personal(store, folder, tag, 'https://example.invalid/v1/embeddings',
                         approve=approve or (lambda *_: True), exchange=send or (lambda _, body: reply(body)))


def run(engine, q='Which sampling points did Alder use?', papers=()):
    return engine.search(Query(question=q, selected=papers), allowed=engine.titles)


def test_no_documents_or_identifiers_in_one_explicit_call_and_no_history(prepared):
    from rag_lab.copilot.portable import MODEL, PROBES, PREFIX
    sent = []
    confirmations = []
    engine = session(prepared, approve=lambda *a: confirmations.append(a) or True,
                     send=lambda h, b: sent.append((h, b)) or reply(b))
    q = 'Which boundary conditions did each study impose?'
    result = run(engine, q, ('alder', 'birch'))
    assert len(sent) == 1 and sent == confirmations
    assert sent[0][0] == 'example.invalid'
    request = json.loads(sent[0][1])
    assert set(request) == {'model', 'input', 'encoding_format'}
    assert request['model'] == MODEL
    assert request['input'][:2] == [PREFIX + p for p in PROBES]
    assert request['input'][2:] == [PREFIX + q]
    assert {p.paper_id for p in result.passages} == {'alder', 'birch'}
    assert sum(c['requested'] for c in result.trace['lookups']) == 20
    assert result.trace['backend'] == 'personal'
    assert 'example.invalid' not in str(result.public()) + str(result.trace)
    other = run(engine, 'How many points in this experiment?', ('birch',))
    assert other.passages and len(sent) == 2 and sent == confirmations
    assert q.encode() not in sent[1][1]


def test_mismatched_selection_too_many_sources_and_declines_send_nothing(prepared):
    from rag_lab.copilot.personal import Refused
    approvals = []
    engine = session(prepared, approve=lambda *_: approvals.append(True) and True,
                     send=lambda *_: pytest.fail('Consent was not granted'))
    assert run(engine, 'Which optimizer did Alder use?', ('birch',)).request.unresolved_scope
    assert not approvals
    with pytest.raises(Refused):
        run(engine, 'Compare sampling.', ('alder', 'birch', 'cedar'))
    assert not approvals
    with pytest.raises(Refused):
        run(engine)
    assert len(approvals) == 1


def test_recheck_active_collection_after_consent_and_after_http(prepared):
    from rag_lab.copilot.personal import Refused
    store, _, _ = prepared
    def change(*_):
        (store / 'active.json').rename(store / 'was-active.json')
        return True
    engine = session(prepared, approve=change, send=lambda *_: pytest.fail('Changed before send'))
    with pytest.raises(Refused):
        run(engine)
    (store / 'was-active.json').rename(store / 'active.json')
    engine = session(prepared, send=lambda h, b: change() and reply(b))
    with pytest.raises(Refused):
        run(engine)


@pytest.mark.parametrize('bad', ['http://host.invalid/v1/embeddings','https://user@host.invalid/v1/embeddings',
    'https://host.invalid/v1/embeddings?secret=123', 'https://host.invalid/v1/embeddings#secret',
    'https://host.invalid:80/v1/embeddings', 'https://host.invalid/x', 'https://localhost/v1/embeddings',
    'https://host./v1/embeddings', 'https://a.invalid\r\nbad/v1/embeddings','https://127.0.0.1/v1/embeddings',
    'https://example.invalid/../v1/embeddings'])
def test_endpoint_cannot_carry_keys_or_transmit_over_cleartext(bad):
    from rag_lab.copilot.personal import endpoint
    with pytest.raises(ValueError) as failure:
        endpoint(bad)
    assert bad not in str(failure.value)


@pytest.mark.parametrize('problem', ['model', 'width', 'order', 'count', 'calibration', 'infinite',
                                     'http', 'oversize', 'malformed', 'duplicate', 'bool', 'not_bytes'])
def test_no_unverified_ranking_no_paid_retry_no_raw_errors(prepared, problem):
    from rag_lab.copilot.personal import Refused
    sends = []
    def send(host, body):
        sends.append(1)
        r = payload(body)
        if problem == 'model':
            r['model'] += '-different'
        if problem == 'count':
            r['data'].pop()
        elif problem == 'width':
            r['data'][0]['embedding'] = [1]
        elif problem == 'order':
            r['data'][0]['index'] = 0
        elif problem == 'calibration':
            r['data'][-1]['embedding'] = vector(10)
        elif problem == 'infinite':
            r['data'][0]['embedding'][0] = float('inf')
        elif problem == 'bool':
            r['data'][0]['index'] = True
        elif problem == 'http':
            raise TimeoutError('sensitive-provider-detail')
        elif problem == 'oversize':
            return b' ' * 500_000 + reply(body)
        elif problem == 'not_bytes':
            return r
        elif problem == 'malformed':
            return b'sensitive-provider-detail'
        elif problem == 'duplicate':
            return b'{"model":"changed",' + reply(body)[1:]
        return json.dumps(r).encode()
    engine = session(prepared, send=send)
    with pytest.raises(Refused) as err:
        run(engine)
    assert len(sends) == 1 and 'sensitive-provider-detail' not in str(err.value)
    assert 'Alder' not in str(err.value)


def test_index_pins_bind_profile_weights_and_collection(prepared):
    from rag_lab.copilot import portable
    store, folder, tag = prepared
    root, bundle = active_root(store)
    assert portable.profile(folder, tag, bundle)['bundle'] == bundle
    for identity, active in ((tag, 'e' * 64), ('f' * 64, bundle)):
        with pytest.raises(ValueError):
            portable.profile(folder, identity, active)
    doc = read(folder / 'reader.json')
    doc['spec']['name'] = 'changed'
    (folder / 'reader.json').write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        portable.profile(folder, digest(doc), bundle)
    with pytest.raises(ValueError):
        session(prepared)


def test_only_private_terminal_may_collect_personal_secret(monkeypatch):
    from rag_lab.copilot.personal import terminal_exchange
    monkeypatch.setattr('sys.stdin.isatty', lambda: False)
    monkeypatch.setattr('getpass.getpass', lambda *_: pytest.fail('No terminal'))
    with pytest.raises(ValueError):
        terminal_exchange()
def test_saved_hosted_passages_can_be_checked_offline_without_provider(prepared, tmp_path):
    from rag_lab.copilot.records import make_record, save_record, verify_file
    engine = session(prepared)
    result = run(engine)
    record = make_record(engine, result)
    assert record['backend'] == 'personal'
    path = tmp_path / 'record.json'
    save_record(path, record)
    assert verify_file(prepared[0], path)['verified_passages'] == len(result.passages)
    assert 'example.invalid' not in path.read_text()
    assert 'calibration' not in path.read_text()


def test_network_adapter_uses_one_tls_post_ignoring_redirects_and_environment(monkeypatch):
    from rag_lab.copilot import personal
    connects, posts, closes = [], [], []
    class Reply:
        status = 302
        def getheader(self, key, default):
            return {'Content-Type': 'application/json', 'Location': 'https://other.invalid/'}.get(key, default)
        def read(self, n):
            assert self.status == 200
            return b'x' * n
    class Client:
        def __init__(self, host, *, timeout, context):
            assert context.check_hostname and timeout <= 20
            connects.append(host)
        def request(self, method, path, *, body, headers):
            posts.append((method, path, body))
            assert headers['Authorization'] == 'Bearer synthetic-test-value'
            assert headers['Accept-Encoding'] == 'identity'
        def getresponse(self):
            return Reply()
        def close(self):
            closes.append(True)
    monkeypatch.setenv('HTTPS_PROXY', 'http://proxy.invalid')
    monkeypatch.setenv('GEMINI_API_KEY', 'do-not-use')
    monkeypatch.setattr(personal, 'HTTPSConnection', Client)
    with pytest.raises(ValueError):
        personal._post('service.invalid', b'{}', 'synthetic-test-value')
    assert connects == ['service.invalid'] and closes == [True]
    assert posts == [('POST', '/v1/embeddings', b'{}')]
    with pytest.raises(ValueError):
        personal._post('service.invalid', b'{}', 'x-bad\r\nval: foo')
    assert len(connects) == 1
    Reply.status = 200
    assert len(personal._post('service.invalid', b'{}', 'synthetic-test-value')) == personal.MAX_REPLY + 1


def test_interactive_hosted_mode_only_sends_on_explicit_confirmation(prepared, monkeypatch, capsys, tmp_path):
    from rag_lab.cli import main
    from rag_lab.copilot import personal
    store, folder, tag = prepared
    calls = []
    def sender(**kwargs):
        return lambda host, body: calls.append(body) or reply(body)
    monkeypatch.setattr(personal, 'terminal_exchange', sender)
    storepath = tmp_path / 'out.json'
    monkeypatch.setenv('GOOGLE_API_KEY', 'forbidden-in-test')
    lines = iter(['/use alder birch', 'Compare the experiments', '', '/save ' + str(storepath),
                  'How many sampling points?', 'SEND', '/save ' + str(storepath), '/quit'])
    monkeypatch.setattr('builtins.input', lambda prompt: next(lines))
    assert main(['personal', '--store', str(store), '--vector-index', str(folder), '--index-id', tag,
                 '--endpoint', 'https://example.invalid/v1/embeddings']) == 0
    out = capsys.readouterr().out
    assert len(calls) == 1 and 'Canceled' in out and 'Search before saving' in out
    assert calls[0].decode('ascii') in out
    assert 'forbidden-in-test' not in out + storepath.read_text()
    assert read(storepath)['question'] == 'How many sampling points?'


def test_compact_cli_index_binding_and_dashboard_denial(prepared, tmp_path, capsys):
    from rag_lab.cli import main
    from rag_lab.application.local_reader import _OfflineSettings
    from rag_lab.application.research_access import Settings
    store, folder, tag = prepared
    for settings in (Settings, _OfflineSettings):
        with pytest.raises(ValueError, match='backend'):
            settings.model_validate(dict(schema_version='private-search-v1', users={
                'a': dict(token_sha256='1'*64, editions={'a': '2'*64})}, bundles=['3'*64],
                origin='https://test.invalid', backend='personal'))
    args = ['search', '--store', str(store), '--backend', 'compact', '--vector-index', str(folder),
            '--index-id', tag, '--model-dir', 'example', 'How many points did Alder use?']
    assert main(args) == 0
    info = json.loads(capsys.readouterr().out)
    assert info['backend'] == 'compact' and info['answers'] == 'disabled' and info['passages']
    args[8] = 'a'*64
    with pytest.raises(SystemExit):
        main(args)
    assert 'does not match' in capsys.readouterr().err
