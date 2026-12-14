import copy
import json
import pytest

from rag_lab.cli import main
from rag_lab.copilot.bundles import active_root
from rag_lab.copilot.commands import search
from rag_lab.copilot.fixture import install_fixture
from rag_lab.copilot.records import make_record, verify_record, save_record
from rag_lab.copilot.search import Search
from rag_lab.evaluation.experiment import digest


@pytest.fixture(scope='module')
def store(tmp_path_factory):
    directory = tmp_path_factory.mktemp('sources')
    install_fixture(directory)
    return directory


@pytest.mark.parametrize('mode', ['bm25', 'bm25-windows'])
def test_export_only_displayed_sources_and_verify_edition_and_offsets(store, tmp_path, capsys, mode):
    engine = Search(active_root(store)[0], mode)
    result = search(engine, 'How many sampling points did Alder use?')
    record = make_record(engine, result)
    assert [p['id'] for p in record['passages']] == result.trace['context_ids']
    assert 'permitted' not in record and 'candidate_ids' not in record and 'credential' not in str(record)
    assert all(p['paper_id'] == 'alder' for p in record['passages'])
    path = tmp_path / 'sources.json'
    save_record(path, record)
    assert path.stat().st_mode & 0o077 == 0
    with pytest.raises(FileExistsError):
        save_record(path, record)
    assert main(['verify-record', '--store', str(store), '--record', str(path)]) == 0
    response = json.loads(capsys.readouterr().out)
    assert response['verified_passages'] == len(result.passages) and response['verified_highlights'] >= 1
    assert response['scientific_support'] == 'not assessed'
    assert 'sampling' not in str(response)
    for key, value in [('title', 'B'), ('page', 8), ('start', 1), ('edition', 'f'*64), ('text', 'Fake'),
                       ('paper_id', 'other'), ('page', True), ('id', 'missing')]:
        changed = copy.deepcopy(record)
        changed['passages'][0][key] = value
        changed.pop('checksum')
        changed['checksum'] = digest(changed)
        with pytest.raises(ValueError):
            verify_record(engine, changed)
    bad = copy.deepcopy(record)
    bad['highlights'][0]['text'] += ' extra'
    bad.pop('checksum')
    bad['checksum'] = digest(bad)
    with pytest.raises(ValueError):
        verify_record(engine, bad)
    record['question'] += ' altered'
    with pytest.raises(ValueError):
        verify_record(engine, record)


def test_no_saved_empty_result_and_any_changed_source_stops_export(tmp_path):
    install_fixture(tmp_path)
    engine = Search(active_root(tmp_path)[0])
    with pytest.raises(ValueError):
        make_record(engine, search(engine, 'zzyyyzzqqqw'))
    turn = search(engine, 'How many sampling points did Alder use?')
    edition = turn.passages[0].edition
    path = engine.pdf_path(edition)
    path.chmod(0o600)
    path.write_bytes(path.read_bytes() + b'changed')
    with pytest.raises(ValueError):
        make_record(engine, turn)


def test_explore_can_save_and_recheck_without_a_model(store, monkeypatch, tmp_path, capsys):
    path = tmp_path / 'test record.json'
    actions = iter(['/save bad', '/use alder', 'How many sampling points?', f'/save {path}',
                    f'/save {path}', '/reset', '/save bad', '/quit'])
    monkeypatch.setattr('builtins.input', lambda _: next(actions))
    assert main(['explore', '--store', str(store)]) == 0
    out = capsys.readouterr().out
    assert out.count('Search before saving') == 2 and 'Choose a new file' in out
    assert main(['verify-record', '--store', str(store), '--record', str(path)]) == 0
