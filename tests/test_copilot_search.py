from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
import json
import os
import sqlite3

import pytest

from rag_lab.cli import main
from rag_lab.copilot.bundles import active_root, CORPUS, LEXICAL, read, stage, switch, verify_search_bundle
from rag_lab.copilot.commands import search
from rag_lab.copilot.fixture import install_fixture, make_source
from rag_lab.copilot.pages import poppler
from rag_lab.copilot.scope import Query
from rag_lab.copilot.search import Search, sha
from rag_lab.evaluation.jsonl_io import read_jsonl
from rag_lab.retrieval.bundle import verify_bundle
from rag_lab.retrieval.scoped_bm25 import BudgetedBM25Control, ReadOnlyBM25


@pytest.fixture(scope='module')
def demo(tmp_path_factory):
    root = tmp_path_factory.mktemp('serving')
    install_fixture(root)
    return root


def test_temporary_demo_never_uses_an_operator_store(demo, monkeypatch):
    from rag_lab.application import research
    observed = []

    def run(store, settings, fixture, port):
        assert fixture and settings is None and port == 8123 and store != demo
        assert verify_search_bundle(active_root(store)[0])['fixture']
        observed.append(store)

    monkeypatch.setenv('RAG_ARTIFACT_ROOT', str(demo))
    monkeypatch.setattr(research, 'serve', run)
    assert main(['demo', '--port', '8123']) == 0
    assert len(observed) == 1 and not observed[0].exists() and demo.is_dir()
    with pytest.raises(SystemExit):
        main(['demo', '--store', str(demo)])


def test_cli_search_no_inference_and_exact_read_only_control(demo, capsys, monkeypatch):
    monkeypatch.delenv('GOOGLE_API_KEY', raising=False)
    monkeypatch.delenv('GEMINI_API_KEY', raising=False)
    question = 'Compare sampling points and boundary conditions in Alder and Birch.'
    root, identity = active_root(demo)
    assert verify_bundle(root)['identity'] == identity
    with pytest.raises(ValueError, match='unavailable'):
        Search(root, 'colbert')
    assert main(['search', '--store', str(demo), question]) == 0
    cli = json.loads(capsys.readouterr().out)
    engine = Search(root)
    result = search(engine, question)
    assert result.context == engine.replay(question).context
    assert cli['context_sha256'] == sha(result.context)
    assert 'lookups' not in cli and cli['answers'] == 'disabled'
    assert [p['id'] for p in cli['passages']] == result.trace['context_ids']
    assert len(result.cells) == 4 and all(c.status == 'located' for c in result.cells)
    assert all(engine.page(p)[p.start:p.end] == p.text and p.page >= 1 for p in result.passages)
    with closing(BudgetedBM25Control(read_jsonl(root / CORPUS), engine.registry)) as control:
        ids, calls = control.lookup(question, 19)
    assert [c['requested'] for c in calls] == [10, 9]
    assert engine.store.lookup(question, 19)[0] == ids
    assert engine.store.lookup('???', 20)[1][0]['requested'] == 20
    with closing(engine.store.connect()) as db, pytest.raises(sqlite3.OperationalError):
        db.execute('DROP TABLE scoped_passages')
    with pytest.raises(ValueError):
        replace(result, passages=result.passages[::-1])


def test_parallel_authorization_and_no_global_fallback(demo):
    engine = Search(active_root(demo)[0])

    def run(i):
        key = ('alder', 'birch', 'cedar')[i % 3]
        result = engine.search(Query(question='sampling points'), allowed={key})
        assert {p.paper_id for p in result.passages} == {key}
        assert all(engine.docs[j].metadata['paper_id'] == key for j in result.trace['candidate_ids'])
        assert len(result.trace['lookups']) == 1
        return result.trace['context_sha256']

    with ThreadPoolExecutor(max_workers=5) as pool:
        assert len(set(pool.map(run, range(100)))) == 3
    none = engine.search(Query(question='velocimetry', selected=('alder',)), allowed=engine.titles)
    assert none.missing == ('alder',) and not none.passages
    bad = engine.search(Query(question='Compare Alder with Birch'), allowed=['alder'])
    assert bad.request.unresolved_scope and not bad.trace['lookups']
    assert not engine.search(Query(question='sample'), allowed=[]).passages
    partial = engine.search(Query(question='boundary conditions', selected=('alder', 'cedar')), allowed=engine.titles)
    assert partial.missing == ('cedar',)
    assert {c.status for c in partial.cells} == {'incomplete', 'located'}


def test_invalid_physical_offsets_and_partial_index_never_activated(tmp_path, demo):
    make_source(tmp_path)
    rows = read_jsonl(tmp_path / CORPUS)
    rows[0]['metadata']['char_start'] = 9
    (tmp_path / CORPUS).write_text(''.join(json.dumps(r) + '\n' for r in rows))
    active = active_root(demo)
    with pytest.raises(ValueError, match='offsets'):
        stage(demo, 'broken', tmp_path, [tmp_path / 'papers'], tmp_path / 'fixture-tokenizer.json', fixture=True)
    assert active_root(demo) == active
    with pytest.raises(ValueError):
        switch(demo, 'broken')
    with pytest.raises(ValueError):
        switch(demo, '../demo-1')
    with pytest.raises(ValueError):
        stage(demo, 'missing', tmp_path, [], tmp_path / 'fixture-tokenizer.json', fixture=True)
    with pytest.raises(FileExistsError):
        stage(demo, 'demo-1', tmp_path, [], tmp_path / 'fixture-tokenizer.json', fixture=True)


def test_corruption_and_rollback(tmp_path):
    one = install_fixture(tmp_path, 'one')
    two = install_fixture(tmp_path, 'two')
    assert one['identity'] != two['identity']
    assert switch(tmp_path)['identity'] == one['identity']
    db = tmp_path / 'versions/two' / LEXICAL
    db.chmod(0o600)
    db.write_bytes(b'partial')
    with pytest.raises(ValueError):
        switch(tmp_path)
    assert active_root(tmp_path)[1] == one['identity']
    with pytest.raises(ValueError):
        verify_search_bundle(active_root(tmp_path)[0], expected=two['identity'])


def test_isolated_reader_rejects_non_pdf_and_non_allowlisted_executable(tmp_path):
    bad = tmp_path / 'test.pdf'
    bad.write_bytes(b'not a pdf')
    with pytest.raises(ValueError):
        poppler(bad, ['/usr/bin/pdfinfo', '-'])
    bad.write_bytes(b'%PDF-')
    with pytest.raises(ValueError):
        poppler(bad, ['/bin/echo', 'forbidden'])


def test_property_budget_is_charged_on_empty_duplicate_and_excess_fields(demo):
    from types import SimpleNamespace
    from rag_lab.copilot.scope import resolve, Need
    from rag_lab.retrieval.property_evidence import allocation, retrieve
    engine = Search(active_root(demo)[0])
    q = Query(question='Compare sampling points and boundary conditions at −7 K without drift.',
              selected=('alder', 'birch'))
    req = resolve(q, engine.registry)
    paths = {'alder': {'alder.pdf'}, 'birch': {'birch.pdf'}}
    plan, skipped = allocation(req, paths)
    assert [r[-1] for r in plan] == [5, 5, 5, 5]
    assert not skipped and all('−7 K without drift' in r[-2] for r in plan)
    many = replace(req, needs=tuple(Need(p, str(i), q.question) for p in paths for i in range(13)))
    plan, skipped = allocation(many, paths)
    assert len(skipped) == 6 and len(plan) == sum(c[-1] for c in plan) == 20
    alder = next(doc for doc in engine.docs.values() if doc.metadata['paper_id'] == 'alder')

    def lookup(question, k, filter, **kwargs):
        return [] if filter['source'] == 'birch.pdf' else [alder] * k

    retriever = SimpleNamespace(paths=paths, count=engine.count, store=SimpleNamespace(similarity_search=lookup))
    result = retrieve(retriever, req, {'alder.pdf', 'birch.pdf'})
    assert sum(c['requested'] for c in result.trace['lookups']) == 20
    assert len(result.trace['candidate_ids']) == 1
    with pytest.raises(ValueError, match='scope'):
        retrieve(retriever, req, {'alder.pdf'})
