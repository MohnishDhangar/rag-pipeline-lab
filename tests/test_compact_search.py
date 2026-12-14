"""A small semantic index must preserve paper access, payload identity and lookup budgets."""
import math

import pytest
from langchain_core.documents import Document


def papers():
    return {k: Document(page_content=text, metadata={'source': paper, 'paper_id': paper, 'id': k})
            for k, paper, text in (
                ('a', 'A', 'Oak size, trunk diameter.'),
                ('b', 'A', 'The copper plate was chilled rapidly.'),
                ('c', 'A', 'The metal slab accumulates heat.'),
                ('d', 'B', 'Rapid cooling of copper.'))}


class Encoder:
    spec = {'model': 'synthetic', 'query_prefix': 'find'}

    def __init__(self):
        self.calls = []
        self.values = [(0, 1), (1, 0), (0.8, 0.6), (1, 0)]

    def embed_documents(self, docs):
        self.calls.append(tuple(docs))
        return self.values[:len(docs)]

    def embed_query(self, question):
        self.calls.append(question)
        return [1, 0]


def index_data(tmp_path):
    from rag_lab.copilot.vectors import build_index, read_index
    data = papers()
    encoder = Encoder()
    folder = tmp_path / 'index'
    identity = build_index(folder, data, 'a' * 64, encoder)
    bank = read_index(folder, identity, data, 'a' * 64, encoder.spec)
    return data, encoder, folder, identity, bank


def test_index_preserves_membership_and_can_reuse_exact_subsets(tmp_path):
    from rag_lab.copilot.vectors import build_index, read_index
    docs, enc, folder, _, bank = index_data(tmp_path)
    assert enc.calls == [tuple(d.page_content for d in docs.values())]
    selected = {k: docs[k] for k in 'cb'}
    identity = build_index(tmp_path / 'subset', selected, 'b' * 64, enc, reuse=bank)
    subset = read_index(tmp_path / 'subset', identity, selected, 'b' * 64, enc.spec)
    assert list(subset.keys) == ['c', 'b']
    assert len(enc.calls) == 1
    assert subset.vectors.tolist()[0] == pytest.approx([0.8, 0.6])
    with pytest.raises(FileExistsError):
        build_index(folder, docs, 'a' * 64, enc)
    docs['a'].page_content = 'Substituted.'
    with pytest.raises(ValueError):
        build_index(tmp_path / 'invalid', docs, 'b' * 64, enc, reuse=bank)


@pytest.mark.parametrize('change', ['edition', 'question_encoder', 'text', 'order', 'vector', 'symlink', 'identity'])
def test_reject_incompatible_or_mutated_index(tmp_path, change):
    from rag_lab.copilot.vectors import read_index
    data, enc, folder, identity, _ = index_data(tmp_path)
    spec, bundle = enc.spec, 'a' * 64
    path = folder / 'vectors.f32'
    if change == 'edition':
        bundle = 'b' * 64
    elif change == 'question_encoder':
        spec = dict(spec, query_prefix='different')
    elif change == 'text':
        data['a'].page_content = 'Quiet change.'
    elif change == 'order':
        data = dict(reversed(list(data.items())))
    elif change == 'vector':
        raw = path.read_bytes()
        path.write_bytes(raw[8:] + raw[:8])
    elif change == 'symlink':
        path.rename(tmp_path / 'elsewhere')
        path.symlink_to(tmp_path / 'elsewhere')
    else:
        identity = 'c' * 64
    with pytest.raises(ValueError):
        read_index(folder, identity, data, bundle, spec)


@pytest.mark.parametrize('row', [[0, 0], [1], [1, 0, 0], [math.nan, 1], [math.inf, 0], [7, 2], [True, False]])
def test_reject_invalid_vector_before_publication(tmp_path, row):
    from rag_lab.copilot.vectors import build_index
    enc = Encoder()
    enc.values[2] = row
    with pytest.raises(ValueError):
        build_index(tmp_path / 'bad', papers(), 'a' * 64, enc)
    assert not (tmp_path / 'bad' / 'index.json').exists()


def test_semantic_hit_without_keyword_overlap_and_early_authorization(tmp_path):
    from rag_lab.copilot.compact import Primary
    data, enc, _, _, bank = index_data(tmp_path)
    search = Primary(data, bank=bank, encoder=enc)
    enc.calls.clear()
    query = 'Rapid cooling'
    assert not search.similarity_search(query, k=2, permitted_sources=set())
    assert not search.similarity_search(query, k=2, filter={'source': 'B'}, permitted_sources={'A'})
    assert not enc.calls
    hits = search.similarity_search(query, k=2, permitted_sources={'A'})
    assert hits == [data['b'], data['c']]
    assert enc.calls == [query]
    rows = search.similarity_search_pair([('A', query), ('B', query)], k=1, permitted_sources={'A', 'B'})
    assert rows == [[data['b']], [data['d']]]
    assert enc.calls == [query, query]
    # The next question can have a different grant. No query or authorization is cached.
    enc.calls.clear()
    assert search.similarity_search_pair([('B', 'hidden'), ('A', 'now')], k=4,
                                          permitted_sources={'A'})[0] == []
    assert enc.calls == ['now']
    with pytest.raises(ValueError):
        search.similarity_search(query, k=21)
    with pytest.raises(ValueError):
        search.similarity_search(query, k=3, filter={'unexpected': 'A'})
    enc.embed_query = lambda _: [math.nan, 1]
    with pytest.raises(ValueError):
        search.similarity_search(query, k=2)


def test_lexical_control_needs_no_weights_or_provider():
    from rag_lab.copilot.compact import Primary
    data = papers()
    search = Primary(data)
    assert search.similarity_search('Rapid cooling', k=1, permitted_sources={'A'}) == []
    assert search.similarity_search('Rapid cooling', k=4) == [data['d']]
    assert not search.similarity_search('the', k=3)


@pytest.mark.parametrize('variant', ['terms', 'vectors', 'compact'])
def test_compact_application_traces_and_excerpts_match_grants(tmp_path, variant):
    from rag_lab.copilot.bundles import active_root
    from rag_lab.copilot.compact import CompactSearch
    from rag_lab.copilot.fixture import install_fixture
    from rag_lab.copilot.scope import Query
    from rag_lab.copilot.search import Search
    from rag_lab.copilot.vectors import build_index
    from scripts.copilot.window_study import audit
    install_fixture(tmp_path)
    root, identity = active_root(tmp_path)
    enc = Encoder()
    opts = {}
    if variant != 'terms':
        docs = Search(root, 'bm25', expected=identity).docs
        enc.values *= len(docs)
        folder = tmp_path / 'cpu'
        opts.update(index=(folder, build_index(folder, docs, identity, enc)), encoder=enc,
                    semantic_weight=1 if variant == 'vectors' else .7)
        enc.calls.clear()
    engine = CompactSearch(root, expected=identity, **opts)
    assert engine.backend == variant
    allowed = {'alder', 'birch'}
    for chosen in (('alder', 'birch'), ('alder',), ()):
        result = engine.search(Query(question='How many sampling points were used?', selected=chosen),
                               allowed=allowed)
        audit(engine, result)
        assert {p.paper_id for p in result.passages} == set(chosen or allowed)
        assert not result.missing
        assert result.trace['backend'] == variant
        assert all(engine.passage(i).paper_id in (chosen or allowed) for i in result.trace['candidate_ids'])
    enc.calls.clear()
    wrong = engine.search(Query(question='How many sampling points did Birch use?', selected=('alder',)),
                          allowed=allowed)
    assert wrong.request.unresolved_scope and not wrong.passages and not wrong.trace['lookups']
    assert not enc.calls


def test_query_batch_contains_only_distinct_authorized_rows(tmp_path):
    from rag_lab.copilot.compact import Primary
    docs, enc, _, _, bank = index_data(tmp_path)
    sent = []
    enc.embed_queries = lambda qs: sent.append(qs) or [[1., 0.]] * len(qs)
    enc.embed_query = lambda q: pytest.fail('Duplicated inference')
    primary = Primary(docs, bank=bank, encoder=enc)
    search = primary.similarity_search_pair
    search([('A', 'visible'), ('B', 'excluded')], k=1, permitted_sources={'A'})
    search([('A', 'shared'), ('B', 'shared')], k=4)
    search([('A', 'here'), ('B', 'there')], k=2)
    search([('X', 'unknown'), ('B', 'excluded')], k=3, permitted_sources={'X'})
    assert sent == [('visible',), ('shared',), ('here', 'there')]
    enc.embed_queries = lambda qs: [[1., 0.]]
    with pytest.raises(ValueError):
        search([('A', 'a'), ('B', 'b')], k=3)
