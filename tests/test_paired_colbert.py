"""A single request may share query encoding but never grants, sources or hits."""
from concurrent.futures import ThreadPoolExecutor

import pytest

from rag_lab.copilot.scope import Query, resolve
from rag_lab.knowledge.paper_registry import PaperRegistry
from rag_lab.retrieval.colbert_backend import ColBERTVectorStoreShim
from rag_lab.retrieval.comparison_evidence import ComparisonEvidenceRetriever


class Encoder:
    def __init__(self):
        self.calls = []

    def encode(self, texts, *, is_query, show_progress_bar):
        assert is_query and not show_progress_bar and len(texts) == 1
        self.calls.extend(texts)
        return [[texts[0]]]


class Index:
    def __init__(self):
        self.calls = []
        self.output = None

    def retrieve(self, *, queries_embeddings, k, subset):
        self.calls.append((queries_embeddings, k, subset))
        if self.output is not None:
            return self.output
        batches = subset if isinstance(subset[0], list) else [subset]
        return [[dict(id=i, score=1.0) for i in (group * 2)[:k]] for group in batches]


def setup():
    keys = ('a', 'b', 'c')
    corpus = {k: f'Grid pressure {k}.' for k in keys}
    meta = {k: dict(source=k + '.pdf', page=0, paper_id=k) for k in keys}
    engine = ColBERTVectorStoreShim('unused', corpus, meta, model=Encoder(), index=object(), retriever=Index())
    registry = PaperRegistry([dict(short_id=k, title=name, file=k + '.pdf')
                              for k, name in zip(keys, ('RiverNet', 'OceanNet', 'LakeNet'), strict=True)])
    return engine, registry


def test_share_within_question_and_keep_scoped_charges_and_order():
    engine, registry = setup()
    ranker = ComparisonEvidenceRetriever(engine, registry, len)
    question = 'Compare RiverNet and OceanNet for pressure.'
    req = resolve(Query(question=question), registry)
    kwargs = dict(depth=14, request=req, permitted_sources={'a.pdf', 'b.pdf'})
    result = ranker.retrieve(question, focused=True, **kwargs)
    assert len(engine.model.calls) == len(engine.retriever.calls) == 1
    assert engine.retriever.calls[0][1:] == (7, [['a'], ['b']])
    a, b = result.trace['lookups']
    assert a['requested'] == b['requested'] == 7
    assert a['source'] == 'a.pdf' and b['source'] == 'b.pdf'
    assert a['returned_ids'] == result.trace['candidate_ids'][:1] * 2
    assert b['returned_ids'] == result.trace['candidate_ids'][1:] * 2
    assert len(result.documents) == 2
    old = ranker.retrieve(question, **kwargs)
    assert old.prompt_context == result.prompt_context and old.trace['candidate_ids'] == result.trace['candidate_ids']
    assert len(engine.model.calls) == len(engine.retriever.calls) == 3
    ranker.retrieve(question, focused=True, **kwargs)
    assert len(engine.model.calls) == len(engine.retriever.calls) == 4


def test_empty_and_denied_filters_cannot_fall_back_to_unrestricted_search():
    engine, _ = setup()
    arguments = [('a.pdf', 'same'), ('b.pdf', 'same')]
    both = engine.similarity_search_pair(arguments, k=7, permitted_sources=set())
    assert both == [[], []] and not engine.retriever.calls and not engine.model.calls
    left, right = engine.similarity_search_pair(arguments, k=7, permitted_sources={'b.pdf'})
    assert not left and right and all(d.metadata['paper_id'] == 'b' for d in right)
    assert engine.retriever.calls[-1][2] == ['b']
    empty = engine.similarity_search_pair([('z.pdf', 'one'), ('x.pdf', 'two')], k=7)
    assert empty == [[], []] and len(engine.retriever.calls) == 1
    for bad in ([], arguments[:1], [(None, 'query'), arguments[1]]):
        with pytest.raises(ValueError):
            engine.similarity_search_pair(bad, k=7)
    with pytest.raises(ValueError):
        engine.similarity_search_pair(arguments, k=0)


def test_two_distinct_clauses_and_concurrent_users_stay_in_their_source_order():
    engine, _ = setup()

    def search(peer):
        paths = [('a.pdf', 'one'), (peer + '.pdf', 'two')]
        return [[doc.metadata['paper_id'] for doc in group] for group in
                engine.similarity_search_pair(paths, k=1, permitted_sources={p for p, _ in paths})]

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(search, ('b', 'c'))) == [[['a'], ['b']], [['a'], ['c']]]
    assert len(engine.model.calls) == 4
    assert all(c[0] == [['one'], ['two']] for c in engine.retriever.calls)


@pytest.mark.parametrize('invalid', [[], [[]], [[{'id': 'b'}], [{'id': 'a'}]], [[], [{'id': 'c'}]],
                                     [[{'id': 'a'}] * 2, []], [[{'id': 'unknown'}], []]])
def test_fail_closed_before_exposing_swapped_or_excess_hits(invalid):
    engine, _ = setup()
    engine.retriever.output = invalid
    with pytest.raises(ValueError):
        engine.similarity_search_pair([('a.pdf', 'q'), ('b.pdf', 'q')], k=1)
    assert len(engine.retriever.calls) == 1


def test_mixed_embedding_lengths_remain_unpadded_and_keep_their_own_subsets():
    engine, _ = setup()
    engine._embed_query = lambda text: [[text] * len(text)]
    first, second = engine.similarity_search_pair([('a.pdf', 'x'), ('c.pdf', 'yy')], k=1)
    assert engine.retriever.calls == [([['x']], 1, ['a']), ([['yy', 'yy']], 1, ['c'])]
    assert first[0].metadata['original_id'] == 'a'
    assert second[0].metadata['original_id'] == 'c'
    engine.retriever.output = [[], []]
    with pytest.raises(ValueError, match='single-source'):
        engine.similarity_search_pair([('a.pdf', 'x'), ('b.pdf', 'yy')], k=1)


def test_one_lookup_can_return_nothing_but_still_uses_its_full_allocation():
    engine, registry = setup()
    engine.retriever.output = [[], [dict(id='b')]]
    question = 'Compare RiverNet and OceanNet for pressure.'
    req = resolve(Query(question=question), registry)
    ranker = ComparisonEvidenceRetriever(engine, registry, len)
    result = ranker.retrieve(question, depth=14, request=req, focused=True, permitted_sources={'a.pdf', 'b.pdf'})
    assert [c['requested'] for c in result.trace['lookups']] == [7, 7]
    assert [len(c['returned_ids']) for c in result.trace['lookups']] == [0, 1]
    assert len(engine.retriever.calls) == 1
    assert [d.metadata['paper_id'] for d in result.documents] == ['b']


def test_uneven_depth_preserves_the_original_per_source_budget():
    engine, registry = setup()
    question = 'Compare RiverNet and OceanNet for pressure.'
    req = resolve(Query(question=question), registry)
    ranker = ComparisonEvidenceRetriever(engine, registry, len)
    selection = ranker.retrieve(question, depth=13, request=req, focused=True)
    assert [(c[1], c[2]) for c in engine.retriever.calls] == [(7, ['a']), (6, ['b'])]
    assert [c['requested'] for c in selection.trace['lookups']] == [7, 6]
