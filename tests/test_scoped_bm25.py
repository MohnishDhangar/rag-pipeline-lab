from contextlib import closing

from rag_lab.knowledge.paper_registry import PaperRegistry
from rag_lab.retrieval.scoped_bm25 import ScopedBM25, search_terms


def test_query_cleanup_removes_only_the_named_phrase():
    assert search_terms("How does Ａlpha Flow’s flow at 5 Hz change?", ['Alpha Flow']) == [
        'flow', '5', 'hz', 'change',
    ]


def test_scope_balances_named_papers_and_keeps_exact_candidate_ids():
    registry = PaperRegistry([
        {'short_id': 'alpha', 'file': 'alpha.pdf', 'title': 'Alpha Flow'},
        {'short_id': 'beta', 'file': 'beta.pdf', 'title': 'Beta Flow'},
    ])
    corpus = [
        {'text': 'pressure', 'metadata': {'id': 'a-2', 'source': '/papers/alpha.pdf'}},
        {'text': 'pressure', 'metadata': {'id': 'a-1', 'paper_id': 'alpha'}},
        {'text': 'pressure rises with heat', 'metadata': {'id': 'b', 'paper_id': 'beta'}},
        {'text': 'pressure', 'metadata': {'id': 'c', 'paper_id': 'gamma'}},
    ]
    with closing(ScopedBM25(corpus, registry)) as searcher:
        assert searcher.search('Compare pressure in Alpha Flow and Beta Flow', 2) == ['a-1', 'b']
        assert searcher.search('What is the pressure in Ａlpha Flow?', 20) == ['a-1', 'a-2']
        assert searcher.search('What is the pressure in these papers and Alpha Flow?', 20) == [
            'a-1', 'a-2', 'c', 'b',
        ]
        assert searcher.search('Does Alpha Flow discuss heat?', 20) == ['b']
        assert searcher.search('?', 20) == []
