import pytest
from langchain_core.documents import Document

from rag_lab.knowledge.citations import format_context
from rag_lab.knowledge.paper_registry import PaperRegistry
from rag_lab.retrieval.context_selection import select_context


def passage(ident, text, paper='alpha'):
    return Document(page_content=text, metadata={
        'id': ident, 'paper_id': paper, 'pdf_page_number': 1,
    })


def count_words(text):
    return len(text.split())


def test_complementary_passage_replaces_a_near_duplicate():
    first = passage('1', 'pressure gradient causes pressure variation')
    repeated = passage('2', 'pressure gradient causes pressure variation also')
    additional = passage('3', 'temperature decreases with thermal diffusion')
    docs = [first, repeated, additional]

    args = ('How do pressure and temperature vary?', docs, None, count_words)
    chosen, context = select_context(*args, passages=2, tokens=50)

    assert [doc.metadata['id'] for doc in chosen] == ['3', '1']
    assert context == '\n\n'.join(map(format_context, chosen))
    assert select_context(*args, passages=2, tokens=50) == (chosen, context)
    assert docs == [first, repeated, additional]


def test_budget_skip_does_not_consume_named_paper_or_context_slot():
    papers = PaperRegistry([
        {'short_id': 'alpha', 'file': 'alpha.pdf', 'title': 'Alpha'},
        {'short_id': 'beta', 'file': 'beta.pdf', 'title': 'Beta'},
    ])
    oversized = passage('1', 'pressure ' * 40, 'beta')
    alpha = passage('2', 'pressure changes', 'alpha')
    repeat = passage('3', 'pressure increases', 'alpha')
    beta = passage('4', 'pressure decreases', 'beta')

    limit = count_words(format_context(alpha)) + count_words(format_context(beta))
    chosen, context = select_context(
        'Compare Alpha and Beta for pressure', [oversized, alpha, repeat, beta], papers, count_words,
        passages=2, tokens=limit,
    )

    assert chosen == [alpha, beta]
    assert count_words(context) == limit


def test_empty_candidates_and_duplicate_id_handling():
    assert select_context('pressure', [], None, count_words, passages=1, tokens=10) == ([], '')
    with pytest.raises(ValueError, match='unique passage IDs'):
        select_context('pressure', [passage('1', 'a'), passage('1', 'b')], None, count_words,
                       passages=2, tokens=20)


def test_named_scope_persists_after_first_passage_and_allows_fallback():
    registry = PaperRegistry([{'short_id': 'alpha', 'file': 'alpha.pdf', 'title': 'Alpha'}])
    distractor = passage('1', 'pressure gradient viscosity thermal diffusion', 'other')
    first = passage('2', 'pressure changes')
    second = passage('3', 'viscosity falls')
    del second.metadata['paper_id']
    second.metadata['source'] = '/papers/alpha.pdf'
    docs = [distractor, first, second]
    args = ('In Alpha how do pressure gradient viscosity and thermal diffusion change?', docs, registry, count_words)
    selected, _ = select_context(*args, passages=2, tokens=100)
    assert set(doc.metadata['id'] for doc in selected) == {'2', '3'}
    selected, _ = select_context(*args, passages=3, tokens=100)
    assert selected[-1] == distractor
