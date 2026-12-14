import re

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from rag_lab.core.factory import BASE_STRATEGIES, STRATEGIES, build_pipeline
from rag_lab.knowledge.paper_registry import PaperRegistry
from rag_lab.retrieval.bounded_repair import BoundedEvidenceRetriever, RepairPolicy, pack_context
from rag_lab.retrieval.provenance import ProvenanceStore
from rag_lab.strategies.bounded_repair import TOKENIZER_PATH


class Store:
    def __init__(self, first, corrected):
        self.first = first
        self.corrected = corrected
        self.id_to_metadata = {d.metadata['id']: d.metadata for d in first + corrected}
        self.calls = []

    def similarity_search(self, query, *, k, filter=None):
        self.calls.append((query, k, filter))
        if filter:
            return [doc for doc in self.corrected if doc.metadata['source'] == filter['source']][:k]
        if ' — ' in query:
            return self.corrected[:k]
        return self.first[:k]


def document(paper, idx, text, *, filename=None):
    return Document(page_content=text, metadata={
        'id': f'{paper}-{idx}', 'source': filename or f'{paper}.pdf',
        'paper_id': paper, 'page': idx, 'pdf_page_number': idx + 1,
    })


def registry():
    return PaperRegistry([
        {'short_id': 'alpha', 'file': 'alpha.pdf', 'title': 'Alpha'},
        {'short_id': 'beta', 'file': 'beta.pdf', 'title': 'Beta', 'aliases': ['Beta method']},
    ])


def build_retriever(store, policy=RepairPolicy()):
    papers = registry()
    return BoundedEvidenceRetriever(ProvenanceStore(store, papers), papers, lambda text: len(text.split()), policy)


def test_a_missing_source_uses_one_filtered_lookup_and_keeps_both_papers():
    first = [document('alpha', i, f'Alpha measures pressure with a gradient {i}') for i in range(20)]
    beta = document('beta', 1, 'Beta measures pressure directly')
    store = Store(first, [beta])
    selection = build_retriever(store).retrieve('Compare Alpha and Beta for pressure')
    assert [(k, criteria) for _, k, criteria in store.calls] == [(14, None), (6, {'source': 'beta.pdf'})]
    assert [doc.metadata['paper_id'] for doc in selection.documents[:2]] == ['alpha', 'beta']
    assert selection.trace['gap']['reason'] == 'missing_named_source'
    assert selection.trace['lookup_calls'] == 2
    assert len(selection.trace['candidate_ids']) == 15
    assert len(selection.documents) == 6


def test_lexical_repair_is_conditional_and_source_only_ignores_it():
    first = [document('alpha', 1, 'Theory of pressure')]
    corrected = [document('alpha', 2, 'Temperature evolution with a periodic boundary')]
    store = Store(first, corrected)
    strategy = build_retriever(store)
    question = 'How does temperature evolution depend on a periodic boundary?'
    source_only = strategy.retrieve(question, mode='source_only')
    assert source_only.trace['lookup_calls'] == 1

    adaptive = strategy.retrieve(question)
    assert adaptive.trace['lookup_calls'] == 2
    assert adaptive.trace['repair_query'].startswith('temperature evolution')
    assert adaptive.trace['repair_source'] is None
    assert corrected[0].page_content in adaptive.prompt_context

    no_lexical = build_retriever(store, RepairPolicy(lexical_correction=False))
    assert no_lexical.retrieve(question).trace['lookup_calls'] == 1
    covered = 'What is the theory of pressure?'
    assert strategy.retrieve(covered).trace['lookup_calls'] == 1
    assert strategy.retrieve(covered, mode='unconditional').trace['lookup_calls'] == 2


def test_candidate_overlap_does_not_fill_context_twice_and_oversized_passages_are_skipped():
    old = document('alpha', 0, 'pressure')
    new = document('alpha', 1, 'temperature evolution periodic boundary')
    store = Store([old], [old, new])
    selection = build_retriever(store).retrieve('How does temperature evolution depend on a periodic boundary?')
    assert len(selection.trace['candidate_ids']) == 2
    assert len(selection.trace['context_ids']) == 2

    huge = document('alpha', 2, 'large ' * 50)
    docs, context = pack_context([huge, old], lambda text: len(text.split()), passages=2, tokens=5)
    assert docs == [old]
    assert context.endswith('\npressure')


def test_factory_synthesizes_once_from_the_traced_original_passages(tmp_path):
    tokenizer = Tokenizer(WordLevel({'[UNK]': 0}, unk_token='[UNK]'))
    tokenizer.pre_tokenizer = Whitespace()
    target = tmp_path / TOKENIZER_PATH
    target.parent.mkdir(parents=True)
    tokenizer.save(str(target))

    alpha = document('alpha', 1, 'Alpha solves for pressure.')
    beta = document('beta', 3, 'Beta estimates pressure with measured gradients.')
    store = Store([alpha], [beta])
    prompts = []

    def synthesize(prompt):
        content = prompt.to_messages()[0].content
        prompts.append(content)
        citations = re.findall(r'\[SOURCE [^\]]+\]', content)
        return 'Both methods estimate pressure. ' + ' '.join(citations[1:])

    model = RunnableLambda(synthesize)
    assert 'bounded_repair' in STRATEGIES and 'bounded_repair' not in BASE_STRATEGIES
    pipeline = build_pipeline('bounded_repair', store, model, registry(), root=tmp_path, backend='colbert')
    result = pipeline.run_with_trace('Compare Alpha and Beta for pressure', cross_document=True)
    assert len(prompts) == 1
    assert result.generation_status == 'answered'
    assert result.contexts == [alpha.page_content, beta.page_content]
    assert all(passage in prompts[0] for passage in result.contexts)
    assert result.trace['bounded_repair']['context_ids'] == [src['id'] for src in result.sources]
    assert result.trace['reliability']['action'] == 'accept'
