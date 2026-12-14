from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from rag_lab.knowledge.paper_registry import PaperRegistry
from rag_lab.retrieval.comparison_evidence import ComparisonEvidenceRetriever
from rag_lab.retrieval.provenance import ProvenanceStore
from rag_lab.strategies.bounded_repair import SelectedEvidenceStrategy


class Store:
    def __init__(self):
        self.id_to_metadata = {
            'a': dict(source='a.pdf', paper_id='alpha', page=0),
            'b': dict(source='beta.pdf', paper_id='beta', page=1),
            'c': dict(source='second-alpha.pdf', paper_id='alpha', page=2),
        }

    def similarity_search(self, query, k, filter=None):
        candidates = [Document(page_content=f'{query} passage {key}', metadata=meta)
                      for key, meta in self.id_to_metadata.items()
                      if not filter or meta['source'] == filter['source']]
        return (candidates + candidates)[:k]


def retriever():
    registry = PaperRegistry([
        {'short_id':'alpha','title':'Alpha','file':'a.pdf'}, {'short_id':'beta','title':'Beta','file':'beta.pdf'},
        {'short_id':'gamma','title':'Gamma','file':'gamma.pdf'},
    ])
    return ComparisonEvidenceRetriever(ProvenanceStore(Store(), registry), registry, lambda s: len(s.split()))


def test_budget_shared_across_papers_then_paths_and_duplicates():
    question = "Compare the pressure in Alpha's cavity and Beta's channel. Exclude boundary points."
    chosen = retriever().retrieve(question, depth=7, passages=2)
    trace = chosen.trace
    assert [(c['source'], c['requested']) for c in trace['lookups']] == [
        ('a.pdf', 2), ('beta.pdf', 3), ('second-alpha.pdf', 2)]
    assert all('Exclude boundary points' in c['query'] for c in trace['lookups'])
    assert 'channel' not in trace['lookups'][0]['query']
    assert 'cavity' not in trace['lookups'][1]['query']
    assert [doc.metadata['paper_id'] for doc in chosen.documents] == ['alpha','beta']
    assert len(trace['candidate_ids']) == 3


def test_unresolved_missing_source_and_premise_preserve_original_wording():
    r = retriever()
    for question in ('Compare Alpha and Gamma', 'Compare Alpha with Omega', 'How do these papers and Beta use pressure?',
                     "A reader claims that Alpha never solves pressure. Is that correct?"):
        s = r.retrieve(question, depth=1, tokens=1)
        call, = s.trace['lookups']
        assert (call['source'], call['requested'], call['query']) == (None, 1, question)
        assert s.documents == [] and s.prompt_context == ''
    assert r.retrieve('Compare Alpha and Beta', depth=1).trace['lookups'][0]['requested'] == 1


def test_concurrent_pipeline_keeps_each_prompt_bound_to_its_evidence():
    prompts = {}
    def record(prompt):
        content = prompt.to_messages()[0].content
        context, question = content.split('labels and never invent citations. Context:\n')[1].rsplit('\n\nQuestion: ', 1)
        prompts[question] = context
        return 'answer'
    strategy = SelectedEvidenceStrategy(retriever(), RunnableLambda(record), 'comparison_evidence')
    questions = ('How does Alpha solve displacement?', 'Which pressure did Beta report?')
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(strategy.run_with_trace, questions))
    for q, result in zip(questions, results, strict=True):
        trace = result.trace['comparison_evidence']
        assert sha256(prompts[q].encode()).hexdigest() == trace['context_sha256'] == trace['prompt_context_sha256']
        assert trace['context_ids'] == [s['id'] for s in result.sources]


def test_table_method_peers_keep_raw_lookup_and_one_required_paper():
    from rag_lab.copilot.scope import Query, resolve
    r = retriever()
    question = "In Alpha's table, what errors are reported for Alpha and Ridge?"
    request = resolve(Query(question=question), r.registry)
    assert not request.unresolved_scope and request.paper_ids == ('alpha',)
    result = r.retrieve(question, request=request)
    assert not result.trace['unresolved_scope']
    call, = result.trace['lookups']
    assert call['query'] == question and call['source'] is None
    assert {d.metadata['paper_id'] for d in result.documents} == {'alpha'}
    selected = resolve(Query(question=question, selected=('alpha',)), r.registry)
    restricted = r.retrieve(question, request=selected)
    assert {c['source'] for c in restricted.trace['lookups']} == {'a.pdf', 'second-alpha.pdf'}
