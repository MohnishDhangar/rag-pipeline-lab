"""Synthetic, edition-bound tests for preindexed page windows and paper names."""
from pathlib import Path
import json

from langchain_core.documents import Document
import pytest

from rag_lab.copilot.scope import Query, resolve, permitted_registry
from rag_lab.knowledge.citations import format_context
from rag_lab.knowledge.paper_registry import PaperRegistry, passage_id
from rag_lab.retrieval.bounded_repair import Selection


def parts(page='First definition. The experiment. Last result.', *, key='a', number=1, edition='a'*64):
    result = []
    for start in range(0, len(page), 15):
        text = page[start:start+19]
        pid = passage_id(key, key+'.pdf', number-1, text)
        result.append(Document(page_content=text,
            metadata=dict(id=pid, paper_id=key, source=key+'.pdf', pdf_sha256=edition,
                          page=number-1, pdf_page_number=number, pdf_page_index=number-1,
                          char_start=start, char_end=start+len(text))))
        if start+len(text)==len(page):
            break
    return result


def docs(items):
    return {d.metadata['id']: d for d in items}


def test_window_hits_are_bound_before_the_query_and_duplicate_requests_still_cost():
    from rag_lab.retrieval.windows import WindowIndex
    text = 'First definition. The experiment. Last result.'
    pieces = parts(text)
    other = parts('Other paper.', key='b')
    catalog = docs(pieces+other)
    index = WindowIndex(catalog, len)
    keys = list(docs(pieces))
    window = index.by_key[keys[1]]
    assert index.documents[window].page_content == text
    assert set(index.members[window]) == set(keys)
    assert index.by_key == WindowIndex(dict(reversed(list(catalog.items()))), len).by_key
    assert index.identity == WindowIndex(catalog, len).identity
    old = Selection(pieces[:1], '', dict(version='test', candidate_ids=keys, lookups=[
        dict(requested=12, returned_ids=keys+[keys[0]]), dict(requested=8, returned_ids=[])]))
    answer = index.select(old, len)
    assert answer.documents == [index.documents[window]]
    assert answer.trace['candidate_ids'] == [window]
    assert sum(c['requested'] for c in answer.trace['lookups']) == 20
    assert answer.trace['lookups'][0]['returned_ids'] == [window]*(len(keys)+1)
    assert old.trace['lookups'][0]['returned_ids'] == keys+[keys[0]]
    assert answer.prompt_context == format_context(index.documents[window])
    assert index.select(Selection([], '', dict(version='empty', candidate_ids=[], lookups=[])), len).trace['lookups'] == []


def test_context_never_crosses_page_edition_gap_or_limit():
    from rag_lab.retrieval.windows import WindowIndex
    a,b,c = parts()
    for replacement in (dict(pdf_page_number=9),dict(pdf_sha256='c'*64),dict(paper_id='b'),dict(char_start=20)):
        m=dict(b.metadata,**replacement)
        m['char_end'] = m['char_start']+len(b.page_content)
        changed = Document(page_content=b.page_content,metadata=m)
        assert WindowIndex(docs([a,changed]),len).by_key[a.metadata['id']] == a.metadata['id']
    wrong=Document(page_content='X'*len(b.page_content),metadata=b.metadata)
    with pytest.raises(ValueError):
        WindowIndex(docs([a,wrong]),len)
    index = WindowIndex(docs([a,b,c]),lambda t: 800 if len(t.split('\n')[-1])>19 else 250)
    assert index.by_key == {i:i for i in docs([a,b,c])}
    arr = [parts(f'Paper {i}.',key=str(i))[0] for i in range(8)]
    index = WindowIndex(docs(arr),len)
    ids = list(docs(arr))
    old = Selection(arr[:6],'',dict(version='test',candidate_ids=ids,
                                   lookups=[dict(requested=20,returned_ids=ids)]))
    selected = index.select(old, lambda t:t.count('[SOURCE ')*750)
    assert len(selected.documents)==5
    assert len(index.select(old,len).documents)==6


def test_complete_title_takes_precedence_over_an_embedded_short_name():
    registry = PaperRegistry([dict(short_id='first', title='Valley Learning', aliases=['ValleyNet']),
                             dict(short_id='second', title='Efficient ValleyNet on Grids', aliases=['HI-ValleyNet'])])
    for question in ('What does HI-ValleyNet predict?', 'How does Efficient ValleyNet on Grids work?'):
        request = resolve(Query(question=question),registry)
        assert request.paper_ids == ('second',) and not request.unresolved_scope
    both = resolve(Query(question='Compare ValleyNet and HI-ValleyNet.'),registry)
    assert set(both.paper_ids)=={'second','first'} and not both.unresolved_scope
    missing = resolve(Query(question='Compare ValleyNet and HI-ValleyNet.'),
                      permitted_registry(registry,{'first'}))
    assert missing.unresolved_scope



def test_private_window_search_and_clarification(tmp_path):
    from rag_lab.copilot.bundles import active_root
    from rag_lab.copilot.fixture import install_fixture
    from rag_lab.copilot.search import Search
    install_fixture(tmp_path)
    engine = Search(active_root(tmp_path)[0], 'bm25-windows')
    response = engine.search(Query(question='How many sampling points?', selected=('alder',)), allowed={'alder'})
    assert response.passages
    assert set(response.trace['context_ids']) <= set(response.trace['candidate_ids'])
    assert all(engine.docs[i].metadata['paper_id']=='alder' for i in response.trace['key_ids'])
    assert all(engine.page(p)[p.start:p.end]==p.text for p in response.passages)
    assert sum(c['requested'] for c in response.trace['lookups'])==20
    for query in (Query(question='Compare Alder and Birch.'), Query(question='In this paper, which grid?')):
        result = engine.search(query, allowed={'alder'})
        assert not result.trace['lookups'] and not result.passages


def test_structured_window_lookups_respect_source_and_prepaid_depth():
    from rag_lab.retrieval.windows import WindowIndex
    from rag_lab.retrieval.scientific_structure import Structure
    from rag_lab.copilot.scope import Request, Need
    text = 'Segment 1234567890 start and middle of the method. Finish. Extra data and notes.'
    items = parts(text, key='p', number=2)
    lead = items[0].metadata['id']
    diagram = parts('Overview of the proposed network.', key='p', number=4)[0]
    other = parts('Abstract figure.', key='b', number=1)
    catalog = docs(items + [diagram] + other)
    index = WindowIndex(catalog, len)
    structure = Structure(index, catalog)
    query = 'Which operations are used?'
    need = Need('p', query, query)
    request = Request(query, ('p',), (), (), (), None, False, (need,))
    seed = Selection(items[:1], '', dict(version='test', lookups=[
        dict(requested=18, returned_ids=[lead])], candidate_ids=[lead]))
    result = structure.extend(seed, request)
    assert result.trace['lookups'][-1]['requested'] == 2
    assert result.trace['candidate_ids'][0] == lead and len(result.trace['candidate_ids']) > 1
    assert all(catalog[k].metadata['paper_id'] == 'p' for k in result.trace['candidate_ids'])
    assert seed.trace['candidate_ids'] == [lead] and len(seed.trace['lookups']) == 1
    wrong = Selection([], '', dict(seed.trace, lookups=[dict(requested=19, returned_ids=[lead])]))
    with pytest.raises(ValueError):
        structure.extend(wrong, request)
    with pytest.raises(ValueError):
        structure.neighbors([lead], 'b', 2)


def test_overview_and_timing_promotions_preserve_leading_hits_and_locators():
    from rag_lab.retrieval.windows import WindowIndex
    from rag_lab.retrieval.scientific_structure import Structure
    from rag_lab.copilot.scope import Request
    def one(key, i, text):
        return parts(text, key=key, number=i)[0] if len(text)<=19 else Document(
            page_content=text, metadata=dict(id=passage_id(key,key+'.pdf',i-1,text), paper_id=key, source=key+'.pdf',
              page=i-1,pdf_page_number=i,pdf_sha256=key*64,char_start=0,char_end=len(text)))
    items = [one(key, i, f'Result {i}.') for i in range(2,5) for key in ('a','b')]
    review = [one('a', 1, 'Abstract. A new process.'), one('b', 5, 'Overview of the proposed model.')]
    timing = [one('a', 6, 'Results on GPU and CPU.')]
    catalog = docs(items+review+timing)
    index = WindowIndex(catalog, len)
    structure = Structure(index, catalog)
    keys = list(docs(items+review))
    def request(question, papers=('a','b')):
        return Request(question,papers,(),(),(),None,len(papers)>1,())
    q = request('Which graph operation is used?')
    assert structure.overview('a',q,[keys[0]],1)==[keys[6]]
    assert structure.overview('b',q,[keys[1]],1)==[keys[7]]
    assert not structure.overview('a',request('Which operation in Figure 2?'),[keys[0]],1)
    order = structure.order(q,keys,keys[:6])
    assert order[:4] == keys[:4] and set(order[4:6])==set(keys[6:])
    unchanged = structure.order(request('What operation does Figure 4 show?'),keys,keys[:6])
    assert unchanged[:6]==keys[:6]
    assert set(order)==set(keys)
    group = [one('a', i, f'Sample {i}') for i in range(7,14)] + timing
    local = docs(group)
    grouped = Structure(WindowIndex(local,len),local)
    selected = grouped.order(request('Which devices are timed?',('a',)),list(local),list(local)[:6])
    assert timing[0].metadata['id'] in selected[:6]



def test_related_tables_and_scope_paragraphs_can_replace_redundant_leads():
    from rag_lab.retrieval.scientific_structure import Structure
    from rag_lab.retrieval.windows import WindowIndex
    from rag_lab.copilot.scope import Request

    def item(i, text):
        return Document(page_content=text, metadata=dict(id=passage_id('a', 'a.pdf', i-1, text), paper_id='a',
            source='a.pdf', page=i-1, pdf_page_number=i, pdf_sha256='a'*64, char_start=0, char_end=len(text)))

    base = [item(i, f'Background paragraph {i}.') for i in range(1, 6)]
    references = item(6, 'Prior work 2007, 2010, 1995, bibliography.')
    tables = [item(7, 'Table 2: Plate cooling mixed boundary conditions under low temperature.'),
              item(8, 'Table 3: Plate cooling mixed boundary conditions under high temperature.')]
    method = item(9, '2.1 Scope and limitations\nThe experiments cover planar bending of beams.')
    catalog = docs(base + [references] + tables + [method])
    structure = Structure(WindowIndex(catalog, len), catalog)
    keys = list(catalog)

    def order(question):
        req = Request(question, ('a',), (), (), (), None, False, ())
        return structure.order(req, keys, keys[:6])

    assert order('Which plate cooling boundary conditions were combined?')[:6] == keys[:4] + keys[6:8]
    assert method.metadata['id'] in order('What experiments cover bending of beams?')[:6]
    assert order('Which plate cooling boundary conditions in Table 9?')[:6] == keys[:6]
    assert references.metadata['id'] == order('Which plate cooling parameters?')[-1]

