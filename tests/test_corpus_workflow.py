import json
import pytest
from rag_lab.retrieval.ingest import page_chunks, extract
from rag_lab.knowledge.paper_registry import PaperRegistry
from rag_lab.retrieval.source_aware import requested_sources
from rag_lab.evaluation.heldout_validate import check


def test_page_chunks_preserve_exact_offsets_and_overlap():
    text='Equation: x + y = z.\nNew paragraph.'
    chunks=list(page_chunks(text,size=15,overlap=4))
    assert all(text[a:b]==content for a,b,content in chunks)
    assert ''.join(c[2] if i==0 else c[2][4:] for i,c in enumerate(chunks))==text
    with pytest.raises(ValueError):
        list(page_chunks(text,4,4))


def test_registry_titles_and_single_named_scope():
    registry=PaperRegistry([{'short_id':'new_paper','title':'Scientific Error Estimation',
                             'file':'new.pdf','aliases':['Author et al.']},
                            {'short_id':'xpinn','file':'xpinn.pdf'}])
    assert requested_sources('What does Scientific Error Estimation conclude?',registry).paper_ids==('new_paper',)
    assert requested_sources('According to Author et al., how is error estimated?',registry).paper_ids==('new_paper',)
    assert not requested_sources('In XPINN, how does this paper handle interfaces?',registry).unresolved_scope
    assert requested_sources('Explain this paper and its results.',registry).unresolved_scope
    assert requested_sources('Compare XPINN and GNS with all three papers in this batch.').unresolved_scope


def test_paper_disjoint_and_review_evidence_gates(tmp_path):
    dev={'metadata':{'papers':[{'short_id':'old','file':'old.pdf'}]},
         'questions':[{'id':'old','question':'What physical equations are used for the old method?',
                       'source_documents':['old']}]}
    candidate={'metadata':{'papers':[{'short_id':'new','file':'new.pdf'}],
                            'evaluation_protocol':'heldout-scientific-rag-v1','human_reference_reviewed':False},
               'questions':[{'id':'new','question':'Explain the convergence mechanism of a newly proposed algorithm.',
                              'question_type':'single_document','source_documents':['new'],
                              'ground_truth':'The convergence mechanism depends on its stated contraction assumptions.'}]}
    a=tmp_path/'dev.json';b=tmp_path/'candidate.json'
    a.write_text(json.dumps(dev));b.write_text(json.dumps(candidate))
    assert check(a,b,minimum=1,paper_disjoint=True)['paper_disjoint']
    with pytest.raises(ValueError,match='review'):
        check(a,b,minimum=1,paper_disjoint=True,require_reviewed=True)
    candidate['metadata']['human_reference_reviewed']=True;b.write_text(json.dumps(candidate))
    with pytest.raises(ValueError,match='evidence quotes'):
        check(a,b,minimum=1,paper_disjoint=True,require_reviewed=True)
    candidate['questions'][0]['evidence']=[{'paper_id':'new','pdf_page_number':1,'quote':'Contraction assumptions'}]
    b.write_text(json.dumps(candidate))
    assert check(a,b,minimum=1,paper_disjoint=True,require_reviewed=True)['review_declaration']


def test_extraction_records_bad_unicode_and_refuses_overwrite(tmp_path,monkeypatch):
    import pypdf
    class Page:
        def extract_text(self):
            return 'A formula with invalid PDF font text: \ud800 plus evidence.'
    class Reader:
        pages=[Page()]
    monkeypatch.setattr(pypdf,'PdfReader',lambda *a,**k:Reader())
    papers=tmp_path/'papers';papers.mkdir();(papers/'test.pdf').write_bytes(b'fake')
    registry=tmp_path/'papers.json';registry.write_text(json.dumps([{'short_id':'test','file':'test.pdf'}]))
    output=tmp_path/'corpus.jsonl'
    result=extract(papers,registry,output)
    assert result['unicode_repaired_pages'][0]['invalid_unicode']==1
    assert '\ufffd' in json.loads(output.read_text())['text']
    assert json.loads(output.read_text())['metadata']['pdf_page_number']==1
    with pytest.raises(FileExistsError):
        extract(papers,registry,output)
