import json
from pathlib import Path
import pytest
from rag_lab.retrieval.ingest import index
from rag_lab.core.settings import index_locations
from rag_lab.evaluation.human_review import reference_packet,apply_reference_review


def test_interrupted_embeddings_resume_only_missing_passages(tmp_path):
    rows=[{'text':f'evidence {i}','metadata':{'id':str(i),'paper_id':'p','source':'p.pdf','page':0}}
          for i in range(3)]
    corpus=tmp_path/'corpus.jsonl';corpus.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    class Embeddings:
        def __init__(self,fail=False):self.calls=[];self.fail=fail
        def embed_documents(self,texts):
            self.calls.append(texts)
            if self.fail and len(self.calls)==2:raise ConnectionError('interrupted')
            return [[float(t[-1])+1,1.0,0.5] for t in texts]
    first=Embeddings(fail=True)
    output=tmp_path/'index'
    with pytest.raises(ConnectionError):
        index(corpus,output,batch_size=2,embedding_client=first)
    assert not (output/'index_manifest.json').exists()
    resumed=Embeddings()
    result=index(corpus,output,batch_size=2,resume=True,embedding_client=resumed)
    assert resumed.calls==[['evidence 2']]
    assert result['chunks']==3 and result['dimensions']==3
    complete=Embeddings()
    index(corpus,output,resume=True,embedding_client=complete)
    assert complete.calls==[]
    with pytest.raises(ValueError,match='different corpus'):
        index(corpus,output,resume=True,model='different',embedding_client=complete)


def test_runtime_paths_are_resolved_relative_to_project(tmp_path,monkeypatch):
    monkeypatch.delenv('RAG_CHROMA_PATH',raising=False)
    monkeypatch.delenv('RAG_COLBERT_ROOT',raising=False)
    (tmp_path/'config').mkdir()
    (tmp_path/'config/runtime.json').write_text(json.dumps({'chroma_path':'data/new_dense',
                                                          'colbert_root':'data/new_colbert'}))
    dense,colbert=index_locations(tmp_path)
    assert dense==tmp_path/'data/new_dense' and colbert==tmp_path/'data/new_colbert'
    override,_=index_locations(tmp_path,tmp_path/'explicit')
    assert override==tmp_path/'explicit'


def test_embedding_quota_retry_preserves_batches_and_paces(tmp_path,monkeypatch):
    from rag_lab.retrieval import ingest
    elapsed=[0.0]
    sleeps=[]
    def sleep(seconds):
        sleeps.append(seconds)
        elapsed[0]+=seconds
    monkeypatch.setattr(ingest.time,'sleep',sleep)
    monkeypatch.setattr(ingest.time,'monotonic',lambda:elapsed[0])
    rows=[{'text':str(i),'metadata':{'id':str(i),'paper_id':'p'}} for i in range(3)]
    corpus=tmp_path/'corpus.jsonl'
    corpus.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    class Embeddings:
        calls=[]
        def embed_documents(self,texts):
            self.calls.append(list(texts))
            if len(self.calls)==2:
                raise RuntimeError('429 RESOURCE_EXHAUSTED. Please retry in 75s.')
            return [[float(text)+1,1.0] for text in texts]
    client=Embeddings()
    result=index(corpus,tmp_path/'index',embedding_client=client,batch_size=1,
                 passages_per_minute=60,max_retries=1)
    assert result['chunks']==3
    assert client.calls==[['0'],['1'],['1'],['2']]
    assert 1.0 in sleeps and 76.0 in sleeps


def test_embedding_retries_are_bounded_and_auth_failures_fail_immediately(monkeypatch):
    from rag_lab.retrieval import ingest
    monkeypatch.setattr(ingest.time,'sleep',lambda seconds:None)
    class Embeddings:
        def __init__(self,message):self.message=message;self.calls=0
        def embed_documents(self,texts):
            self.calls+=1
            raise RuntimeError(self.message)
    quota=Embeddings('RESOURCE_EXHAUSTED')
    with pytest.raises(RuntimeError,match='RESOURCE_EXHAUSTED'):
        ingest._embed_batch(quota,['passage'],2)
    assert quota.calls==3
    auth=Embeddings('API_KEY_INVALID')
    with pytest.raises(RuntimeError,match='API_KEY_INVALID'):
        ingest._embed_batch(auth,['passage'],2)
    assert auth.calls==1


def test_reference_approval_requires_actual_completed_review_and_matching_hash(tmp_path):
    corpus=tmp_path/'corpus.jsonl'
    corpus.write_text(json.dumps({'text':'Evidence supports a mechanism.',
                                 'metadata':{'paper_id':'p','pdf_page_number':1,'pdf_sha256':'pdfhash'}})+'\n')
    candidate={'metadata':{'papers':[{'short_id':'p','title':'Paper','file':'p.pdf','source_url':'https://example.org/p'}],
                            'human_reference_reviewed':False},
               'questions':[{'id':'q','question':'Explain the mechanism?',
                             'ground_truth':'A test reference.','source_documents':['p'],
                             'evidence':[{'paper_id':'p','pdf_page_number':1,'quote':'Evidence supports',
                                          'source_sha256':'pdfhash'}]}]}
    dataset=tmp_path/'dataset.json';dataset.write_text(json.dumps(candidate))
    packet=tmp_path/'review'
    reference_packet(dataset,corpus,packet)
    decisions=packet/'decisions.json';out=tmp_path/'approved.json'
    with pytest.raises(ValueError,match='Reviewer'):
        apply_reference_review(dataset,corpus,decisions,out)
    d=json.loads(decisions.read_text());d.update(reviewer='test reviewer',reviewed_at='2026-10-25')
    decisions.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='Unapproved'):
        apply_reference_review(dataset,corpus,decisions,out)
    d['questions'][0].update(reference_correct=True,evidence_sufficient=True,question_unambiguous=True)
    decisions.write_text(json.dumps(d))
    apply_reference_review(dataset,corpus,decisions,out)
    assert json.loads(out.read_text())['metadata']['human_reference_reviewed'] is True
    candidate['questions'][0]['ground_truth']='Changed after reviewing'
    dataset.write_text(json.dumps(candidate))
    with pytest.raises(ValueError,match='different dataset'):
        apply_reference_review(dataset,corpus,decisions,tmp_path/'bad.json')


def test_controller_refuses_backends_with_different_corpus_hashes(tmp_path):
    from rag_lab.core.factory import build_pipeline
    from rag_lab.knowledge.paper_registry import PaperRegistry
    folder=tmp_path/'data/colbert_index';folder.mkdir(parents=True);(folder/'present').write_text('index')
    class Store: pass
    dense=Store();dense.corpus_sha256='new16'
    colbert=Store();colbert.corpus_sha256='old11'
    with pytest.raises(ValueError,match='different or unverified corpora'):
        build_pipeline('heuristic_controller',dense,object(),PaperRegistry([]),root=tmp_path,
                       backend_loader=lambda *args:colbert)
