import json
import numpy as np
import pytest
from rag_lab.retrieval.local_embeddings import LocalEmbeddings, specification, MODEL, QUERY_PREFIX
from rag_lab.retrieval.ingest import index, _embed_batch


def test_local_encoder_preserves_long_text_and_distinguishes_query_instruction():
    class Tokenizer:
        def encode(self,text,**kwargs):return list(text)+['special','special']
    class Model:
        tokenizer=Tokenizer()
        max_seq_length=80
        calls=[]
        def encode(self,texts,**kwargs):
            self.calls.append(texts)
            assert all(len(self.tokenizer.encode(t))<=80 for t in texts)
            return np.array([[len(t),1.0,2.0] for t in texts])
    encoder=LocalEmbeddings.__new__(LocalEmbeddings)
    encoder.model=Model();encoder.spec={'query_prefix':QUERY_PREFIX}
    encoder.batch_size=4;encoder.split_documents=0
    text='A scientific passage with equations. '*12
    vectors=encoder.embed_documents([text,'short'])
    assert len(vectors)==2 and all(np.isclose(np.linalg.norm(v),1) for v in vectors)
    assert ''.join(encoder.model.calls[0][:-1])==text
    assert encoder.split_documents==1
    query=encoder.embed_query('Which PDE solver?')
    assert encoder.model.calls[-1]==[QUERY_PREFIX+'Which PDE solver?']
    assert len(query)==3 and encoder.embed_documents([])==[]


def test_model_changes_rejected_before_loading_weights(tmp_path):
    folder=tmp_path/'model';(folder/'1_Pooling').mkdir(parents=True)
    for name in ('model.safetensors','config.json','tokenizer.json','modules.json','1_Pooling/config.json'):
        (folder/name).write_text('{}')
    spec=specification(folder,tmp_path)
    (folder/'tokenizer.json').write_text('{"changed":true}')
    with pytest.raises(ValueError,match='differ'):
        LocalEmbeddings(spec,tmp_path)


def test_local_index_reload_without_google_credentials_and_reject_changed_spec(tmp_path,monkeypatch):
    from rag_lab.retrieval import local_embeddings
    from rag_lab.retrieval.backend_factory import create_backend
    class Encoder:
        def __init__(self,*args,**kwargs):pass
        def embed_documents(self,texts):return [[1.0,float(i)+1] for i,_ in enumerate(texts)]
        def embed_query(self,text):return [1.0,1.0]
    monkeypatch.setattr(local_embeddings,'LocalEmbeddings',Encoder)
    monkeypatch.delenv('GOOGLE_API_KEY',raising=False)
    monkeypatch.delenv('GEMINI_API_KEY',raising=False)
    rows=[{'text':'PDE solution','metadata':{'id':'x','paper_id':'p','source':'p.pdf'}}]
    corpus=tmp_path/'corpus.jsonl';corpus.write_text(json.dumps(rows[0])+'\n')
    spec={'provider':'sentence_transformers','model':MODEL,'revision':'pinned'}
    path=tmp_path/'index'
    record=index(corpus,path,model=MODEL,embedding_spec=spec,root=tmp_path)
    assert record['embedding_spec']==spec
    store=create_backend('dense',tmp_path,chroma_path=path)
    assert store.similarity_search('PDE',k=1)[0].page_content=='PDE solution'
    with pytest.raises(ValueError,match='different corpus/model'):
        index(corpus,path,model=MODEL,embedding_spec={**spec,'revision':'changed'},resume=True)


def test_daily_quota_does_not_retry(monkeypatch):
    from rag_lab.retrieval import ingest
    monkeypatch.setattr(ingest.time,'sleep',lambda seconds:pytest.fail('Daily quotas must not retry'))
    class Client:
        def embed_documents(self,texts):
            raise RuntimeError('RESOURCE_EXHAUSTED requests per day limit exceeded')
    with pytest.raises(RuntimeError,match='per day'):
        _embed_batch(Client(),['text'],3)
