import json
from types import SimpleNamespace
import numpy as np
import pytest
from rag_lab.evaluation.experiment import file_digest
from rag_lab.knowledge.paper_registry import passage_id
from rag_lab.retrieval import ingest,repair_pages


def test_physical_page_extraction_preserves_internal_form_feeds(monkeypatch):
    import pypdf
    monkeypatch.setattr(pypdf,'PdfReader',lambda _:SimpleNamespace(pages=[1,2]))
    def run(args,**kwargs):
        number=int(args[args.index('-f')+1])
        assert args[args.index('-l')+1]==str(number)
        return SimpleNamespace(stdout={1:'alpha\fbeta\f',2:'gamma\f'}[number])
    monkeypatch.setattr(ingest.subprocess,'run',run)
    assert ingest.physical_pdf_pages('paper.pdf')==['alpha\fbeta','gamma']


def test_page_metadata_migration_reuses_vectors_exactly(tmp_path,monkeypatch):
    from rag_lab.retrieval.colbert_manifest import write_manifest,validate_manifest
    from rag_lab.retrieval.ingest import index
    import chromadb
    pdf=tmp_path/'paper.pdf';pdf.write_bytes(b'test PDF fixture')
    monkeypatch.setattr(repair_pages,'physical_pdf_pages',lambda _:['alpha\fbeta','gamma'])
    rows=[]
    for page,text in enumerate(['alpha','beta','gamma']):
        meta={'source':pdf.name,'paper_id':'p','page':page,'pdf_page_index':page,
              'pdf_page_number':page+1,'char_start':0,'char_end':len(text),
              'pdf_sha256':file_digest(pdf),'id':passage_id('p',pdf.name,page,text)}
        rows.append({'text':text,'metadata':meta})
    corpus=tmp_path/'old.jsonl';corpus.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    old=tmp_path/'old';new=tmp_path/'new';output=tmp_path/'corrected.jsonl'
    class Embeddings:
        def embed_documents(self,texts):return [[float(i+1),1.0] for i in range(len(texts))]
    index(corpus,old/'dense_bge',embedding_client=Embeddings())
    (old/'data/colbert_index').mkdir(parents=True)
    (old/'data/colbert_index/vector_fixture').write_bytes(b'unchanged vector bytes')
    texts={f'chunk_{i}':r['text'] for i,r in enumerate(rows)}
    metas={f'chunk_{i}':r['metadata'] for i,r in enumerate(rows)}
    (old/'data/id_to_text.json').write_text(json.dumps(texts))
    (old/'data/id_to_metadata.json').write_text(json.dumps(metas))
    write_manifest(old,texts,metas,model_name='test-model',corpus_sha256=file_digest(corpus))
    result=repair_pages.migrate(corpus,tmp_path,old,new,output)
    fixed=[json.loads(l) for l in output.read_text().splitlines()]
    from rag_lab.retrieval import validate_local
    monkeypatch.setattr(validate_local,'physical_pdf_pages',lambda _:['alpha\fbeta','gamma'])
    assert validate_local.validate_pdf_provenance(fixed,tmp_path)=={'paper.pdf':2}
    with pytest.raises(ValueError,match='Physical PDF'):
        validate_local.validate_pdf_provenance(rows,tmp_path)
    assert [r['text'] for r in fixed]==[r['text'] for r in rows]
    assert [r['metadata']['pdf_page_number'] for r in fixed]==[1,1,2]
    assert [r['metadata']['char_start'] for r in fixed]==[0,6,0]
    assert result['embedding_calls']==0 and result['changed_metadata_by_paper']=={'p':2}
    assert (old/'data/colbert_index/vector_fixture').read_bytes()==(new/'data/colbert_index/vector_fixture').read_bytes()
    new_metas=json.loads((new/'data/id_to_metadata.json').read_text())
    assert validate_manifest(new,texts,new_metas,strict=True)['corpus_sha256']==file_digest(output)
    target=chromadb.PersistentClient(path=str(new/'dense_bge')).get_collection('langchain')
    for i,r in enumerate(fixed):
        vec=target.get(ids=[r['metadata']['id']],include=['embeddings'])['embeddings'][0]
        assert np.array_equal(vec,[float(i+1),1.0])
    assert json.loads(corpus.read_text().splitlines()[2])['metadata']['pdf_page_number']==3
    monkeypatch.setattr(repair_pages,'physical_pdf_pages',lambda _:['different text','gamma'])
    with pytest.raises(ValueError,match='Passage differs'):
        repair_pages.repair_rows(rows,tmp_path)
