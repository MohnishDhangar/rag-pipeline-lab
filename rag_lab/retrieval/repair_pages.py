"""Repair legacy form-feed page metadata while reusing unchanged passage vectors.

Writes new corpus/index versions. Never changes the original frozen artifacts.
Every passage is checked against independently extracted physical PDF pages.
"""
import argparse
import json
import shutil
from pathlib import Path
from collections import Counter
from rag_lab.evaluation.experiment import file_digest, snapshot
from rag_lab.evaluation.jsonl_io import read_jsonl
from rag_lab.knowledge.paper_registry import passage_id
from rag_lab.retrieval.ingest import physical_pdf_pages
from rag_lab.retrieval.colbert_manifest import validate_manifest, write_manifest


def repair_rows(rows, papers):
    page_maps={}
    audit={}
    for source in sorted({r['metadata']['source'] for r in rows}):
        path=Path(papers)/source
        sha=file_digest(path)
        pages=physical_pdf_pages(path)
        fragments=[]
        for page_index,text in enumerate(pages):
            offset=0
            for part in text.split('\f'):
                fragments.append((page_index,offset,part))
                offset+=len(part)+1
        page_maps[source]=(sha,pages,fragments)
        audit[source]={'physical_pages':len(pages),'legacy_fragments':len(fragments)}
    corrected=[]
    changed=Counter()
    for row in rows:
        meta=dict(row['metadata']);source=meta['source']
        sha,pages,fragments=page_maps[source]
        if meta['pdf_sha256']!=sha:
            raise ValueError(f'Source PDF changed: {source}')
        page,offset,fragment=fragments[meta['page']]
        start,end=meta['char_start'],meta['char_end']
        if fragment[start:end]!=row['text'] or pages[page][offset+start:offset+end]!=row['text']:
            raise ValueError(f'Passage differs from physical PDF extraction: {meta["id"]}')
        meta.update(page=page,pdf_page_index=page,pdf_page_number=page+1,
                    char_start=offset+start,char_end=offset+end)
        meta['id']=passage_id(meta['paper_id'],source,page,row['text'])
        if meta!=row['metadata']:changed[meta['paper_id']]+=1
        corrected.append({'text':row['text'],'metadata':meta})
    if len({r['metadata']['id'] for r in corrected})!=len(rows):
        raise ValueError('Repaired corpus contains duplicate passage IDs; cannot reuse this migration')
    return corrected,{'pdfs':audit,'changed_metadata_by_paper':dict(changed),'chunks':len(rows),
                      'all_passages_verified_against_physical_pdf_pages':True,'text_changed':False}


def migrate(corpus, papers, old_root, new_root, output_corpus):
    old_root,new_root,output_corpus=map(Path,(old_root,new_root,output_corpus))
    if new_root.exists() or output_corpus.exists():
        raise FileExistsError('Choose new migration output paths')
    original=read_jsonl(corpus)
    corrected,audit=repair_rows(original,papers)
    original_sha=file_digest(corpus)
    texts=json.loads((old_root/'data/id_to_text.json').read_text())
    metas=json.loads((old_root/'data/id_to_metadata.json').read_text())
    verified=validate_manifest(old_root,texts,metas,strict=True)
    dense_manifest=json.loads((old_root/'dense_bge/index_manifest.json').read_text())
    if verified['corpus_sha256']!=original_sha or dense_manifest['corpus_sha256']!=original_sha:
        raise ValueError('Source indexes do not certify the original corpus')
    old_by_id={r['metadata']['id']:r for r in original}
    replacement={old['metadata']['id']:new for old,new in zip(original,corrected)}
    if len(texts)!=len(original) or {m['id'] for m in metas.values()}!=set(old_by_id):
        raise ValueError('Source ColBERT passage IDs/count differ from corpus')
    for key,meta in metas.items():
        if old_by_id[meta['id']]!={'text':texts[key],'metadata':meta}:
            raise ValueError('Source ColBERT passages differ from corpus')
    import chromadb
    old_dense=chromadb.PersistentClient(path=str(old_root/'dense_bge')).get_collection(dense_manifest['collection'])
    raw=old_dense.get(include=['documents','metadatas','embeddings'])
    if len(raw['ids'])!=len(original) or set(raw['ids'])!=set(old_by_id):
        raise ValueError('Source dense passage IDs/count differ from corpus')
    for ident,text,meta in zip(raw['ids'],raw['documents'],raw['metadatas']):
        if old_by_id[ident]!={'text':text,'metadata':meta}:
            raise ValueError('Source dense passages differ from corpus')
    with output_corpus.open('x') as f:
        for row in corrected:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    new_sha=file_digest(output_corpus)
    lineage={'kind':'verified_metadata_only_page_repair','source_corpus_sha256':original_sha,
             'corpus_sha256':new_sha,'source_dense_manifest_sha256':file_digest(old_root/'dense_bge/index_manifest.json'),
             'source_colbert_manifest_sha256':file_digest(old_root/'data/colbert_manifest.json'),
             'embedding_calls':0,**audit}
    new_root.mkdir(parents=True)
    (new_root/'data').mkdir()
    shutil.copytree(old_root/'data/colbert_index',new_root/'data/colbert_index')
    before=snapshot(old_root/'data/colbert_index')
    if snapshot(new_root/'data/colbert_index')!=before:
        raise ValueError('Copied ColBERT vector files differ')
    lineage['unchanged_colbert_vector_files_sha256']=before
    new_metas={key:replacement[meta['id']]['metadata'] for key,meta in metas.items()}
    (new_root/'data/id_to_text.json').write_text(json.dumps(texts,ensure_ascii=False)+'\n')
    (new_root/'data/id_to_metadata.json').write_text(json.dumps(new_metas,ensure_ascii=False)+'\n')
    manifest=write_manifest(new_root,texts,new_metas,model_name=verified['model'],corpus_sha256=new_sha)
    manifest['derivation']=lineage
    (new_root/'data/colbert_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    target=chromadb.PersistentClient(path=str(new_root/'dense_bge')).create_collection(
        dense_manifest['collection'],configuration={'hnsw':{'num_threads':2}})
    ordered=[replacement[ident] for ident in raw['ids']]
    target.add(ids=[r['metadata']['id'] for r in ordered],documents=[r['text'] for r in ordered],
               metadatas=[r['metadata'] for r in ordered],embeddings=raw['embeddings'])
    rebuilt=target.get(include=['embeddings'])
    import numpy as np
    old_vectors={new['metadata']['id']:vec for new,vec in zip(ordered,raw['embeddings'])}
    if len(rebuilt['ids'])!=len(original) or any(not np.array_equal(vec,old_vectors[ident])
            for ident,vec in zip(rebuilt['ids'],rebuilt['embeddings'])):
        raise ValueError('Reused dense vectors differ')
    dense_manifest.update(corpus_sha256=new_sha,derivation=lineage)
    (new_root/'dense_bge/index_manifest.json').write_text(json.dumps(dense_manifest,indent=2)+'\n')
    marker=json.loads((old_root/'dense_bge/build_manifest.json').read_text())
    marker['corpus_sha256']=new_sha
    (new_root/'dense_bge/build_manifest.json').write_text(json.dumps(marker,indent=2)+'\n')
    (new_root/'page_repair.json').write_text(json.dumps(lineage,indent=2)+'\n')
    output_corpus.with_suffix(output_corpus.suffix+'.manifest.json').write_text(json.dumps(lineage,indent=2)+'\n')
    return lineage


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--corpus',required=True);p.add_argument('--papers',default='data/papers')
    p.add_argument('--old-root',required=True);p.add_argument('--new-root',required=True)
    p.add_argument('--output-corpus',required=True)
    a=p.parse_args()
    print(json.dumps(migrate(a.corpus,a.papers,a.old_root,a.new_root,a.output_corpus),indent=2))


if __name__=='__main__':main()
