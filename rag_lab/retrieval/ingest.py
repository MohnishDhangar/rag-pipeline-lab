"""Reproducible PDF extraction and explicitly requested dense embedding builds.

Extraction is local. Indexing supports Gemini or explicitly selected local BGE.
Neither command overwrites an existing corpus or index.
"""
import argparse
import json
import re
import subprocess
import time
from pathlib import Path
from rag_lab.knowledge.paper_registry import PaperRegistry
from rag_lab.evaluation.experiment import file_digest, digest
from rag_lab.evaluation.jsonl_io import read_jsonl


def physical_pdf_pages(pdf):
    """Poppler can emit form feeds inside a PDF page; never split on all of them."""
    from pypdf import PdfReader
    pages=[]
    for number in range(1,len(PdfReader(pdf).pages)+1):
        text=subprocess.run(['pdftotext','-f',str(number),'-l',str(number),
                             '-layout','-enc','UTF-8',str(pdf),'-'],
                            check=True,capture_output=True,text=True,timeout=120).stdout
        if not text.endswith('\f'):
            raise ValueError(f'Missing Poppler page terminator: {pdf}, page {number}')
        pages.append(text[:-1])  # Remove only the physical page's final delimiter.
    return pages


def page_chunks(text, size=1200, overlap=200):
    if size < 1 or not 0 <= overlap < size:
        raise ValueError('Require chunk_size > overlap >= 0')
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        # Keep exact source text and offsets; no whitespace/math normalization.
        yield start, end, text[start:end]
        if end == len(text):
            break
        start = end - overlap


def normalize_pdf_text(text):
    """Replace embedded NULs without shifting Python character offsets."""
    return text.replace('\x00', ' ')


def normalize_corpus(source, output, registry_path):
    """Migrate an existing physical-page corpus while retaining unaffected IDs."""
    source, output = Path(source), Path(output)
    sidecar = output.with_suffix(output.suffix + '.manifest.json')
    if output.exists() or sidecar.exists():
        raise FileExistsError(output)
    source_digest = file_digest(source)
    source_manifest = json.loads(source.with_suffix(source.suffix + '.manifest.json').read_text())
    if source_manifest.get('corpus_sha256') != source_digest:
        raise ValueError('Source corpus does not match its manifest')
    registry_data = json.loads(Path(registry_path).read_text())
    registry = PaperRegistry(registry_data)
    rows = read_jsonl(source)
    changes = []
    for row in rows:
        raw, meta = row['text'], row['metadata']
        if ('pdf_page_index' not in meta or meta['pdf_page_index'] != meta.get('page')
                or meta.get('pdf_page_number') != meta['pdf_page_index'] + 1
                or meta.get('char_end', 0) - meta.get('char_start', 0) != len(raw)):
            raise ValueError('Expected physical-page provenance and matching character offsets')
        normalized = normalize_pdf_text(raw)
        if normalized == raw:
            continue
        old_id = meta['id']
        updated = registry.enrich(meta, normalized)
        if 'original_id' not in meta:
            updated.pop('original_id', None)
        row.update(text=normalized, metadata=updated)
        changes.append({'old_id': old_id, 'new_id': updated['id'], 'nul_count': raw.count('\x00')})
    if (not rows or any(not row['text'].strip() for row in rows)
            or len({row['metadata']['id'] for row in rows}) != len(rows)):
        raise ValueError('Normalization produced blank or duplicate passages')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    record = {'schema': 'pdf-corpus-nul-repair-v1', 'source_corpus_sha256': source_digest,
              'corpus_sha256': file_digest(output), 'registry_sha256': digest(registry_data),
              'chunks': len(rows), 'normalization': 'nul-to-space-v1', 'changed_passages': changes}
    with sidecar.open('x', encoding='utf-8') as handle:
        handle.write(json.dumps(record, indent=2) + '\n')
    return record


def extract(papers, registry_path, output, *, chunk_size=1200, overlap=200, extractor='pypdf'):
    from pypdf import PdfReader
    if chunk_size < 1 or not 0 <= overlap < chunk_size:
        raise ValueError('Require chunk_size > overlap >= 0')
    output = Path(output)
    if output.exists() or output.with_suffix(output.suffix+'.manifest.json').exists():
        raise FileExistsError(output)
    registry_data = json.loads(Path(registry_path).read_text())
    registry = PaperRegistry(registry_data)
    pdfs = sorted(Path(papers).glob('*.pdf'))
    if not pdfs:
        raise ValueError('No PDF files found')
    records, sources, blank_pages, repaired_pages, nul_pages = [], {}, [], [], []
    for pdf in pdfs:
        paper = registry.resolve(pdf.name)
        if paper is None:
            raise ValueError(f'Unregistered PDF: {pdf.name}; add an audited filename/title alias')
        source_sha = file_digest(pdf)
        sources[pdf.name] = source_sha
        if extractor=='pdftotext':
            pages=physical_pdf_pages(pdf)
        elif extractor=='pypdf':
            pages=PdfReader(pdf).pages
        else:
            raise ValueError(f'Unknown extractor: {extractor}')
        for page_index, page in enumerate(pages):
            try:
                text = page if isinstance(page,str) else page.extract_text() or ''
            except Exception as exc:
                raise ValueError(f'Extraction failed for {pdf.name}, PDF page {page_index+1}; try --extractor pdftotext') from exc
            invalid=len(re.findall(r'[\ud800-\udfff]',text))
            if invalid:
                # Some PDF fonts yield invalid Unicode. Preserve offsets, flag for review,
                # and replace each invalid code point rather than dropping scientific text.
                text=re.sub(r'[\ud800-\udfff]','\ufffd',text)
                repaired_pages.append({'source':pdf.name,'page':page_index,'invalid_unicode':invalid})
            nuls = text.count('\x00')
            if nuls:
                nul_pages.append({'source': pdf.name, 'page': page_index, 'nul_count': nuls})
                text = normalize_pdf_text(text)
            if not text.strip():
                blank_pages.append({'source': pdf.name, 'page': page_index})
            for start, end, chunk in page_chunks(text, chunk_size, overlap):
                if not chunk.strip():
                    continue
                metadata = registry.enrich({'source': pdf.name, 'page': page_index,
                                            'char_start': start, 'char_end': end,
                                            'pdf_sha256': source_sha}, chunk)
                records.append({'text': chunk, 'metadata': metadata})
    if not records:
        raise ValueError('No extractable passages; inspect PDFs or add an OCR stage')
    if len({r['metadata']['id'] for r in records}) != len(records):
        raise ValueError('Repeated identical passages on a page; adjust chunking or source files')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False)+'\n')
    from importlib.metadata import version
    extractor_version=(version('pypdf') if extractor=='pypdf' else
                       subprocess.run(['pdftotext','-v'],capture_output=True,text=True,check=True).stderr.splitlines()[0])
    record = {'schema': 'pdf-corpus-v1', 'pdfs': sources, 'registry_sha256': digest(registry_data),
              'chunk_size': chunk_size, 'overlap': overlap, 'chunks': len(records),
              'extractor':extractor,'extractor_version':extractor_version, 'corpus_sha256': file_digest(output),
              'blank_pages': blank_pages,
              'unicode_repaired_pages':repaired_pages,
              'nul_repaired_pages': nul_pages, 'normalization': 'nul-to-space-v1',
              'limitations': 'Page text and character offsets preserved; equations, tables, columns and OCR require source review.'}
    with output.with_suffix(output.suffix+'.manifest.json').open('x') as f:
        json.dump(record, f, indent=2)
        f.write('\n')
    return record


def _embed_batch(client, texts, max_retries):
    for attempt in range(max_retries + 1):
        try:
            return client.embed_documents(texts)
        except Exception as exc:
            cause = exc.__cause__ or exc
            rate_limited = (getattr(cause, 'code', None) == 429
                            or 'RESOURCE_EXHAUSTED' in str(exc))
            if 'requests per day' in str(exc).lower() or 'RequestsPerDay' in str(exc):
                raise  # A minute-scale retry cannot resolve a daily quota.
            if not rate_limited or attempt == max_retries:
                raise
            suggested = re.search(r'retry in ([\d.]+)s', str(exc), re.IGNORECASE)
            delay = max(60.0, float(suggested.group(1)) + 1 if suggested else 60.0)
            print(f'Embedding rate limit; retrying batch in {delay:g}s '
                  f'({attempt + 1}/{max_retries})', flush=True)
            time.sleep(delay)


def index(chunks, output, *, model='models/gemini-embedding-001', collection='langchain',
          batch_size=32, resume=False, embedding_client=None,
          passages_per_minute=None, max_retries=3, embedding_spec=None, root=Path('.')):
    import math
    import os
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    if passages_per_minute is not None and (not math.isfinite(passages_per_minute)
                                           or passages_per_minute <= 0):
        raise ValueError('passages_per_minute must be positive and finite')
    if max_retries < 0:
        raise ValueError('max_retries must be nonnegative')
    output = Path(output)
    rows = read_jsonl(chunks)
    if not rows:
        raise ValueError('Empty corpus')
    if any('\x00' in row['text'] for row in rows):
        raise ValueError('Corpus contains embedded NULs; normalize or re-extract it before indexing')
    ids = [r['metadata']['id'] for r in rows]
    if len(set(ids)) != len(ids) or any(not r['text'].strip() for r in rows):
        raise ValueError('Duplicate passage IDs or empty passages')
    expected={'schema':'dense-build-v1','model':model,'collection':collection,
              'chunks':len(rows),'corpus_sha256':file_digest(chunks)}
    if embedding_spec is not None:
        if embedding_spec.get('provider')!='sentence_transformers' or embedding_spec.get('model')!=model:
            raise ValueError('Local embedding specification does not match model/provider')
        expected['embedding_spec']=embedding_spec
    marker=output/'build_manifest.json'
    completed=output/'index_manifest.json'
    if output.exists():
        if not resume:
            raise FileExistsError(f'Index exists; use --resume for an identical build: {output}')
        if not marker.exists() or json.loads(marker.read_text())!=expected:
            raise ValueError('Cannot resume a different corpus/model/collection')
    import chromadb
    output.mkdir(parents=True,exist_ok=True)
    if not marker.exists():
        marker.write_text(json.dumps(expected,indent=2)+'\n')
    client = chromadb.PersistentClient(path=str(output))
    target=client.get_or_create_collection(collection, **(
        {'configuration': {'hnsw': {'num_threads': 2}}} if embedding_spec is not None else {}))
    existing=target.get(include=['documents','metadatas'])
    by_id={r['metadata']['id']:r for r in rows}
    for ident,text,meta in zip(existing['ids'],existing['documents'],existing['metadatas']):
        if ident not in by_id or by_id[ident]['text']!=text or by_id[ident]['metadata']!=meta:
            raise ValueError('Stored passages differ from the build corpus')
    done=set(existing['ids'])
    pending=[r for r in rows if r['metadata']['id'] not in done]
    if pending and embedding_client is None:
        if embedding_spec is not None:
            from rag_lab.retrieval.local_embeddings import LocalEmbeddings
            embedding_client=LocalEmbeddings(embedding_spec,root,batch_size=batch_size)
        else:
            from rag_lab.core.settings import load_embedding_credentials
            load_embedding_credentials(root)
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
            embedding_client=GoogleGenerativeAIEmbeddings(model=model)
    dimension=None
    next_batch_at=0.0
    for start in range(0,len(pending),batch_size):
        batch=pending[start:start+batch_size]
        texts=[r['text'] for r in batch]
        if passages_per_minute is not None:
            time.sleep(max(0.0,next_batch_at-time.monotonic()))
            next_batch_at=time.monotonic()+60*len(batch)/passages_per_minute
        vectors=_embed_batch(embedding_client,texts,max_retries)
        if len(vectors)!=len(batch) or not vectors or not vectors[0]:
            raise ValueError('Embedding provider returned an invalid batch')
        dimension=len(vectors[0])
        if any(len(v)!=dimension or any(not math.isfinite(x) for x in v) for v in vectors):
            raise ValueError('Embedding provider returned nonfinite or inconsistent vectors')
        target.add(ids=[r['metadata']['id'] for r in batch],documents=texts,
                   metadatas=[r['metadata'] for r in batch],embeddings=vectors)
        print(f'Embedded {len(done)+min(start+len(batch),len(pending))}/{len(rows)} passages',flush=True)
    if target.count()!=len(rows):
        raise ValueError('Final index count differs from corpus')
    if dimension is None:
        dimension=len(target.get(limit=1,include=['embeddings'])['embeddings'][0])
    record = {'schema': 'dense-index-v1', 'model': model, 'collection': collection,
              'chunks': target.count(), 'corpus_sha256': file_digest(chunks),
              'dimensions':dimension,'paper_ids':sorted({r['metadata']['paper_id'] for r in rows})}
    if embedding_spec is not None:
        record['embedding_spec']=embedding_spec
    temp=completed.with_suffix('.json.tmp')
    temp.write_text(json.dumps(record,indent=2)+'\n')
    os.replace(temp,completed)
    return record


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='command', required=True)
    extract_parser = sub.add_parser('extract')
    extract_parser.add_argument('--papers', default='data/papers')
    extract_parser.add_argument('--registry', default='config/papers.json')
    extract_parser.add_argument('--output', required=True)
    extract_parser.add_argument('--chunk-size', type=int, default=1200)
    extract_parser.add_argument('--overlap', type=int, default=200)
    extract_parser.add_argument('--extractor',choices=['pypdf','pdftotext'],default='pypdf')
    normalize_parser = sub.add_parser('normalize', help='Normalize NULs in a physical-page corpus')
    normalize_parser.add_argument('--source', required=True, type=Path)
    normalize_parser.add_argument('--output', required=True, type=Path)
    normalize_parser.add_argument('--registry', default='config/papers.json', type=Path)
    index_parser = sub.add_parser('index')
    index_parser.add_argument('--chunks', required=True)
    index_parser.add_argument('--output', required=True)
    index_parser.add_argument('--model', default='models/gemini-embedding-001')
    index_parser.add_argument('--local-model',type=Path,
                              help='Downloaded pinned BGE-small directory; uses offline CPU encoding')
    index_parser.add_argument('--root', type=Path, default=Path('.'),
                              help='Bundle root for locating local model files at runtime')
    index_parser.add_argument('--collection', default='langchain')
    index_parser.add_argument('--batch-size', type=int, default=32)
    index_parser.add_argument('--resume',action='store_true')
    index_parser.add_argument('--passages-per-minute',type=float,
                              help='Optional passage pacing; leave headroom below provider quota')
    index_parser.add_argument('--max-retries',type=int,default=3,
                              help='Retries per batch for provider rate-limit errors')
    a = p.parse_args()
    if a.command == 'extract':
        result = extract(a.papers, a.registry, a.output, chunk_size=a.chunk_size, overlap=a.overlap,extractor=a.extractor)
    elif a.command == 'normalize':
        result = normalize_corpus(a.source, a.output, a.registry)
    else:
        spec=None
        if a.local_model:
            from rag_lab.retrieval.local_embeddings import specification,MODEL
            spec=specification(a.local_model, a.root)
            a.model=MODEL
        result = index(a.chunks, a.output, model=a.model, collection=a.collection,
                       batch_size=a.batch_size,resume=a.resume,
                       passages_per_minute=a.passages_per_minute,max_retries=a.max_retries,
                       embedding_spec=spec, root=a.root)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
