"""Offline integrity and live retrieval checks before activating local indexes."""
import argparse
import json
import time
from collections import Counter
from pathlib import Path
import numpy as np
from rag_lab.evaluation.experiment import file_digest
from rag_lab.evaluation.jsonl_io import read_jsonl
from rag_lab.retrieval.backend_factory import create_backend
from rag_lab.retrieval.colbert_manifest import validate_manifest
from rag_lab.retrieval.ingest import normalize_pdf_text, physical_pdf_pages

QUERIES = [
    ('fno', 'What is the Fourier Neural Operator approach for PDE solution operators?'),
    ('deeponet', 'What is the DeepONet architecture for nonlinear operator learning?'),
    ('pino', 'What is the Physics-Informed Neural Operator approach?'),
    ('mp_pde', 'What does Message Passing Neural PDE Solvers propose?'),
    ('pinn_grad', 'What gradient pathologies arise when training physics-informed neural networks?'),
]


def validate_pdf_provenance(rows, papers, *, normalized=False):
    cached={}
    for row in rows:
        meta=row['metadata'];source=meta['source']
        if source not in cached:
            path=Path(papers)/source
            cached[source]=(file_digest(path),physical_pdf_pages(path))
        sha,pages=cached[source]
        page,start,end=meta['page'],meta['char_start'],meta['char_end']
        excerpt = pages[page][start:end] if 0 <= page < len(pages) else ''
        if normalized:
            excerpt = normalize_pdf_text(excerpt)
        if (not 0<=page<len(pages) or meta['pdf_page_index']!=page
                or meta['pdf_page_number']!=page+1 or meta['pdf_sha256']!=sha
                or not 0<=start<end<=len(pages[page]) or excerpt!=row['text']):
            raise ValueError(f'Physical PDF page/offset/text mismatch: {meta["id"]}')
    return {source:len(pages) for source,(_,pages) in cached.items()}


def validate(root, corpus, dense_path, colbert_root, *, papers=None):
    root, corpus, dense_path, colbert_root = (Path(path).resolve() for path in (root, corpus, dense_path, colbert_root))
    rows = read_jsonl(corpus)
    sidecar = corpus.with_suffix(corpus.suffix + '.manifest.json')
    normalization = json.loads(sidecar.read_text()).get('normalization') if sidecar.is_file() else None
    physical_pages=validate_pdf_provenance(rows, papers or root/'data/papers',
                                          normalized=normalization == 'nul-to-space-v1')
    expected = {row['metadata']['id']: row for row in rows}
    if len(expected) != len(rows):
        raise ValueError('Duplicate corpus passage IDs')
    dense_manifest = json.loads((dense_path/'index_manifest.json').read_text())
    texts = json.loads((colbert_root/'data/id_to_text.json').read_text())
    metas = json.loads((colbert_root/'data/id_to_metadata.json').read_text())
    colbert_manifest = validate_manifest(colbert_root, texts, metas)
    if not dense_manifest.get('embedding_spec'):
        raise ValueError('Local validation requires an offline dense encoder')
    sha = file_digest(corpus)
    if dense_manifest['corpus_sha256'] != sha or colbert_manifest.get('corpus_sha256') != sha:
        raise ValueError('Indexes must certify the supplied corpus')
    if len(texts) != len(rows) or len({m['id'] for m in metas.values()}) != len(rows):
        raise ValueError('ColBERT corpus passage count mismatch')
    for key, meta in metas.items():
        if expected.get(meta['id']) != {'text': texts[key], 'metadata': meta}:
            raise ValueError('ColBERT stored passages differ from corpus')
    dense = create_backend('dense', root, chroma_path=dense_path)
    raw = dense.get(include=['documents', 'metadatas', 'embeddings'])
    if set(raw['ids']) != set(expected):
        raise ValueError('Dense passage IDs differ from corpus')
    for ident, text, meta in zip(raw['ids'], raw['documents'], raw['metadatas']):
        if expected[ident] != {'text': text, 'metadata': meta}:
            raise ValueError('Dense stored passages differ from corpus')
    vectors = np.asarray(raw['embeddings'])
    if (vectors.shape != (len(rows), dense_manifest['dimensions']) or
            not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)):
        raise ValueError('Local dense vectors must be finite, normalized and correctly sized')
    from rag_lab.retrieval.colbert_backend import ColBERTVectorStoreShim
    colbert = ColBERTVectorStoreShim(str(colbert_root/'data/colbert_index'), texts, metas,
                                    model_name=colbert_manifest['model'])
    results = []
    source_by_paper = {r['metadata']['paper_id']: r['metadata']['source'] for r in rows}
    for name, store in [('dense', dense), ('colbert', colbert)]:
        for paper, question in QUERIES:
            start = time.perf_counter()
            docs = store.similarity_search(question, k=5)
            latency = (time.perf_counter()-start)*1000
            filtered = store.similarity_search(question, k=3, filter={'source': source_by_paper[paper]})
            if len(docs) != 5 or len(filtered) != 3 or any(d.metadata['paper_id'] != paper for d in filtered):
                raise ValueError(f'{name}: source filtering or result count failed for {paper}')
            item = {'backend': name, 'query': question, 'expected_paper': paper,
                    'top5_papers': [d.metadata['paper_id'] for d in docs],
                    'expected_paper_in_top5': any(d.metadata['paper_id'] == paper for d in docs),
                    'filtered_count': len(filtered), 'latency_ms': round(latency, 2)}
            results.append(item)
            print(json.dumps(item), flush=True)
    return {'corpus_sha256': sha, 'chunks': len(rows),
            'physical_pdf_page_counts':physical_pages,'physical_pdf_provenance_verified':True,
            'paper_counts': dict(sorted(Counter(r['metadata']['paper_id'] for r in rows).items())),
            'exact_text_metadata_match': True, 'finite_unit_dense_vectors': True,
            'dense_dimensions': dense_manifest['dimensions'], 'dense_model': dense_manifest['model'],
            'colbert_model': colbert_manifest['model'], 'cpu_threads': 2, 'queries': results,
            'scope': 'Generic retrieval smoke checks; no held-out questions or answer-quality evaluation.'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--corpus', type=Path, required=True)
    p.add_argument('--dense-path', type=Path, required=True)
    p.add_argument('--colbert-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--papers', type=Path, help='Source PDFs if stored separately from the bundle')
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    result = validate(a.root, a.corpus, a.dense_path, a.colbert_root, papers=a.papers)
    with a.output.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')


if __name__ == '__main__':
    main()
