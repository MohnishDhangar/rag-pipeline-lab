"""Build an isolated, provenance-checked extension of the sealed corpus."""
import json
from pathlib import Path
import shutil

from rag_lab.evaluation.experiment import file_digest
from rag_lab.evaluation.jsonl_io import read_jsonl
from rag_lab.retrieval.bundle import verify_bundle
from rag_lab.retrieval.ingest import extract

ROOT = Path('data/benchmarks/m2-m3-20261210')
BASE = Path('data/releases/corpus-v3')
PAPERS = {
    'transolver': ('2402.02366v1', 'Transolver: A Fast Transformer Solver for PDEs on General Geometries'),
    'pdeformer': ('2402.12652v1', 'PDEformer: Towards a Foundation Model for One-Dimensional Partial Differential Equations'),
    'pdebench': ('2210.07182v1', 'PDEBench: An Extensive Benchmark for Scientific Machine Learning'),
    'wno': ('2205.02191v1', 'Wavelet neural operator: a neural operator for parametric partial differential equations'),
}


def write_json(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n')


def main():
    bundle = verify_bundle(BASE)
    added = [
        {'short_id': paper, 'title': title, 'file': f'{paper}.pdf', 'venue': 'arXiv:'+edition,
         'source_url': 'https://arxiv.org/abs/'+edition, 'pdf_url': 'https://arxiv.org/pdf/'+edition}
        for paper, (edition,title) in PAPERS.items()
    ]
    registry = json.loads((BASE/'config/papers.json').read_bytes())
    assert set(PAPERS).isdisjoint({p['short_id'] for p in registry})
    support = ROOT/'data'
    support.mkdir(exist_ok=True)
    config = ROOT/'config'; config.mkdir(exist_ok=True)
    path = config/'papers.json'
    write_json(path, registry+added)
    new = support/'new-corpus.jsonl'
    extract(ROOT/'papers', path, new, extractor='pdftotext')
    archive = BASE/'data/corpus.jsonl'
    corpus = support/'corpus.jsonl'
    with corpus.open('xb') as dst:
        for source in (archive,new):
            with source.open('rb') as f:
                shutil.copyfileobj(f,dst)
    docs=read_jsonl(corpus)
    assert len(docs)==len({r['metadata']['id'] for r in docs})
    new_docs=read_jsonl(new)
    write_json(support/'corpus.manifest.json',{
        'base_corpus_sha256':file_digest(archive),'base_bundle_sha256':file_digest(BASE/'bundle.manifest.json'),
        'corpus_sha256':file_digest(corpus),'new_corpus_sha256':file_digest(new),'registry_sha256':file_digest(path),
        'passages':len(docs),'new_passages':len(new_docs),'base_passages':len(docs)-len(new_docs),
        'sources':[{**paper,'pdf_sha256':file_digest(ROOT/'papers'/paper['file'])} for paper in added],
    })
    assert bundle['corpus_sha256']==file_digest(archive)
    print(f'{len(docs)} passages, including {len(new_docs)} in the four held-out papers',flush=True)


if __name__=='__main__':
    main()
