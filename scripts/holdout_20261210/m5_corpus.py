"""Build the M5 candidate corpus and its persistent offline BM25 index."""
import argparse
from collections import Counter
from contextlib import closing
import os
from pathlib import Path
import shutil
import sqlite3
import unicodedata

from compare_repair import HOLDOUT_SHA256, write
from compare_retrieval import BM25, colbert_search, read, validate_rank
from rag_lab.evaluation.experiment import file_digest
from rag_lab.evaluation.jsonl_io import read_jsonl
from rag_lab.evaluation.m5 import family_ids
from rag_lab.retrieval.ingest import extract


DEVELOPMENT = Path('data/benchmarks/m2-m3-20261210')
ROOT = Path('data/benchmarks/m5-corpus-20261210')
COLBERT_REVISION = '0b9b1e380096a3b72b6b4877f68d59effb62e0f2'
PAPERS = [
    ('weak_gnn', '2607.27901v2', 'Data-free neural PDE solvers based on Graph Neural Networks and weak forms',
     'Mikel M. Iparraguirre, Iciar Alfaro, David Gonzalez, Elias Cueto',
     ('weak-form GNN',), 'PIGNN', 'https://creativecommons.org/licenses/by-nc-nd/4.0/'),
    ('p_divgnn', '2507.05291v1', 'Physics-Informed Graph Neural Networks to Reconstruct Local Fields Considering Finite Strain Hyperelasticity',
     'Manuel Ricardo Guevara Garban, Yves Chemisky, Étienne Prulière, Michaël Clément',
     ('P-DivGNN',), 'PIGNN', 'https://creativecommons.org/licenses/by/4.0/'),
    ('distance_pinn', '2504.18091v3', 'Reliable and efficient inverse analysis using physics-informed neural networks with normalized distance functions and adaptive weight tuning',
     'Shota Deguchi, Mitsuteru Asai', ('Deguchi and Asai', 'distance-function PINN'),
     'PINN', 'https://creativecommons.org/licenses/by/4.0/'),
    ('hcp_pinn', '2601.06244v1', 'Hard Constraint Projection in a Physics Informed Neural Network',
     'Miranda J. S. Horne, Peter K. Jimack, Amirul Khan, He Wang',
     ('HCP PINN', 'Horne et al.'), 'PINN', 'https://arxiv.org/licenses/nonexclusive-distrib/1.0/license.html'),
    ('me_gnn', '2607.11672v1', 'A multi-scale feature enhanced graph neural network for fluid dynamics prediction in complex geometries',
     'Li Xiao, Tianyu Li, Yiye Zou, Mingjie Zhang, Xiaogangd Deng',
     ('ME-GNN',), 'GNN', 'https://arxiv.org/licenses/nonexclusive-distrib/1.0/license.html'),
]


class StoredBM25(BM25):
    def __init__(self, data, corpus_sha256):
        path = data / 'bm25.sqlite3'
        manifest = read(data / 'bm25.manifest.json')
        if (manifest.get('schema') != 'rag-bm25-index-v1' or manifest['corpus_sha256'] != corpus_sha256
                or manifest['database_sha256'] != file_digest(path)):
            raise ValueError('BM25 index does not match the frozen runtime corpus')
        self.db = sqlite3.connect(path.resolve().as_uri() + '?mode=ro&immutable=1', uri=True)


def build(root):
    dev_data = DEVELOPMENT / 'data'
    old_registry = DEVELOPMENT / 'config/papers.json'
    old_corpus = dev_data / 'corpus.jsonl'
    old = read(dev_data / 'corpus.manifest.json')
    holdout = DEVELOPMENT / 'holdout.frozen.json'
    if (file_digest(holdout) != HOLDOUT_SHA256 or file_digest(old_corpus) != read(holdout)['corpus_sha256']
            or file_digest(old_registry) != old['registry_sha256']):
        raise ValueError('M3 inputs differ from the original freeze')

    prior = read(old_registry)
    prior_families = set().union(*(family_ids(paper) for paper in prior))
    old_rows = read_jsonl(old_corpus)
    old_pdfs = {row['metadata']['pdf_sha256'] for row in old_rows}
    added = []
    for short, version, title, authors, aliases, category, license_url in PAPERS:
        paper = {
            'short_id': short, 'title': title, 'authors': authors, 'file': f'{short}.pdf',
            'aliases': list(aliases), 'venue': f'arXiv:{version}', 'category': category,
            'source_url': f'https://arxiv.org/abs/{version}', 'pdf_url': f'https://arxiv.org/pdf/{version}',
            'license_url': license_url, 'sha256': file_digest(root / 'papers' / f'{short}.pdf'),
        }
        if family_ids(paper) & prior_families or paper['sha256'] in old_pdfs:
            raise ValueError(f'Paper already present in the M3 corpus: {short}')
        added.append(paper)
        prior_families.update(family_ids(paper))
        old_pdfs.add(paper['sha256'])

    data = root / 'data'
    registry = root / 'config/papers.json'
    data.mkdir()
    registry.parent.mkdir()
    write(registry, prior + added)
    new = data / 'new-corpus.jsonl'
    extract(root / 'papers', registry, new, extractor='pdftotext')
    corpus = data / 'corpus.jsonl'
    with corpus.open('xb') as out:
        for path in (old_corpus, new):
            with path.open('rb') as source:
                shutil.copyfileobj(source, out)
    new_rows = read_jsonl(new)
    counts = Counter(row['metadata']['paper_id'] for row in new_rows)
    rows = old_rows + new_rows
    if len({row['metadata']['id'] for row in rows}) != len(rows) or counts.keys() != {p['short_id'] for p in added}:
        raise ValueError('Unexpected new papers or duplicate passage IDs')
    corpus_sha = file_digest(corpus)
    write(data / 'corpus.manifest.json', {
        'schema': 'rag-m5-candidate-corpus-v1', 'corpus_sha256': corpus_sha,
        'base_corpus_sha256': file_digest(old_corpus), 'base_holdout_sha256': HOLDOUT_SHA256,
        'registry_sha256': file_digest(registry), 'new_corpus_sha256': file_digest(new),
        'passages': len(rows), 'base_passages': len(old_rows), 'new_passages': len(new_rows),
        'passages_by_added_paper': dict(counts), 'sources': added,
        'extraction_manifest_sha256': file_digest(new.with_suffix('.jsonl.manifest.json')),
    })
    path = data / 'bm25.sqlite3'
    path.touch(mode=0o600, exist_ok=False)
    sparse = BM25(rows)
    try:
        sparse.db.commit()
        with closing(sqlite3.connect(path)) as destination:
            sparse.db.backup(destination)
            destination.execute("INSERT INTO passages(passages) VALUES ('integrity-check')")
            if destination.execute('PRAGMA integrity_check').fetchone() != ('ok',):
                raise ValueError('BM25 database integrity check failed')
            stored = dict(destination.execute('SELECT id, body FROM passages'))
            if stored != {row['metadata']['id']: unicodedata.normalize('NFKC', row['text']).casefold() for row in rows}:
                raise ValueError('BM25 stored passages differ from the frozen corpus')
            destination.commit()
    finally:
        sparse.db.close()
    write(data / 'bm25.manifest.json', {
        'schema': 'rag-bm25-index-v1', 'database_sha256': file_digest(path), 'corpus_sha256': corpus_sha,
        'passages': len(rows), 'sqlite_version': sqlite3.sqlite_version,
        'tokenizer': 'unicode61', 'text_normalization': 'NFKC then casefold',
        'query': 'OR of unique normalized Unicode terms',
    })
    print(f'Combined corpus and BM25 ready: {len(rows)} passages, including {len(new_rows)} new.', flush=True)


def verify(root):
    """Check persistent artifacts and retrieve all five new paper titles."""
    data = root / 'data'
    manifest = read(data / 'corpus.manifest.json')
    archive = DEVELOPMENT / 'data/corpus.jsonl'
    corpus_path = data / 'corpus.jsonl'
    if (file_digest(corpus_path) != manifest['corpus_sha256']
            or file_digest(archive) != manifest['base_corpus_sha256']
            or file_digest(root / 'config/papers.json') != manifest['registry_sha256']
            or file_digest(data / 'new-corpus.jsonl') != manifest['new_corpus_sha256']):
        raise ValueError('Expanded corpus, source registry, or original development corpus changed')
    old = archive.read_bytes()
    if not corpus_path.read_bytes().startswith(old):
        raise ValueError('The expanded corpus must preserve the original passages byte for byte')
    for source in manifest['sources']:
        if file_digest(root / 'papers' / source['file']) != source['sha256']:
            raise ValueError(f'Changed PDF: {source["file"]}')
    rows = read_jsonl(corpus_path)
    papers = {row['metadata']['id']: row['metadata']['paper_id'] for row in rows}
    if len(papers) != len(rows) or len(rows) != manifest['passages']:
        raise ValueError('Expanded corpus passage identity or count differs from its manifest')

    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    search_colbert = colbert_search(root, rows, manifest['corpus_sha256'], COLBERT_REVISION)
    sparse = StoredBM25(data, manifest['corpus_sha256'])
    memory = BM25(rows)
    checks = []
    passage_ids = set(papers)
    try:
        if sparse.db.execute('PRAGMA quick_check').fetchone() != ('ok',):
            raise ValueError('Persisted BM25 index failed the database integrity check')
        for source in manifest['sources']:
            title, target = source['title'], source['short_id']
            lexical, late = sparse.search(title, 12), search_colbert(title, 12)
            if lexical != memory.search(title, 12):
                raise ValueError('Persisted BM25 ranking differs from the M3 in-memory implementation')
            for name, ranked in [('bm25', lexical), ('colbert', late)]:
                validate_rank(ranked, passage_ids, 12)
                ranks = [i for i, ident in enumerate(ranked, start=1) if papers[ident] == target]
                if not ranks:
                    raise ValueError(f'{name} did not retrieve the expected new source: {target}')
                checks.append({'backend': name, 'paper_id': target, 'first_target_rank': ranks[0]})
    finally:
        sparse.db.close()
        memory.db.close()
    write(data / 'index-verification.json', {
        'schema': 'rag-m5-candidate-index-verification-v1', 'corpus_sha256': manifest['corpus_sha256'],
        'passages': len(rows), 'base_preserved_byte_for_byte': True, 'cloud_embedding_calls': 0,
        'bm25_manifest_sha256': file_digest(data / 'bm25.manifest.json'),
        'colbert_manifest_sha256': file_digest(data / 'colbert_manifest.json'),
        'checks': checks,
    })
    print(f'Verified both indexes over {len(rows)} passages with {len(checks)} new-paper title checks.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default=ROOT, type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    os.umask(0o077)
    if args.verify:
        verify(args.root)
    else:
        build(args.root)
