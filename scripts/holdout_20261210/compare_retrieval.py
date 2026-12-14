"""Compare four offline retrieval methods on the frozen evidence benchmark."""
import argparse
from collections import defaultdict
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re
import sqlite3
from statistics import mean, median
from time import perf_counter_ns, process_time
import unicodedata

import numpy as np
from langchain_core.documents import Document
from tokenizers import Tokenizer

from rag_lab.evaluation.experiment import file_digest
from rag_lab.evaluation.jsonl_io import read_jsonl
from rag_lab.knowledge.citations import format_context
from rag_lab.retrieval.colbert_backend import ColBERTVectorStoreShim
from rag_lab.retrieval.colbert_manifest import validate_manifest
from rag_lab.retrieval.local_embeddings import LocalEmbeddings
from rag_lab.strategies.rag_fusion import reciprocal_rank_fusion


BASE = Path('data/releases/corpus-v3')
ARMS = ('bge', 'colbert', 'bm25', 'rrf')
WARMUP = 'How are scientific surrogate models evaluated on numerical simulations?'


def read(path):
    return json.loads(path.read_bytes())


def terms(text):
    normalized = unicodedata.normalize('NFKC', text).casefold()
    return list(dict.fromkeys(re.findall(r'[^\W_]+', normalized)))


class BM25:
    def __init__(self, rows):
        self.db = sqlite3.connect(':memory:')
        self.db.execute('CREATE VIRTUAL TABLE passages USING fts5(id UNINDEXED, body, tokenize=unicode61)')
        self.db.executemany('INSERT INTO passages VALUES (?, ?)', (
            (row['metadata']['id'], unicodedata.normalize('NFKC', row['text']).casefold())
            for row in rows
        ))

    def search(self, query, depth):
        words = terms(query)
        if not words:
            return []
        fts_query = ' OR '.join(f'"{word}"' for word in words)
        return [row[0] for row in self.db.execute(
            'SELECT id FROM passages WHERE passages MATCH ? ORDER BY bm25(passages), id LIMIT ?',
            (fts_query, depth),
        )]


def bge_search(data, rows, corpus_sha):
    manifest = read(data / 'bge_vectors.manifest.json')
    vectors = data / 'bge_vectors.npy'
    if manifest['corpus_sha256'] != corpus_sha or manifest['vectors_sha256'] != file_digest(vectors):
        raise ValueError('The BGE vectors do not match the frozen corpus')
    spec = manifest['embedding_spec']
    engine = LocalEmbeddings(spec, BASE)
    matrix = np.load(vectors, allow_pickle=False)
    if (matrix.shape != (len(rows), engine.model.get_sentence_embedding_dimension())
            or not np.isfinite(matrix).all() or not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5)):
        raise ValueError('The BGE vectors must be normalized and aligned to corpus rows')
    ids = np.array([row['metadata']['id'] for row in rows])

    def search(query, depth):
        vector = np.asarray(engine.embed_query(query), dtype=matrix.dtype)
        scores = matrix @ vector
        return ids[np.lexsort((ids, -scores))[:depth]].tolist()

    tokenizer = Tokenizer.from_file(str(BASE / spec['model_path'] / 'tokenizer.json'))
    return search, tokenizer


def load_colbert(root, rows, corpus_sha, revision):
    data = root / 'data'
    texts, metas = read(data / 'id_to_text.json'), read(data / 'id_to_metadata.json')
    manifest = validate_manifest(root, texts, metas)
    if manifest.get('corpus_sha256') != corpus_sha or manifest.get('revision') != revision:
        raise ValueError('ColBERT corpus or checkpoint mismatch')
    by_id = {r['metadata']['id']: r for r in rows}
    if (len(metas) != len(by_id) or {m['id'] for m in metas.values()} != by_id.keys()
            or any(by_id[m['id']] != {'text': texts[key], 'metadata': m} for key, m in metas.items())):
        raise ValueError('ColBERT index text/metadata are not aligned to the frozen corpus')
    engine = ColBERTVectorStoreShim(str(data / 'colbert_index'), texts, metas, model_name=manifest['model'])
    return engine, metas


def colbert_search(root, rows, corpus_sha, revision):
    engine, metas = load_colbert(root, rows, corpus_sha, revision)

    def search(query, depth):
        return [metas[d.metadata['original_id']]['id'] for d in engine.similarity_search(query, k=depth)]

    return search


def fuse(bge, bm25, decay):
    lists = [[Document(page_content=ident) for ident in arm] for arm in (bge, bm25)]
    return [doc.page_content for doc in reciprocal_rank_fusion(lists, k=decay)]


def time_search(search, query, depth):
    start = perf_counter_ns()
    ids = search(query, depth)
    return ids, (perf_counter_ns() - start) / 1_000_000


def rank_all(queries, search, depth):
    search(WARMUP, depth)
    return {qid: time_search(search, query, depth) for qid, query in queries.items()}


def rank_fusion(queries, bge, bm25, protocol):
    depth, decay = protocol['rrf_depth_per_component'], protocol['rrf_k']
    # Measure both sequential components and fusion at the assigned depth.
    def search(query, depth):
        return fuse(bge(query, depth), bm25(query, depth), decay)
    return rank_all(queries, search, depth)


def validate_rank(ids, allowed_ids, limit):
    if len(ids) > limit or len(set(ids)) != len(ids) or not allowed_ids.issuperset(ids):
        raise ValueError('Retrieval exceeded the candidate budget or returned unknown or duplicate passages')


def pack(ids, formatted, tokenizer, protocol):
    kept, context, count = [], '', 0
    for ident in ids:
        proposed = '\n\n'.join(filter(None, (context, formatted[ident])))
        tokens = len(tokenizer.encode(proposed, add_special_tokens=False).ids)
        if tokens <= protocol['max_context_wordpieces']:
            context, count = proposed, tokens
            kept.append(ident)
            if len(kept) == protocol['max_context_passages']:
                break
    return kept, count


def hits(facets, ids):
    present = set(ids)
    return [
        facet['id'] for facet in facets
        if all(present.intersection(anchor['passage_ids']) for anchor in facet['anchors'])
    ]


def score(questions, rankings, rows, tokenizer, protocol):
    formatted = {
        row['metadata']['id']: format_context(Document(page_content=row['text'], metadata=row['metadata']))
        for row in rows
    }
    allowed = set(formatted)
    scored = []
    for question in questions:
        facets, qid = question['facets'], question['id']
        row = {'id': qid, 'paper_families': question['paper_families'], 'facets': len(facets), 'arms': {}}
        for arm, rank in rankings.items():
            ids, latency = rank[qid]
            validate_rank(ids, allowed, protocol['candidate_budget_per_query'])
            selected, tokens = pack(ids, formatted, tokenizer, protocol)
            candidate_hits, context_hits = hits(facets, ids), hits(facets, selected)
            row['arms'][arm] = {
                'candidates': ids, 'context': selected, 'context_wordpieces': tokens, 'lookup_ms': latency,
                'candidate_facets': candidate_hits, 'context_facets': context_hits,
                'candidate_recall': len(candidate_hits) / len(facets),
                'context_recall': len(context_hits) / len(facets),
                'all_context_facets': len(context_hits) == len(facets),
            }
        scored.append(row)
    return scored


def summarize(rows):
    result = {}
    for arm in ARMS:
        items = [row['arms'][arm] for row in rows]
        samples = sorted(item['lookup_ms'] for item in items)
        result[arm] = {
            'queries': len(samples),
            'candidate_recall': mean(row['candidate_recall'] for row in items),
            'context_recall': mean(row['context_recall'] for row in items),
            'all_context_facets': sum(row['all_context_facets'] for row in items),
            'mean_candidates': mean(len(row['candidates']) for row in items),
            'mean_context_passages': mean(len(row['context']) for row in items),
            'mean_context_wordpieces': mean(row['context_wordpieces'] for row in items),
            'lookup_p50_ms': median(samples),
            'lookup_p95_ms': samples[math.ceil(.95 * len(samples)) - 1],
        }
    return result


def paired(rows):
    result = {}
    for i, left in enumerate(ARMS):
        for right in ARMS[:i]:
            diffs = [row['arms'][left]['context_recall'] - row['arms'][right]['context_recall'] for row in rows]
            result[f'{left}_minus_{right}'] = {
                'mean_context_recall_delta': mean(diffs), 'wins': sum(x > 0 for x in diffs),
                'ties': sum(x == 0 for x in diffs), 'losses': sum(x < 0 for x in diffs),
            }
    return result


def run(root, freeze_sha):
    started, cpu_start = perf_counter_ns(), process_time()
    frozen_path = root / 'holdout.frozen.json'
    if file_digest(frozen_path) != freeze_sha:
        raise ValueError('The benchmark differs from the predeclared freeze')
    frozen = read(frozen_path)
    protocol = frozen['protocol']
    questions = frozen['questions']
    queries = {item['id']: item['question'] for item in questions}
    data, corpus_sha = root / 'data', frozen['corpus_sha256']
    corpus = data / 'corpus.jsonl'
    if (file_digest(corpus) != corpus_sha or len(queries) != len(questions)
            or file_digest(BASE / 'bundle.manifest.json') != frozen['base_bundle_sha256']):
        raise ValueError('Benchmark or corpus alignment failed')
    rows = read_jsonl(corpus)
    by_id = {row['metadata']['id']: row['metadata'] for row in rows}
    if len(by_id) != len(rows):
        raise ValueError('Corpus contains duplicate canonical IDs')
    for question in questions:
        for facet in question['facets']:
            for anchor in facet['anchors']:
                if not anchor['passage_ids'] or any(
                    (by_id[ident]['paper_id'], by_id[ident]['pdf_page_number'])
                    != (anchor['paper_id'], anchor['pdf_page_number']) for ident in anchor['passage_ids']
                ):
                    raise ValueError('Frozen anchor provenance does not match the corpus')

    depth = protocol['candidate_budget_per_query']
    if 2 * protocol['rrf_depth_per_component'] != depth:
        raise ValueError('RRF component depths must sum to the candidate budget')
    load_start = perf_counter_ns()
    bge, tokenizer = bge_search(data, rows, corpus_sha)
    bge_load = (perf_counter_ns() - load_start) / 1_000_000
    load_start = perf_counter_ns()
    bm25 = BM25(rows)
    bm25_load = (perf_counter_ns() - load_start) / 1_000_000
    rankings = {
        'bge': rank_all(queries, bge, depth), 'bm25': rank_all(queries, bm25.search, depth),
        'rrf': rank_fusion(queries, bge, bm25.search, protocol),
    }
    bm25.db.close()
    del bge
    print('Finished BGE, BM25 and RRF rankings', flush=True)
    load_start = perf_counter_ns()
    colbert = colbert_search(root, rows, corpus_sha, protocol['colbert_revision'])
    colbert_load = (perf_counter_ns() - load_start) / 1_000_000
    rankings['colbert'] = rank_all(queries, colbert, depth)
    scored = score(questions, rankings, rows, tokenizer, protocol)
    groups = defaultdict(list)
    for row in scored:
        key = row['paper_families'][0] if len(row['paper_families']) == 1 else 'cross-paper'
        groups[key].append(row)
    return {
        'schema': 'rag-retrieval-holdout-result-v1', 'holdout_sha256': freeze_sha, 'corpus_sha256': corpus_sha,
        'bge_manifest_sha256': file_digest(data / 'bge_vectors.manifest.json'),
        'colbert_manifest_sha256': file_digest(data / 'colbert_manifest.json'),
        'packages': {package: version(package) for package in ('numpy', 'torch', 'pylate', 'sentence-transformers', 'fast-plaid')},
        'sqlite_version': sqlite3.sqlite_version, 'network_inference_calls': 0, 'corpus_passages': len(rows),
        'load_ms': {'bge': bge_load, 'bm25': bm25_load, 'colbert': colbert_load},
        'comparison_cpu_seconds': process_time() - cpu_start,
        'comparison_wall_seconds': (perf_counter_ns() - started) / 1_000_000_000,
        'protocol': protocol, 'summary': summarize(scored),
        'groups': {group: summarize(items) for group, items in sorted(groups.items())},
        'paired': paired(scored), 'rows': scored,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--freeze-sha256', required=True)
    args = parser.parse_args()
    for flag in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE'):
        os.environ[flag] = '1'
    target = args.root / 'retrieval-result.json'
    if target.exists():
        raise FileExistsError(target)
    record = run(args.root, args.freeze_sha256)
    with target.open('x', encoding='utf-8') as f:
        json.dump(record, f, indent=2)
        f.write('\n')
    print(json.dumps(record['summary'], indent=2))


if __name__ == '__main__':
    main()
