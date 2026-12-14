"""Run M4 without inference on the pinned four-family exploratory holdout."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

from langchain_core.documents import Document
from tokenizers import Tokenizer

from compare_retrieval import BASE, BM25, WARMUP, hits, load_colbert, read, validate_rank
from freeze import normalized
from rag_lab.evaluation.experiment import file_digest
from rag_lab.evaluation.jsonl_io import read_jsonl
from rag_lab.knowledge.paper_registry import PaperRegistry
from rag_lab.retrieval.bounded_repair import (
    VERSION, BoundedEvidenceRetriever, RepairPolicy, pack_context, query_terms, word_set,
)
from rag_lab.retrieval.provenance import ProvenanceStore


ARMS = ('fixed_colbert', 'fixed_bm25', 'source_only', 'unconditional', 'adaptive')
HOLDOUT_SHA256 = '2293fb7511e040b2cd9ccf132d78bd5d45bff9c7252cdba5bea0bc8938562021'
MIN_CONTEXT_GAIN = 0.05


def write(path, data):
    with path.open('x', encoding='utf-8') as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write('\n')


def policy_freeze(root, tokenizer_path):
    data = root / 'data'
    registry = root / 'config/papers.json'
    frozen_path = root / 'holdout.frozen.json'
    holdout = read(frozen_path)
    corpus = data / 'corpus.jsonl'
    if (file_digest(frozen_path) != HOLDOUT_SHA256
            or holdout['corpus_sha256'] != file_digest(corpus)
            or read(data / 'corpus.manifest.json')['registry_sha256'] != file_digest(registry)
            or holdout['base_bundle_sha256'] != file_digest(BASE / 'bundle.manifest.json')):
        raise ValueError('The M4 inputs differ from the frozen M3 benchmark')
    experiment = {
        'schema': 'rag-bounded-repair-pilot-v1',
        'version': VERSION,
        'holdout_sha256': HOLDOUT_SHA256, 'corpus_sha256': holdout['corpus_sha256'],
        'registry_sha256': file_digest(registry), 'tokenizer_sha256': file_digest(tokenizer_path),
        'colbert_manifest_sha256': file_digest(data / 'colbert_manifest.json'),
        'code_sha256': {str(path): file_digest(path) for path in (
            Path('rag_lab/retrieval/bounded_repair.py'), Path('rag_lab/retrieval/source_aware.py'),
            Path('rag_lab/knowledge/citations.py'), Path(__file__).with_name('compare_retrieval.py'), Path(__file__),
        )},
        'policy': asdict(RepairPolicy()),
        'primary': 'Paired change in mean final-context required-facet recall, adaptive versus fixed ColBERT.',
        'min_primary_gain': MIN_CONTEXT_GAIN,
        'controls': {
            'fixed_colbert': 'Single global ColBERT lookup.',
            'fixed_bm25': 'Single global BM25 lookup.',
            'source_only': 'Repair when an explicitly named source is absent from the selected context.',
            'unconditional': 'One focused second lookup on every question.',
        },
        'visibility': 'The policy receives question text, source registry and retrieved documents.',
        'representation_ablation': 'Replace each selected passage with its two nonempty lines most overlapping the query terms. Count retained anchor cues within the resulting excerpts.',
    }
    path = root / 'm4-policy.frozen.json'
    if path.exists():
        if read(path) != experiment:
            raise ValueError('The M4 policy differs from the recorded freeze')
    else:
        write(path, experiment)
    return holdout, file_digest(path)


def intermediate_lines(doc, terms):
    lines = [line.strip() for line in doc.page_content.splitlines() if line.strip()]
    indices = sorted(range(len(lines)), key=lambda i: (-len(word_set(lines[i]).keys() & terms), i))[:2]
    return [normalized(lines[i]) for i in sorted(indices)]


def intermediate_hits(question, docs):
    terms = set(query_terms(question['question']))
    excerpts = {
        doc.metadata['id']: intermediate_lines(doc, terms)
        for doc in docs
    }
    return [
        facet['id'] for facet in question['facets']
        if all(any(anchor['cue'] in line for pid in anchor['passage_ids'] for line in excerpts.get(pid, ()))
               for anchor in facet['anchors'])
    ], excerpts


def fixed(docs, tokenize, policy):
    chosen, context = pack_context(docs, tokenize, passages=policy.context_passages, tokens=policy.context_tokens)
    ids = [doc.metadata['id'] for doc in docs]
    return chosen, context, {
        'lookup_calls': 1, 'candidate_ids': ids, 'initial_candidates': ids, 'repair_candidates': [],
        'repair_query': None, 'context_tokens': tokenize(context), 'context_ids': [doc.metadata['id'] for doc in chosen],
    }


def score(question, selected, context, trace, elapsed, policy, by_id):
    candidates = trace['candidate_ids']
    ids = trace['context_ids']
    validate_rank(candidates, set(by_id), policy.candidates)
    validate_rank(ids, set(candidates), policy.context_passages)
    if len(trace['initial_candidates']) + len(trace['repair_candidates']) > policy.candidates:
        raise ValueError('Returned candidate count exceeded budget before deduplication')
    if trace['context_tokens'] > policy.context_tokens or trace['lookup_calls'] > 2:
        raise ValueError('Excess context tokens or retrieval lookups')
    if any(by_id[doc.metadata['id']].page_content != doc.page_content for doc in selected):
        raise ValueError('Selected passage does not match the frozen corpus')
    facets = question['facets']
    found = hits(facets, ids)
    excerpt_hits, excerpts = intermediate_hits(question, selected)
    return {
        **trace, 'lookup_and_selection_ms': elapsed,
        'prompt_context_sha256': sha256(context.encode()).hexdigest(),
        'candidate_facets': hits(facets, candidates), 'context_facets': found,
        'context_recall': len(found) / len(facets),
        'all_facets_in_context': len(found) == len(facets),
        'intermediate_facets': excerpt_hits, 'intermediate_excerpts': excerpts,
        'intermediate_recall': len(excerpt_hits) / len(facets),
    }


def report(rows):
    summary = {}
    for arm in ARMS:
        results = [row['arms'][arm] for row in rows]
        latencies = sorted(row['lookup_and_selection_ms'] for row in results)
        summary[arm] = {
            'context_recall': mean(row['context_recall'] for row in results),
            'candidate_recall': mean(len(row['arms'][arm]['candidate_facets']) / row['facets'] for row in rows),
            'intermediate_recall': mean(row['intermediate_recall'] for row in results),
            'all_facets_in_context': sum(row['all_facets_in_context'] for row in results),
            'repair_queries': sum(row['lookup_calls'] - 1 for row in results),
            'mean_candidates': mean(len(row['candidate_ids']) for row in results),
            'lookup_and_selection_p50_ms': median(latencies),
            'lookup_and_selection_p95_ms': latencies[math.ceil(.95 * len(latencies)) - 1],
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    root = args.root
    target = root / 'm4-pilot-result.json'
    if target.exists():
        raise FileExistsError(target)
    tokenizer_path = BASE / 'data/models/bge-small-en-v1.5/tokenizer.json'
    holdout, freeze_sha = policy_freeze(root, tokenizer_path)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    def tokenize(text):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    rows = read_jsonl(root / 'data/corpus.jsonl')
    by_id = {r['metadata']['id']: Document(page_content=r['text'], metadata=r['metadata']) for r in rows}
    registry = PaperRegistry(read(root / 'config/papers.json'))
    engine, _ = load_colbert(root, rows, holdout['corpus_sha256'], holdout['protocol']['colbert_revision'])
    colbert = ProvenanceStore(engine, registry)
    bm25 = BM25(rows)
    runner = BoundedEvidenceRetriever(colbert, registry, tokenize)
    policy = runner.policy
    colbert.similarity_search(WARMUP, k=policy.candidates)
    bm25.search(WARMUP, policy.candidates)

    results = []
    for question in holdout['questions']:
        text = question['question']
        item = {'id': question['id'], 'paper_families': question['paper_families'],
                'facets': len(question['facets']), 'arms': {}}
        for arm in ARMS:
            started = perf_counter_ns()
            if arm == 'fixed_colbert':
                selected, context, trace = fixed(colbert.similarity_search(text, k=policy.candidates), tokenize, policy)
            elif arm == 'fixed_bm25':
                docs = [by_id[ident] for ident in bm25.search(text, policy.candidates)]
                selected, context, trace = fixed(docs, tokenize, policy)
            else:
                output = runner.retrieve(text, mode=arm)
                selected, context, trace = output.documents, output.prompt_context, output.trace
            elapsed = (perf_counter_ns() - started) / 1_000_000
            item['arms'][arm] = score(question, selected, context, trace, elapsed, policy, by_id)
        results.append(item)
        print(f'Completed {len(results)}/{len(holdout["questions"])} questions', flush=True)
    bm25.db.close()

    summary = report(results)
    paired = {}
    for arm in ARMS[:-1]:
        deltas = [row['arms']['adaptive']['context_recall'] - row['arms'][arm]['context_recall'] for row in results]
        paired[arm] = {'mean_delta': mean(deltas), 'wins': sum(d > 0 for d in deltas),
                       'ties': sum(d == 0 for d in deltas), 'losses': sum(d < 0 for d in deltas)}
    groups = {}
    for group in sorted({p for row in results for p in row['paper_families']} | {'cross-paper'}):
        subset = [row for row in results if row['paper_families'] == [group]
                  or (group == 'cross-paper' and len(row['paper_families']) > 1)]
        groups[group] = report(subset)
    result = {
        'schema': 'rag-bounded-repair-result-v1', 'm4_freeze_sha256': freeze_sha,
        'holdout_sha256': HOLDOUT_SHA256, 'corpus_sha256': holdout['corpus_sha256'], 'cloud_inference_calls': 0,
        'questions': len(results), 'summary': summary, 'adaptive_minus_control': paired, 'groups': groups,
        'primary_gate_passed': paired['fixed_colbert']['mean_delta'] >= MIN_CONTEXT_GAIN, 'rows': results,
    }
    write(target, result)
    print(json.dumps({'summary': summary, 'paired': paired, 'primary_gate_passed': result['primary_gate_passed']}, indent=2))


if __name__ == '__main__':
    main()
