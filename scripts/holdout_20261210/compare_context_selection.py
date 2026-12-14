"""Compare context selection and source-scoped retrieval on local benchmark corpora."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from math import ceil
import os
from pathlib import Path
from statistics import mean
from time import perf_counter_ns
from types import SimpleNamespace

from langchain_core.documents import Document
from tokenizers import Tokenizer

from compare_retrieval import BASE, BM25, WARMUP, colbert_search, load_colbert
from m5_corpus import COLBERT_REVISION
from m5_study import output_file
from rag_lab.evaluation.experiment import file_digest, snapshot
from rag_lab.evaluation.jsonl_io import read_jsonl
from rag_lab.evaluation.judge_v2 import ReferenceContents, verify_sources
from rag_lab.evaluation.m5 import coverage, family_ids, normalized, parse, seal, unique, verify
from rag_lab.evaluation.m5_analysis import cluster_interval, connected_clusters
from rag_lab.knowledge.paper_registry import PaperRegistry
from rag_lab.retrieval.bounded_repair import pack_context
from context_selection_v1 import VERSION, select_context
from rag_lab.retrieval import context_selection
from rag_lab.retrieval import scoped_bm25
from rag_lab.retrieval import scoped_colbert
from rag_lab.strategies.bounded_repair import TOKENIZER_PATH

M5 = Path('data/benchmarks/m5-live-20261210')
M5_CORPUS = Path('data/benchmarks/m5-corpus-20261210')
BACKENDS = ('colbert', 'bm25')


def development_inputs():
    cohort = parse(M5 / 'freeze/cohort.private.json')
    packet = parse(M5 / 'generation/requests.json')
    saved = parse(M5 / 'generation/mapping.private.json')
    verify(cohort, 'rag-m5-blind-cohort-v1')
    verify(packet, 'rag-m5-generation-requests-v1')
    verify(saved, 'rag-m5-generation-map-v1')
    if (cohort['identity'] != packet['cohort_identity'] or saved['request_identity'] != packet['identity']
            or digest_inputs(M5_CORPUS) != (cohort['corpus_sha256'], cohort['registry_sha256'])):
        raise ValueError('M5 ranked lists must match their frozen corpus and queries')
    references = {
        row['query_id']: ReferenceContents.model_validate(
            {key: row['reference'][key] for key in ReferenceContents.model_fields}
        ) for row in cohort['rows']
    }
    groups = connected_clusters(cohort['rows'])
    families = {row['query_id']: groups[row['question_id']] for row in cohort['rows']}
    return references, families, saved['rows'], saved['identity']


def digest_inputs(corpus_root):
    return (file_digest(corpus_root / 'data/corpus.jsonl'), file_digest(corpus_root / 'config/papers.json'))


def confirmation_inputs(root, manifest, policy_path):
    frozen = parse(root / 'references.private.json')
    verify(frozen, 'rag-context-selection-references-v1')
    if frozen['policy_sha256'] != file_digest(policy_path) or frozen['corpus_sha256'] != manifest['corpus_sha256']:
        raise ValueError('Fresh references must match the frozen policy and corpus')
    refs = unique(frozen['references'], 'question_id')
    references = {key: ReferenceContents.model_validate(row) for key, row in refs.items()}
    families = {key: ref.source_family for key, ref in references.items()}
    prior = parse(M5_CORPUS / 'config/papers.json')
    prior_families = set().union(*(family_ids(paper) for paper in prior))
    added = manifest['added_sources']
    sources = unique(added, 'short_id')
    ids = Counter(families.values())
    if (len(sources) != 6 or any(family_ids(paper) & prior_families for paper in added)
            or ids != dict.fromkeys(sources, 4)):
        raise ValueError('Need four questions from each of six fresh paper families')
    seen_pdfs = {row['metadata']['pdf_sha256'] for row in read_jsonl(M5_CORPUS / 'data/corpus.jsonl')}
    for paper in sources.values():
        if paper['sha256'] in seen_pdfs or file_digest(root / 'papers' / paper['file']) != paper['sha256']:
            raise ValueError('A confirmation PDF must be fresh and match its source digest')
        seen_pdfs.add(paper['sha256'])
    prior_questions = {normalized(ref.question) for ref in development_inputs()[0].values()}
    fresh_questions = {normalized(ref.question) for ref in references.values()}
    if (len(fresh_questions) != len(references) or fresh_questions & prior_questions
            or any(ref.answerability != 'answerable' or any(span.paper_id != ref.source_family for span in ref.spans)
                   for ref in references.values())):
        raise ValueError('Confirmation needs unique, answerable single-paper questions')
    return references, families, frozen['identity']


def fresh_rankings(root, queries, corpus, corpus_hash, depth):
    sparse = BM25(corpus)
    try:
        search = colbert_search(root, corpus, corpus_hash, COLBERT_REVISION)
        for question in WARMUP:
            search(question, depth)
            sparse.search(question, depth)
        results = []
        for key, question in queries.items():
            for name, lookup in zip(BACKENDS, (search, sparse.search), strict=True):
                start = perf_counter_ns()
                ids = lookup(question, depth)
                results.append({'query_id': key, 'arm': name, 'candidate_ids': ids,
                                'lookup_ms': (perf_counter_ns() - start) / 1_000_000})
        return results
    finally:
        sparse.db.close()


def replay(rankings, queries, documents, registry, count, limits, selector=select_context):
    depth, passages, tokens = (limits[key] for key in ('candidates', 'passages', 'wordpieces'))
    if ({(row['query_id'], row['arm']) for row in rankings} != {
        (query, backend) for query in queries for backend in BACKENDS
    } or len(rankings) != 2 * len(queries)):
        raise ValueError('Need one candidate list per backend for every question')
    traces = {}
    for row in rankings:
        ids = row['candidate_ids']
        if len(ids) > depth or len(set(ids)) != len(ids) or not set(ids) <= documents.keys():
            raise ValueError('Saved ranking contains invalid or excessive candidates')
        docs = [documents[pid] for pid in ids]
        question = queries[row['query_id']]
        arms = traces.setdefault(row['query_id'], {})
        for mode in ('fixed', 'selected'):
            start = perf_counter_ns()
            if mode == 'fixed':
                chosen, context = pack_context(docs, count, passages=passages, tokens=tokens)
            else:
                chosen, context = selector(question, docs, registry, count, passages=passages, tokens=tokens)
            latency = (perf_counter_ns() - start) / 1_000_000
            selected = [doc.metadata['id'] for doc in chosen]
            context_hash, size = sha256(context.encode()).hexdigest(), count(context)
            if len(selected) > passages or size > tokens or not set(selected) <= set(ids):
                raise ValueError('Context exceeds the matched evidence limits')
            if mode == 'fixed' and 'context_ids' in row and (
                selected != row['context_ids'] or context_hash != row['context_sha256']
            ):
                raise ValueError('Baseline must exactly replay the saved M5 context')
            arms[f'{row["arm"]}_{mode}'] = {
                'candidate_ids': ids, 'context_ids': selected, 'context_wordpieces': size,
                'context_sha256': context_hash, 'selection_ms': latency, 'lookup_ms': row.get('lookup_ms'),
            }
    return traces


def summarize(rows, primary):
    summary = {}
    grouped = defaultdict(list)
    for item in rows:
        arms = item['arms']
        difference = (
            arms[primary['treatment']]['final_coverage'] - arms[primary['control']]['final_coverage']
        )
        grouped[item['family']].append(difference)
    for arm in rows[0]['arms']:
        cases = [row['arms'][arm] for row in rows]
        latencies = sorted(case['selection_ms'] for case in cases)
        total = sorted(case['lookup_ms'] + case['selection_ms'] for case in cases if case['lookup_ms'] is not None)
        summary[arm] = {
            'candidate_coverage': mean(case['candidate_coverage'] for case in cases),
            'final_coverage': mean(case['final_coverage'] for case in cases),
            'all_facets': sum(case['final_coverage'] == 1 for case in cases),
            'selection_p95_ms': latencies[ceil(0.95 * len(latencies)) - 1],
            'lookup_and_selection_p95_ms': total[ceil(0.95 * len(total)) - 1] if total else None,
        }
    delta = mean(value for family in grouped.values() for value in family)
    interval = cluster_interval(grouped)
    return summary, {
        'mean_delta': delta, 'cluster_95_interval': interval, 'paper_families': len(grouped),
        'mean_delta_by_family': {key: mean(family) for key, family in sorted(grouped.items())},
        'passes_gate': delta >= primary['minimum_gain'] and interval is not None and interval[0] > 0
        and summary['colbert_selected']['final_coverage'] >= summary['colbert_fixed']['final_coverage'],
    }


def compare_scoped(rows, treatment, controls=('colbert_selected', 'bm25_selected')):
    deltas = {}
    for arm in controls:
        differences = defaultdict(list)
        for row in rows:
            arms = row['arms']
            differences[row['family']].append(
                arms[treatment]['final_coverage'] - arms[arm]['final_coverage']
            )
        values = [value for group in differences.values() for value in group]
        deltas[arm] = {
            'mean_delta': mean(values), 'cluster_95_interval': cluster_interval(differences),
            'wins': sum(value > 0 for value in values), 'losses': sum(value < 0 for value in values),
        }
    return deltas


def select_trace(question, ids, lookup_ms, documents, registry, count, selector, passages, limits):
    if (len(ids) > limits['candidates'] or len(set(ids)) != len(ids)
            or not set(ids) <= documents.keys()):
        raise ValueError('Candidate ranking has excessive, duplicate, or unknown IDs')
    docs = [documents[pid] for pid in ids]
    start = perf_counter_ns()
    chosen, context = selector(question, docs, registry, count, passages=passages, tokens=limits['wordpieces'])
    selection_ms = (perf_counter_ns() - start) / 1_000_000
    selected = [doc.metadata['id'] for doc in chosen]
    size = count(context)
    if len(selected) > passages or size > limits['wordpieces'] or not set(selected) <= set(ids):
        raise ValueError('Context exceeded the evidence limits')
    return {
        'candidate_ids': ids, 'context_ids': selected, 'context_wordpieces': size,
        'context_sha256': sha256(context.encode()).hexdigest(),
        'selection_ms': selection_ms, 'lookup_ms': lookup_ms,
    }


def frozen_selector_path(path):
    if path == 'rag_lab/retrieval/context_selection.py':
        return Path(__file__).with_name('context_selection_v1.py')
    return Path(path)


def run(root, mode, *, replay_current=False, include_scoped_bm25=False, scoped_context_passages=None,
        include_scoped_colbert=False, colbert_context_passages=None):
    if (include_scoped_bm25 or include_scoped_colbert) and not replay_current:
        raise ValueError('Scoped retrieval comparisons require the retrospective replay mode')
    policy_path = root / 'policy.json'
    policy = parse(policy_path)
    if scoped_context_passages is not None and (
        not include_scoped_bm25 or not policy['limits']['passages'] < scoped_context_passages
        <= policy['limits']['candidates']
    ):
        raise ValueError('An expanded scoped context needs a passage cap above the baseline and within candidate depth')
    if colbert_context_passages is not None and (
        not include_scoped_colbert or not policy['limits']['passages'] < colbert_context_passages
        <= policy['limits']['candidates']
    ):
        raise ValueError('An expanded ColBERT context needs a passage cap above the baseline and within candidate depth')
    tokenizer_path = BASE / TOKENIZER_PATH
    if (policy['selector_version'] != VERSION or policy['tokenizer_sha256'] != file_digest(tokenizer_path)
            or any(file_digest(frozen_selector_path(path)) != value for path, value in policy['selector_code_sha256'].items())):
        raise ValueError('Selector and tokenizer must match the policy freeze')
    corpus_root = M5_CORPUS if mode == 'development' else root
    corpus_hash, registry_hash = digest_inputs(corpus_root)
    corpus = read_jsonl(corpus_root / 'data/corpus.jsonl')
    registry = PaperRegistry(parse(corpus_root / 'config/papers.json'))
    colbert_hash = None
    if mode == 'development':
        refs, families, rankings, input_identity = development_inputs()
    else:
        manifest = parse(root / 'data/corpus.manifest.json')
        extension = parse(root / 'data/index-extension.json')
        colbert_hash = snapshot(root / 'data/colbert_index')
        if (corpus_hash != manifest['corpus_sha256'] or registry_hash != manifest['registry_sha256']
                or extension['colbert_index_sha256'] != colbert_hash
                or extension['colbert_manifest_sha256'] != file_digest(root / 'data/colbert_manifest.json')):
            raise ValueError('The confirmation corpus and ColBERT index must match their manifests')
        refs, families, input_identity = confirmation_inputs(root, manifest, policy_path)
        if not replay_current:
            rankings = fresh_rankings(root, {key: ref.question for key, ref in refs.items()}, corpus, corpus_hash,
                                      policy['limits']['candidates'])
    provenance = {}
    selector = select_context
    if replay_current:
        prior = parse(root / f'{mode}.json')
        identity = verify(prior, 'rag-context-selection-results-v1')
        expected = (mode, input_identity, file_digest(policy_path), corpus_hash, colbert_hash)
        if tuple(prior[k] for k in ('phase', 'input_identity', 'policy_sha256', 'corpus_sha256',
                                    'colbert_index_sha256')) != expected:
            raise ValueError('Saved rankings do not match the replay inputs')
        by_question = {ref.question_id: key for key, ref in refs.items()}
        rankings = [
            {**row['arms'][f'{arm}_fixed'], 'query_id': by_question[row['question_id']], 'arm': arm}
            for row in prior['rows'] for arm in BACKENDS
        ]
        selector = context_selection.select_context
        provenance = {'previous_result_identity': identity, 'selector_version': context_selection.VERSION,
                      'selector_sha256': file_digest(Path(context_selection.__file__))}

    by_id = {row['metadata']['id']: row for row in corpus}
    if len(by_id) != len(corpus):
        raise ValueError('Corpus passage IDs must be unique')
    documents = {key: Document(page_content=row['text'], metadata=row['metadata']) for key, row in by_id.items()}
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    queries = {key: ref.question for key, ref in refs.items()}
    limits = policy['limits']
    traces = replay(rankings, queries, documents, registry, count, limits, selector)
    if include_scoped_bm25:
        treatments = {'scoped_bm25_selected': limits['passages']}
        if scoped_context_passages is not None:
            treatments['scoped_bm25_expanded'] = scoped_context_passages
        provenance['scoped_bm25_passage_limits'] = treatments
        start = perf_counter_ns()
        with closing(scoped_bm25.ScopedBM25(corpus, registry)) as searcher:
            provenance['scoped_bm25_build_ms'] = (perf_counter_ns() - start) / 1_000_000
            for key, question in queries.items():
                start = perf_counter_ns()
                ids = searcher.search(question, limits['candidates'])
                lookup_ms = (perf_counter_ns() - start) / 1_000_000
                for arm, passage_limit in treatments.items():
                    traces[key][arm] = select_trace(question, ids, lookup_ms, documents, registry, count,
                                                    selector, passage_limit, limits)
        provenance.update(scoped_bm25_version=scoped_bm25.VERSION,
                          scoped_bm25_sha256=file_digest(Path(scoped_bm25.__file__)))
    if include_scoped_colbert:
        index_hash = snapshot(corpus_root / 'data/colbert_index') if mode == 'development' else colbert_hash
        manifest_hash = file_digest(corpus_root / 'data/colbert_manifest.json')
        if mode == 'development':
            frozen = parse(M5 / 'freeze/cohort.private.json')
            if index_hash != frozen['colbert_index_sha256'] or manifest_hash != frozen['colbert_manifest_sha256']:
                raise ValueError('ColBERT index differs from the development freeze')
        engine, _ = load_colbert(corpus_root, corpus, corpus_hash, COLBERT_REVISION)
        searcher = scoped_colbert.ScopedColBERT(engine, registry)
        searcher.search(WARMUP, limits['candidates'])
        colbert_treatments = {'scoped_colbert_selected': limits['passages']}
        if colbert_context_passages is not None:
            colbert_treatments.update(scoped_colbert_expanded=colbert_context_passages,
                                      colbert_expanded=colbert_context_passages)
        for key, question in queries.items():
            start = perf_counter_ns()
            ids = searcher.search(question, limits['candidates'])
            lookup_ms = (perf_counter_ns() - start) / 1_000_000
            for arm, passage_limit in colbert_treatments.items():
                arm_ids, arm_ms = ids, lookup_ms
                if arm == 'colbert_expanded':
                    saved = traces[key]['colbert_selected']
                    arm_ids, arm_ms = saved['candidate_ids'], saved['lookup_ms']
                traces[key][arm] = select_trace(question, arm_ids, arm_ms, documents, registry, count,
                                                selector, passage_limit, limits)
        provenance.update(scoped_colbert_version=scoped_colbert.VERSION,
                          scoped_colbert_sha256=file_digest(Path(scoped_colbert.__file__)),
                          scoped_colbert_index_sha256=index_hash, scoped_colbert_manifest_sha256=manifest_hash,
                          colbert_passage_limits=colbert_treatments)
    rows = []
    for key, arms in traces.items():
        ref = refs[key]
        verify_sources(SimpleNamespace(reference=ref, evidence=[]), by_id)
        for result in arms.values():
            result['candidate_coverage'] = coverage(ref, set(result['candidate_ids']))
            result['final_coverage'] = coverage(ref, set(result['context_ids']))
        rows.append({'question_id': ref.question_id, 'family': families[key], 'arms': arms})
    summary, primary = summarize(rows, policy['primary'])
    schema = 'rag-context-selection-replay-v2' if replay_current else 'rag-context-selection-results-v1'
    if include_scoped_bm25:
        schema = 'rag-context-selection-scoped-bm25-v1'
        provenance['scoped_bm25_paired'] = {arm: compare_scoped(rows, arm) for arm in treatments}
    if include_scoped_colbert:
        schema = 'rag-context-selection-scoped-colbert-v1'
        provenance['colbert_paired'] = {
            arm: compare_scoped(rows, arm, ('colbert_selected', 'colbert_expanded')
                                if arm == 'scoped_colbert_expanded' else ('colbert_selected',))
            for arm in colbert_treatments
        }
    return seal(schema, {
        **provenance,
        'phase': mode, 'input_identity': input_identity, 'policy_sha256': file_digest(policy_path),
        'corpus_sha256': corpus_hash, 'colbert_index_sha256': colbert_hash, 'questions': len(rows),
        'cloud_inference_calls': 0, 'summary': summary, 'primary': primary, 'rows': rows,
    })


if __name__ == '__main__':
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('development', 'confirmation'))
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--replay-current', action='store_true',
                        help='Score the current selector retrospectively on the sealed candidate lists')
    parser.add_argument('--scoped-bm25', action='store_true',
                        help='Also run a local source-scoped BM25 treatment at the same limits')
    parser.add_argument('--scoped-context-passages', type=int,
                        help='Also test a larger passage cap for scoped BM25 within the original token budget')
    parser.add_argument('--scoped-colbert', action='store_true',
                        help='Run source-scoped ColBERT with the pinned local checkpoint')
    parser.add_argument('--colbert-context-passages', type=int,
                        help='Also test a larger passage cap for global and scoped ColBERT')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    output_file(args.output, run(args.root, args.phase, replay_current=args.replay_current,
                                 include_scoped_bm25=args.scoped_bm25,
                                 scoped_context_passages=args.scoped_context_passages,
                                 include_scoped_colbert=args.scoped_colbert,
                                 colbert_context_passages=args.colbert_context_passages))
    print(args.output)
