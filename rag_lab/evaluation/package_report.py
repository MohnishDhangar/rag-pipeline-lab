"""Summarize a complete or partial manifest-bound benchmark without inference."""
import argparse
from collections import Counter
from datetime import datetime
import json
from math import ceil
from pathlib import Path
from statistics import mean

from rag_lab.evaluation.batch_judge import generation_manifest, generation_rows, prior_scores
from rag_lab.evaluation.jsonl_io import read_jsonl
from rag_lab.evaluation.metrics import score_retrieval
from rag_lab.evaluation.paired_audit import _interval
from rag_lab.evaluation.provider_judge import eligible
from rag_lab.evaluation.spend import atomic_json


def _average(values):
    return mean(values) if values else None


def _percentile(values, quantile):
    return sorted(values)[ceil(len(values) * quantile) - 1] if values else None


def _seconds(job, start, end):
    if not job.get(start) or not job.get(end):
        return None
    return (datetime.fromisoformat(job[end].replace('Z', '+00:00'))
            - datetime.fromisoformat(job[start].replace('Z', '+00:00'))).total_seconds()


def report(generation, output, batches=(), *, opening_only=False, additional_judgments=()):
    generation, output = Path(generation), Path(output)
    experiment, rows = generation_rows(generation)
    _, config = generation_manifest(generation)
    scores = {}
    for score_path in (output, *map(Path, additional_judgments)):
        sidecar = score_path.with_name(score_path.name + '.manifest.json')
        if not sidecar.exists():
            if score_path != output:
                raise ValueError(f'Supplementary judgments lack a manifest: {score_path}')
            continue
        identity = json.loads(sidecar.read_text())['inference']
        _, _, accepted = prior_scores(score_path, experiment, identity, rows)
        if scores.keys() & accepted.keys():
            raise ValueError('The judgment inputs contain scores for the same benchmark row')
        scores.update(accepted)
    question_ids = config.get('opening_question_ids') if opening_only else config['question_ids']
    if not question_ids:
        raise ValueError('No opening cohort was frozen for this experiment')
    if opening_only:
        wanted = set(question_ids)
        rows = {key: row for key, row in rows.items() if key[2] in wanted}
        scores = {key: score for key, score in scores.items() if key[2] in wanted}
    eligible_count = sum(eligible(row) for row in rows.values())
    arms, adjusted, missing = {}, {}, []
    grouped = {}
    for (strategy, backend, question), row in rows.items():
        grouped.setdefault((strategy, backend), {})[question] = row
    for backend in config['backends']:
        backend += '+graph' if config.get('graph_path') else ''
        for strategy in config['strategies']:
            arm = f'{backend}:{strategy}'
            observed = grouped.get((strategy, backend), {})
            arm_scores = [score for key, score in scores.items() if key[:2] == (strategy, backend)]
            expected = question_ids
            missing.extend([[strategy, backend, qid] for qid in expected if qid not in observed])
            ranks = [score_retrieval([s.get('paper_id') for s in row.get('sources', [])],
                                     row.get('source_documents'), k=4)['paper_recall_at_k']
                     for row in observed.values()]
            latency = [row['latency_ms'] for row in observed.values() if row.get('latency_ms') is not None]
            adjusted[arm] = {}
            for qid, row in observed.items():
                score = scores.get((strategy, backend, qid))
                if row.get('generation_status') == 'abstained':
                    adjusted[arm][qid] = 0.0
                elif score:
                    adjusted[arm][qid] = score['answer_correctness']
            arms[arm] = {'expected': len(expected), 'generated': len(observed), 'judged': len(arm_scores),
                         'answered': sum(row.get('generation_status') == 'answered' for row in observed.values()),
                         'abstained': sum(row.get('generation_status') == 'abstained' for row in observed.values()),
                         'paper_recall_at_4': _average([value for value in ranks if value is not None]),
                         'latency_ms_p50': _percentile(latency, .5), 'latency_ms_p95': _percentile(latency, .95),
                         **{metric: _average([score[metric] for score in arm_scores]) for metric in
                            ('faithfulness', 'answer_correctness', 'answer_relevance', 'citation_support')}}
            if additional_judgments:
                arms[arm]['judged_by_tier'] = dict(Counter(score['judge_inference']['tier'] for score in arm_scores))
    pairs = {}
    baseline = adjusted.get('dense:naive', {})
    for arm, values in adjusted.items():
        if arm == 'dense:naive':
            continue
        common = sorted(values.keys() & baseline.keys())
        if common:
            deltas = [values[qid] - baseline[qid] for qid in common]
            pairs[arm] = {'n': len(common), 'mean_delta': mean(deltas),
                          'bootstrap_interval_95': _interval(deltas, iterations=2000)}
    events = read_jsonl(generation.with_name(generation.name + '.events.jsonl'))
    if opening_only:
        events = [event for event in events if event['id'] in wanted]
    generation_usage, judge_usage = Counter(), Counter()
    for row in [*rows.values(), *events]:
        generation_usage.update(row.get('inference_usage', {}))
    for score in scores.values():
        judge_usage.update({key: value for key, value in score.get('judge_inference_usage', {}).items()
                            if isinstance(value, (int, float))})
    ledger = generation.with_name(generation.name + '.spend.json')
    spend = json.loads(ledger.read_text())['charges'] if ledger.exists() else None
    timings = {}
    for batch in batches:
        path = Path(batch) / 'job.json'
        job = json.loads(path.read_text())
        timings[job['batch_id']] = {'state': job['state'], 'queue_seconds': _seconds(job, 'createTime', 'startTime'),
                                    'processing_seconds': _seconds(job, 'startTime', 'endTime')}
    unjudged = [key for key, row in rows.items() if eligible(row) and key not in scores]
    tier_counts = {'judged_by_tier': dict(Counter(score['judge_inference']['tier'] for score in scores.values()))}
    return {'experiment_id': experiment, 'scope': 'opening cohort' if opening_only else 'development benchmark', 'arms': arms,
            **(tier_counts if additional_judgments else {}),
            'paired_correctness_vs_dense_naive_zero_abstentions': pairs,
            'expected_rows': len(rows) + len(missing), 'completed_rows': len(rows),
            'eligible_rows': eligible_count, 'judged_rows': len(scores),
            'missing_generation_keys': missing, 'unjudged_keys': unjudged,
            'interrupted_attempts': events, 'generation_usage': dict(generation_usage),
            'accepted_judge_usage': dict(judge_usage), 'batch_timings': timings,
            'estimated_or_reserved_usd': sum(spend.values()) / 1_000_000 if spend is not None else None,
            'incomplete': bool(missing or unjudged)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--generation', type=Path, required=True)
    parser.add_argument('--judgments', type=Path, required=True)
    parser.add_argument('--additional-judgments', type=Path, action='append', default=[],
                        help='Add disjoint, manifest-bound judgments from another tier')
    parser.add_argument('--batch', type=Path, action='append', default=[])
    parser.add_argument('--opening-only', action='store_true', help='Check completeness of just the frozen opening cohort')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.output.resolve() in {path.resolve() for path in (args.generation, args.judgments,
                                                                *args.additional_judgments)}:
            raise ValueError('Report output must differ from the input paths')
        if args.output.exists():
            raise FileExistsError(args.output)
        result = report(args.generation, args.judgments, args.batch, opening_only=args.opening_only,
                        additional_judgments=args.additional_judgments)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(args.output, result)
    except (OSError, ValueError) as exc:
        parser.exit(1, f'{parser.prog}: {exc}\n')
    print(json.dumps({key: result[key] for key in ('expected_rows', 'completed_rows', 'judged_rows', 'incomplete')}))
    return int(result['incomplete'])
