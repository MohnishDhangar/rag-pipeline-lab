"""Paired actual-router evaluation with measured utility and bootstrap uncertainty.

Requires complete, matched question sets for every requested baseline and router arm.
This evaluates saved executions, not predictions replayed as if they were real runs.
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path
from statistics import mean
from .jsonl_io import read_jsonl
from .utility import score_index, linked_score, utility
from rag_lab.core.outcomes import answered, status


def percentile(values, quantile):
    values = sorted(values)
    if not values:
        return None
    pos = (len(values) - 1) * quantile
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def paired_interval(deltas, seed=42, repetitions=2000):
    rng = random.Random(seed)
    samples = [mean(rng.choices(deltas, k=len(deltas))) for _ in range(repetitions)]
    return [percentile(samples, .025), percentile(samples, .975)]


def report(generations, scores, dataset, *, baseline_arms, router_arm=None,
           lambda_calls=.025, lambda_seconds=0.0):
    truth = {q['id']: q for q in dataset['questions']}
    if not truth or len(truth) != len(dataset['questions']):
        raise ValueError('Dataset must have nonempty unique question IDs')
    if len(set(baseline_arms)) != len(baseline_arms) or not baseline_arms or router_arm in baseline_arms:
        raise ValueError('Specify distinct baseline and router arms')
    arms = list(baseline_arms) + ([router_arm] if router_arm else [])
    judged = score_index(scores)
    grouped = {a: {} for a in arms}
    index_fingerprints={}
    registry_hashes=set()
    judged_models=set()
    identity_recorded=[]
    for row in generations:
        arm = f"{row.get('backend')}:{row.get('strategy')}"
        if arm not in grouped:
            continue
        qid = row['id']
        if qid not in truth:
            raise ValueError(f'Unexpected question: {qid}')
        if qid in grouped[arm]:
            raise ValueError(f'Duplicate generation: {arm}/{qid}')
        fingerprints=row.get('index_fingerprints',{})
        identity_recorded.append(bool(fingerprints))
        for key,value in fingerprints.items():
            if key in index_fingerprints and index_fingerprints[key]!=value:
                raise ValueError(f'Index identity changed across experiments: {key}')
            index_fingerprints[key]=value
        registry_hash=(row.get('retrieval_config') or {}).get('registry_sha256')
        if registry_hash:
            registry_hashes.add(registry_hash)
        for field in ('question', 'ground_truth', 'source_documents'):
            if row.get(field) != truth[qid].get(field):
                raise ValueError(f'Dataset mismatch for {qid}: {field}')
        if answered(row):
            score = linked_score(row, judged)
            if score is None:
                raise ValueError(f'Missing matching judge: {arm}/{qid}')
            quality = score['answer_correctness']
            judged_models.add(score.get('model'))
        elif status(row) == 'abstained':
            quality = 0.0
        else:
            raise ValueError(f'Failed or invalid outcome: {arm}/{qid}')
        value = utility(row, quality, lambda_calls=lambda_calls, lambda_seconds=lambda_seconds)
        if row.get('latency_ms') is None:
            raise ValueError(f'Missing latency: {arm}/{qid}')
        grouped[arm][qid] = {'row': row, 'quality': quality, 'utility': value}
    for arm, rows in grouped.items():
        if set(rows) != set(truth):
            raise ValueError(f'Incomplete arm {arm}: missing {sorted(set(truth)-set(rows))}')
    if len({r['row'].get('model') for rows in grouped.values() for r in rows.values()}) != 1:
        raise ValueError('Generation models differ across compared arms')
    if len(registry_hashes)>1 or len(judged_models)>1:
        raise ValueError('Registry or judge models differ across compared arms')
    if any(identity_recorded) and not all(identity_recorded):
        raise ValueError('Cannot mix manifested and legacy index identities')
    summaries = {}
    for arm, rows in grouped.items():
        data = list(rows.values())
        latencies = [x['row']['latency_ms'] for x in data]
        routes = Counter()
        for item in data:
            trace = item['row'].get('trace') or {}
            controller = trace.get('controller_v2')
            route = f"{controller['backend']}:{controller['strategy']}" if controller else trace.get('selected_route', arm)
            routes[route] += 1
        summaries[arm] = {'n': len(data), 'answer_rate': mean(answered(x['row']) for x in data),
                          'quality_including_abstention': mean(x['quality'] for x in data),
                          'mean_utility': mean(x['utility'] for x in data),
                          'p50_latency_ms': percentile(latencies, .5),
                          'p95_latency_ms': percentile(latencies, .95),
                          'mean_gpt_calls': mean(x['row']['trace']['gpt_requests'] for x in data),
                          'route_counts': dict(routes)}
    best_fixed = max(baseline_arms, key=lambda a: summaries[a]['mean_utility'])
    result = {'purpose': 'exploratory_actual_execution_comparison',
              'human_reference_reviewed': bool(dataset.get('metadata', {}).get('human_reference_reviewed')),
              'index_identity': 'recorded' if all(identity_recorded) else 'legacy_unverified',
              'objective': {'lambda_calls': lambda_calls, 'lambda_seconds': lambda_seconds,
                            'abstention_quality': 0}, 'arms': summaries,
              'best_fixed_arm_on_this_sample': best_fixed,
              'oracle_mean_utility': mean(max(grouped[a][q]['utility'] for a in baseline_arms) for q in truth),
              'limitations': 'Bootstrap intervals resample questions, not papers; references and model judgments require independent review. Best fixed and oracle are descriptive hindsight baselines.'}
    if router_arm:
        comparisons = {}
        for baseline in baseline_arms:
            deltas = [grouped[router_arm][q]['utility'] - grouped[baseline][q]['utility'] for q in truth]
            comparisons[baseline] = {'mean_utility_delta': mean(deltas),
                                     'paired_bootstrap_95_interval': paired_interval(deltas)}
        result['router_comparisons'] = comparisons
        result['router_mean_regret_to_baseline_oracle'] = mean(
            max(grouped[a][q]['utility'] for a in baseline_arms) - grouped[router_arm][q]['utility'] for q in truth)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--generated', nargs='+', required=True)
    p.add_argument('--judged', nargs='+', required=True)
    p.add_argument('--eval-set', required=True)
    p.add_argument('--baseline-arms', nargs='+', required=True)
    p.add_argument('--router-arm')
    p.add_argument('--lambda-calls', type=float, default=.025)
    p.add_argument('--lambda-seconds', type=float, default=0)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    result = report([r for f in a.generated for r in read_jsonl(f)],
                    [r for f in a.judged for r in read_jsonl(f)], json.loads(Path(a.eval_set).read_text()),
                    baseline_arms=a.baseline_arms, router_arm=a.router_arm,
                    lambda_calls=a.lambda_calls, lambda_seconds=a.lambda_seconds)
    with Path(a.output).open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
