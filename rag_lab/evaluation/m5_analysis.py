"""Paired M5 reporting with connected paper-family clusters."""
from collections import Counter, defaultdict
from math import ceil
from random import Random
from statistics import mean, median

ARMS = ('colbert', 'bm25')
RESAMPLES = 10_000
SEED = 20261210
GAIN = 0.05
ERROR_MARGIN = 0.03
METRICS = (
    'facet_correctness', 'critical_error', 'grounding_exact', 'citation_identity',
    'citation_precision', 'citation_completeness', 'retrieval_facet_coverage',
    'candidate_facet_coverage', 'abstention_appropriate', 'generation_latency_ms',
    'retrieval_latency_ms', 'generated_input_tokens', 'generated_output_tokens',
    'judge_latency_ms', 'judge_input_tokens', 'judge_output_tokens',
    'generation_cost_micro_usd', 'judge_cost_micro_usd',
    'generation_estimated_cost_micro_usd', 'judge_estimated_cost_micro_usd',
)


def connected_clusters(questions):
    """Include cross-paper links even when the linking question is ungraded."""
    parent = {}

    def root(paper):
        while paper != parent[paper]:
            paper = parent[paper]
        return paper

    for row in questions:
        for paper in row['paper_ids']:
            parent.setdefault(paper, paper)
        family = root(row['paper_ids'][0])
        for paper in row['paper_ids'][1:]:
            parent[root(paper)] = family
    return {row['question_id']: root(row['paper_ids'][0]) for row in questions}


def cluster_interval(by_cluster):
    groups = [(sum(values), len(values)) for _, values in sorted(by_cluster.items())]
    if len(groups) < 2:
        return None
    rng = Random(SEED)
    samples = []
    for _ in range(RESAMPLES):
        draw = rng.choices(groups, k=len(groups))
        samples.append(sum(total for total, _ in draw) / sum(n for _, n in draw))
    samples.sort()
    return [samples[ceil(0.025 * RESAMPLES) - 1], samples[ceil(0.975 * RESAMPLES) - 1]]


def paired(rows, metric, groups):
    clustered, differences, lower, upper = defaultdict(list), [], [], []
    for row in rows:
        left, right = (row['arms'][arm].get(metric) for arm in ARMS)
        lower.append((0 if left is None else left) - (1 if right is None else right))
        upper.append((1 if left is None else left) - (0 if right is None else right))
        if left is not None and right is not None:
            delta = float(left) - float(right)
            differences.append(delta)
            clustered[groups[row['question_id']]].append(delta)
    return {
        'complete_pairs': len(differences), 'mean_delta': mean(differences) if differences else None,
        'paired_clusters': len(clustered), 'paired_cluster_bootstrap_95': cluster_interval(clustered),
        'full_cohort_bounds': [mean(lower), mean(upper)] if lower else None,
        'wins': sum(delta > 0 for delta in differences), 'ties': differences.count(0.0),
        'losses': sum(delta < 0 for delta in differences),
    }


def summarize(rows):
    summary = {}
    for arm in ARMS:
        data = [row['arms'][arm] for row in rows]
        metrics = {}
        for metric in METRICS:
            values = sorted(row[metric] for row in data if row.get(metric) is not None)
            stats = {'available': len(values), 'mean': mean(values) if values else None}
            if metric.endswith('_latency_ms') and values:
                stats.update(p50=median(values), p95=values[ceil(.95 * len(values)) - 1])
            if metric.endswith(('_micro_usd', '_tokens')) and values:
                stats['total'] = sum(values)
            metrics[metric] = stats
        summary[arm] = {
            'planned': len(rows), 'states': dict(Counter(row['state'] for row in data)),
            'missing_reasons': dict(Counter(row['reason'] for row in data if row.get('reason'))),
            'observed_dispositions': dict(Counter(row['disposition'] for row in data if row.get('disposition'))),
            'metrics': metrics,
        }
    return summary


def analyze(rows, *, clusters=None):
    if not rows or len({row['question_id'] for row in rows}) != len(rows):
        raise ValueError('Expected a nonempty, unique paired question set')
    if any(set(row['arms']) != set(ARMS) or not row['paper_ids'] for row in rows):
        raise ValueError('Each question must have both fixed arms and its reviewed source families')
    groups = connected_clusters(rows)
    if clusters is not None:
        if set(clusters) != set(groups):
            raise ValueError('A cluster is required for every question')
        for group in set(groups.values()):
            if len({clusters[qid] for qid, value in groups.items() if value == group}) != 1:
                raise ValueError('Related papers cannot be split between clusters')
        groups = clusters
    primary = [row for row in rows if row['answerability'] == 'answerable']
    correctness = paired(primary, 'facet_correctness', groups)
    # A critical error on a challenge question still counts against safety.
    critical = paired(rows, 'critical_error', groups)
    gain_ci = correctness['paired_cluster_bootstrap_95']
    error_ci = critical['paired_cluster_bootstrap_95']
    conditions = {
        'meaningful_observed_gain': correctness['mean_delta'] is not None and correctness['mean_delta'] >= GAIN,
        'positive_correctness_interval': gain_ci is not None and gain_ci[0] > 0,
        'critical_error_margin': error_ci is not None and error_ci[0] != error_ci[1] and error_ci[1] <= ERROR_MARGIN,
        'robust_to_missing_outcomes': bool(correctness['full_cohort_bounds']
                                            and correctness['full_cohort_bounds'][0] > 0
                                            and critical['full_cohort_bounds'][1] <= ERROR_MARGIN),
    }
    strata = {
        'single_paper': [r for r in rows if len(r['paper_ids']) == 1],
        'cross_paper': [r for r in rows if len(r['paper_ids']) > 1],
        'premise_reversal': [r for r in rows if r['premise_reversal']],
    }
    return {
        'primary_questions': len(primary), 'family_components': len(set(groups.values())),
        'primary_correctness': correctness, 'critical_errors': critical, 'decision_checks': conditions,
        'decision': 'advance_colbert' if all(conditions.values()) else 'advancement_not_established',
        'summary': summarize(rows), 'strata': {name: summarize(subset) for name, subset in strata.items() if subset},
    }
