"""Verify completed offline runs and export counts only, without paper or question keys."""
from __future__ import annotations

import argparse
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import mean, median

from rag_lab.evaluation.m5 import parse, unique
from rag_lab.evaluation.m5_analysis import RESAMPLES, SEED
from rag_lab.retrieval.property_evidence import MEASURED
from scripts.copilot.audit import check
from scripts.copilot.experiment import LEXICAL_MEASURED
from scripts.copilot.runs import CORPORA, fresh, write


def paired(summary, families):
    """Replace family keys with cohort-local ordinals, retaining within-cohort pairing."""
    groups = {}
    for label, arms in summary['groups'].items():
        group = groups[label] = {}
        for policy, results in arms.items():
            # Only the comparison treatment changes. Identical inherited arms
            # are checked before omitting redundant single/reversal tables.
            if label not in ('comparison', 'all') and policy not in ('bm25', 'colbert'):
                check(results == arms['colbert'], 'Unexpected change outside comparison stratum')
                continue
            row = group[policy] = dict(results)
            for field in ('candidate', 'final'):
                stage = results[field]
                key = 'paired_bm25' if policy == LEXICAL_MEASURED else 'paired_colbert'
                paired_stats = stage[key]
                anonymous = {families[k]: value for k, value in paired_stats['family_mean'].items()}
                row[field] = dict(stage, **{key: dict(paired_stats, family_mean=anonymous)})
    return dict(summary, groups=groups)


def serving(rows, parity, policy):
    """Charge a clarification on an answerable question as zero, including for scope misses."""
    arm = MEASURED if policy == 'comparison' else policy
    check(rows.keys() == parity.keys(), 'Missing serving decisions')
    by_stratum = {}
    for key, row in rows.items():
        observed = parity[key]
        expected = row['arms'][arm]
        trace = observed['trace']
        check(observed['clarify'] == row['serving_clarification']
              and trace['request'] == row['resolved']
              and (set(trace['request']['paper_ids']) == set(row['papers'])) == row['scope_exact']
              and trace['bundle'] == expected['trace']['bundle']
              and observed['stratum'] == row['stratum'], 'Serving input mismatch')
        if observed['clarify']:
            check(not trace['lookups'] and not trace['candidate_ids'] and not trace['context_ids']
                  and not observed['displayed'], 'Clarification ranked evidence')
        else:
            check(observed['candidate_match'] and observed['context_match']
                  and all(trace[k] == expected['trace'][k] for k in
                          ('candidate_ids', 'context_ids', 'context_sha256', 'context_wordpieces')),
                  'Serving output differs from recorded policy')
        for stratum in ('all', row['stratum']):
            by_stratum.setdefault(stratum, []).append((observed, expected, row['scope_exact']))

    def metrics(items):
        answerable = [(r, arm, exact) for r, arm, exact in items if arm['final'] is not None]
        latency = sorted(r['trace']['elapsed_ms'] for r, _, _ in items)
        # An authorized global search can find the reviewed spans without having
        # identified the intended source. Show the stricter blind-run count too.
        result = dict(n=len(items), answerable=len(answerable), clarified=sum(r['clarify'] for r, _, _ in items),
                      answerable_clarifications=sum(r['clarify'] for r, _, _ in answerable),
                      unscoped_answerable=sum(not r['clarify'] and not r['trace']['request']['paper_ids']
                                              for r, _, _ in answerable),
                      complete_with_exact_scope=sum(not r['clarify'] and exact and arm['final'] == 1
                                                    for r, arm, exact in answerable),
                      displayed=sum(r['displayed'] for r, _, _ in items),
                      latency_ms=dict(p50=median(latency), p95=latency[ceil(.95*len(latency))-1]))
        for field in ('candidate', 'final'):
            values = [0. if r['clarify'] else arm[field] for r, arm, _ in answerable]
            sources = [0. if r['clarify'] else arm[field + '_sources'] for r, arm, _ in answerable]
            result[field] = dict(coverage=mean(values) if values else None, complete=values.count(1),
                                 source_mean=mean(sources) if sources else None, all_sources=sources.count(1))
        return result

    return {label: metrics(items) for label, items in sorted(by_stratum.items())}


def aggregate(source):
    """Require exact parity for resolved requests and retain every original denominator."""
    totals = parse(source / 'report/metrics.private.json')
    recorded = parse(source / 'recorded/summary.json')
    answers = parse(source / 'answers/summary.json')
    data = dict(usage='exposed development only', max_requested=20, max_passages=6, max_wordpieces=4000,
                cluster_resamples=RESAMPLES, seed=SEED, gates=totals['gates'],
                diagnostic_union=recorded['m5_replay']['cross']['pooled_diagnostic'],
                compatibility={}, serving={}, answers={}, controls={}, parity={})
    for name in CORPORA:
        if name in ('m5', 'pilot'):
            replay = answers[name]
            check(replay['legacy'] == recorded[name]['counts']
                  and replay['report'] == recorded[name]['identity'], 'Archived judgment drift')
            data['answers'][name] = {k: replay[k] for k in (
                'legacy', 'scope', 'all_rows', 'accepted', 'imperfect', 'other_accepted', 'gaps_exposed')}
        rows = unique(parse(source / 'experiment' / name / 'experiment.private.json')['rows'], 'question_id')
        labels = sorted({row['family'] for row in rows.values()})
        families = {k: f'group-{i+1}' for i, k in enumerate(labels)}
        data['compatibility'][name] = paired(totals['cohorts'][name], families)
        data['compatibility'][name]['group_sizes'] = dict(Counter(families[r['family']] for r in rows.values()))
        for backend in ('bm25', 'colbert', 'comparison'):
            key = name + '-' + backend
            if backend != 'comparison':
                control = parse(source / 'controls' / key / 'summary.json')
                check(len(rows) == control['count'] == control['candidate_order']
                      == control['context_order'] == control['exact_context'], 'Unmatched control')
                data['controls'][key] = control
            folder = source / 'parity' / key
            observations = unique(parse(folder / 'rows.private.json'), 'question_id')
            summary = parse(folder / 'summary.json')
            data['serving'][key] = serving(rows, observations, backend)
            current = data['serving'][key]['all']
            check(len(rows) == summary['cli_service_matches']
                  and summary['resolved'] == summary['historical_context_matches']
                  == summary['historical_candidate_matches'] == len(rows) - current['clarified']
                  and summary['displayed_verified'] == current['displayed'], 'Partial parity checks')
            data['parity'][key] = summary
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    fresh(args.output, inputs=str(args.input), prompt=None, policy='verified aggregate')
    write(args.output / 'aggregate.json', aggregate(args.input))
