"""Aggregate exposed experiments, preserving separate errors, subgroups and missing values."""
import argparse
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path
from statistics import mean, median

from rag_lab.evaluation.m5 import parse
from rag_lab.evaluation.m5_analysis import cluster_interval
from rag_lab.retrieval.property_evidence import CANDIDATE, MEASURED, RESERVED
from scripts.copilot.audit import check, inputs
from scripts.copilot.experiment import LEXICAL_MEASURED
from scripts.copilot.runs import CORPORA, fresh, write


def paired(rows, policy, outcome, *, baseline='colbert'):
    grouped = defaultdict(list)
    for row in rows:
        case = row['arms'][policy][outcome]
        control = row['arms'][baseline][outcome]
        if case is not None and control is not None:
            grouped[row['family']].append(case-control)
    diffs = [v for group in grouped.values() for v in group]
    return dict(pairs=len(diffs), wins=sum(v > 0 for v in diffs), ties=diffs.count(0),
                losses=sum(v < 0 for v in diffs), delta=mean(diffs) if diffs else None,
                family_mean={k: mean(v) for k, v in grouped.items()},
                descriptive_cluster_95=cluster_interval(grouped))


def summarize(rows, policy):
    baseline = 'bm25' if policy == LEXICAL_MEASURED else 'colbert'
    values = [r['arms'][policy] for r in rows]
    scored = [v for v in values if v['final'] is not None]
    latency = sorted(v['trace']['elapsed_ms'] for v in values)
    def stats(field):
        return dict(coverage=mean(v[field] for v in scored) if scored else None,
                    complete=sum(v[field] == 1 for v in scored),
                    all_sources=sum(v[field + '_sources'] == 1 for v in scored),
                    source_mean=mean(v[field + '_sources'] for v in scored) if scored else None,
                    **{'paired_' + baseline: paired(rows, policy, field, baseline=baseline)})
    return dict(n=len(rows), answerable=len(scored), candidate=stats('candidate'), final=stats('final'),
                candidate_gaps=sum(v['candidate'] < 1 for v in scored),
                packing_losses=sum(v['final'] < v['candidate'] for v in scored),
                latency_ms=dict(p50=median(latency), p95=latency[ceil(.95*len(latency))-1]))


def report(source, output):
    fresh(output, inputs=str(source), policy='paired exposed analysis', prompt=None)
    data, summary = {}, {}
    for name in CORPORA:
        record = parse(source / name / 'experiment.private.json')
        rows = record['rows']
        data[name] = rows
        strata = {s: [r for r in rows if r['stratum'] == s] for s in {r['stratum'] for r in rows}}
        strata['all'] = rows
        historical = {}
        if name in ('m5', 'pilot'):
            judgments = inputs(name)[2]['rows']
            arms = [a for r in judgments for a in r['arms'].values()]
            historical = dict(states=dict(Counter(a['state'] for a in arms)),
                              valid_below_full_correctness=sum(a.get('facet_correctness') is not None and
                                                              a['facet_correctness'] < 1 for a in arms),
                              below_full_despite_complete_evidence=sum(a.get('facet_correctness') is not None
                                and a['facet_correctness'] < 1 and a['retrieval_facet_coverage'] == 1 for a in arms))
        summary[name] = dict(
            groups={s: {k: summarize(subset, k) for k in rows[0]['arms']
                        if s in ('all', 'comparison') or k != LEXICAL_MEASURED}
                    for s, subset in sorted(strata.items())},
            historical_answers=historical, startup_seconds=record['startup_seconds'],
            peak_rss_kib=record['max_rss_kib'],
            original_anchors=dict(Counter(m['kind'] for r in rows for span in r['spans'] for m in span['exact'])),
            missing_page_anchors=sum(not span['exact'] for r in rows for span in r['spans']),
            scope={s: dict(total=len(subset), exact=sum(r['scope_exact'] for r in subset),
                           clarified=sum(r['serving_clarification'] for r in subset))
                   for s, subset in sorted(strata.items())})
    comparisons = summary['m5']['groups']['comparison']
    single = [row for rows in data.values() for row in rows if row['stratum'] in ('single', 'reversal')]
    dev = [row for row in data['m5'] if row['stratum'] == 'comparison']
    gates = {}
    for policy in (CANDIDATE, RESERVED, MEASURED):
        values = comparisons[policy]
        gain = values['candidate']['paired_colbert']['delta']
        preserved = all(row['arms'][policy][k] >= row['arms']['colbert'][k]
                        for row in single for k in ('candidate', 'final'))
        intact = all(row['arms'][policy]['candidate'] == 1 for row in dev if row['arms']['colbert']['candidate'] == 1)
        gates[policy] = dict(gain=gain, complete_candidates_preserved=intact, singles_and_reversals=preserved,
                             qualifying_search=gain >= .05 and preserved and intact,
                             final_pass=values['final']['complete'] >= 3 and preserved)
    for policy, baseline in ((MEASURED, 'colbert'), (LEXICAL_MEASURED, 'bm25')):
        for rows in data.values():
            for row in rows:
                trace = row['arms'][policy]['trace']
                source_trace = row['arms'][baseline]['trace']
                check(all(trace[key] == source_trace[key] for key in ('candidate_ids', 'lookups')),
                      'Candidate changes invalidate selection comparison')
                if row['stratum'] != 'comparison' or row['serving_clarification']:
                    check(all(trace[key] == source_trace[key] for key in
                              ('context_ids', 'context_sha256', 'context_wordpieces')),
                          'Changed context outside a resolved comparison')
    write(output / 'metrics.private.json', dict(cohorts=summary, gates=gates))
    print(gates)
    for k, v in comparisons.items():
        print(k, v['candidate']['coverage'], v['candidate']['complete'],
              v['final']['coverage'], v['final']['complete'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    report(args.input, args.output)
