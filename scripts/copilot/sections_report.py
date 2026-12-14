"""Pair frozen development traces and test budget feasibility outside the runtime."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

from rag_lab.copilot.bundles import read
from rag_lab.copilot.scope import Query, resolve
from rag_lab.copilot.search import Search, matrix
from rag_lab.evaluation.experiment import file_digest
from rag_lab.evaluation.m5 import coverage, unique
from rag_lab.evaluation.m5_analysis import connected_clusters, cluster_interval
from rag_lab.knowledge.citations import format_context
from scripts.copilot.audit import check
from scripts.copilot.controls import cohort
from scripts.copilot.recovery import score
from scripts.copilot.runs import CORPORA, fresh, write

ARMS = ('bm25', 'colbert', 'comparison', 'adjacent', 'sections')


def fact_states(ref, trace):
    """A fact requires every span of any one of its sufficient sets."""
    spans = {s.id: set(s.passage_ids) for s in ref.spans}
    stages = dict(candidate=set(trace['candidate_ids']), final=set(trace['context_ids']))
    return {f.id: {stage: any(all(spans[s] & ids for s in group) for group in f.sufficient_sets)
                   for stage, ids in stages.items()} for f in ref.facets}


def paired(rows, values, control):
    by_family = defaultdict(list)
    deltas = []
    for row, a, b in zip(rows, values, control, strict=True):
        by_family[row['cluster']].append(a-b)
        deltas.append(a-b)
    return dict(wins=sum(x > 0 for x in deltas), ties=deltas.count(0), losses=sum(x < 0 for x in deltas),
                mean_delta=mean(deltas), families=len(by_family), interval=cluster_interval(by_family))


def summarize(rows, *, uncertainty=False):
    result = dict(n=len(rows), exact_scope=sum(r['exact'] for r in rows), arms={},
                  rank_only=sum(r['rank_only'] == 1 for r in rows),
                  old_selector_new_pool=sum(r['original_selector'] == 1 for r in rows))
    for arm in ARMS:
        entry = dict(exact_complete=sum(r['exact'] and r[arm]['final'] == 1 for r in rows))
        for stage in ('candidate', 'final'):
            values = [r[arm][stage] for r in rows]
            stats = dict(complete=values.count(1), mean=mean(values))
            if uncertainty and arm != 'sections':
                challenger = [r['sections'][stage] for r in rows]
                stats['challenger_vs_arm'] = paired(rows, challenger, values)
                stats['complete_vs_arm'] = paired(rows, [x == 1 for x in challenger], [x == 1 for x in values])
            entry[stage] = stats
        result['arms'][arm] = entry
    for arm in ('adjacent', 'sections'):
        result[arm] = dict(Counter(r['diagnostics'][arm]['state'] for r in rows))
    return result


def diagnose(engine, ref, row, arm):
    trace = row['trace']
    metrics = score(engine, ref, trace, not row['clarify'])
    check(metrics == row[arm], 'Trace score changed')
    result = dict(scope=trace['request']['paper_ids'], missing=trace['missing'], facts=fact_states(ref, trace))
    if row['stratum'] == 'negative':
        return dict(**result, state='negative')
    if row['clarify']:
        return dict(**result, state='clarified')
    if metrics['candidate'] < 1:
        return dict(**result, state='pool')
    if metrics['final'] == 1:
        return dict(**result, state='exact' if row['exact'] else 'global')
    relevant = {pid for span in ref.spans for pid in span.passage_ids}
    ids = [pid for pid in trace['candidate_ids'] if pid in relevant]
    for size in range(1, 7):
        for chosen in combinations(ids, size):
            if coverage(ref, set(chosen)) == 1:
                length = engine.count('\n\n'.join(format_context(engine.docs[pid]) for pid in chosen))
                if length <= 4000:
                    return dict(**result, state='packing', witness=chosen, wordpieces=length)
    return dict(**result, state='budget')


def report(store, archive, run, output):
    paths = dict(archive=archive / 'final', baseline=run / 'baseline', final=run / 'final',
                 parity=run / 'parity-final', original=run / 'parity')
    files = {(key, name): root / name / 'rows.private.json' for key, root in paths.items() for name in CORPORA}
    fresh(output, policy='adjacent vs sections', inputs={str(f): file_digest(f) for f in files.values()})
    data = []
    for name in CORPORA:
        engine = Search(store / 'versions' / name)
        sets = {k: unique(read(files[k, name]), 'question_id') for k in paths}
        questions = list(cohort(name))
        check(all(set(t) == {q[0].question_id for q in questions} for t in sets.values()), 'Incomplete cohort')
        for ref, papers, family, stratum, _ in questions:
            parts = {k: rows[ref.question_id] for k, rows in sets.items()}
            base, new = parts['baseline'], parts['final']
            for key, actual in [('archive', base), ('original', base), ('parity', new)]:
                check(all(parts[key]['trace'][field] == actual['trace'][field] for field in
                          ('bundle', 'request', 'candidate_ids', 'context_ids', 'context_sha256')), 'Trace drift')
            check((papers, family, stratum) == (new['papers'], new['family'], new['stratum'])
                  and all(base[k] == new[k] for k in (*ARMS[:-1], 'exact', 'clarify')), 'Changed assignment')
            diagnostics = {arm: diagnose(engine, ref, row, arm) for arm, row in
                           [('adjacent', base), ('sections', new)]}
            request = resolve(Query(question=ref.question), engine.registry)
            passages = tuple(engine.passage(i) for i in new['trace']['context_ids'])
            current = [c.status for c in matrix(request, passages)]
            data.append(dict(**new, cohort=name, key=name+'/'+ref.question_id, current_cells=current,
                             reference=ref.model_dump(),
                             historical=base['historical'], diagnostics=diagnostics,
                             previous_context=base['trace']['context_ids'],
                             previous_candidates=base['trace']['candidate_ids']))
    groups = connected_clusters([dict(question_id=r['key'], paper_ids=r['papers']) for r in data])
    for row in data:
        row['cluster'] = groups[row['key']]
    write(output / 'paired.private.json', data)
    pos = [r for r in data if r['stratum'] != 'negative']
    slices = dict(all=pos, **{s: [r for r in pos if r['stratum'] == s] for s in ('single','reversal','comparison')})
    slices['pignn'] = [r for r in pos if set(r['papers']) & {'weak_gnn', 'p_divgnn', 'galerkin_gnn'}]
    slices['pignn_comparisons'] = [r for r in slices['pignn'] if r['stratum'] == 'comparison']
    for name in CORPORA:
        slices[name] = [r for r in pos if r['cohort'] == name]
        slices[name+'_single'] = [r for r in slices[name] if r['stratum'] == 'single']
    summary = {k: summarize(rows, uncertainty=k in ('all', 'comparison', 'single', 'reversal'))
               for k, rows in slices.items() if rows}
    ten = [r for r in slices['m5'] if r['stratum'] == 'comparison']
    summary['m5_comparisons'] = dict(historical=mean(r['historical']['adjacent'] for r in ten),
        serving=mean(r['adjacent']['candidate'] for r in ten),
        sections_serving=mean(r['sections']['candidate'] for r in ten))
    summary['negatives'] = [dict(clarified=r['clarify'], cells=r['cells'], calls=len(r['trace']['lookups']))
                            for r in data if r['stratum'] == 'negative']
    for arm in ('adjacent', 'sections'):
        witnesses = [r['diagnostics'][arm]['witness'] for r in pos if 'witness' in r['diagnostics'][arm]]
        summary['all'][arm]['witness_sizes'] = dict(Counter(map(len, witnesses)))
        facts = [f for r in pos for f in r['diagnostics'][arm]['facts'].values()]
        summary['all'][arm]['facts'] = dict(total=len(facts), candidate=sum(f['candidate'] for f in facts),
                                            final=sum(f['final'] for f in facts))
    summary['warnings'] = dict(
        changed=sum(r['cells'] != r['current_cells'] for r in data),
        all_located=sum(set(r['current_cells']) == {'located'} for r in pos),
        located_incomplete=sum(set(r['current_cells']) == {'located'} and r['sections']['final'] < 1 for r in pos),
        gap_complete=sum('incomplete' in r['current_cells'] and r['sections']['final'] == 1 for r in pos))
    write(output / 'aggregate.json', summary)
    print(summary['all']['adjacent'], summary['all']['sections'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('store', 'archive', 'run', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    report(**vars(parser.parse_args()))
