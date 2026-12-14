"""Replay display policies on identical, already ranked pools. No ranking or model."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

from rag_lab.copilot.bundles import read
from rag_lab.copilot.scope import Query, resolve
from rag_lab.copilot.search import Search, sha
from rag_lab.evaluation.experiment import file_digest
from rag_lab.evaluation.m5 import coverage, unique, verify
from rag_lab.knowledge.citations import format_context
from rag_lab.retrieval.bounded_repair import Selection
from rag_lab.retrieval.scientific_focus import Focus
from scripts.copilot.audit import check
from scripts.copilot.controls import cohort
from scripts.copilot.runs import CORPORA, fresh, write
from scripts.copilot.sections_report import paired
from scripts.copilot.window_study import located


def score_function(engine, ref):
    """All reference-dependent logic stays outside retrieval and selection."""
    if isinstance(ref, dict):
        def score(ids):
            return mean(int(any(located(engine.docs[i], a) for i in ids)) for a in ref['anchors'])
    else:
        def score(ids):
            return coverage(ref, {k for wid in ids for k in engine.windows.members[wid]})
    return score


def feasible(engine, candidates, score):
    """Find one shortest sufficient combination under the actual serialized limit."""
    if score(candidates) < 1:
        return None
    for size in range(1, min(6, len(candidates)) + 1):
        for subset in combinations(candidates, size):
            if score(subset) < 1:
                continue
            context = '\n\n'.join(format_context(engine.docs[i]) for i in subset)
            cost = engine.count(context)
            if cost <= 4000:
                return dict(ids=list(subset), wordpieces=cost)
    return None


def replay(engine, focus, trace, request, score, evidence=None):
    windows = engine.windows
    check(trace['bundle'] == engine.record['identity'] and trace['window_index'] == windows.identity
          and trace['request']['question'] == request.question
          and list(request.paper_ids) == trace['request']['paper_ids'], 'Changed source, index, question or scope')
    calls = [dict(c, returned_ids=c['key_ids']) for c in trace['lookups']]
    keys, leads = trace['key_ids'], trace['key_leads']
    check(all([windows.by_key[key] for key in c['key_ids']] == c['returned_ids'] for c in trace['lookups'])
          and all(sha(engine.docs[i].page_content) == fingerprint for i, fingerprint in trace['text_sha256'].items()),
          'Changed key or passage')
    seed = dict(version='replay', candidate_ids=keys, lookups=calls)
    results = {}
    policies = [('rank', None), ('windows', engine.structure), ('focused', focus)]
    if evidence is not None:
        policies.append(('evidence', evidence))
    for name, strategy in policies:
        original = Selection([] if strategy is None else [engine.docs[k] for k in leads], '', seed)
        selected = windows.select(original, engine.count, structure=strategy, request=request)
        ids = [d.metadata['id'] for d in selected.documents]
        check(selected.trace['candidate_ids'] == trace['candidate_ids'] and selected.trace['key_ids'] == keys
              and set(ids) <= set(trace['candidate_ids']) and len(ids) <= 6
              and engine.count(selected.prompt_context) <= 4000, 'Replay changed the pool or exceeded a limit')
        if name == trace['backend']:
            check(ids == trace['context_ids'] and sha(selected.prompt_context) == trace['context_sha256'],
                  'Replay failed to reproduce the served display')
        results[name] = dict(ids=ids, score=score(ids), wordpieces=engine.count(selected.prompt_context))
    return dict(pool=score(trace['candidate_ids']), selectors=results,
                feasible=feasible(engine, trace['candidate_ids'], score))


def summarize(rows, arms=('windows', 'focused')):
    summary = {}
    for arm in arms:
        group = [r[arm] for r in rows]
        result = dict(complete_pool=sum(r['pool'] == 1 for r in group),
                      shortest=dict(Counter(len(r['feasible']['ids']) for r in group if r['feasible'])),
                      selectors={})
        for strategy in ('rank', *arms):
            current = [r['selectors'][strategy]['score'] for r in group]
            original = [r['selectors']['windows']['score'] for r in group]
            result['selectors'][strategy] = dict(
                complete=current.count(1), mean=mean(current),
                paired_with_windows=paired(rows, current, original) if strategy != 'windows' else None,
                changed=sum(r['selectors'][strategy]['ids'] != r['selectors']['windows']['ids'] for r in group))
            if strategy == 'evidence':
                control = [r['selectors']['focused']['score'] for r in group]
                result['selectors'][strategy].update(
                    paired_with_focused=paired(rows, current, control),
                    complete_vs_focused=paired(rows, [v == 1 for v in current], [v == 1 for v in control]))
        if 'evidence' in arms:
            result['infeasible_complete_pools'] = sum(r['pool'] == 1 and r['feasible'] is None for r in group)
        summary[arm] = result
    return summary


def run(pairs, output, store=None, probes=None, bundle=None, *, with_evidence=False):
    inputs = {'pairs': file_digest(pairs)}
    if probes:
        inputs['probes'] = file_digest(probes)
        cases = read(probes)
        verify(cases, 'literature-probes-v1')
    fresh(output, policy='fixed-pool replay', inputs=inputs)
    batches = defaultdict(list)
    for row in read(pairs):
        if row['stratum'] != 'negative':
            batches[row.get('cohort')].append(row)
    check(set(batches) == ({None} if probes else set(CORPORA)), 'Unexpected collection')
    results = []
    arms = ('windows', 'focused', 'evidence') if with_evidence else ('windows', 'focused')
    for name, batch in batches.items():
        root = bundle if probes else store / 'versions' / name
        engine = Search(root, 'bm25-windows')
        if probes:
            check(cases['corpus'] == engine.record['corpus_sha256']
                  and cases.get('bundle', engine.record['identity']) == engine.record['identity'], 'Foreign probes')
            refs = unique(cases['rows'], 'question_id')
        else:
            refs = {r.question_id: r for r, _, _, kind, _ in cohort(name) if kind != 'negative'}
        check(unique(batch, 'question_id').keys() == refs.keys(), 'Missing questions')
        focus = Focus(engine.windows, engine.docs)
        evidence = None
        if with_evidence:
            from rag_lab.retrieval.scientific_evidence import Evidence
            evidence = Evidence(engine.windows, engine.docs)
        for row in batch:
            ref = refs[row['question_id']]
            question = ref['question'] if probes else ref.question
            request = resolve(Query(question=question), engine.registry)
            score = score_function(engine, ref)
            item = dict(cohort=name, question_id=row['question_id'], cluster=row['cluster'], stratum=row['stratum'])
            for arm in arms:
                trace = row['diagnostics'][arm]['trace']
                check(trace['backend'] == arm, 'Selector provenance mismatch')
                replayed = replay(engine, focus, trace, request, score, evidence)
                check(row[arm]['candidate'] == replayed['pool']
                      and row[arm]['final'] == replayed['selectors'][arm]['score'], 'Score drift')
                item[arm] = replayed
            results.append(item)
    write(output / 'rows.private.json', results)
    stats = {kind: summarize([r for r in results if kind == 'all' or r['stratum'] == kind], arms)
             for kind in ('all', 'single', 'comparison')}
    write(output / 'summary.json', stats)
    for arm in arms:
        print(arm, 'pool', stats['all'][arm]['complete_pool'],
              {k: v['complete'] for k, v in stats['all'][arm]['selectors'].items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pairs', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--store', type=Path)
    parser.add_argument('--bundle', type=Path)
    parser.add_argument('--probes', type=Path)
    parser.add_argument('--with-evidence', action='store_true', help='Replay the evidence policy on every pool')
    args = parser.parse_args()
    if not ((args.store and not args.probes and not args.bundle) or (args.probes and args.bundle and not args.store)):
        parser.error('Choose the historical --store or a research --bundle and --probes')
    run(**vars(args))
