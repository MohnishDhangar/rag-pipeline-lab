"""Paired, private diagnostics on exposed questions and source-anchored probes."""
import argparse
from collections import defaultdict
from pathlib import Path
import re
from statistics import mean

from rag_lab.copilot.bundles import read, verify_search_bundle
from rag_lab.copilot.scope import Query
from rag_lab.copilot.search import Search, sha
from rag_lab.evaluation.experiment import file_digest
from rag_lab.evaluation.m5 import coverage, seal, unique, verify
from rag_lab.knowledge.citations import format_context
from scripts.copilot.audit import check
from scripts.copilot.controls import cohort
from scripts.copilot.runs import CORPORA, fresh, write
from scripts.copilot.sections_report import ARMS, fact_states, paired

POLICIES = (*ARMS, 'bm25-windows', 'windows')


def contains(outer, inner):
    """Credit only a complete, byte-identical original passage at its exact location."""
    a, b = outer.metadata, inner.metadata
    x, y = (b[key] - a['char_start'] for key in ('char_start', 'char_end'))
    return (all(a[k] == b[k] for k in ('paper_id', 'source', 'pdf_sha256', 'pdf_page_number', 'page'))
            and 0 <= x < y <= len(outer.page_content) and outer.page_content[x:y] == inner.page_content)


def audit(engine, result):
    t = result.trace
    calls = t['lookups']
    pool, final = t['candidate_ids'], t['context_ids']
    context = '\n\n'.join(format_context(engine.docs[i]) for i in final)
    clear = result.request.unresolved_scope
    check(not t['compatibility'] and t['bundle'] == engine.record['identity']
          and sum(c['requested'] for c in calls) == (0 if clear else 20)
          and set(final) <= set(pool) == {i for c in calls for i in c['returned_ids']}
          and len(pool) == len(set(pool)) <= 20 and len(final) == len(set(final)) <= 6
          and engine.count(context) == t['context_wordpieces'] <= 4000
          and context == result.context and sha(context) == t['context_sha256'], 'Budget or display drift')
    for p in result.passages:
        check(engine.page(p)[p.start:p.end] == p.text, 'Wrong displayed page')
    if not engine.windows:
        return t
    windows = engine.windows
    check(t['window_index'] == windows.identity and set(t['display_order']) == set(pool)
          and t['candidate_ids'] == list(dict.fromkeys(windows.by_key[i] for i in t['key_ids']))
          and set(t['key_ids']) == {i for c in calls for i in c['key_ids']}
          and all([windows.by_key[i] for i in c['key_ids']] == c['returned_ids'] for c in calls)
          and all(contains(engine.docs[wid], engine.docs[i]) for wid in pool for i in windows.members[wid]),
          'Missing or mismatched original passage')
    return dict(t, candidate_ids=list(dict.fromkeys(i for w in pool for i in windows.members[w])),
                context_ids=list(dict.fromkeys(i for w in final for i in windows.members[w])))


def exposed(engine, name, controls):
    rows = []
    records = unique([r for r in read(controls) if r['cohort'] == name], 'question_id')
    for ref, papers, family, stratum, _ in cohort(name):
        r = records[ref.question_id]
        check((papers, family, stratum, ref.model_dump()) == (r['papers'], r['family'], r['stratum'], r['reference'])
              and r['trace']['bundle'] == engine.record['identity'], 'Original questions or edition changed')
        result = engine.search(Query(question=ref.question), allowed=engine.titles)
        t = result.trace
        expanded = audit(engine, result)
        exact = set(papers) == set(result.request.paper_ids)
        check(exact == r['exact'] and result.request.unresolved_scope == r['clarify']
              and list(result.request.paper_ids) == r['trace']['request']['paper_ids'], 'Scope drift')
        primary = [c for c in t['lookups'] if 'kind' not in c]
        old = [c for c in r['trace']['lookups'] if 'kind' not in c]
        same = len(primary) == len(old) and all(
            a['key_ids'] == b['returned_ids'][:a['requested']] and a['query'] == b['query']
            and a.get('source') == b.get('source') for a, b in zip(primary, old))
        metrics = dict(candidate=coverage(ref, set(expanded['candidate_ids'])),
                       final=coverage(ref, set(expanded['context_ids'])),
                       keys=coverage(ref, set(t['key_ids'])), leads=coverage(ref, set(t['key_leads'])))
        rows.append(dict(question_id=ref.question_id, key=r['key'], cohort=name, cluster=r['cluster'],
                         papers=papers, stratum=stratum, exact=exact, clarify=result.request.unresolved_scope,
                         primary_prefix=same, cells=[c.status for c in result.cells], trace=t,
                         facts=fact_states(ref, expanded), metrics=metrics, **{a: r[a] for a in ARMS}))
    check(len(rows) == len(records), 'Missing query')
    return rows


def located(doc, anchor):
    m = doc.metadata
    a, b = anchor['start'] - m['char_start'], anchor['end'] - m['char_start']
    return (m['paper_id'] == anchor['paper'] and m['pdf_sha256'] == anchor['edition']
            and m['pdf_page_number'] == anchor['page'] and 0 <= a < b <= len(doc.page_content)
            and doc.page_content[a:b] == anchor['text'])


def rebind_anchor(anchor, old, new):
    """Keep the exact same words, symbols, case, edition and physical page."""
    page, start, end = (anchor[k] for k in ('page', 'start', 'end'))
    quote = anchor['text']
    check(all(type(i) is int for i in (page, start, end)) and page > 0
          and 0 <= start < end <= len(old) and quote.strip() and old[start:end] == quote,
          'Invalid original probe location')
    if old == new:
        return dict(anchor)
    pattern = re.compile(r'\s+'.join(re.escape(word) for word in quote.split()))
    matches = list(pattern.finditer(new))
    check(len(matches) == 1, 'Changed or ambiguous quotation requires manual review')
    match, = matches
    return dict(anchor, start=match.start(), end=match.end(), text=match[0])


def rebind(source, previous, bundle, output):
    """Migrate an exposed diagnostic to a new extraction without using rankings."""
    original = read(source)
    verify(original, 'literature-probes-v1')
    before, after = (verify_search_bundle(root) for root in (previous, bundle))
    check(before['corpus_sha256'] == original['corpus'] and before['editions'] == after['editions']
          and not (before['fixture'] or after['fixture']), 'Mismatched research collections')
    fresh(output, inputs=file_digest(source), policy='rebind', previous=before['identity'], bundle=after['identity'])
    rows, changes = [], []
    for row in unique(original['rows'], 'question_id').values():
        anchors = []
        for a in row['anchors']:
            check(before['editions'][a['paper']] == a['edition'], 'Changed edition')
            pages = [read(root / 'pages' / (a['edition'] + '.json')) for root in (previous, bundle)]
            check(0 < a['page'] <= len(pages[0]) == len(pages[1]), 'Changed physical pages')
            new = rebind_anchor(a, *(p[a['page'] - 1] for p in pages))
            if a != new:
                changes.append(dict(question_id=row['question_id'], prior=a, revised=new))
            anchors.append(new)
        rows.append(dict(row, anchors=anchors))
    meta = {k: v for k, v in original.items() if k not in ('schema', 'identity', 'rows', 'corpus')}
    revised = seal(original['schema'], dict(meta, rows=rows, corpus=after['corpus_sha256'],
                                            previous=original['identity'], bundle=after['identity']))
    write(output / 'probes.private.json', revised)
    write(output / 'changes.private.json', changes)
    print(len(rows), 'unchanged questions,', len(changes), 'rebound locations')


def serving_probes(record, data):
    """Return only text and identifiers for sealed development workload checks."""
    verify(data, 'literature-probes-v1')
    if (record['fixture'] or data.get('bundle') != record['identity']
            or data.get('corpus') != record['corpus_sha256'] or not data.get('rows')):
        raise ValueError('Expected exposed development probes pinned to this bundle and corpus')
    return [(key, row['stratum'], row['question']) for key, row in unique(data['rows'], 'question_id').items()]


def probes(engine, source):
    data = read(source)
    verify(data, 'literature-probes-v1')
    check(engine.record['corpus_sha256'] == data['corpus']
          and data.get('bundle', engine.record['identity']) == engine.record['identity'],
          'Probes require the registered research corpus')
    questions = unique(data['rows'], 'question_id')
    # The public path receives question text only. Scores are computed afterwards.
    results = {k: engine.search(Query(question=r['question']), allowed=engine.titles) for k, r in questions.items()}
    out = []
    for k, row in questions.items():
        result = results[k]
        t = result.trace
        audit(engine, result)
        facts = {}
        for anchor in row['anchors']:
            paper = anchor['paper']
            check(engine.record['editions'][paper] == anchor['edition'], 'Wrong edition')
            pages = read(engine.root / 'pages' / (anchor['edition'] + '.json'))
            check(0 < anchor['page'] <= len(pages), 'Invalid physical page')
            page = pages[anchor['page'] - 1]
            rebind_anchor(anchor, page, page)
            facts[anchor['id']] = {stage: any(located(engine.docs[i], anchor) for i in t[field])
                                   for stage, field in [('candidate', 'candidate_ids'), ('final', 'context_ids')]}
        check(len(facts) == len(row['anchors']) > 0, 'Duplicate or missing probe')
        metrics = {stage: mean(int(f[stage]) for f in facts.values()) for stage in ('candidate', 'final')}
        exact = set(row['papers']) == set(result.request.paper_ids)
        out.append(dict(question_id=k, cluster=row['cluster'], papers=row['papers'], stratum=row['stratum'],
                        exact=exact, clarify=result.request.unresolved_scope, metrics=metrics, facts=facts, trace=t,
                        cells=[c.status for c in result.cells]))
    return out


def aggregate(rows, arms):
    stats = dict(n=len(rows), groups=len({r['cluster'] for r in rows}), arms={})
    for arm in arms:
        scores = [r[arm] for r in rows]
        entry = dict(exact_complete=sum(r['exact'] and s['final'] == 1 for r, s in zip(rows, scores, strict=True)))
        for stage in ('candidate', 'final'):
            values = [s[stage] for s in scores]
            entry[stage] = dict(complete=values.count(1), mean=mean(values))
        stats['arms'][arm] = entry
    return stats


def check_pairing(arm, row, expected=None):
    """Do not join similar-looking IDs from different inputs or editions."""
    t, facts = row['trace'], row['facts']
    binding = (t['bundle'], t['request'], frozenset(facts))
    calls, pool, final = t['lookups'], t['candidate_ids'], t['context_ids']
    check(t['backend'] == arm and (expected is None or expected == binding)
          and sum(c['requested'] for c in calls) == (0 if row['clarify'] else 20)
          and all(0 < c['requested'] and len(c['returned_ids']) <= c['requested'] for c in calls)
          and set(final) <= set(pool) == {i for c in calls for i in c['returned_ids']}
          and len(pool) == len(set(pool)) <= 20 and len(final) == len(set(final)) <= 6
          and 0 <= t['context_wordpieces'] <= 4000, 'Unpaired question, edition or retrieval trace')
    if row['stratum'] != 'negative':
        check(facts and all(not f['final'] or f['candidate'] for f in facts.values())
              and all(mean(int(f[stage]) for f in facts.values()) == row['metrics'][stage]
                      for stage in ('candidate', 'final')), 'Fact decisions and scores disagree')
    return binding


def report(run, output, *, transfer, focused_run=None, evidence_run=None):
    check(not evidence_run or focused_run, 'Include the focused comparator with the evidence challenger')
    extra = {name: path for name, path in [('focused', focused_run), ('evidence', evidence_run)] if path}
    policies = POLICIES + tuple(extra)
    challenger = policies[-1]
    paths = {arm: ([run / arm / 'rows.private.json'] if transfer else
                   [run / arm / c / 'rows.private.json' for c in CORPORA])
             for arm in (POLICIES if transfer else ('bm25-windows', 'windows'))}
    for arm, path in extra.items():
        paths[arm] = ([path / arm / 'rows.private.json'] if transfer else
                      [path / arm / c / 'rows.private.json' for c in CORPORA])
    fresh(output, inputs={str(p): file_digest(p) for group in paths.values() for p in group},
          policy='anchors' if transfer else 'complete original passages', challenger=challenger)
    joined, bindings, inputs = {}, {}, {}
    for arm, group in paths.items():
        items = []
        for path in group:
            spec = read(path.parent / 'run.json')
            cohort_name = None if transfer else path.parent.name
            check(spec['policy'] == arm and spec['cohort'] == cohort_name
                  and inputs.setdefault(cohort_name, spec['inputs']) == spec['inputs'],
                  'Different input questions, references or backend')
            items.extend(read(path))
        key = 'question_id' if transfer else 'key'
        records = unique(items, key)
        if joined:
            check(records.keys() == joined.keys(), 'Mismatched questions')
        for qid, row in records.items():
            bindings[qid] = check_pairing(arm, row, bindings.get(qid))
            common = {k: row[k] for k in ('question_id', 'stratum', 'papers', 'cluster', 'exact', 'clarify')}
            if not transfer:
                common.update(cohort=row['cohort'], **{k: row[k] for k in ARMS})
            merged = joined.setdefault(qid, dict(**common, diagnostics={}))
            check(all(merged[k] == v for k, v in common.items()), 'Unpaired metadata or scope')
            merged[arm] = row['metrics']
            merged['diagnostics'][arm] = {k: row[k] for k in ('facts', 'trace', 'cells', 'primary_prefix') if k in row}
    write(output / 'paired.private.json', list(joined.values()))
    pos = [r for r in joined.values() if r['stratum'] != 'negative']
    sets = defaultdict(list)
    for row in pos:
        sets['all'].append(row)
        sets[row['stratum']].append(row)
        if not transfer:
            sets[row['cohort']].append(row)
            if row['stratum'] == 'single':
                sets[row['cohort'] + '_single'].append(row)
            if set(row['papers']) & {'weak_gnn', 'p_divgnn', 'galerkin_gnn'}:
                sets['pignn'].append(row)
                if row['stratum'] == 'comparison':
                    sets['pignn_comparisons'].append(row)
    summary = {name: aggregate(group, policies) for name, group in sets.items()}
    summary['challenger'] = challenger
    for name in ('all', 'comparison'):
        group = sets[name]
        for arm in policies[:-1]:
            for stage in ('candidate', 'final'):
                base = [r[arm][stage] for r in group]
                new = [r[challenger][stage] for r in group]
                target = summary[name]['arms'][arm][stage]
                target.update(challenger_vs_arm=paired(group, new, base),
                              complete_vs_arm=paired(group, [x == 1 for x in new], [x == 1 for x in base]))
    summary['diagnostics'] = {}
    for arm in paths:
        checks = [r['diagnostics'][arm] for r in pos]
        facts = [f for c in checks for f in c['facts'].values()]
        stages = {stage: sum(f[stage] for f in facts) for stage in ('candidate', 'final')}
        costs = [c['trace']['context_wordpieces'] for c in checks]
        summary['diagnostics'][arm] = dict(
            facts=dict(total=len(facts), **stages), maximum=max(costs), mean_cost=mean(costs),
            exact=sum(r['exact'] for r in pos), clarified=sum(r['clarify'] for r in pos),
            key_only={field: sum(r[arm].get(field) == 1 for r in pos) for field in ('keys', 'leads')}
                     if not transfer else None,
            primary_prefix=sum(c.get('primary_prefix', False) for c in checks) if not transfer else None,
            incomplete_marked_located=sum(set(c['cells']) == {'located'} and r[arm]['final'] < 1
                                          for c, r in zip(checks, pos, strict=True)))
    summary['negatives'] = [dict(clarify=r['clarify'], calls=len(r['diagnostics'][challenger]['trace']['lookups']),
                                 cells=r['diagnostics'][challenger]['cells']) for r in joined.values()
                            if r['stratum'] == 'negative']
    write(output / 'aggregate.json', summary)
    for name in ('all', 'comparison'):
        print(name, len(sets[name]), {a: summary[name]['arms'][a]['final']['complete'] for a in policies})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('exposed', 'probes', 'report', 'rebind'))
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--bundle', type=Path)
    parser.add_argument('--previous', type=Path, help='Original verified research bundle for rebind')
    parser.add_argument('--backend', choices=(*POLICIES, 'focused', 'evidence'))
    parser.add_argument('--name', choices=tuple(CORPORA))
    parser.add_argument('--transfer', action='store_true')
    parser.add_argument('--focused-run', type=Path, help='Pair the original policies with this separate focused run')
    parser.add_argument('--evidence-run', type=Path, help='Include sentence retrieval as the challenger')
    args = parser.parse_args()
    if args.mode == 'report':
        return report(args.source, args.output, transfer=args.transfer, focused_run=args.focused_run,
                      evidence_run=args.evidence_run)
    if args.mode == 'rebind':
        check(args.previous and args.bundle, 'Supply previous and new bundles')
        return rebind(args.source, args.previous, args.bundle, args.output)
    check(args.bundle and args.backend and (args.mode == 'probes' or args.name and
          args.backend in ('bm25-windows', 'windows', 'focused', 'evidence')),
          'Supply the eligible backend and bundle')
    fresh(args.output, inputs=file_digest(args.source), policy=args.backend, cohort=args.name)
    engine = Search(args.bundle, args.backend)
    rows = (exposed(engine, args.name, args.source) if args.mode == 'exposed' else probes(engine, args.source))
    write(args.output / 'rows.private.json', rows)
    positives = [r for r in rows if r['stratum'] != 'negative']
    print(args.name, args.backend, len(positives),
          {stage: sum(r['metrics'][stage] == 1 for r in positives) for stage in ('candidate', 'final')}, flush=True)


if __name__ == '__main__':
    main()

