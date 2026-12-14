"""Paired exposed-development diagnostics over actual serving decisions, including misses."""
import argparse
from collections import Counter
from math import ceil
from pathlib import Path
import resource
from statistics import mean, median
from time import perf_counter

from rag_lab.copilot.bundles import read
from rag_lab.copilot.scope import Query
from rag_lab.copilot.search import Search, sha
from rag_lab.evaluation.m5 import coverage, unique
from rag_lab.knowledge.citations import format_context
from rag_lab.retrieval.bounded_repair import pack_context
from rag_lab.retrieval.property_evidence import complementary
from scripts.copilot.audit import check
from scripts.copilot.controls import cohort
from scripts.copilot.runs import CORPORA, fresh, inventory, write


def score(engine, ref, trace, allowed):
    pool, final = trace['candidate_ids'], trace['context_ids']
    calls = trace['lookups']
    context = '\n\n'.join(format_context(engine.docs[i]) for i in final)
    check(trace['bundle'] == engine.record['identity'] and trace['request']['question'] == ref.question
          and trace['compatibility'] is False and set(final) <= set(pool)
          and len(pool) == len(set(pool)) <= 20 and len(final) <= 6
          and set(pool) == {i for c in calls for i in c['returned_ids']}
          and sum(c['requested'] for c in calls) == (20 if allowed else 0)
          and sha(context) == trace['context_sha256'] and engine.count(context) == trace['context_wordpieces'] <= 4000,
          'Invalid serving trace')
    return dict(candidate=coverage(ref, set(pool)), final=coverage(ref, set(final)))


def summary(rows):
    result = dict(n=len(rows), clarified=sum(r['clarify'] for r in rows))
    for key in ('bm25', 'colbert', 'comparison', 'adjacent'):
        values = [r[key] for r in rows]
        result[key] = {stage: dict(mean=mean(v[stage] for v in values),
                                    complete=sum(v[stage] == 1 for v in values))
                       for stage in ('candidate', 'final')}
        result[key]['exact_complete'] = sum(r['exact'] and r[key]['final'] == 1 for r in rows)
    result['rank_only'] = sum(r['rank_only'] == 1 for r in rows)
    result['measured_only'] = sum(r['measured_only'] == 1 for r in rows)
    result['source_complete'] = sum(r['source_complete'] for r in rows)
    for stage in ('candidate', 'final'):
        pairs = [(r['comparison'][stage], r['adjacent'][stage]) for r in rows]
        result[stage] = dict(wins=sum(a < b for a, b in pairs), ties=sum(a == b for a, b in pairs),
                             losses=sum(a > b for a, b in pairs), lost_complete=sum(a == 1 > b for a, b in pairs))
    return result


def run(store, study, name, output):
    inputs = inventory(CORPORA[name])
    fresh(output, inputs=inputs, cohort=name, policy='adjacent', baseline=str(study), prompt='SOURCE')
    saved = {k: unique(read(study / 'parity' / f'{name}-{k}' / 'rows.private.json'), 'question_id')
             for k in ('bm25', 'colbert', 'comparison')}
    start = perf_counter()
    engine = Search(store / 'versions' / name, 'adjacent')
    startup = perf_counter() - start
    check(all(engine.record[k] == inputs[k] for k in ('corpus_sha256', 'registry_sha256',
          'tokenizer_sha256', 'colbert_index_sha256')), 'Collection drift')
    rows = []
    for ref, papers, family, stratum, frozen in cohort(name):
        response = engine.search(Query(question=ref.question), allowed=engine.titles)
        trace = response.trace
        clarify = response.request.unresolved_scope
        for passage in response.passages:
            check(engine.page(passage)[passage.start:passage.end] == passage.text, 'Page drift')
        scores = {}
        for key, controls in saved.items():
            original = controls[ref.question_id]
            check(original['clarify'] == clarify and
                  original['trace']['request']['paper_ids'] == list(response.request.paper_ids), 'Scope changed')
            scores[key] = score(engine, ref, original['trace'], not clarify)
        scores['adjacent'] = score(engine, ref, trace, not clarify)
        pool = [engine.docs[i] for i in trace['candidate_ids']]
        chosen, _ = pack_context(pool, engine.count, passages=6, tokens=4000)
        rank_only = coverage(ref, {d.metadata['id'] for d in chosen})
        measured_only = scores['adjacent']['final']
        if not clarify and len(response.request.paper_ids) > 1:
            measured, _ = complementary(response.request, pool, engine.count, measured=True)
            measured_only = coverage(ref, {d.metadata['id'] for d in measured})
        # Unresolved comparisons never search in serving. Reproduce legacy global
        # rankings separately before including them in a historical comparison.
        historical = {}
        if stratum == 'comparison':
            legacy = engine.replay(ref.question).trace if clarify else trace
            if clarify:
                check(legacy['candidate_ids'] == frozen['colbert']['candidate_ids'], 'Control drift')
            historical = dict(colbert=coverage(ref, set(frozen['colbert']['candidate_ids'])),
                              adjacent=coverage(ref, set(legacy['candidate_ids'])))
        rows.append(dict(question_id=ref.question_id, family=family, papers=papers, stratum=stratum,
                         exact=not clarify and set(response.request.paper_ids) == set(papers), clarify=clarify,
                         source_complete=set(papers) <= {p.paper_id for p in response.passages},
                         rank_only=rank_only, measured_only=measured_only, historical=historical,
                         cells=dict(Counter(c.status for c in response.cells)), trace=trace, **scores))
    write(output / 'rows.private.json', rows)
    answerable = [r for r in rows if r['stratum'] != 'negative']
    groups = {'all': answerable, **{s: [r for r in answerable if r['stratum'] == s]
                                   for s in ('comparison', 'single', 'reversal')}}
    times = sorted(r['trace']['elapsed_ms'] for r in rows)
    calls = [c for r in rows for c in r['trace']['lookups'] if c.get('kind') == 'same_page']
    result = dict(name=name, groups={k: summary(v) for k, v in groups.items() if v},
                  by_family={k: summary([r for r in answerable if r['family'] == k])
                             for k in sorted({r['family'] for r in answerable})},
                  reserved=sum(c['requested'] for c in calls), added=sum(len(c['returned_ids']) for c in calls),
                  p50_ms=median(times), p95_ms=times[ceil(.95*len(times))-1], startup_seconds=startup,
                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if groups['comparison']:
        result['historical_candidate'] = {k: mean(r['historical'][k] for r in groups['comparison'])
                                           for k in ('colbert', 'adjacent')}
    write(output / 'summary.json', result)
    print(name, result.get('historical_candidate'), result['groups']['all']['adjacent'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=tuple(CORPORA))
    for arg in ('store', 'study', 'output'):
        parser.add_argument('--' + arg, type=Path, required=True)
    run(**vars(parser.parse_args()))
