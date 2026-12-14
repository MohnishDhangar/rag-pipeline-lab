"""Exposed development comparison. Only a validated user question enters the runtime."""
import argparse
from math import ceil
from pathlib import Path
import resource
from statistics import median
from time import perf_counter

from rag_lab.copilot.bundles import read
from rag_lab.copilot.scope import Query
from rag_lab.copilot.search import Search
from rag_lab.evaluation.experiment import file_digest
from rag_lab.evaluation.m5 import coverage, unique
from rag_lab.retrieval.adjacent import select
from rag_lab.retrieval.context_selection import with_preceding_context
from scripts.copilot.audit import check
from scripts.copilot.controls import cohort
from scripts.copilot.recovery import score
from scripts.copilot.runs import CORPORA, fresh, inventory, write


def run(store, baseline, output, name):
    path = baseline / name / 'rows.private.json'
    controls = unique(read(path), 'question_id')
    inputs = inventory(CORPORA[name])
    fresh(output, inputs=inputs, baseline=file_digest(path), policy='sections', prompt='SOURCE', cohort=name)
    start = perf_counter()
    engine = Search(store / 'versions' / name, 'sections')
    startup = perf_counter() - start
    check(all(engine.record[k] == inputs[k] for k in ('corpus_sha256', 'tokenizer_sha256',
          'registry_sha256', 'colbert_index_sha256')), 'Unverified inputs')
    rows = []
    for ref, papers, family, stratum, _ in cohort(name):
        result = engine.search(Query(question=ref.question), allowed=engine.titles)
        trace = result.trace
        old = controls[ref.question_id]
        control = old['trace']
        check(old['papers'] == papers and old['stratum'] == stratum and old['family'] == family
              and old['clarify'] == result.request.unresolved_scope
              and control['request']['paper_ids'] == list(result.request.paper_ids)
              and old['adjacent'] == score(engine, ref, control, not old['clarify']), 'Control drift')
        for p in result.passages:
            engine.page(p)
        scores = score(engine, ref, trace, not old['clarify'])
        primary = [c for c in trace['lookups'] if not c.get('kind')]
        check([c['returned_ids'] for c in primary] == [c['returned_ids'] for c in control['lookups']
              if not c.get('kind')], 'Primary ranking changed')
        # Isolate candidate retrieval from any change to presentation order.
        before = old['adjacent']['final']
        if stratum == 'comparison' and not old['clarify']:
            pool = [engine.docs[i] for i in trace['candidate_ids']]
            extra = {i for c in trace['lookups'] if c.get('kind') for i in c['returned_ids']}
            packed, _ = select(result.request, pool, extra, engine.count)
            before = coverage(ref, {d.metadata['id'] for d in packed})
        else:
            check(trace['candidate_ids'] == control['candidate_ids'], 'Unmatched candidate pool')
            if trace['version'] == 'preceding-context-v1':
                chosen, context = with_preceding_context([engine.docs[i] for i in control['context_ids']],
                    [engine.docs[i] for i in control['candidate_ids']], engine.count, question=ref.question)
                check(context == result.context and [d.metadata['id'] for d in chosen] == trace['context_ids'],
                      'Fixed-pool replay mismatch')
        rows.append(dict(question_id=ref.question_id, papers=papers, family=family, stratum=stratum,
                         exact=old['exact'], clarify=old['clarify'], rank_only=old['rank_only'],
                         original_selector=before, cells=[c.status for c in result.cells],
                         **{k: old[k] for k in ('bm25', 'colbert', 'comparison', 'adjacent')},
                         sections=scores, trace=trace))
    times = sorted(r['trace']['elapsed_ms'] for r in rows)
    write(output / 'rows.private.json', rows)
    summary = dict(startup_seconds=startup, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   p50_ms=median(times), p95_ms=times[ceil(.95*len(times))-1],
                   candidate=sum(r['sections']['candidate'] == 1 for r in rows),
                   final=sum(r['sections']['final'] == 1 for r in rows))
    write(output / 'summary.json', summary)
    print(name, summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=tuple(CORPORA))
    for key in ('store', 'baseline', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
