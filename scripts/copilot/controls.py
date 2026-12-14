"""Replay the two frozen policies using fresh local rankings and original evidence labels."""
import argparse
from dataclasses import asdict
from pathlib import Path
import resource
from time import perf_counter

from rag_lab.copilot.scope import Query, resolve
from rag_lab.copilot.search import Search, sha
from rag_lab.evaluation.judge_v2 import ReferenceContents
from rag_lab.evaluation.m5 import parse, unique, verify
from rag_lab.evaluation.m5_analysis import connected_clusters
from rag_lab.knowledge.citations import format_context
from scripts.copilot.audit import check, inputs
from scripts.copilot.runs import CORPORA, M5, PILOT, SIX, fresh, inventory, write


def cohort(name):
    """Separate reference loading from runtime. Only the question crosses into search."""
    if name == 'six':
        saved = parse(SIX / 'references.private.json')
        verify(saved, 'rag-context-selection-references-v1')
        rows = [dict(question_id=r['question_id'], reference=r, paper_ids=[r['source_family']],
                     premise_reversal=False) for r in saved['references']]
    else:
        frozen, _, _, mapping = inputs(name)
        rows = frozen['rows']
    family = connected_clusters(rows)
    if name != 'pilot':
        phase = 'development' if name == 'm5' else 'confirmation'
        replay = parse(SIX / f'{phase}-comparison-evidence-final.json')
        verify(replay, 'rag-comparison-evidence-replay-v1')
        traces = {row['question_id']: {arm: row['arms'][key]['trace']
                                      for arm, key in [('colbert', 'comparison'), ('bm25', 'budgeted_bm25')]}
                  for row in replay['rows']}
    else:
        traces = {row['question_id']: {arm: next(link for link in mapping['rows']
                    if link['query_id'] == row['query_id'] and arm == link['arm']) for arm in ('colbert', 'bm25')}
                  for row in rows}
    for row in rows:
        ref = ReferenceContents.model_validate({k: row['reference'][k] for k in ReferenceContents.model_fields})
        stratum = ('negative' if ref.answerability != 'answerable' else 'reversal' if row['premise_reversal']
                   else 'comparison' if len(row['paper_ids']) > 1 else 'single')
        yield ref, row['paper_ids'], family[ref.question_id], stratum, traces[ref.question_id]


def run(store, name, backend, output):
    versions = inventory(CORPORA[name])
    fresh(output, inputs=versions, backend=backend, policy='controls-v1', prompt='exact SOURCE context',
          cohort=name)
    start = perf_counter()
    engine = Search(store / 'versions' / name, backend)
    startup = perf_counter() - start
    check(all(engine.record[k] == versions[k] for k in ['corpus_sha256', 'registry_sha256', 'tokenizer_sha256']),
          'Staged corpus drift')
    if backend == 'colbert':
        check(versions['colbert_index_sha256'] == engine.record['colbert_index_sha256'], 'Index drift')
    rows = []
    for ref, expected, family, stratum, traces in cohort(name):
        control = traces[backend]
        answer = engine.replay(ref.question)
        trace = answer.trace
        source = resolve(Query(question=ref.question), engine.registry)
        original = '\n\n'.join(format_context(engine.docs[i]) for i in control['context_ids'])
        check(sha(original) == control.get('context_sha256', sha(original)), 'Damaged archived context')
        check(all(c['requested'] > 0 for c in trace['lookups']), 'Invalid request')
        rows.append(dict(question_id=ref.question_id, family=family, stratum=stratum, trace=trace,
                         matches={k: trace[k] == control[k] for k in ('candidate_ids', 'context_ids')},
                         exact_context=answer.context == original,
                         serving_scope=asdict(source), exact_scope=set(source.paper_ids) == set(expected)))
    summary = dict(backend=backend, name=name, count=len(rows), startup_seconds=startup,
                   max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   candidate_order=sum(r['matches']['candidate_ids'] for r in rows),
                   context_order=sum(r['matches']['context_ids'] for r in rows),
                   exact_context=sum(r['exact_context'] for r in rows),
                   clarify=sum(bool(r['serving_scope']['ambiguity']) for r in rows))
    write(output / 'rows.private.json', rows)
    write(output / 'summary.json', summary)
    print(summary, flush=True)
    check(summary['count'] == summary['candidate_order'] == summary['context_order'] == summary['exact_context'],
          'Ranking or context differs from frozen control')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=tuple(CORPORA))
    parser.add_argument('backend', choices=('bm25', 'colbert'))
    parser.add_argument('--store', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    run(args.store, args.name, args.backend, args.output)
