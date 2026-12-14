"""Compare the operator CLI and authorized service against one immutable control."""
import argparse
from pathlib import Path
from secrets import token_urlsafe
import shutil
from tempfile import TemporaryDirectory

from rag_lab.application.research_access import Research, token_digest
from rag_lab.copilot import BACKENDS, WINDOW_BACKENDS
from rag_lab.copilot.bundles import MANIFEST, active_root, read, switch
from rag_lab.copilot.commands import search
from rag_lab.evaluation.m5 import unique
from rag_lab.knowledge.citations import format_context
from rag_lab.retrieval.property_evidence import MEASURED
from scripts.copilot.audit import check
from scripts.copilot.controls import cohort
from scripts.copilot.runs import CORPORA, fresh, write


def verify_serving(service, sid, question, frozen):
    """Only the caller of the runtime knows the frozen IDs and expectations."""
    engine = service.engine
    cli = search(engine, question)
    with service.session(sid).lock:
        access = service.authorize(sid)
        turn = service.search(sid, access, question, [], replace=True)
        result = service.recheck(sid, access).turn(turn.trace_id).result
        check(result.public() == cli.public() and result.request == cli.request
              and cli.context == result.context and all(cli.trace[k] == result.trace[k]
              for k in ('candidate_ids', 'context_ids', 'text_sha256')), 'CLI and service differ')
        for passage in result.passages:
            key = access.session.passage_ref(turn.trace_id, passage.id)
            item = access.passage(turn.trace_id, key)
            check(passage == item == engine.passage(item.id)
                  and engine.page(item)[item.start:item.end] == item.text
                  and engine.pdf_path(item.edition), 'Invalid edition or page')
    control = '\n\n'.join(format_context(engine.docs[i]) for i in frozen['context_ids'])
    return dict(trace=result.trace, clarify=result.request.unresolved_scope, displayed=len(result.passages),
                candidate_match=result.trace['candidate_ids'] == frozen['candidate_ids'],
                context_match=result.trace['context_ids'] == frozen['context_ids'] and control == result.context)


def compare(root, path, record, backend, neural_threads, cases):
    credential = token_urlsafe(32)
    user = dict(token_sha256=token_digest(credential), editions=record['editions'])
    write(path, dict(schema_version='private-search-v1', origin='https://localhost.invalid',
                     users={'test': user}, bundles=[record['identity']], backend=backend,
                     neural_threads=neural_threads, ttl_seconds=7200))
    service = Research(root, path)
    try:
        sid = service.login(credential)
        try:
            return [dict(question_id=qid, stratum=stratum, **verify_serving(service, sid, text, frozen))
                    for qid, stratum, text, frozen in cases]
        finally:
            service.logout(sid)
    finally:
        service.close()


def report(output, name, backend, rows, *, all_cases=False):
    eligible = [r for r in rows if not r['clarify']]
    summary = dict(name=name, backend=backend, cli_service_matches=len(rows),
                   displayed_verified=sum(r['displayed'] for r in rows),
                   clarified=len(rows)-len(eligible), resolved=len(eligible),
                   historical_candidate_matches=sum(r['candidate_match'] for r in eligible),
                   historical_context_matches=sum(r['context_match'] for r in eligible))
    write(output / 'rows.private.json', rows)
    write(output / 'summary.json', summary)
    print(summary, flush=True)
    check(all(r['candidate_match'] and r['context_match'] for r in (rows if all_cases else eligible)),
          'Serving decisions differ from the frozen target')


def development(store, backend, output, experiments, neural_threads, probes):
    from scripts.copilot.window_study import serving_probes

    if not experiments or not probes:
        raise ValueError('Supply both sealed probes and their ranked development run')
    active, identity = active_root(store)
    record, source = read(active / MANIFEST), read(probes)
    questions = serving_probes(record, source)
    rows = unique(read(experiments / 'rows.private.json'), 'question_id')
    check(rows.keys() == {key for key, _, _ in questions}, 'Mismatched parity questions')
    cases = []
    for key, stratum, text in questions:
        trace = rows[key]['trace']
        check(trace['request']['question'] == text and trace['backend'] == backend
              and trace['bundle'] == identity == record['identity'], 'Changed question, policy or bundle')
        cases.append((key, stratum, text, trace))
    fresh(output, inputs=identity, policy=backend, prompt='exact SOURCE context', cohort='probes',
          probes=source['identity'], neural_threads=neural_threads, reference='development selection')
    with TemporaryDirectory(dir=output) as directory:
        results = compare(store, Path(directory) / 'settings.json', record, backend, neural_threads, cases)
    report(output, 'probes', backend, results, all_cases=True)


def run(store, name, backend, output, experiments=None, neural_threads=None):
    original = store / 'versions' / name
    record = read(original / MANIFEST)
    fresh(output, inputs=record['identity'], policy=backend, prompt='exact SOURCE context', cohort=name,
          neural_threads=neural_threads,
          reference='development selection' if backend not in ('bm25', 'colbert') else 'archived control')
    if record['fixture']:
        raise ValueError('Expected verified development editions')
    reference = {}
    if backend in ('adjacent', 'sections', *WINDOW_BACKENDS):
        if not experiments:
            raise ValueError('Supply the fresh recovery run')
        rows = read(experiments / name / 'rows.private.json')
        reference = {r['question_id']: r['trace'] for r in rows}
    if backend == 'comparison':
        if not experiments:
            raise ValueError('Supply a fixed-candidate selection comparison')
        rows = read(experiments / name / 'experiment.private.json')['rows']
        reference = {r['question_id']: r['arms'][MEASURED]['trace'] for r in rows}
    with TemporaryDirectory(dir=output) as directory:
        root = Path(directory)
        shutil.copytree(original, root / 'versions' / name, symlinks=True)
        switch(root, name)
        cases = [(ref.question_id, stratum, ref.question, reference[ref.question_id]
                  if backend not in ('bm25', 'colbert') else frozen[backend])
                 for ref, _, _, stratum, frozen in cohort(name)]
        rows = compare(root, root / 'settings.json', record, backend, neural_threads, cases)
    report(output, name, backend, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=(*CORPORA, 'probes'))
    parser.add_argument('backend', choices=BACKENDS)
    parser.add_argument('--experiments', type=Path)
    parser.add_argument('--probes', type=Path, help='Sealed exposed questions pinned to the active bundle')
    parser.add_argument('--neural-threads', type=int)
    parser.add_argument('--store', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.name == 'probes':
        development(args.store, args.backend, args.output, args.experiments, args.neural_threads, args.probes)
    elif args.probes:
        parser.error('Supply --probes only with the probes cohort')
    else:
        run(args.store, args.name, args.backend, args.output, args.experiments, args.neural_threads)
