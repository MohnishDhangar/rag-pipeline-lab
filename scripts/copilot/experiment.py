"""Paired, exposed-only search experiments. References never enter a lookup or packer."""
import argparse
from dataclasses import asdict
from pathlib import Path
import resource
from time import perf_counter

from rag_lab.copilot.scope import Query, control_request, resolve
from rag_lab.copilot.search import Search, sha
from rag_lab.evaluation.m5 import coverage, parse, unique
from rag_lab.knowledge.citations import format_context
from rag_lab.retrieval.property_evidence import CANDIDATE, MEASURED, RESERVED, SELECTOR, complementary, retrieve
from scripts.copilot.anchors import anchor
from scripts.copilot.audit import check
from scripts.copilot.controls import cohort
from scripts.copilot.runs import CORPORA, fresh, inventory, write

LEXICAL_MEASURED = 'bm25-' + MEASURED


def trials(engine, question, controls):
    request = control_request(resolve(Query(question=question), engine.registry))
    active = len(request.paper_ids) >= 2 and not request.unresolved_scope
    arms = dict(controls)
    control = arms['colbert']
    if not active:
        for variant in (CANDIDATE, RESERVED, SELECTOR, MEASURED):
            arms[variant] = dict(control, inherited_control=True)
        arms[LEXICAL_MEASURED] = dict(arms['bm25'], inherited_control=True)
        return request, arms
    for version in (CANDIDATE, RESERVED):
        start = perf_counter()
        sources = {s for p in request.paper_ids for s in engine._neural.paths[p]}
        selected = retrieve(engine._neural, request, sources, reserve=version == RESERVED)
        measured = engine.finish(request, selected, set(request.paper_ids), start)
        arms[version] = measured.trace
    # The supplemental lexical sensitivity test uses only the frozen BM25 IDs.
    for policy, base in ((SELECTOR, control), (MEASURED, control), (LEXICAL_MEASURED, arms['bm25'])):
        docs = [engine.docs[i] for i in base['candidate_ids']]
        start = perf_counter()
        chosen, context = complementary(request, docs, engine.count, measured=policy != SELECTOR)
        ms = (perf_counter() - start) * 1000
        arms[policy] = dict(base, context_ids=[d.metadata['id'] for d in chosen],
                            context_sha256=sha(context), context_wordpieces=engine.count(context),
                            version=policy, packing_ms=ms,
                            elapsed_ms=ms + sum(c['latency_ms'] for c in base['lookups']),
                            latency_basis='replayed lookups plus fresh packing')
    return request, arms


def measure(engine, ref, papers, trace):
    """Score after retrieval. A union of the two arms is never a candidate policy."""
    candidates, selected = trace['candidate_ids'], trace['context_ids']
    context = '\n\n'.join(format_context(engine.docs[i]) for i in selected)
    check(set(selected) <= set(candidates) and len(set(candidates)) == len(candidates) <= 20
          and sum(c['requested'] for c in trace['lookups']) == 20 and len(selected) <= 6
          and engine.count(context) == trace['context_wordpieces'] <= 4000
          and sha(context) == trace['context_sha256'], 'Budget or prompt mismatch')
    result = {'trace': trace}
    for key, ids in [('candidate', candidates), ('final', selected)]:
        seen = {engine.docs[i].metadata['paper_id'] for i in ids}
        result[key + '_sources'] = len(set(papers) & seen) / len(set(papers))
        result[key] = coverage(ref, set(ids))
        result[key + '_missing_spans'] = [s.id for s in ref.spans if not set(s.passage_ids) & set(ids)]
    return result


def run(store, name, controls, output):
    versions = inventory(CORPORA[name])
    fresh(output, inputs=versions, policy=[CANDIDATE, RESERVED, SELECTOR, MEASURED, LEXICAL_MEASURED], controls=controls,
          prompt='exact SOURCE context', cohort=name)
    baselines = {}
    for backend, parent in controls.items():
        root = Path(parent) / f'{name}-{backend}'
        baselines[backend] = unique(parse(root / 'rows.private.json'), 'question_id')
        check(parse(root / 'run.json')['inputs'] == versions, 'Input mismatch')
    start = perf_counter()
    engine = Search(store / 'versions' / name, 'colbert')
    startup = perf_counter() - start
    results = []
    for ref, papers, family, stratum, original in cohort(name):
        saved = {k: rows[ref.question_id]['trace'] for k, rows in baselines.items()}
        for key, trace in saved.items():
            check(trace['bundle'] == engine.record['identity']
                  and trace['request']['question'] == ref.question
                  and all(trace[k] == original[key][k] for k in ('candidate_ids', 'context_ids')),
                  'Archived control does not match fresh ranking')
        # Only the original question and two verified, label-free runtime traces cross this boundary.
        request, arms = trials(engine, ref.question, saved)
        spans = []
        for span in ref.spans:
            # Require the historical passage and its full physical page to contain the original quote.
            exact = []
            for pid in span.passage_ids:
                p = engine.passage(pid)
                page = engine.page(p)
                check(p.page == span.physical_pdf_page and p.edition == span.pdf_sha256
                      and p.paper_id == span.paper_id, 'Reviewed edition/page drift')
                a, b, kind = anchor(p.text, span.quote)
                check(page[p.start+a:p.start+b] == p.text[a:b], 'Offset drift')
                exact.append(dict(id=pid, page=p.page, start=p.start+a, end=p.start+b, kind=kind))
            spans.append(dict(id=span.id, exact=exact))
        result = {k: measure(engine, ref, papers, t) for k, t in arms.items()}
        results.append(dict(question_id=ref.question_id, family=family, papers=papers,
                            stratum=stratum, resolved=asdict(request), spans=spans, arms=result,
                            serving_clarification=request.unresolved_scope,
                            scope_exact=set(request.paper_ids) == set(papers)))
    write(output / 'experiment.private.json', dict(
        rows=results, method='fresh scoped ColBERT, fixed fresh controls, measured selection on saved IDs',
        startup_seconds=startup, max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print(name, len(results), 'scored', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=tuple(CORPORA))
    parser.add_argument('--store', required=True, type=Path)
    for arm in ('bm25', 'colbert'):
        parser.add_argument('--' + arm, required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    run(args.store, args.name, dict(bm25=args.bm25, colbert=args.colbert), args.output)
