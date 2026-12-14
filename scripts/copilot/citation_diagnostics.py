"""Reconcile archived M5 citation markers with their original claim assignments.

Operator-only sensitivity analysis. Never changes a grade or reviewer packet.
"""
import argparse
from collections import Counter
from pathlib import Path

from rag_lab.copilot.bundles import read
from rag_lab.copilot.search import Search
from rag_lab.evaluation.citation_groups import links
from rag_lab.evaluation.experiment import digest, file_digest
from rag_lab.evaluation.judge_v2 import Case, validate_assessment
from rag_lab.evaluation.m5 import load_receipts, parse, receipt_result, seal, unique, verify
from scripts.copilot.audit import check, inputs
from scripts.copilot.runs import M5, fresh, write


def _received(folder):
    packet = parse(M5 / folder / 'requests.json')
    receipts = load_receipts(packet, parse(M5 / folder / 'receipts.json'))
    return packet['environment'], receipts, unique(packet['requests'], 'id')


def _text(bundle, phase, key):
    environment, receipts, requests = bundle
    result = receipt_result(receipts[key], environment, phase, requests[key])
    check(result['state'] == 'received', 'Expected a verified historical response')
    return result['answer']


def _classification(before, after):
    if after['citation_precision'] is None:
        return 'no precision denominator'
    if after['citation_precision'] == 1:
        if before['citation_precision'] == 1:
            return 'already perfect precision'
        return 'precision restored by grouping'
    if after['expanded_groups']:
        return 'grouping and other issues'
    return 'other citation issues'


def _stats(rows):
    result = dict(rows=len(rows), answered=sum(r['outcome'] == 'answered' for r in rows),
                  with_groups=sum(bool(r['expanded']['expanded_groups']) for r in rows),
                  groups=sum(r['expanded']['expanded_groups'] for r in rows),
                  member_labels=sum(r['expanded']['expanded_labels'] for r in rows),
                  categories=Counter(r['diagnosis'] for r in rows))
    for version in ('archived', 'expanded'):
        values = [r[version] for r in rows]
        result[version] = {
            name: dict(perfect=sum(v[name] == 1 for v in values),
                       measured=sum(v[name] is not None for v in values))
            for name in ('citation_identity', 'citation_precision', 'citation_completeness')
        }
        result[version].update({k: sum(v[k] for v in values) for k in
                                ('emitted_citations', 'resolved', 'supporting_links', 'linked_citations',
                                 'unassigned_citation_markers')})
    result['precision_changes'] = Counter(
        'missing' if None in (a, b) else 'same' if a == b else 'up' if b > a else 'down'
        for a, b in [(r['archived']['citation_precision'], r['expanded']['citation_precision']) for r in rows])
    result['assessed_grounding'] = Counter(c['grounding'] for r in rows for c in r['expanded']['claims'])
    return result


def run(store, audit, screening, output):
    _, mapping, report, _ = inputs('m5')
    sample, notes = read(audit), read(screening)
    verify(sample, 'copilot-evidence-audit-v1')
    check(not sample['simulation'] and notes['audit'] == sample['identity']
          and notes['approved'] is False and notes['independent'] is False, 'Unbound operator screening')
    fresh(output, policy='archived citation marker sensitivity only', study=report['identity'],
          inputs={str(f): file_digest(f) for f in [audit, screening]})
    judge, generation = _received('judge'), _received('generation')
    engine = Search(store / 'versions' / 'm5')
    grades = unique(report['rows'], 'question_id')
    linked = unique(notes['rows'], 'case')
    disputes = {}
    for cid, note in linked.items():
        key = (note['question_id'], note['arm'])
        rows = [r for r in sample['rows'] if r['case'] == cid]
        check(rows and all(r['group'] == 'discrepancy' and (r['question_id'], r['arm']) == key
                           and r['binding'] == digest({k: v for k, v in r.items() if k != 'binding'}) for r in rows)
              and [r['binding'] for r in rows] == note['bindings'] and key not in disputes, 'Unbound case')
        disputes[key] = note
    cases, excluded = [], Counter()
    for link in mapping['rows']:
        if 'judge_id' not in link:
            excluded[link['state']] += 1
            continue
        case = Case.model_validate(link['case'])
        key = case.reference.question_id, link['arm']
        old = grades[key[0]]['arms'][key[1]]
        if old['state'] != 'scored':
            excluded[old['state']] += 1
            continue
        gid = link['generation_id']
        check(case.id == link['judge_id'] and case.visibility == 'exact_synthesis'
              and gid == old['generation_id'] and digest(generation[1][gid]) == case.generation_sha256
              and case.answer == _text(generation, 'generation', gid), 'Wrong generation')
        answer = _text(judge, 'judge', link['judge_id'])
        assessment, _ = validate_assessment(case, answer, compact=True, verified=True)
        sources = {}
        for p in case.evidence:
            observed = engine.passage(p.id)
            check((p.paper_id, p.pdf_page_number, p.text) == (observed.paper_id, observed.page, observed.text)
                  and engine.page(observed)[observed.start:observed.end] == observed.text
                  and engine.pdf_path(observed.edition), 'Source drift in archived case')
            sources[p.id] = dict(paper=p.paper_id, page=observed.page, start=observed.start, end=observed.end,
                                 edition=observed.edition, text_sha256=digest(observed.text))
        before, after = [links(case, assessment['claims'], expand=flag) for flag in (False, True)]
        check(all(before[k] == old[k] for k in before if k in old), 'Historical metric failed exact replay')
        discrepancy = old['retrieval_facet_coverage'] < 1 and old['facet_correctness'] == 1
        check(discrepancy == (key in disputes), 'Incomplete discrepancy set')
        record = dict(question_id=key[0], arm=key[1], outcome=case.outcome, question=case.reference.question,
                      answer=case.answer, generation=case.generation_sha256, judge_receipt=digest(judge[1][case.id]),
                      sources=sources, archived=before, expanded=after, diagnosis=_classification(before, after),
                      original={k: old[k] for k in ('retrieval_facet_coverage', 'facet_correctness', 'grounding_exact')},
                      screening=disputes.get(key))
        cases.append(dict(**record, binding=digest(record)))
    private = seal('archived-citation-diagnostic-v1', dict(study=report['identity'], audit=sample['identity'],
                                                           rows=cases))
    write(output / 'operator.private.json', private)
    disputed = [r for r in cases if r['screening']]
    check(len(disputed) == len(disputes), 'Unmatched screening row')
    summary = dict(all_scored=_stats(cases), discrepancies=_stats(disputed), unscored=excluded,
                   unchanged_historical_grades=True, independent_decisions=0)
    write(output / 'summary.json', summary)
    lines = ['# Private citation audit', '',
             'Operator copy. Each claim keeps the original judge’s marker assignments. The second count splits '
             'groups of exact labels. The assessment of scientific support is unchanged and unverified.', '']
    for i, r in enumerate(disputed, 1):
        note = r['screening']
        lines += [f"## {i}. {r['question_id']} · {r['arm']} · {r['diagnosis']}", '',
                  ' '.join(r['question'].split()), '',
                  f"Assistant screening ({note['priority']}) · {note['reason']}", '',
                  f"Missing strict facts · {', '.join(note['missing'])}", '',
                  'Metric | Archived | Grouped labels', '---|---:|---:']
        for metric in ('citation_identity', 'citation_precision', 'citation_completeness'):
            lines.append(f"{metric} | {r['archived'][metric]} | {r['expanded'][metric]}")
        lines += ['', 'Archived claim assessments', '']
        for claim in r['expanded']['claims']:
            def refs(field):
                return ', '.join(f"{pid} p. {r['sources'][pid]['page']}" for pid in claim[field]) or 'none'
            quote = ' '.join(claim['quote'].split()).replace('<', '&lt;').replace('>', '&gt;')
            lines.extend([f"- {claim['grounding']} · {quote}",
                          f"  - Cited · {refs('cited')}",
                          f"  - Missing from the assigned citations · {refs('missing')}",
                          f"  - Outside the judge’s evidence set · {refs('outside')}"])
        lines.append('')
    with (output / 'DISCREPANCIES.private.md').open('x') as stream:
        stream.write('\n'.join(lines))
    print(summary['discrepancies'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('store', 'audit', 'screening', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    run(**vars(parser.parse_args()))
