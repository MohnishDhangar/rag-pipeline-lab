"""Offline rehearsal only. Every question, PDF, approval and receipt is synthetic."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from rag_lab.copilot.dispatch import Dispatcher
from rag_lab.copilot.simulation import Clock, Simulated, enqueue, mock_policy, success, temporary_authority
from rag_lab.evaluation.copilot_pilot import (confirmation, design_confirmation, frozen_requests, prepare_generation,
    prepare_judging, review_sample, summarize_trial)
from rag_lab.evaluation.copilot_review import freeze, search_once
from rag_lab.evaluation.experiment import digest
from scripts.copilot.runs import fresh, write
from scripts.copilot.study_fixture import (FixtureComparison, collection, synthetic_draft,
                                           synthetic_forms, synthetic_history)


def generate(payload):
    """Only the exact query and delivered contexts are visible to this stand-in."""
    if set(payload) != {'question', 'requested_fields', 'context'}:
        raise ValueError('Generation leakage')
    passages = {}
    for item in payload['context'].split('\n\n'):
        label, text = item.split('\n', 1)
        pid = label.removeprefix('[SOURCE ').split(':pdfpage')[0]
        passages[pid.split(':')[0]] = pid, text
    cells = []
    for field in payload['requested_fields']:
        pid, statement = passages[field['paper_id']]
        cells.append(dict(**field, disposition='quoted',
                          claims=[dict(text=statement, quote=statement, passage_ids=[pid])]))
    return dict(cells=cells)


def judge(payload):
    """Exercise the established schema. Scores here have no scientific meaning."""
    ref = payload['reviewed_reference']
    abstained = payload['system_outcome'] == 'abstained'
    disposition = ('appropriate_abstention' if ref['answerability'] == 'ambiguous'
                   else 'inappropriate_abstention') if abstained else 'answer'
    data = dict(disposition=disposition, facets=[dict(id=f['id'], grade='0/0' if abstained else '2/2')
                                               for f in ref['facets']], claims=[])
    for number, link in payload['citations'].items():
        p = next(p for p in payload['system_evidence'] if p['id'] == link['passage_id'])
        if p['text'] not in payload['answer']:
            raise ValueError('The visible answer differs from the expected fixture quote')
        data['claims'].append(dict(quote=p['text'], grounding='supported', evidence_ids=[p['id']],
                                   citation_worthy=True, citations=[int(number)], critical_error=False))
    return data


def execute(a, phase, output=None):
    if a.policy.mode != 'simulation':
        raise ValueError('Never dispatch a live request from a rehearsal')
    packet, mapping = phase.artifacts()
    if output is not None:
        write(output / f'{phase.kind}-packet.private.json', packet)
        write(output / f'{phase.kind}-map.private.json', mapping)
        packet = json.loads((output / f'{phase.kind}-packet.private.json').read_text())
    calls = frozen_requests(packet, a.policy, digest(phase.quote))
    enqueue(a, calls)
    sender = Simulated()
    dispatcher = Dispatcher(a, sender)
    receipts, initial = {}, None
    opening_complete = False
    for call in calls:
        if call.identity not in phase.opening and not opening_complete:
            initial = phase.operational(receipts, opening=True)
            if not initial['may_continue']:
                raise ValueError('Opening transport checks failed')
            opening_complete = True
        payload = json.loads(json.loads(call.body)['contents'][0]['parts'][0]['text'])
        response = generate(payload) if phase.kind == 'generation' else judge(payload)
        sender.replies.append(success(json.dumps(response)))
        receipts[call.identity] = dispatcher.send(call, authorize=lambda: True)
        a.clock.advance(10)
        if not phase.operational(receipts)['may_continue']:
            break
    if len(sender.sent) != len(set(sender.sent)):
        raise ValueError('Duplicate simulated request')
    if output is not None:
        write(output / f'{phase.kind}-receipts.private.json', {k: vars(r) for k, r in receipts.items()})
    return receipts, dict(opening=initial, final=phase.operational(receipts), mock_posts=len(sender.sent),
                          mock_ceiling_micro_usd=phase.quote['gross_micro_usd'])


def run(out):
    fresh(out, inputs='synthetic multi-family fixtures only', policy='offline-qualification-v1',
          prompt='quoted evidence and verified compact judge', seed=20261213)
    a_search = collection(out / 'search', 'Cypress')
    raw = synthetic_draft(a_search, 'search')
    cohort, runtime, history = freeze(raw, synthetic_forms(raw), a_search, synthetic_history(), simulation=True)
    quality = search_once(a_search, cohort, runtime, out / 'claims')
    write(out / 'search-synthetic.json', quality)
    engine = collection(out / 'pilot', 'Willow')
    comparison = FixtureComparison(engine)
    raw = synthetic_draft(comparison, 'pilot')
    cohort, runtime, _ = freeze(raw, synthetic_forms(raw), comparison, history, simulation=True)
    engines = {'colbert': comparison, 'bm25': engine}
    clock = Clock()
    policy = mock_policy(clock)
    counter = Simulated().count
    with TemporaryDirectory(dir=out) as folder:
        a = temporary_authority(Path(folder), policy, clock)
        generation = prepare_generation(cohort, runtime, engines, policy, counter=counter, authorize=lambda r: True)
        generated, gen = execute(a, generation, out)
        judging = prepare_judging(cohort, runtime, generation, generated, policy, counter=counter,
                                  authorize=lambda case: True)
        judged, assessment = execute(a, judging, out)
        report, rows, audit = summarize_trial(cohort, judging, judged)
        metrics = a.metrics()
    groups = {r['reference']['question_id']: r['group'] for r in cohort['rows']}
    review = review_sample(audit)
    write(out / 'review-synthetic.json', review)
    write(out / 'paired-synthetic.json', report)
    write(out / 'metrics-synthetic.json', metrics)
    summary = dict(simulation=True, shared_access=False, provider_calls=0, spend_micro_usd=0,
                   search=dict(evidence_rules_exercised=quality['quality_met'], groups=len(quality['groups'])),
                   generation=gen, judging=assessment, decision=report['decision'],
                   synthetic_review_selection={k: review[k] for k in ('mandatory', 'random')},
                   confirmation_example=design_confirmation(rows, groups),
                   absolute_example=confirmation(rows, groups),
                   arms='deliberate lexical tie, no neural ranking or scientific inference')
    write(out / 'summary.json', summary)
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
