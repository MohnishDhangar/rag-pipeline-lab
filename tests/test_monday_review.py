"""Only temporary ledgers, synthetic papers and test decisions."""
from copy import deepcopy
import json
from random import Random

import pytest

from rag_lab.copilot.bundles import active_root
from rag_lab.copilot.fixture import install_fixture
from rag_lab.copilot.search import Search
from rag_lab.evaluation.evidence_review import prepare
from rag_lab.evaluation.judge_v2 import ReferenceContents
from rag_lab.evaluation.m5 import seal


@pytest.fixture(scope='module')
def papers(tmp_path_factory):
    store = tmp_path_factory.mktemp('audit')
    install_fixture(store)
    engine = Search(active_root(store)[0])
    first, second = [engine.passage(i) for i in engine.docs if engine.passage(i).paper_id == 'alder']
    reference = ReferenceContents.model_validate(dict(
        version='original', question_id='test', question='How many samples?', source_family='a',
        answerability='answerable', criteria=['Report an exact count.'],
        facets=[dict(id='count', claim='Fifty points were used in the cavity.', sufficient_sets=[['s']])],
        spans=[dict(id='s', paper_id='alder', physical_pdf_page=second.page, pdf_sha256=second.edition,
                    quote='channel experiment', passage_ids=[second.id])]))
    packet, key = prepare(engine, reference, [first.id], rng=Random(7))
    blind = seal('copilot-evidence-packets-v1', dict(packets=[packet.model_dump()]))
    index = seal('copilot-evidence-map-v1', dict(packet_sha256=blind['identity'], cases={
        packet.case: dict(**key, arm='one', group='discrepancy', historical={'retrieval_facet_coverage': 0})}))
    form = dict(packet_sha256=blind['identity'], reviewer='synthetic-first',
                reviewed_at='2026-12-14T08:00:00+05:30', reviews=[dict(case=packet.case, findings=[
                    dict(fact='f0', verdict='supported', citations=[dict(passage='p0', quote='50 sampling points')])])])
    return engine, reference, blind, index, form, first, second


def test_missing_disagreement_and_revision_are_separate(papers):
    from rag_lab.evaluation.evidence_review import audit, revision
    engine, ref, blind, index, form, first, second = papers
    args = engine, {'test': ref}, blind, index
    report = audit(*args)
    assert report['rows'][0]['strict'] is False
    assert report['rows'][0]['model']['state'] == 'missing'
    assert report['summary']['reviewed'] == 0 and report['summary']['agreement'] is None
    with pytest.raises(ValueError):
        revision(*args, [], {}, {'test': {'one': [first.id], 'two': [second.id]}})
    other = dict(deepcopy(form), reviewer='synthetic-second')
    forms = [form, other]
    with pytest.raises(ValueError):
        audit(*args, forms=forms)
    report = audit(*args, forms=forms, simulation=True)
    row = report['rows'][0]
    anchor = row['readings'][0]['anchors'][0]
    assert engine.page(first)[anchor['start']:anchor['end']] == '50 sampling points'
    assert anchor['page'] == first.page and anchor['edition'] == first.edition
    assert report['summary']['agreement'] == 1 and row['category'] == 'alternative_pending'
    decision = dict(report=report['identity'], adjudicator='synthetic-third',
                    reviewed_at='2026-12-14T08:30:00+05:30', approved=[row['binding']])
    revised = revision(*args, forms, decision, {'test': {'one': [first.id], 'two': [second.id]}}, simulation=True)
    assert revised['scores']['test']['one'] == dict(original=0, revised=1)
    assert revised['scores']['test']['two'] == dict(original=1, revised=1)
    assert ref.facets[0].sufficient_sets == [['s']]
    other['reviews'][0]['findings'][0].update(verdict='insufficient', citations=[])
    assert audit(*args, forms=forms, simulation=True)['rows'][0]['category'] == 'disagreement'
    with pytest.raises(ValueError):
        revision(*args, forms, decision, {'test': {'one': [first.id], 'two': [second.id]}}, simulation=True)


def test_tampering_and_simulated_restart(papers, tmp_path):
    from rag_lab.evaluation.evidence_review import audit, rehearse
    engine, ref, blind, index, *_ = papers
    changed = deepcopy(index)
    changed['cases'][blind['packets'][0]['case']]['question_id'] = 'wrong'
    with pytest.raises(ValueError):
        audit(engine, {'test': ref}, blind, changed)
    result = rehearse(blind, tmp_path)
    assert result['simulated_sends'] == 1 and result['duplicate_sends'] == 0
    assert result['provider_requests'] == 0 and result['restart_blocked']


@pytest.mark.parametrize('quote,flag', [
    ('Experiment B used -5 ms and 10 nodes.', 'experiment'),
    ('Experiment A used -5 s and 10 nodes.', 'measurement'),
    ('Experiment A used 5 ms and 10 nodes.', 'magnitude_or_sign'),
    ('Experiment A did not use -5 ms and 10 nodes.', 'negation'),
    ('Experiment A used -5 ms.', 'magnitude_or_sign'),
    ('Experiment A used -5 ms and 10 nodes.', None),
])
def test_verbatim_alone_does_not_clear_semantic_traps(quote, flag):
    from rag_lab.evaluation.evidence_review import Packet, review_flags, validate
    packet = Packet.model_validate(dict(case='a'*16, question='What was the setting?',
        facts=[dict(key='f0', source='s0', claim='Experiment A used -5 ms and 10 nodes.')],
        passages=[dict(key='p0', source='s0', text=quote)]))
    result = validate(packet, json.dumps(dict(case=packet.case, findings=[
        dict(fact='f0', verdict='supported', citations=[dict(passage='p0', quote=quote)])])))
    flags = review_flags(packet.facts[0], result.findings[0])
    assert (flag in flags) if flag else not flags


@pytest.mark.parametrize('failure', ['quota', 'timeout', 'malformed'])
def test_evidence_failure_stays_ungraded_after_restart(papers, tmp_path, failure):
    from rag_lab.copilot.admission import Authority, Blocked
    from rag_lab.copilot.dispatch import Dispatcher
    from rag_lab.copilot.simulation import (Clock, Reply, Simulated, enqueue, fixture_call, mock_policy,
                                            success, temporary_authority)
    from rag_lab.evaluation.evidence_review import PHASE, Packet, audit, body_for
    from rag_lab.evaluation.project_budget import ProjectBudget
    engine, ref, blind, index, *_ = papers
    packet = Packet.model_validate(blind['packets'][0])
    clock = Clock()
    policy = mock_policy(clock, phases=(PHASE,), max_evidence_posts=2)
    authority = temporary_authority(tmp_path, policy, clock)
    call = fixture_call(policy, packet.case, body_for(packet), phase=PHASE)
    enqueue(authority, [call])
    sender = Simulated({'quota': Reply(429), 'timeout': TimeoutError(), 'malformed': success('{')}[failure])
    response = Dispatcher(authority, sender).send(call, authorize=lambda: True)
    report = audit(engine, {'test': ref}, blind, index, receipts={packet.case: (call, response)},
                   policy=policy, simulation=True)
    grade = report['rows'][0]['model']
    assert grade['state'] == ('invalid' if failure == 'malformed' else 'missing')
    if failure != 'malformed':
        assert grade['reason'] == ('rejected' if failure == 'quota' else 'uncertain')
    assert report['summary']['comparable'] == 0
    clock.advance(600)
    restarted = Authority(ProjectBudget(authority.ledger.path, policy.project), policy, clock=clock)
    with pytest.raises(Blocked):
        Dispatcher(restarted, sender).send(call, authorize=lambda: True)
    assert sender.sent == [call.identity]


def test_screening_cannot_change_a_review_or_supply_a_different_page(papers):
    from rag_lab.evaluation.evidence_review import audit
    from scripts.copilot.review_evidence import screening_queue
    engine, ref, blind, index, _, first, _ = papers
    extra = deepcopy(index['cases'])
    note = dict(case=next(iter(extra)), priority='alternate', reason='Unverified', excerpts=[dict(
        passage=first.id, page=first.page, edition=first.edition, start=first.start, end=first.end, text=first.text)])
    extra[note['case']]['historical'].update(citation_precision=1, grounding_exact=1)
    key = seal('copilot-evidence-map-v1', dict(packet_sha256=blind['identity'], cases=extra))
    result = audit(engine, {'test': ref}, blind, key)
    screening = dict(packet=blind['identity'], independent=False, approved=False, rows=[note])
    assert screening_queue(engine, result, screening)['rows'][0]['categories'] == ['review_pending']
    with pytest.raises(ValueError):
        screening_queue(engine, result, dict(screening, independent=True))
    note['excerpts'][0]['page'] += 1
    with pytest.raises(ValueError):
        screening_queue(engine, result, screening)


def test_operator_breakdown_tracks_alternatives_and_complete_sets(papers):
    from scripts.copilot.sections_report import fact_states, paired
    _, ref, _, _, _, first, second = papers
    trace = dict(candidate_ids=[first.id, second.id], context_ids=[first.id])
    states = fact_states(ref, trace)
    assert states == {'count': {'candidate': True, 'final': False}}
    alternative = ref.model_copy(deep=True)
    alternate = alternative.spans[0].model_copy(update={'id': 'alt', 'passage_ids': [first.id]})
    alternative.spans.append(alternate)
    alternative.facets[0].sufficient_sets = [['s', 'alt']]
    assert fact_states(alternative, trace) == states
    alternative.facets[0].sufficient_sets = [['s'], ['alt']]
    assert fact_states(alternative, trace)['count']['final']
    result = paired([dict(cluster='one')]*3, [1, 0, .5], [0, 1, .5])
    assert result['interval'] is None and result['wins'] == result['losses'] == result['ties'] == 1
