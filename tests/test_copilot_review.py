from copy import deepcopy
from pathlib import Path

import pytest

from rag_lab.evaluation.copilot_review import (Draft, bind, freeze, packet, review_form,
                                             score_search, search_once, validate)
from rag_lab.evaluation.experiment import digest
from rag_lab.evaluation.m5 import seal
from scripts.copilot.study_fixture import (FixtureComparison, collection, synthetic_draft,
                                            synthetic_forms, synthetic_history)


@pytest.fixture(scope='module')
def collections(tmp_path_factory):
    base = tmp_path_factory.mktemp('study')
    search = collection(base / 'search', 'Cypress')
    pilot = collection(base / 'pilot', 'Willow')
    return search, pilot


def test_empty_packets_and_unreviewed_intake_are_not_approvals(collections, tmp_path):
    search, _ = collections
    for purpose, count in [('search', 40), ('pilot', 32)]:
        raw, _ = packet(purpose)
        form = review_form(raw)
        assert len(raw['questions']) == len(form['decisions']) == count
        assert not any(row['approved'] for row in form['decisions'])
        with pytest.raises(ValueError):
            Draft.model_validate(raw)
    raw = synthetic_draft(search, 'search')
    with pytest.raises(ValueError):
        freeze(raw, [], search, synthetic_history(), simulation=True)
    with pytest.raises(ValueError):
        freeze(raw, synthetic_forms(raw), search, synthetic_history())


def test_locked_reviewed_cohort_runtime_excludes_labels_and_consumes_once(collections, tmp_path):
    search, _ = collections
    raw = synthetic_draft(search, 'search')
    cohort, runtime, history = freeze(raw, synthetic_forms(raw)[:1], search, synthetic_history(), simulation=True)
    assert 'search' in history['phases']
    assert all(set(q) == {'id','question'} for q in runtime['queries'])
    assert 'REFERENCE ONLY' not in str(runtime)
    assert len({r['group'] for r in cohort['rows']}) == 8
    result = search_once(search, cohort, runtime, tmp_path)
    assert result['simulation'] and result['quality_met']
    assert result['comparisons']['complete'] == 16 and result['negative']['complete'] == 8
    with pytest.raises(FileExistsError):
        search_once(search, cohort, runtime, tmp_path)
    runtime['queries'][0]['question'] = 'changed'
    with pytest.raises(ValueError):
        bind(cohort, runtime)


def test_interrupted_blind_search_cannot_be_reopened_by_refreezing(collections, tmp_path, monkeypatch):
    search, _ = collections
    raw = synthetic_draft(search, 'search')
    cohort, runtime, _ = freeze(raw, synthetic_forms(raw), search, synthetic_history(), simulation=True)
    calls = []

    def interrupted(*args, **kwargs):
        calls.append(1)
        raise RuntimeError('Simulated interruption')

    monkeypatch.setattr(search, 'search', interrupted)
    with pytest.raises(RuntimeError, match='Simulated interruption'):
        search_once(search, cohort, runtime, tmp_path)
    # A new draft identity, new review, changed order and different capitalization
    # do not make any of these questions independent again.
    raw['questions'].reverse()
    for row in raw['questions']:
        row['reference']['question'] = '  ' + row['reference']['question'].upper()
    fresh, rerun, _ = freeze(raw, synthetic_forms(raw), search, synthetic_history(), simulation=True)
    assert fresh['draft_sha256'] != cohort['draft_sha256']
    with pytest.raises(FileExistsError):
        search_once(search, fresh, rerun, tmp_path)
    assert calls == [1]


def test_connected_families_premise_pairs_digests_and_disjointness(collections):
    search, pilot = collections
    first = synthetic_draft(search, 'search')
    frozen, runtime, history = freeze(first, synthetic_forms(first), search, synthetic_history(), simulation=True)
    engine = FixtureComparison(pilot)
    raw = synthetic_draft(engine, 'pilot')
    forms = synthetic_forms(raw)
    cohort, _, _ = freeze(raw, forms, engine, history, simulation=True)
    assert len(cohort['rows']) == 32 and len({r['group'] for r in cohort['rows']}) == 8
    for change in ('shared', 'pair', 'source', 'question', 'support', 'stratum'):
        draft = deepcopy(raw)
        if change == 'shared':
            draft['questions'][0]['related'] = draft['questions'][1]['related']
        if change == 'pair':
            draft['questions'][24]['related'] = 'mismatched'
        if change == 'source':
            draft['questions'][2]['reference']['spans'][0]['physical_pdf_page'] += 1
        if change == 'question':
            draft['questions'][1]['reference']['question'] = ' OLD   QUESTION '
        if change == 'support':
            draft['questions'][0]['reference']['spans'][0]['quote'] = 'unavailable'
        if change == 'stratum':
            draft['questions'].pop()
        with pytest.raises(ValueError):
            validate(Draft.model_validate(draft), engine, history, simulation=True)
    for bad in ([forms[0]], [forms[0], forms[0]], [dict(forms[0], reviewer=raw['author']), forms[1]]):
        with pytest.raises(ValueError):
            freeze(raw, bad, engine, history, simulation=True)
    forms[1]['decisions'][0]['approved'] = False
    with pytest.raises(ValueError):
        freeze(raw, forms, engine, history, simulation=True)
    overlap = FixtureComparison(search)
    with pytest.raises(ValueError, match='exposed'):
        validate(Draft.model_validate(synthetic_draft(overlap, 'pilot')), overlap, history, simulation=True)


def test_search_failure_denominators_do_not_hide_abstentions():
    rows = [dict(question_id=str(i), stratum=kind, group=str(i%8), correct_identity=True,
                 silent_substitution=False, complete=True)
            for i, kind in enumerate(['comparison']*16 + ['ordinary']*16 + ['negative']*8)]
    def score():
        return score_search(rows, simulation=True)
    for i in range(4):
        rows[i]['complete'] = False
    assert score()['quality_met'] and score()['comparisons']['rate'] == .75
    rows[4]['complete'] = False
    assert not score()['quality_met'] and score()['answerable']['total'] == 32
    rows[4]['complete'] = True
    rows[-1]['complete'] = False
    assert not score()['quality_met']
    rows[-1]['complete'] = True
    rows[5]['silent_substitution'] = True
    assert not score()['quality_met']
    rows[5]['silent_substitution'] = False
    rows[5]['correct_identity'] = False
    assert not score()['quality_met']


@pytest.fixture(scope='module')
def pilot(collections, tmp_path_factory):
    from rag_lab.copilot.simulation import Clock, Simulated, mock_policy, temporary_authority
    from rag_lab.evaluation.copilot_pilot import prepare_generation, prepare_judging
    from scripts.copilot.rehearse import execute

    search, ordinary = collections
    first = synthetic_draft(search, 'search')
    _, _, history = freeze(first, synthetic_forms(first), search, synthetic_history(), simulation=True)
    challenger = FixtureComparison(ordinary)
    raw = synthetic_draft(challenger, 'pilot')
    cohort, runtime, _ = freeze(raw, synthetic_forms(raw), challenger, history, simulation=True)
    engines = {'bm25': ordinary, 'colbert': challenger}
    clock = Clock()
    policy = mock_policy(clock)
    authority = temporary_authority(tmp_path_factory.mktemp('pilot'), policy, clock)
    options = dict(counter=Simulated().count, authorize=lambda _: True)
    gen = prepare_generation(cohort, runtime, engines, policy, **options)
    outputs, first = execute(authority, gen)
    assert first['opening']['requests'] + first['opening']['local_dispositions'] == 8
    judge = prepare_judging(cohort, runtime, gen, outputs, policy, **options)
    ratings, second = execute(authority, judge)
    assert second['opening']['requests'] == 8
    return cohort, runtime, engines, policy, options, gen, outputs, judge, ratings


def test_blinded_phase_limits_views_and_frozen_evidence(pilot):
    import json
    from rag_lab.evaluation.copilot_pilot import frozen_requests

    cohort, runtime, engines, policy, options, gen, outputs, judge, ratings = pilot
    assert gen.cohort == judge.cohort == cohort['identity']
    for phase in (gen, judge):
        packet, mapping = phase.artifacts()
        assert mapping['phase'] == packet['identity'] and 'mapping' not in packet
        assert 'arm' not in packet['requests'][0] and 'arm' in next(iter(mapping['mapping'].values()))
        assert frozen_requests(packet, policy, digest(phase.quote)) == phase.calls
        with pytest.raises(ValueError):
            frozen_requests(packet, policy, digest('foreign quote'))
        packet['requests'][0]['body'] += ' '
        with pytest.raises(ValueError):
            frozen_requests(packet, policy, digest(phase.quote))
    assert len(gen.calls) == 56 and len(judge.calls) == 64
    assert gen.quote['gross_micro_usd'] == 56 * 29184 and judge.quote['gross_micro_usd'] == 3121152
    for call in gen.calls:
        assert b'REFERENCE ONLY' not in call.body and b'question_id' not in call.body
        assert call.adjusted == 19456
    for call in judge.calls:
        handed = json.loads(json.loads(call.body)['contents'][0]['parts'][0]['text'])
        link = judge.private[call.attempt]
        assert 'arm' not in handed and 'adjudication_sha256' not in handed['reviewed_reference']
        assert 'synthetic-A' not in str(handed) and call.adjusted == 32512
        assert handed['answer'] == link['displayed']['answer']
        result = gen.private[link['generation_id']]['result']
        assert [p['text'] for p in handed['system_evidence']] == [p.text for p in result.passages]
    assert gen.operational(outputs)['local_dispositions'] == 8
    assert judge.operational(ratings)['valid'] == 64


def test_preflight_and_operational_stop_before_quality(pilot):
    from dataclasses import replace
    from rag_lab.evaluation.copilot_pilot import prepare_generation, prepare_judging

    cohort, runtime, engines, policy, options, gen, outputs, judge, ratings = pilot
    tampered = deepcopy(runtime)
    tampered['queries'][0]['answer'] = 'gold'
    with pytest.raises(ValueError):
        prepare_generation(cohort, tampered, engines, policy, **options)
    for opts in [dict(authorize=lambda _: False), dict(counter=lambda *args: {})]:
        with pytest.raises(ValueError):
            prepare_generation(cohort, runtime, engines, policy, **{**options, **opts})
    with pytest.raises(ValueError):
        prepare_generation(cohort, runtime, dict(engines, colbert=engines['bm25']), policy, **options)
    with pytest.raises(ValueError):
        prepare_judging(cohort, runtime, gen, {}, policy, **options)
    first = next(iter(gen.opening))
    bad = {**outputs, first: replace(outputs[first], text='{}')}
    assert not gen.operational(bad, opening=True)['may_continue']
    with pytest.raises(ValueError, match='validity'):
        prepare_judging(cohort, runtime, gen, bad, policy, **options)
    with pytest.raises(ValueError):
        gen.operational({**outputs, first: outputs[gen.calls[-1].identity]})
    with pytest.raises(ValueError):
        judge.operational(outputs)
    late = [key for key in ratings if key not in judge.opening]
    invalid = {key: replace(ratings[key], text='{"claims":[]}') for key in late[:4]}
    stop = judge.operational(invalid)
    assert not stop['may_continue'] and stop['pending'] == 60
    assert not any(k in stop for k in ('correctness', 'arm', 'disposition'))


def test_dropped_pairs_retained_invalid_citations_and_human_review(pilot):
    from dataclasses import replace
    import json
    from rag_lab.evaluation.copilot_pilot import summarize_trial, review_sample, disagreement

    cohort, _, _, _, _, _, _, judge, ratings = pilot
    changed = dict(ratings)
    key = next(k for k, r in ratings.items() if json.loads(r.text)['claims'])
    malformed = json.loads(ratings[key].text)
    malformed['claims'][0]['citations'] = [999]
    changed[key] = replace(ratings[key], text=json.dumps(malformed))
    del changed[next(k for k in changed if k != key)]
    report, rows, audit = summarize_trial(cohort, judge, changed)
    assert len(rows) == 32 and len(audit) == 64 and report['valid'] == 62
    assert report['decision'] == 'advancement_not_established' and not report['validity_met']
    assert report['critical_errors']['complete_pairs'] < 32
    lo, hi = report['critical_errors']['full_cohort_bounds']
    assert lo < hi
    assert audit[judge.private[next(c.attempt for c in judge.calls if c.identity == key)]['case'].id][
        'grade']['reason'] == 'invalid_judgment'
    packet = review_sample(audit)
    assert review_sample(audit) == packet
    assert packet['random'] == (64-packet['mandatory']+3)//4
    selected = {r['id'] for r in packet['rows']}
    assert all(k in selected for k, r in audit.items()
               if r['grade']['state'] != 'scored' or r['grade']['outcome'] == 'abstained')
    assert all('arm' not in r for r in packet['rows'])
    form = dict(reviewer='person A', packet=packet['identity'],
                rows=[dict(id=k, decision='agree') for k in sorted(selected)])
    with pytest.raises(ValueError):
        disagreement(packet, [form, form])
    other = dict(deepcopy(form), reviewer='person B')
    other['rows'][0]['decision'] = 'unresolved'
    check = disagreement(packet, [form, other])
    assert check['disagreement'] == 1 and len(check['pending']) == 1


def test_confirmation_precision_and_absolute_criteria():
    from rag_lab.evaluation.copilot_pilot import confirmation, design_confirmation, zero_event_upper
    assert zero_event_upper([]) is None
    assert zero_event_upper([1]*32) == pytest.approx(.089368, abs=1e-5)
    assert zero_event_upper([1]*98) >= .03 > zero_event_upper([1]*99)
    assert zero_event_upper([1]*98+[10]) > .03
    grade = dict(state='scored', outcome='answered', critical_error=False, facet_correctness=1.,
                 citation_precision=1., citation_completeness=1., disposition='answer')
    rows = [dict(question_id=str(i), answerability='answerable', arms={'colbert': dict(grade)}) for i in range(120)]
    for row in rows[100:]:
        row['answerability'] = 'ambiguous'
        row['arms']['colbert'].update(outcome='abstained', disposition='appropriate_abstention')
    groups = {str(i): str(i) for i in range(120)}
    assert not confirmation(rows, groups)['meets_absolute_thresholds']
    assert confirmation(rows, groups, human_complete=True)['meets_absolute_thresholds']
    assert not confirmation(rows, groups, human_complete=True, unresolved=['1'])['meets_absolute_thresholds']
    assert not confirmation(rows, {str(i): str(i//4) for i in range(120)}, human_complete=True)['conditions']['critical']
    for row in rows[:11]:
        row['arms']['colbert'].update(outcome='abstained')
    rates = confirmation(rows, groups, human_complete=True)
    assert rates['rates']['correctness']['lower'] == .89
    assert not rates['conditions']['answered_when_warranted']
    rows[0]['arms']['colbert'].update(state='missing', facet_correctness=None)
    assert design_confirmation(rows, groups)['missing_fraction'] == pytest.approx(.01)
    assert not confirmation(rows, groups, human_complete=True)['conditions']['critical']


def test_pilot_cannot_be_reused_for_absolute_confirmation(pilot):
    from rag_lab.evaluation.copilot_pilot import assess_confirmation
    from rag_lab.evaluation.copilot_review import rules
    cohort, runtime, *_ = pilot
    with pytest.raises(ValueError, match='separate blind'):
        assess_confirmation(cohort, runtime, synthetic_history(), [], {}, [])
    assert rules('confirmation', 123)['questions'] == 123
    assert rules('confirmation', 123)['upper_critical_exclusive'] == .03
    assert 'initial_pairs' not in rules('confirmation', 123)


@pytest.mark.parametrize('backend', ['adjacent', 'sections'])
def test_search_intake_can_pin_the_exact_neural_policy(collections, backend):
    raw = synthetic_draft(collections[0], 'search')
    raw['policy'] = backend
    draft = Draft.model_validate(raw)
    assert draft.policy == backend
    with pytest.raises(ValueError, match='Wrong bundle or policy'):
        validate(draft, collections[0], synthetic_history(), simulation=True)


def test_review_accepts_window_policy_and_checks_only_reachable_display_passages(collections):
    from rag_lab.copilot.search import Search
    original, _ = collections
    engine = Search(original.root, 'bm25-windows')
    raw = synthetic_draft(original, 'search')
    raw['policy'] = engine.backend
    history = synthetic_history()
    draft = Draft.model_validate(raw)
    assert len(validate(draft, engine, history, simulation=True)) == 40
    pid = raw['questions'][0]['reference']['spans'][0]['passage_ids'][0]
    # A retrieval key that no longer exists in the display index cannot be a reviewed result.
    assert pid in engine.docs
    del engine.windows.documents[pid]
    with pytest.raises(ValueError):
        validate(draft, engine, history, simulation=True)
