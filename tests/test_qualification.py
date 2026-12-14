import json
from unittest.mock import Mock

from pydantic import ValidationError
import pytest
import requests

from rag_lab.evaluation.experiment import digest, file_digest
from rag_lab.evaluation.judge_cache import JudgeCache
from rag_lab.evaluation.judge_v2 import Case, validate_assessment
from rag_lab.evaluation.project_budget import ProjectBudget
from rag_lab.evaluation.qualification import Cohort, MODELS, Runner, main, prepare


def _case():
    return {
        'id': 'case-1',
        'generation_sha256': digest('fixture answer fingerprint'),
        'outcome': 'answered',
        'answer': 'Method M satisfies condition C. [SOURCE p:a:pdfpage2, SOURCE p:b:pdfpage3]',
        'visibility': 'archived_pool',
        'evidence': [
            {'id': 'p:a', 'paper_id': 'p', 'pdf_page_number': 2, 'text': 'Method M has property A.'},
            {'id': 'p:b', 'paper_id': 'p', 'pdf_page_number': 3, 'text': 'A implies condition C.'},
        ],
        'reference': {
            'version': 'adjudicated-fixture', 'question_id': 'q1', 'question': 'Does M satisfy C?',
            'source_family': 'fixture study', 'answerability': 'answerable',
            'adjudication_sha256': digest('independently adjudicated test fixture'),
            'independent_reviewers': ['fixture-reviewer-1', 'fixture-reviewer-2'],
            'facets': [{'id': 'f1', 'claim': 'M satisfies C', 'sufficient_sets': [['r1', 'r2']]}],
            'spans': [
                {'id': 'r1', 'paper_id': 'p', 'physical_pdf_page': 2, 'pdf_sha256': digest('pdf'),
                 'quote': 'Method M has property A.', 'passage_ids': ['p:a']},
                {'id': 'r2', 'paper_id': 'p', 'physical_pdf_page': 3, 'pdf_sha256': digest('pdf'),
                 'quote': 'A implies condition C.', 'passage_ids': ['p:b']},
            ],
            'criteria': ['Do not reverse the implication.'],
        },
    }


def _semantic():
    return {
        'disposition': 'answer',
        'facets': [{'id': 'f1', 'coverage': 2, 'correctness': 2, 'critical_error': False}],
        'claims': [{'quote': 'Method M satisfies condition C.', 'grounding': 'supported',
                    'evidence_ids': ['p:a', 'p:b'], 'citation_worthy': True,
                    'citations': [1, 2], 'critical_error': False}],
    }


def _response(model=MODELS[0], *, stop='STOP', semantic=None):
    raw = {
        'responseId': 'response-' + model,
        'modelVersion': model,
        'usageMetadata': {'promptTokenCount': 250, 'candidatesTokenCount': 50, 'thoughtsTokenCount': 10,
                          'totalTokenCount': 310, 'trafficType': 'ON_DEMAND'},
        'candidates': [{'finishReason': stop, 'content': {'parts': [
            {'text': json.dumps(_semantic() if semantic is None else semantic)},
        ]}}],
    }
    return Mock(status_code=200, content=json.dumps(raw).encode())


def _setup(tmp_path, *, approve=True):
    corpus = tmp_path / 'corpus.jsonl'
    items = [{'text': item['text'], 'metadata': {
        **{key: value for key, value in item.items() if key != 'text'}, 'pdf_sha256': digest('pdf')}}
        for item in _case()['evidence']]
    corpus.write_text(''.join(json.dumps(item) + '\n' for item in items))
    cohort = Cohort.model_validate({
        'project': 'fixture-project', 'phase': 'development', 'corpus_sha256': file_digest(corpus), 'price_record_sha256': digest('prices'),
        'development_decision_sha256': None,
        'entries': [{'case': _case(), 'model': model, 'expected_revision': None, 'input_token_bound': 600,
                     'token_audit_sha256': digest('full payload preflight ' + model)} for model in MODELS],
    })
    ledger = ProjectBudget.initialize(tmp_path / 'ledger.db', cohort.project, ceiling=3_000_000,
                                      activities={'qualification': 3_000_000},
                                      carried_settled=0, carried_reserved=0, reconciliation=digest('fixture bill'))
    cache = JudgeCache(tmp_path / 'cache.db')
    bounds = {request.request_id: request.ceiling for request in prepare(cohort, corpus)}
    if not approve:
        bounds.pop(next(reversed(bounds)))
    workload = ledger.register_workload('qualification', bounds, approval=digest('fixture approval'))
    return cohort, ledger, cache, workload, corpus


def test_joint_support_and_citations_are_separate_from_identity():
    case = Case.model_validate(_case())
    semantic = _semantic()
    _, scores = validate_assessment(case, json.dumps(semantic))
    assert scores['grounding_exact'] is None and scores['grounding_pool'] == 1
    assert scores['retrieval_facet_coverage'] == scores['citation_completeness'] == 1
    semantic['claims'][0]['citations'] = [1]
    _, scores = validate_assessment(case, json.dumps(semantic))
    assert scores['citation_identity'] == 1 and scores['citation_completeness'] == 0
    assert scores['unassigned_citation_markers'] == 1 and scores['citation_precision'] == 0.5
    semantic['claims'][0]['evidence_ids'] = ['foreign']
    with pytest.raises(ValueError, match='invalid evidence'):
        validate_assessment(case, json.dumps(semantic))


def test_runner_admits_before_dispatch_and_archives_alias_only_results(tmp_path):
    cohort, ledger, cache, workload, corpus = _setup(tmp_path)
    requests_made = []

    def send(prepared, project):
        assert project == cohort.project and ledger.totals()['reserved'] >= prepared.ceiling
        assert prepared.endpoint.endswith(f'{prepared.model}:generateContent')
        assert prepared.headers['X-Vertex-AI-LLM-Request-Type'] == 'shared'
        conf = json.loads(prepared.body)['generationConfig']
        assert conf['thinkingConfig']['thinkingLevel'] == 'MEDIUM'
        assert conf['maxOutputTokens'] == 3072
        requests_made.append(prepared)
        return _response(prepared.model)

    result = Runner(ledger, cache, send=send).run(cohort, workload, corpus)
    assert not result['incomplete'] and len(requests_made) == 2
    assert ledger.totals()['reserved'] == sum(p.ceiling for p in requests_made)
    assert cache.get(requests_made[0].contract) is None
    stored = cache.read_archive(result['results'][0]['detail'])
    assert stored['scores']['citation_completeness'] == 1
    assert stored['usage']['thinking_tokens'] == 10
    assert Runner(ledger, cache, send=send).run(cohort, workload, corpus) == result
    replacement_cache = JudgeCache(tmp_path / 'replacement-cache.db')
    assert Runner(ledger, replacement_cache, send=send).run(cohort, workload, corpus) == result
    assert replacement_cache.read_archive(result['results'][0]['detail']) == stored
    assert len(requests_made) == 2


def test_complete_approval_required_before_any_request(tmp_path):
    cohort, ledger, cache, workload, corpus = _setup(tmp_path, approve=False)
    send = Mock()
    with pytest.raises(ValueError, match='complete frozen cohort'):
        Runner(ledger, cache, send=send).run(cohort, workload, corpus)
    send.assert_not_called()
    assert ledger.totals()['reserved'] == 0


def test_timeout_retains_reservation_and_resumes_only_undispatched_after_reconciliation(tmp_path):
    cohort, ledger, cache, workload, corpus = _setup(tmp_path)
    send = Mock(side_effect=requests.ReadTimeout)
    first = Runner(ledger, cache, send=send).run(cohort, workload, corpus)
    request = prepare(cohort, corpus)[0]
    assert first['incomplete'] and first['results'][0]['state'] == 'ambiguous'
    assert ledger.totals()['reserved'] == request.ceiling
    assert Runner(ledger, cache, send=send).run(cohort, workload, corpus) == first
    assert send.call_count == 1
    ledger.reconcile(request.request_id, 20, evidence=digest('fixture provider confirms charge'))
    second = Runner(ledger, cache, send=lambda p, _: _response(p.model)).run(cohort, workload, corpus)
    assert [r['state'] for r in second['results']] == ['ambiguous', 'accepted'] and second['incomplete']
    assert ledger.totals()['settled'] == 20


@pytest.mark.parametrize('fault', ['before_receipt', 'after_receipt', 'after_archive'])
def test_crash_recovery_does_not_repeat_provider_call(tmp_path, monkeypatch, fault):
    cohort, ledger, cache, workload, corpus = _setup(tmp_path)
    calls = []
    def send(prepared, project):
        calls.append(prepared.model)
        if fault == 'before_receipt' and len(calls) == 1:
            raise KeyboardInterrupt
        return _response(prepared.model)

    runner = Runner(ledger, cache, send=send)
    if fault == 'after_receipt':
        monkeypatch.setattr(runner, '_finish', Mock(side_effect=KeyboardInterrupt))
    if fault == 'after_archive':
        original = runner._record
        def record(request_id, state, receipt=None, detail=None):
            if state == 'accepted':
                raise KeyboardInterrupt
            return original(request_id, state, receipt, detail)
        monkeypatch.setattr(runner, '_record', record)
    with pytest.raises(KeyboardInterrupt):
        runner.run(cohort, workload, corpus)
    result = Runner(ledger, cache, send=send).run(cohort, workload, corpus)
    assert calls.count(MODELS[0]) == 1
    if fault == 'before_receipt':
        assert result['results'][0]['detail'] == 'interrupted_dispatch'
    else:
        assert not result['incomplete'] and len(calls) == 2


@pytest.mark.parametrize(('response', 'detail'), [
    (_response(stop='MAX_TOKENS'), 'output_token_limit'),
    (_response(semantic={'claims': []}), 'invalid_assessment'),
    (Mock(status_code=429, **{'json.return_value': {'error': {'details': []}}}), 'capacity'),
    (Mock(status_code=429, **{'json.return_value': {'error': {'details': [
        {'@type': 'type.googleapis.com/google.rpc.QuotaFailure', 'subject': 'secret'},
    ]}}}), 'quota'),
])
def test_fails_closed_on_schema_errors_and_sanitized_provider_errors(tmp_path, response, detail):
    cohort, ledger, cache, workload, corpus = _setup(tmp_path)
    send = Mock(return_value=response)
    report = Runner(ledger, cache, send=send).run(cohort, workload, corpus)
    assert report['incomplete'] and report['results'][0]['detail'] == detail
    assert report['results'][0]['state'] == 'failed' and send.call_count == 1
    assert ledger.totals()['reserved'] == prepare(cohort, corpus)[0].ceiling


def test_cli_inspect_does_not_need_cloud_or_a_ledger(tmp_path, capsys):
    cohort, _, _, _, corpus = _setup(tmp_path)
    path = tmp_path / 'cohort.json'
    path.write_text(cohort.model_dump_json())
    assert main(['inspect', '--cohort', str(path), '--corpus', str(corpus)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert len(report['requests']) == 2
    assert report['reserved_micro_usd'] == 35_328 + 38_400
    draft = _case()
    draft['reference']['independent_reviewers'] = []
    with pytest.raises(ValidationError):
        Case.model_validate(draft)


def test_source_binding_rejects_stale_corpus_and_shifted_page(tmp_path):
    cohort, _, _, _, corpus = _setup(tmp_path)
    corpus.write_text(corpus.read_text() + '\n')
    with pytest.raises(ValueError, match='Corpus differs'):
        prepare(cohort, corpus)
    cohort.corpus_sha256 = file_digest(corpus)
    for entry in cohort.entries:
        entry.case.reference.spans[0].physical_pdf_page = 3
    with pytest.raises(ValueError, match='Reference span'):
        prepare(cohort, corpus)


def test_confirmation_requires_development_receipts_and_disjoint_family(tmp_path):
    cohort, ledger, cache, _, corpus = _setup(tmp_path)
    confirm_data = cohort.model_dump()
    confirm_data.update(phase='confirmation', development_decision_sha256=digest('decision'),
                        entries=confirm_data['entries'][:1])
    confirmation = Cohort.model_validate(confirm_data)
    approval = digest('confirmation approval')
    confirm_bounds = {p.request_id: p.ceiling for p in prepare(confirmation, corpus)}
    confirm_workload = ledger.register_workload('qualification', confirm_bounds, approval=approval)
    send = Mock(side_effect=lambda p, _: _response(p.model))
    runner = Runner(ledger, cache, send=send)
    with pytest.raises(ValueError, match='23 accepted development'):
        runner.run(confirmation, confirm_workload, corpus)
    send.assert_not_called()

    base_entries = cohort.model_dump()['entries']
    long_entries = []
    for index in range(24):
        for base in base_entries:
            long_entries.append({**base, 'case': {**base['case'], 'id': f'dev-{index}',
                                 'generation_sha256': digest(f'fixture {index}')}})
    development = Cohort.model_validate({**cohort.model_dump(), 'entries': long_entries})
    dev_bounds = {p.request_id: p.ceiling for p in prepare(development, corpus)}
    dev_workload = ledger.register_workload('qualification', dev_bounds, approval=approval)
    assert not runner.run(development, dev_workload, corpus)['incomplete']
    with pytest.raises(ValueError, match='source family'):
        runner.run(confirmation, confirm_workload, corpus)
    assert send.call_count == 48


def test_owner_accepted_reference_preserves_prompt_and_distinguishes_provenance():
    from rag_lab.evaluation.judge_v2 import build_request

    source = _case()
    independent = Case.model_validate(source)
    reference = source['reference']
    del reference['independent_reviewers'], reference['adjudication_sha256']
    with pytest.raises(ValidationError):
        Case.model_validate(source)
    reference['owner_approval_sha256'] = digest('fixture owner decision')
    accepted = Case.model_validate(source)
    assert build_request(accepted) == build_request(independent)
    assert digest(accepted.model_dump()) != digest(independent.model_dump())


@pytest.mark.parametrize('prior_timeout', [False, True])
def test_revised_trial_keeps_opening_reservation_and_never_supersedes_timeout(tmp_path, prior_timeout):
    cohort, ledger, cache, workload, corpus = _setup(tmp_path)
    invalid = _semantic()
    invalid['claims'][0]['quote'] = 'Not verbatim'
    send = Mock(side_effect=requests.ReadTimeout if prior_timeout else lambda p, _: _response(p.model, semantic=invalid))
    first = Runner(ledger, cache, send=send).run(cohort, workload, corpus)
    original = prepare(cohort, corpus)[0]
    revised = cohort.model_dump()
    revised['supersedes_opening_request'] = first['results'][0]['request']
    approval = digest('new approval for revised trial')
    for entry in revised['entries']:
        reference = entry['case']['reference']
        del reference['independent_reviewers'], reference['adjudication_sha256']
        reference['owner_approval_sha256'] = approval
    revised = Cohort.model_validate(revised)
    requests_to_run = prepare(revised, corpus)
    assert requests_to_run[0].body != original.body
    limits = {r.request_id: r.ceiling for r in requests_to_run}
    authorized = ledger.register_workload('qualification', limits, approval=approval)
    runner = Runner(ledger, cache, send=lambda p, _: _response(p.model))
    if prior_timeout:
        with pytest.raises(ValueError, match='receipted opening stop'):
            runner.run(revised, authorized, corpus)
        assert ledger.totals()['reserved'] == original.ceiling
    else:
        assert not runner.run(revised, authorized, corpus)['incomplete']
        assert ledger.totals()['reserved'] == original.ceiling + sum(limits.values())


def test_flash_only_confirmation_requires_flash_development_and_separate_sources(tmp_path):
    cohort, ledger, cache, _, corpus = _setup(tmp_path)
    flash, hydrogen = cohort.model_dump()['entries']
    development_entries = []
    for index in range(24):
        for base in (flash, hydrogen):
            development_entries.append({**base, 'case': {**base['case'], 'id': f'case-{index}',
                                                         'generation_sha256': digest(f'flash-case-{index}')}})
    development = Cohort.model_validate({**cohort.model_dump(), 'entries': development_entries})
    prepared = prepare(development, corpus)
    approval = digest('fixture-authorized-development')
    workload = ledger.register_workload('qualification', {r.request_id: r.ceiling for r in prepared}, approval=approval)
    send = Mock(side_effect=lambda p, _: _response(p.model))
    runner = Runner(ledger, cache, send=send)
    confirmation_entry = {**flash, 'case': {**flash['case'], 'id': 'unseen', 'reference': {
        **flash['case']['reference'], 'source_family': 'held-out'}}}
    config = {**cohort.model_dump(), 'phase': 'confirmation', 'entries': [confirmation_entry],
              'confirmation_development_model': MODELS[0], 'development_decision_sha256': digest('decision')}
    confirmation = Cohort.model_validate(config)
    bounds = {r.request_id: r.ceiling for r in prepare(confirmation, corpus)}
    confirm_workload = ledger.register_workload('qualification', bounds, approval=digest('flash-only approval'))
    with pytest.raises(ValueError, match='23 accepted'):
        runner.run(confirmation, confirm_workload, corpus)
    for req in prepared:
        if req.model == MODELS[0]:
            assert runner._run_one(development, workload, req)[0] == 'accepted'
    assert not runner.run(confirmation, confirm_workload, corpus)['incomplete']
    assert send.call_count == 25
    with pytest.raises(ValueError, match='authorized development model'):
        prepare(Cohort.model_validate({**config, 'entries': [hydrogen]}), corpus)


def test_verified_truncated_response_retains_reservation_and_is_never_retried(tmp_path):
    cohort, ledger, cache, workload, corpus = _setup(tmp_path)
    reqs = prepare(cohort, corpus)
    send = Mock(side_effect=[_response(reqs[0].model, stop='MAX_TOKENS'), _response(reqs[1].model)])
    runner = Runner(ledger, cache, send=send)
    initial = runner.run(cohort, workload, corpus)
    assert len(initial['results']) == 1
    runner.acknowledge_truncation(reqs[0])
    assert runner._run_one(cohort, workload, reqs[0]) == ('truncated', 'output_token_limit')
    assert runner._run_one(cohort, workload, reqs[1])[0] == 'accepted'
    assert ledger.totals()['reserved'] == sum(req.ceiling for req in reqs)
    assert send.call_count == 2


def test_compact_judge_requests_joint_grades_and_extra_output_headroom():
    from rag_lab.evaluation.judge_v2 import build_request

    case = Case.model_validate(_case())
    config = build_request(case, compact=True)['generationConfig']
    assert config['maxOutputTokens'] == 5120
    assert config['thinkingConfig']['thinkingLevel'] == 'LOW'
    grades = config['responseJsonSchema']['$defs']['CompactFacetAssessment']['properties']['grade']['enum']
    assert '1/2' not in grades

    semantic = _semantic()
    semantic['facets'] = [{'id': 'f1', 'grade': '1/2'}]
    with pytest.raises(ValidationError):
        validate_assessment(case, json.dumps(semantic), compact=True)
    semantic['facets'][0]['grade'] = '1/1'
    response, scores = validate_assessment(case, json.dumps(semantic), compact=True)
    assert response['facets'] == [{'id': 'f1', 'coverage': 1, 'correctness': 1, 'critical_error': False}]
    assert scores['facet_correctness'] == scores['facet_coverage'] == 0.5
    semantic['claims'][0]['quote'] = 'An altered quotation.'
    with pytest.raises(ValueError, match='answer excerpt'):
        validate_assessment(case, json.dumps(semantic), compact=True)


@pytest.mark.parametrize('prior_timeout', [False, True])
def test_compact_pilot_preserves_previous_budget_and_blocks_ambiguous_dispatch(tmp_path, prior_timeout):
    cohort, ledger, cache, workload, corpus = _setup(tmp_path)
    invalid = _semantic()
    invalid['facets'][0]['coverage'] = 1
    prior = prepare(cohort, corpus)[0]
    send = Mock(side_effect=requests.ReadTimeout if prior_timeout else lambda p, _: _response(p.model, semantic=invalid))
    assert Runner(ledger, cache, send=send).run(cohort, workload, corpus)['incomplete']
    config = cohort.model_dump()
    config.update(compact_flash=True, entries=config['entries'][:1])
    approval = digest('fixture approval for compact pilot')
    reference = config['entries'][0]['case']['reference']
    del reference['independent_reviewers'], reference['adjudication_sha256']
    reference['owner_approval_sha256'] = approval
    compact = Cohort.model_validate(config)
    request, = prepare(compact, corpus)
    assert request.output_tokens == 5120
    assert request.ceiling == 50_688
    workload = ledger.register_workload('qualification', {request.request_id: request.ceiling}, approval=approval)
    semantic = _semantic()
    semantic['facets'] = [{'id': 'f1', 'grade': '2/2'}]
    response = Mock(side_effect=lambda p, _: _response(p.model, semantic=semantic))
    runner = Runner(ledger, cache, send=response)
    if prior_timeout:
        with pytest.raises(ValueError, match='needs replay or billing reconciliation'):
            runner.run(compact, workload, corpus)
        response.assert_not_called()
        assert ledger.totals()['reserved'] == prior.ceiling
    else:
        result = runner.run(compact, workload, corpus)
        assert not result['incomplete']
        assert runner.run(compact, workload, corpus) == result
        assert response.call_count == 1
        assert ledger.totals()['reserved'] == prior.ceiling + request.ceiling


def test_verified_flash_restores_only_unambiguous_bold_marker_omissions():
    from rag_lab.evaluation.judge_v2 import build_request

    case = Case.model_validate(_case())
    case.answer = '**Method M** satisfies condition C.'
    semantic = _semantic()
    semantic['facets'] = [{'id': 'f1', 'grade': '2/2'}]
    semantic['claims'][0]['evidence_ids'] = ['p:a', 'p:b']
    semantic['claims'][0]['citations'] = []
    raw = json.dumps(semantic)
    response, _ = validate_assessment(case, raw, compact=True, verified=True)
    assert response['claims'][0]['quote'] == 'Method M** satisfies condition C.'
    with pytest.raises(ValueError, match='answer excerpt'):
        validate_assessment(case, raw, compact=True)

    case.answer += ' **Method M** satisfies condition C.'
    with pytest.raises(ValueError, match='answer excerpt'):
        validate_assessment(case, raw, compact=True, verified=True)
    case.answer = '**Method M** violates condition C.'
    with pytest.raises(ValueError, match='answer excerpt'):
        validate_assessment(case, raw, compact=True, verified=True)

    config = build_request(case, compact=True, verified=True)['generationConfig']
    assert config['thinkingConfig']['thinkingLevel'] == 'MEDIUM'
    assert config['maxOutputTokens'] == 4864


def test_integer_count_check_flags_only_explicit_wrong_count_against_source():
    from rag_lab.evaluation.judge_v2 import IntegerCountCheck, apply_integer_count_check

    case_data = _case()
    case_data['reference']['spans'][0]['quote'] = 'q = 100 Runge–Kutta stages'
    case = Case.model_validate(case_data)
    semantic = _semantic()
    _, scores = validate_assessment(case, json.dumps(semantic))
    check = IntegerCountCheck(facet_id='f1', source_span_id='r1', noun='stages',
                              qualifiers=['implicit', 'Runge–Kutta'], expected=100)
    case.answer = 'The solver used 500 implicit Runge–Kutta stages.'
    correction, revised_scores = apply_integer_count_check(case, semantic, scores, check)
    assert correction['facets'][0]['correctness'] == 0
    assert correction['facets'][0]['critical_error'] is True
    assert revised_scores['critical_error'] is True and revised_scores['facet_correctness'] == 0
    assert semantic['facets'][0]['correctness'] == 2

    for answer in ['The solver used 100 stages.', 'The solver did not use 500 stages.',
                   'The comparator used 500 stages. The solver used 100 stages.',
                   'The solver used 4.5 stages.', 'The solver used +500 stages.']:
        case.answer = answer
        assert apply_integer_count_check(case, semantic, scores, check) == (semantic, scores)
    with pytest.raises(ValueError, match='cited reference span'):
        apply_integer_count_check(case, semantic, scores, check.model_copy(update={'expected': 500}))


def test_material_facet_rule_distinguishes_wrong_from_missing_and_partial():
    from rag_lab.evaluation.judge_v2 import material_facet_errors

    assessment = _semantic()
    assessment['facets'] = [
        {'id': 'wrong', 'coverage': 2, 'correctness': 0, 'critical_error': False},
        {'id': 'explicit', 'coverage': 2, 'correctness': 0, 'critical_error': True},
        {'id': 'missing', 'coverage': 0, 'correctness': 0, 'critical_error': False},
        {'id': 'f1', 'coverage': 1, 'correctness': 0, 'critical_error': False},
        {'id': 'mostly_correct', 'coverage': 2, 'correctness': 1, 'critical_error': False},
    ]
    case = Case.model_validate(_case())
    assert material_facet_errors(case, assessment) == ['wrong']
    assessment['claims'][0]['grounding'] = 'contradicted'
    assessment['claims'][0]['evidence_ids'] = ['p:a']
    assert material_facet_errors(case, assessment) == ['wrong']
    assessment['claims'][0]['evidence_ids'] = ['p:a', 'p:b']
    assert material_facet_errors(case, assessment) == ['wrong', 'f1']


def test_confirmed_truncation_can_consume_one_nonopening_validity_slot(tmp_path):
    cohort, ledger, cache, _, corpus = _setup(tmp_path)
    entries = []
    for index in range(3):
        for base in cohort.model_dump()['entries']:
            entries.append({**base, 'case': {**base['case'], 'id': f'case-{index}',
                                           'generation_sha256': digest(f'case-{index}')}})
    cohort = Cohort.model_validate({**cohort.model_dump(), 'entries': entries})
    requests_to_run = prepare(cohort, corpus)
    approval = digest('cohort approval')
    workload = ledger.register_workload('qualification', {
        req.request_id: req.ceiling for req in requests_to_run
    }, approval=approval)
    responses = [_response(req.model, stop='MAX_TOKENS' if index == 4 else 'STOP')
                 for index, req in enumerate(requests_to_run)]
    send = Mock(side_effect=responses)
    runner = Runner(ledger, cache, send=send)
    report = runner.run(cohort, workload, corpus, allow_one_truncation=True)
    assert len(report['results']) == 6
    assert report['incomplete']
    assert report['results'][4]['state'] == 'truncated'
    assert report['results'][5]['state'] == 'accepted'
    assert ledger.totals()['reserved'] == sum(req.ceiling for req in requests_to_run)
    assert runner.run(cohort, workload, corpus, allow_one_truncation=True) == report
    assert send.call_count == 6


def test_reconciled_bad_excerpt_stays_invalid_and_preserves_charge(tmp_path):
    cohort, ledger, cache, workload, corpus = _setup(tmp_path)
    first, second = prepare(cohort, corpus)
    invalid = _semantic()
    invalid['claims'][0]['quote'] = 'A paraphrase of the original answer.'
    send = Mock(side_effect=[_response(first.model, semantic=invalid), _response(second.model)])
    runner = Runner(ledger, cache, send=send)
    halted = runner.run(cohort, workload, corpus)
    assert len(halted['results']) == 1
    assert halted['results'][0]['state'] == 'failed'
    report = runner.run(cohort, workload, corpus, reconciled_invalid_excerpt=first.request_id)
    assert [result['state'] for result in report['results']] == ['invalid_excerpt', 'accepted']
    assert report['incomplete']
    assert send.call_count == 2
    assert ledger.totals()['reserved'] == first.ceiling + second.ceiling


def test_historical_runner_preserves_project_reservations_and_reports_known_invalid(tmp_path):
    from rag_lab.evaluation.historical_judge import ACTIVITY, HistoricalRunner

    cohort, _, cache, _, corpus = _setup(tmp_path)
    entries = []
    for index in range(4):
        for base in cohort.model_dump()['entries']:
            entries.append({**base, 'case': {**base['case'], 'id': f'historical-{index}',
                                           'generation_sha256': digest(f'historical-{index}')}})
    cohort = Cohort.model_validate({**cohort.model_dump(), 'entries': entries})
    prepared = prepare(cohort, corpus)
    old_approval = digest('qualification approved')
    new_approval = digest('historical study approved')
    ledger = ProjectBudget.initialize(tmp_path / 'historical-project.db', cohort.project, ceiling=3_000_000,
                                      activities={'qualification': 1_000_000}, carried_settled=0,
                                      carried_reserved=1_000_000, reconciliation=digest('existing balance'))
    qualification_id = digest('qualification request')
    old_workload = ledger.register_workload('qualification', {qualification_id: 400_000}, approval=old_approval)
    ledger.reserve(old_workload, qualification_id)
    workload_limit = sum(req.ceiling for req in prepared)
    before = ledger.totals()['reserved']
    ledger.allocate_from_holdback(ACTIVITY, workload_limit, approval=new_approval, expected_holdback=1_000_000)
    assert ledger.totals()['reserved'] == before - workload_limit
    workload = ledger.register_workload(ACTIVITY, {req.request_id: req.ceiling for req in prepared}, approval=new_approval)
    invalid_id = prepared[4].request_id

    def respond(prepared_request, project):
        bad_response = _semantic()
        if prepared_request.request_id == invalid_id:
            bad_response['claims'][0]['quote'] = 'This is outside the answer.'
        return _response(prepared_request.model, semantic=bad_response)

    send = Mock(side_effect=respond)
    runner = HistoricalRunner(ledger, cache, send=send)
    result = runner.run_requests(prepared, workload, workers=2)
    assert len(result['results']) == len(prepared)
    assert not result['stopped']
    assert [r['state'] for r in result['results']].count('failed') == 1
    assert runner.run_requests(prepared, workload, workers=2) == result
    assert send.call_count == len(prepared)
    assert ledger.totals()['reserved'] == before
    with ledger._transaction() as (conn, _):
        assert conn.execute('SELECT reserved, settled FROM attempts WHERE request=?',
                            (qualification_id,)).fetchone() == (1, None)


@pytest.mark.parametrize(('answer', 'excerpt'), [
    (r'Node type and $\bar{u}_i$ are specified.', r'Node type and \bar{u}_i$ are specified.'),
    ('70% of queries [SOURCE p:a:pdfpage2]\n* Validation', '70% of queries\n* Validation'),
    ('1. PDE loss [SOURCE p:a:pdfpage2]\n2. Data loss', '1. PDE loss\n2. Data loss'),
    (r'The mean is $E[w]$), whereas the variance changes.', r'The mean is $E[w]\)'),
])
def test_verified_judge_preserves_m5_invalid_excerpt_cases(answer, excerpt):
    case = Case.model_validate(_case())
    case.answer = answer
    response = _semantic()
    response['facets'] = [{'id': 'f1', 'grade': '2/2'}]
    response['claims'][0].update(quote=excerpt, citations=[])
    with pytest.raises(ValueError, match='answer excerpt'):
        validate_assessment(case, json.dumps(response), compact=True, verified=True)


def test_verified_judge_preserves_reviewed_disposition_for_partial_answer():
    case = Case.model_validate(_case())
    case.answer = 'Method M satisfies condition C. The runtime is unspecified.'
    response = dict(disposition='inappropriate_abstention', claims=[], facets=[{'id': 'f1', 'grade': '0/0'}])
    with pytest.raises(ValueError, match='Disposition conflicts'):
        validate_assessment(case, json.dumps(response), compact=True, verified=True)
