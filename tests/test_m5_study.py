from copy import deepcopy
from hashlib import sha256
import json

import pytest
import requests

from rag_lab.evaluation.experiment import digest
from rag_lab.evaluation.m5 import (
    JUDGE_MODEL, Generator, cloud_environment, freeze_cohort, generation_packets, judge_packets,
    merge_reference_reviews, outcome_packet, score_study, seal,
)
from rag_lab.evaluation.m5_analysis import analyze
from rag_lab.evaluation.m5_dispatch import ACTIVITY, dispatch, quote_requests, register_approval
from rag_lab.evaluation.project_budget import ProjectBudget


PROJECT = 'rag-m5-fixture'
GENERATOR = Generator(project=PROJECT, model='gemini-fixture', expected_revision='gemini-fixture-001',
                      max_output_tokens=512, temperature=0.0, thinking_level='LOW')
JUDGE = cloud_environment(PROJECT, JUDGE_MODEL, JUDGE_MODEL)
PLAN = {'prompt_template': 'Evidence:\n{context}\n\nQuestion: {question}',
        'limits': {'candidates': 20, 'context_passages': 6, 'bge_wordpieces': 4000}}


def fixture_data():
    papers = [{'short_id': name, 'title': f'Synthetic family {name}', 'file': f'{name}.pdf'}
              for name in ('alpha', 'beta', 'gamma')]
    corpus = {f'{name}:anchor': {'text': 'This passage supports a pressure coefficient.',
                                  'metadata': {'id': f'{name}:anchor', 'paper_id': name,
                                               'pdf_page_number': 2, 'pdf_sha256': digest(name)}}
              for name in ('alpha', 'beta', 'gamma')}
    questions = []
    for index, names in enumerate((['alpha'], ['alpha', 'beta'], ['gamma']), start=1):
        reference = {
            'version': 'fixture-v1', 'question_id': f'q{index}',
            'question': f'What is the pressure coefficient for experiment {index}?',
            'source_family': '+'.join(names), 'answerability': 'answerable',
            'spans': [{'id': name, 'paper_id': name, 'physical_pdf_page': 2, 'pdf_sha256': digest(name),
                       'quote': 'supports a pressure coefficient', 'passage_ids': [f'{name}:anchor']}
                      for name in names],
            'facets': [{'id': 'coefficient', 'claim': 'PRIVATE GOLD pressure coefficient is supported.',
                        'sufficient_sets': [names]}],
            'criteria': ['A wrong coefficient is a critical error.'],
        }
        review = {'reference_sha256': digest(reference), 'decisions': [
            {'reviewer': 'fixture-reviewer-1', 'accepted': True, 'reviewed_at': '2026-12-10'},
            {'reviewer': 'fixture-reviewer-2', 'accepted': True, 'reviewed_at': '2026-12-10'},
        ]}
        reference.update(adjudication_sha256=digest(review),
                         independent_reviewers=['fixture-reviewer-1', 'fixture-reviewer-2'])
        questions.append({'reference': reference, 'paper_ids': names,
                          'premise_reversal': False, 'adjudication': review})
    return {'schema': 'rag-m5-reference-intake-v1', 'questions': questions}, papers, corpus


def freeze():
    intake, papers, corpus = fixture_data()
    development = {'papers': [], 'pdf_sha256s': [], 'question_ids': set(), 'question_texts': set()}
    binding = {'analysis_plan_sha256': digest(PLAN), 'corpus_sha256': digest(corpus)}
    cohort, queries = freeze_cohort(intake, papers, corpus, development, binding)
    return cohort, queries, corpus


def packets():
    cohort, queries, corpus = freeze()

    def retrieve(question):
        pid = 'gamma:anchor' if 'experiment 3' in question else 'alpha:anchor'
        evidence = f'[SOURCE {pid}:pdfpage2]\n{corpus[pid]["text"]}'
        trace = {'context': evidence, 'context_ids': [pid], 'candidate_ids': [pid],
                 'context_wordpieces': len(evidence.split()), 'retrieval_latency_ms': 1.5}
        return {arm: trace for arm in ('colbert', 'bm25')}

    generation, mapping = generation_packets(queries, PLAN, GENERATOR, retrieve)
    return cohort, queries, corpus, generation, mapping


def receipt(request, revision, text):
    return {'id': request['id'], 'body_sha256': request['body_sha256'], 'elapsed_ms': 50,
            'http_status': 200, 'response': {
                'responseId': 'receipt-' + request['id'], 'modelVersion': revision,
                'candidates': [{'finishReason': 'STOP', 'content': {'parts': [{'text': text}]}}],
                'usageMetadata': {'trafficType': 'ON_DEMAND', 'promptTokenCount': 20,
                                  'candidatesTokenCount': 10, 'totalTokenCount': 30},
            }}


def compact(disposition, grade):
    claims = [] if disposition == 'inappropriate_abstention' else [{
        'quote': 'The pressure coefficient is supported by the passage',
        'grounding': 'insufficient', 'evidence_ids': [], 'citation_worthy': True,
        'citations': [], 'critical_error': False,
    }]
    return json.dumps({'disposition': disposition, 'facets': [{'id': 'coefficient', 'grade': grade}],
                       'claims': claims})


def test_blind_intake_rejects_seen_family_and_inexact_adjudication():
    intake, registry, corpus = fixture_data()
    development = {'papers': [{'short_id': 'renamed', 'title': 'SYNTHETIC FAMILY ALPHA'}],
                   'pdf_sha256s': [], 'question_ids': set(), 'question_texts': set()}
    with pytest.raises(ValueError, match='used during project development'):
        freeze_cohort(intake, registry, corpus, development, {})
    development['papers'] = []
    intake['questions'][0]['reference']['facets'][0]['claim'] = 'Changed after review'
    with pytest.raises(ValueError, match='exact reference'):
        freeze_cohort(intake, registry, corpus, development, {})


def test_blind_intake_rejects_seen_text_but_allows_reused_local_labels():
    intake, registry, corpus = fixture_data()
    development = {'papers': [], 'pdf_sha256s': [], 'question_ids': {'q1'}, 'question_texts': set()}
    cohort, _ = freeze_cohort(intake, registry, corpus, development, {})
    assert cohort['rows'][0]['question_id'] == 'q1'
    development['question_texts'].add(intake['questions'][0]['reference']['question'].casefold())
    with pytest.raises(ValueError, match='fresh wording'):
        freeze_cohort(intake, registry, corpus, development, {})


def test_merge_reference_reviews_requires_two_acceptances_on_unchanged_draft():
    intake, registry, corpus = fixture_data()
    questions = []
    for item in intake['questions']:
        contents = {key: value for key, value in item['reference'].items()
                    if key not in ('independent_reviewers', 'adjudication_sha256')}
        questions.append({'reference': contents, 'reference_sha256': digest(contents),
                          'paper_ids': item['paper_ids'], 'premise_reversal': item['premise_reversal']})
    drafts = {'schema': 'rag-m5-reference-drafts-v1', 'questions': questions}
    draft_sha = digest(drafts)
    decision = {
        'schema': 'rag-m5-draft-reference-review-v1', 'reference_drafts_sha256': draft_sha,
        'questions': [{'id': item['reference']['question_id'], 'reference_sha256': item['reference_sha256'],
                       'accepted': True, 'reviewed_at': '2026-12-10'} for item in questions],
    }
    reviews = [{**deepcopy(decision), 'reviewer': person} for person in ('Reviewer one', 'Reviewer two')]
    merged = merge_reference_reviews(drafts, draft_sha, reviews)
    development = {'papers': [], 'pdf_sha256s': [], 'question_ids': set(), 'question_texts': set()}
    _, query_set = freeze_cohort(merged, registry, corpus, development, {})
    assert len(query_set['queries']) == 3

    unsigned = deepcopy(reviews)
    unsigned[1]['questions'][0]['accepted'] = None
    with pytest.raises(ValueError, match='unresolved for 1 questions: q1'):
        merge_reference_reviews(drafts, draft_sha, unsigned)
    reviews[1]['reviewer'] = ' reviewer ONE '
    with pytest.raises(ValueError, match='must be distinct'):
        merge_reference_reviews(drafts, draft_sha, reviews)


def test_full_blinded_protocol_scores_paired_results_and_preserves_failures():
    cohort, queries, corpus, generation, mapping = packets()
    assert all(set(row) == {'id', 'question'} for row in queries['queries'])
    assert 'PRIVATE GOLD' not in json.dumps(generation)
    assert len(generation['requests']) == 6
    source_map = {row['id']: row for row in mapping['rows']}
    gamma = queries['queries'][2]['id']
    alpha = queries['queries'][0]['id']
    unfilled, refused = (next(row['id'] for row in mapping['rows']
                             if row['query_id'] == qid and row['arm'] == 'bm25')
                        for qid in (gamma, alpha))
    answers = {'request_identity': generation['identity'], 'rows': [
        receipt(req, GENERATOR.expected_revision,
                'Insufficient retrieved evidence.' if req['id'] == refused
                else 'The pressure coefficient is supported by the passage.')
        for req in generation['requests'] if req['id'] != unfilled
    ]}
    review = outcome_packet(generation, answers)
    assert all('arm' not in row for row in review['rows'])
    review['reviewer'] = 'synthetic outcome reviewer'
    for row in review['rows']:
        row['outcome'] = 'abstained' if row['id'] == refused else 'answered'
    packet, private = judge_packets(cohort, generation, mapping, answers, review, corpus, PLAN, JUDGE)
    assert len(packet['requests']) == 5
    assert 'independent_reviewers' not in json.dumps(packet)
    assert 'fixture-reviewer-1' not in json.dumps(packet)
    blind_by_id = {row['judge_id']: row for row in private['rows'] if 'judge_id' in row}
    judgments = []
    for req in packet['requests']:
        link = blind_by_id[req['id']]
        original = source_map[link['generation_id']]
        if original['id'] == refused:
            text = compact('inappropriate_abstention', '0/0')
        else:
            text = compact('answer', '2/2' if original['arm'] == 'colbert' else '1/1')
        judgments.append(receipt(req, JUDGE_MODEL, text))
    scores = score_study(cohort, packet, private, {'request_identity': packet['identity'], 'rows': judgments})
    report = scores['report']
    assert report['family_components'] == 2
    assert report['primary_correctness']['complete_pairs'] == 2
    assert report['primary_correctness']['full_cohort_bounds'] == [0.5, 2.5 / 3]
    assert report['summary']['bm25']['states'] == {'scored': 2, 'generation_missing': 1}
    assert not report['decision_checks']['critical_error_margin']
    assert report['decision'] == 'advancement_not_established'
    assert scores['rows'][0]['arms']['bm25']['facet_correctness'] == 0

    tampered = deepcopy(answers)
    tampered['rows'][0]['body_sha256'] = digest('different generation')
    with pytest.raises(ValueError, match='bound to the frozen request'):
        outcome_packet(generation, tampered)
    altered_review = deepcopy(review)
    altered_review['rows'][0]['answer_sha256'] = digest('different answer')
    with pytest.raises(ValueError, match='exact answer text'):
        judge_packets(cohort, generation, mapping, answers, altered_review, corpus, PLAN, JUDGE)


def price_and_audit(packet):
    env = packet['environment']
    price = {key: env[key] for key in ('project', 'provider', 'model', 'location', 'tier')}
    price.update(input_text_usd_per_million='1.0', output_text_usd_per_million='2.0',
                 verified_price_record_sha256=digest('synthetic current contract'))
    audit = {'request_identity': packet['identity'], 'rows': [
        {'id': row['id'], 'body_sha256': row['body_sha256'], 'input_tokens': 40} for row in packet['requests']
    ]}
    return price, audit


def test_dispatch_requires_exact_approval_and_replays_durable_receipts(tmp_path):
    _, _, _, packet, _ = packets()
    prices, audit = price_and_audit(packet)
    quote = quote_requests(packet, audit, prices)
    assert quote['ceiling_micro_usd'] == 6 * (40 + 2 * 512)
    ledger = ProjectBudget.initialize(tmp_path/'ledger.sqlite', PROJECT,
                                      ceiling=20_000, activities={ACTIVITY: 20_000},
                                      carried_settled=0, carried_reserved=0,
                                      reconciliation=digest('fixture ledger'))
    calls = []

    def fake_send(environment, body):
        calls.append(body)
        expected = packet['requests'][len(calls) - 1]
        assert body == expected['body']
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps(receipt(expected, GENERATOR.expected_revision, 'Mock answer.')['response']).encode()
        return response

    with pytest.raises(ValueError, match='must be approved'):
        dispatch(packet, quote, ledger, digest('unapproved'), send=fake_send)
    assert not calls
    approval = {'schema': 'rag-m5-approval-v1', 'project': PROJECT, 'quote_identity': quote['identity'],
                'maximum_gross_micro_usd': quote['ceiling_micro_usd'], 'approved_by': 'fixture-only approval'}
    workload = register_approval(packet, quote, approval, ledger)
    assert register_approval(packet, quote, approval, ledger) == workload
    first = dispatch(packet, quote, ledger, workload, send=fake_send)
    again = dispatch(packet, quote, ledger, workload, send=fake_send)
    assert not first['stopped'] and again == first and len(calls) == 6
    assert ledger.totals()['reserved'] == quote['ceiling_micro_usd']


def test_over_limit_judge_request_is_reported_without_inference():
    payload = json.dumps({'generationConfig': {'maxOutputTokens': 100}})
    packet = seal('rag-m5-judge-requests-v1', {'environment': JUDGE, 'requests': [
        {'id': 'opaque', 'body': payload, 'body_sha256': sha256(payload.encode()).hexdigest()}
    ]})
    prices, audit = price_and_audit(packet)
    audit['rows'][0]['input_tokens'] = 8193
    quote = quote_requests(packet, audit, prices)
    assert quote['ceiling_micro_usd'] == 0 and not quote['rows']
    result = dispatch(packet, quote, None, None, send=lambda *args: pytest.fail('unexpected inference'))
    assert result['rows'][0]['error'] == 'judge_input_cap_exceeded'


def test_uncertain_dispatch_is_not_repeated_and_can_resume_after_reconciliation(tmp_path):
    _, _, _, packet, _ = packets()
    prices, audit = price_and_audit(packet)
    quote = quote_requests(packet, audit, prices)
    ledger = ProjectBudget.initialize(tmp_path/'ledger.sqlite', PROJECT,
                                      ceiling=20_000, activities={ACTIVITY: 20_000},
                                      carried_settled=0, carried_reserved=0,
                                      reconciliation=digest('fixture ledger'))
    limits = {row['ledger_request']: row['ceiling_micro_usd'] for row in quote['rows']}
    workload = ledger.register_workload(ACTIVITY, limits, approval=digest('fixture-only approval'))
    calls = []

    def send(environment, body):
        calls.append(body)
        if len(calls) == 1:
            raise requests.Timeout('synthetic interrupted response')
        expected = packet['requests'][len(calls) - 1]
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps(receipt(expected, GENERATOR.expected_revision, 'Mock answer.')['response']).encode()
        return response

    assert dispatch(packet, quote, ledger, workload, send=send)['stopped'] == 'uncertain_transport_requires_reconciliation'
    assert dispatch(packet, quote, ledger, workload, send=send)['stopped'] == 'prior_dispatch_needs_reconciliation'
    assert len(calls) == 1
    ledger.reconcile(quote['rows'][0]['ledger_request'], 0, evidence=digest('fixture billing evidence'))
    result = dispatch(packet, quote, ledger, workload, send=send)
    assert result['stopped'] is None
    assert result['rows'][0]['error'] == 'reconciled_without_receipt'
    assert len(calls) == 6


def test_later_phase_can_extend_allocation_without_releasing_generation_reserves(tmp_path):
    ledger = ProjectBudget.initialize(tmp_path/'ledger.sqlite', PROJECT,
                                      ceiling=20_000, activities={'other': 1_000},
                                      carried_settled=0, carried_reserved=19_000,
                                      reconciliation=digest('fixture ledger'))
    generation_approval = digest('synthetic generation approval')
    judge_approval = digest('synthetic judge approval')
    ledger.allocate_from_holdback(ACTIVITY, 4_000, approval=generation_approval, expected_holdback=19_000)
    generation_id = digest('synthetic generation request')
    workload = ledger.register_workload(ACTIVITY, {generation_id: 4_000}, approval=generation_approval)
    ledger.reserve(workload, generation_id)
    with pytest.raises(ValueError, match='Project holdback changed'):
        ledger.allocate_from_holdback(ACTIVITY, 3_000, approval=judge_approval, expected_holdback=19_000, extend=True)
    ledger.allocate_from_holdback(ACTIVITY, 3_000, approval=judge_approval, expected_holdback=15_000, extend=True)
    with ledger._transaction() as (db, budget):
        assert budget[4] == 12_000
        assert db.execute('SELECT ceiling FROM activities WHERE name=?', (ACTIVITY,)).fetchone() == (7_000,)
        assert db.execute('SELECT reserved, settled FROM attempts WHERE request=?',
                          (generation_id,)).fetchone() == (1, None)


def test_cluster_links_include_questions_with_missing_judgments():
    rows = [
        {'question_id': 'one', 'paper_ids': ['a'], 'arms': {'colbert': {}, 'bm25': {}}},
        {'question_id': 'two', 'paper_ids': ['b'], 'arms': {'colbert': {}, 'bm25': {}}},
        {'question_id': 'link', 'paper_ids': ['a', 'b'], 'arms': {'colbert': {}, 'bm25': {}}},
    ]
    for row in rows:
        row.update(answerability='answerable', premise_reversal=False)
        for arm in row['arms'].values():
            arm['state'] = 'generation_missing'
    result = analyze(rows)
    assert result['family_components'] == 1
    assert result['primary_correctness']['full_cohort_bounds'] == [-1, 1]
    assert result['primary_correctness']['paired_cluster_bootstrap_95'] is None


@pytest.mark.parametrize('total,expected_calls', [(30, 2), (31, 1)])
def test_truncated_judge_continues_only_with_verified_usage(tmp_path, total, expected_calls):
    body = json.dumps({'generationConfig': {'maxOutputTokens': 100}})
    rows = [{'id': rid, 'body': body, 'body_sha256': sha256(body.encode()).hexdigest()}
            for rid in ('first', 'second')]
    packet = seal('rag-m5-judge-requests-v1', {'environment': JUDGE, 'requests': rows})
    prices, audit = price_and_audit(packet)
    quote = quote_requests(packet, audit, prices)
    ledger = ProjectBudget.initialize(tmp_path/'ledger.sqlite', PROJECT, ceiling=1000,
                                      activities={ACTIVITY: 1000}, carried_settled=0,
                                      carried_reserved=0, reconciliation=digest('fixture'))
    workload = register_approval(packet, quote, {
        'schema': 'rag-m5-approval-v1', 'project': PROJECT, 'quote_identity': quote['identity'],
        'maximum_gross_micro_usd': quote['ceiling_micro_usd'], 'approved_by': 'fixture',
    }, ledger)
    calls = []

    def send(env, payload):
        row = rows[len(calls)]
        calls.append(row['id'])
        data = receipt(row, JUDGE_MODEL, 'partial')['response']
        if row == rows[0]:
            data['candidates'][0]['finishReason'] = 'MAX_TOKENS'
            data['usageMetadata']['totalTokenCount'] = total
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps(data).encode()
        return response

    result = dispatch(packet, quote, ledger, workload, send=send)
    assert dispatch(packet, quote, ledger, workload, send=send) == result
    assert len(calls) == expected_calls
    assert bool(result['stopped']) == (expected_calls == 1)
    assert ledger.totals()['reserved'] == sum(r['ceiling_micro_usd'] for r in quote['rows'][:expected_calls])
