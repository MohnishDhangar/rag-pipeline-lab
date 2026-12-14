"""Offline cohort, request and receipt binding for the M5 blind comparison."""
from hashlib import sha256
import json
import re
from secrets import token_hex
from random import SystemRandom
import unicodedata

from pydantic import Field

from rag_lab.knowledge.citations import citation_label
from rag_lab.llms.cloud import CloudSettings, gemini_request, gemini_text, gemini_usage
from rag_lab.llms.gpt_adapter import InferenceError

from .experiment import digest, require_sha256
from .jsonl_io import _invalid_constant, _unique_object
from .judge_v2 import (INPUT_TOKENS, Case, Passage, Reference, ReferenceContents, StrictModel, Text, build_request,
                       material_facet_errors, validate_assessment, verify_sources)
from .m5_analysis import ARMS, analyze

JUDGE_MODEL = 'gemini-3.8-flash'


def parse(path):
    return json.loads(path.read_bytes(), object_pairs_hook=_unique_object, parse_constant=_invalid_constant)


def seal(schema, fields):
    record = {'schema': schema, **fields}
    return {**record, 'identity': digest(record)}


def verify(record, schema):
    if record.get('schema') != schema or record.get('identity') != digest({
        key: value for key, value in record.items() if key != 'identity'
    }):
        raise ValueError(f'Missing or altered {schema} artifact')
    return record['identity']


def unique(rows, key):
    indexed = {row[key]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f'Duplicate {key}')
    return indexed


def normalized(value):
    return ' '.join(unicodedata.normalize('NFKC', value).casefold().split())


def family_ids(paper):
    names = {normalized(paper[key]) for key in ('short_id', 'title', 'file', 'doi') if paper.get(key)}
    for key in ('source_url', 'pdf_url', 'venue'):
        names.update('arxiv:' + item for item in re.findall(
            r'(?:arxiv:|arxiv\.org/(?:pdf|abs)/)(\d{4}\.\d{4,5})(?:v\d+)?',
            paper.get(key) or '', flags=re.IGNORECASE))
    return names


def check_adjudication(reference, review):
    body = reference.model_dump(exclude={'adjudication_sha256', 'independent_reviewers'})
    if (reference.adjudication_sha256 != digest(review)
            or review.get('reference_sha256') != digest(body)):
        raise ValueError('Adjudication does not bind the exact reference')
    approvals = unique(review['decisions'], 'reviewer')
    if (set(approvals) != set(reference.independent_reviewers)
            or any(not name.strip() or row.get('accepted') is not True
                   or not isinstance(row.get('reviewed_at'), str) or not row['reviewed_at'].strip()
                   for name, row in approvals.items())):
        raise ValueError('Need distinct reviewer acceptances of the exact reference')


def merge_reference_reviews(drafts, drafts_sha256, reviews):
    """Turn two complete reviewer decision records into the M5 intake format."""
    require_sha256(drafts_sha256)
    if drafts.get('schema') != 'rag-m5-reference-drafts-v1' or not drafts.get('questions') or len(reviews) != 2:
        raise ValueError('Expected a reference draft and two independent reviews')
    reviewers = []
    for record in reviews:
        name = record.get('reviewer')
        if (record.get('schema') != 'rag-m5-draft-reference-review-v1'
                or record.get('reference_drafts_sha256') != drafts_sha256
                or not isinstance(name, str) or not name.strip()):
            raise ValueError('Each review must name a reviewer and bind the exact draft')
        reviewers.append((name.strip(), unique(record['questions'], 'id')))
    if normalized(reviewers[0][0]) == normalized(reviewers[1][0]):
        raise ValueError('The two reviewers must be distinct')
    questions = drafts['questions']
    expected = {row['reference']['question_id'] for row in questions}
    if len(expected) != len(questions) or any(set(rows) != expected for _, rows in reviewers):
        raise ValueError('Both reviews must cover the complete, unique question set')

    accepted, unresolved = [], []
    for item in questions:
        contents = ReferenceContents.model_validate(item['reference']).model_dump()
        qid, reference_sha256 = contents['question_id'], digest(contents)
        if reference_sha256 != item['reference_sha256']:
            raise ValueError(f'{qid}: draft reference digest differs from its contents')
        decisions = []
        for reviewer, rows in reviewers:
            row = rows[qid]
            if (row.get('reference_sha256') != reference_sha256 or row.get('accepted') is not True
                    or not isinstance(row.get('reviewed_at'), str) or not row['reviewed_at'].strip()):
                unresolved.append(qid)
                break
            decisions.append({'reviewer': reviewer, 'accepted': True, 'reviewed_at': row['reviewed_at']})
        if len(decisions) != 2:
            continue
        adjudication = {'reference_sha256': reference_sha256, 'decisions': decisions}
        reference = Reference(**contents, adjudication_sha256=digest(adjudication),
                              independent_reviewers=[name for name, _ in reviewers])
        check_adjudication(reference, adjudication)
        accepted.append({'reference': reference.model_dump(), 'paper_ids': item['paper_ids'],
                         'premise_reversal': item['premise_reversal'], 'adjudication': adjudication})
    if unresolved:
        raise ValueError(f'Independent review unresolved for {len(unresolved)} questions: {", ".join(unresolved)}')
    return {'schema': 'rag-m5-reference-intake-v1', 'questions': accepted}


def freeze_cohort(intake, registry, corpus, development, bindings):
    """Validate independent approvals and publish a query-only runtime view."""
    if intake.get('schema') != 'rag-m5-reference-intake-v1' or not intake.get('questions'):
        raise ValueError('The blind intake has no independently reviewed questions')
    registry = unique(registry, 'short_id')
    old_families = set().union(*(family_ids(paper) for paper in development['papers']))
    old_pdfs = set(development['pdf_sha256s'])
    paper_hashes = {}
    for row in corpus.values():
        meta = row['metadata']
        paper_hashes.setdefault(meta['paper_id'], set()).add(require_sha256(meta['pdf_sha256']))
    questions, ids, texts = [], set(), set()
    for row in intake['questions']:
        reference = Reference.model_validate(row['reference'])
        qid, text = reference.question_id, normalized(reference.question)
        # Question labels are local to each cohort. Reused wording or source
        # families, rather than a reused display label, can leak development data.
        if (not qid.strip() or qid in ids or not text or text in texts or text in development['question_texts']):
            raise ValueError('Blind questions must have unique IDs within the cohort and fresh wording')
        ids.add(qid)
        texts.add(text)
        families = row['paper_ids']
        if (not families or len(set(families)) != len(families) or not set(families) <= registry.keys()
                or not set(families) <= paper_hashes.keys()):
            raise ValueError(f'{qid}: invalid or unindexed source families')
        if any(family_ids(registry[paper]) & old_families or paper_hashes[paper] & old_pdfs for paper in families):
            raise ValueError(f'{qid}: a source paper family was used during project development')
        if type(row['premise_reversal']) is not bool:
            raise ValueError(f'{qid}: premise_reversal must be boolean')
        span_families = {span.paper_id for span in reference.spans}
        if not span_families <= set(families) or (
            reference.answerability == 'answerable' and span_families != set(families)
        ):
            raise ValueError(f'{qid}: reviewed evidence does not cover the declared source families')
        check_adjudication(reference, row['adjudication'])
        # The source verifier checks the gold even before any system answer exists.
        verify_sources(Case(id=qid, generation_sha256=digest(None), outcome='abstained',
                            answer='Frozen reference validation.', visibility='exact_synthesis',
                            evidence=[], reference=reference), corpus)
        questions.append({'query_id': token_hex(16), 'question_id': qid, 'paper_ids': families,
                          'premise_reversal': row['premise_reversal'], 'reference': reference.model_dump(),
                          'adjudication': row['adjudication']})
    if not any(row['reference']['answerability'] == 'answerable' for row in questions):
        raise ValueError('The primary comparison requires answerable questions')

    private = seal('rag-m5-blind-cohort-v1', {**bindings, 'intake_sha256': digest(intake), 'rows': questions})
    public = seal('rag-m5-runtime-queries-v1', {
        **bindings, 'cohort_identity': private['identity'],
        'queries': [{'id': row['query_id'], 'question': row['reference']['question']} for row in questions],
    })
    return private, public


class Generator(StrictModel):
    project: Text
    model: Text
    expected_revision: Text
    max_output_tokens: int = Field(gt=0)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    thinking_level: Text

    def environment(self):
        return cloud_environment(self.project, self.model, self.expected_revision)


def cloud_environment(project, model, expected_revision):
    if not re.fullmatch(r'[a-z0-9][a-z0-9.-]*', model) or not expected_revision.strip():
        raise ValueError('Expected a publisher model ID and its permitted observed revision')
    standard = CloudSettings(project, location='global', tier='standard', timeout_seconds=120)
    return {
        'provider': 'gemini_cloud', 'project': project, 'model': model, 'expected_revision': expected_revision,
        'location': 'global', 'tier': 'standard',
        'endpoint': f'{standard.endpoint}/{standard.resource}/publishers/google/models/{model}:generateContent',
        'headers': {**standard.headers(), 'Content-Type': 'application/json'},
        'timeout_seconds': standard.timeout_seconds,
    }


def generation_packets(queries, plan, generator, prepare):
    verify(queries, 'rag-m5-runtime-queries-v1')
    if digest(plan) != queries['analysis_plan_sha256']:
        raise ValueError('The query packet and analysis plan differ')
    requests, mapping = [], []
    shuffle = SystemRandom()
    for query in queries['queries']:
        if set(query) != {'id', 'question'}:
            raise ValueError('Only question text and an opaque ID may enter retrieval')
        prepared = prepare(query['question'])
        if set(prepared) != set(ARMS):
            raise ValueError('Generation requires one fixed retrieval result per arm')
        order = list(ARMS)
        shuffle.shuffle(order)
        for arm in order:
            row = prepared[arm]
            candidate_ids, passages = row['candidate_ids'], row['context_ids']
            limits = plan['limits']
            if (len(candidate_ids) != len(set(candidate_ids)) or len(candidate_ids) > limits['candidates']
                    or len(passages) != len(set(passages)) or len(passages) > limits['context_passages']
                    or not set(passages) <= set(candidate_ids)
                    or not 0 <= row['context_wordpieces'] <= limits['bge_wordpieces']):
                raise ValueError('Runtime evidence exceeds the frozen budget')
            prompt = plan['prompt_template'].format(context=row['context'], question=query['question'])
            request = gemini_request([{'role': 'user', 'content': prompt}], None, None, generator.max_output_tokens)
            request['generationConfig']['thinkingConfig'] = {
                'thinkingLevel': generator.thinking_level, 'includeThoughts': False,
            }
            if generator.temperature is not None:
                request['generationConfig']['temperature'] = generator.temperature
            item_id = token_hex(16)
            body = request_bytes(request)
            requests.append({'id': item_id, 'body_sha256': sha256(body).hexdigest(), 'body': body.decode()})
            mapping.append({'id': item_id, 'query_id': query['id'], 'arm': arm,
                            'context_sha256': sha256(row['context'].encode()).hexdigest(),
                            'context_ids': passages, 'candidate_ids': candidate_ids,
                            'retrieval_latency_ms': row.get('retrieval_latency_ms')})
    packet = seal('rag-m5-generation-requests-v1', {
        'query_identity': queries['identity'], 'cohort_identity': queries['cohort_identity'],
        'environment': generator.environment(), 'requests': requests,
    })
    return packet, seal('rag-m5-generation-map-v1', {'request_identity': packet['identity'], 'rows': mapping})


def request_bytes(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()


def load_receipts(packet, receipts):
    if receipts.get('request_identity') != packet['identity']:
        raise ValueError('Receipts belong to another request packet')
    requests = unique(packet['requests'], 'id')
    index = unique(receipts['rows'], 'id')
    for key, row in index.items():
        if key not in requests or row['body_sha256'] != requests[key]['body_sha256']:
            raise ValueError('Provider receipt cannot be bound to the frozen request')
    return index


def receipt_result(row, environment, phase, request):
    if row is None:
        return {'state': f'{phase}_missing', 'reason': f'{phase} receipt missing'}
    latency = row.get('elapsed_ms')
    metrics = {f'{phase}_latency_ms': latency} if type(latency) in (int, float) and latency >= 0 else {}
    billed = row.get('gross_micro_usd')
    if type(billed) is int and billed >= 0:
        metrics[f'{phase}_cost_micro_usd'] = billed
    estimated = row.get('estimated_gross_micro_usd')
    if type(estimated) is int and estimated >= 0:
        metrics[f'{phase}_estimated_cost_micro_usd'] = estimated
    if phase == 'judge' and row.get('error') == 'judge_input_cap_exceeded':
        return {'state': 'judge_ineligible', 'reason': 'frozen judge input cap exceeded', **metrics}
    if row.get('http_status') != 200:
        reason = f'HTTP {row["http_status"]}' if row.get('http_status') else 'transport or dispatch failure'
        return {'state': f'{phase}_failed', 'reason': reason, **metrics}
    data = row.get('response')
    if not isinstance(data, dict):
        return {'state': f'{phase}_failed', 'reason': 'invalid provider receipt', **metrics}
    if data.get('modelVersion') != environment['expected_revision']:
        return {'state': f'{phase}_failed', 'reason': 'unexpected model revision', **metrics}
    if not isinstance(data.get('responseId'), str) or not data['responseId'].strip():
        return {'state': f'{phase}_failed', 'reason': 'missing response identity', **metrics}
    if len(data.get('candidates') or []) != 1:
        return {'state': f'{phase}_failed', 'reason': 'unexpected candidate count', **metrics}
    try:
        usage = gemini_usage(data)
    except (InferenceError, AttributeError, TypeError, ValueError):
        return {'state': f'{phase}_failed', 'reason': 'incomplete or invalid response', **metrics}
    bound = row.get('input_token_bound')
    if (usage['traffic_type'] != 'ON_DEMAND'
            or any(type(usage[key]) is not int or usage[key] < 0 for key in ('input_tokens', 'output_tokens', 'total_tokens'))
            or usage['input_tokens'] <= 0 or usage['output_tokens'] <= 0
            or (bound is not None and (type(bound) is not int or usage['input_tokens'] > bound))
            or (phase == 'judge' and usage['input_tokens'] > INPUT_TOKENS)
            or usage['output_tokens'] > json.loads(request['body'])['generationConfig']['maxOutputTokens']
            or usage['input_tokens'] + usage['output_tokens'] != usage['total_tokens']):
        return {'state': f'{phase}_failed', 'reason': 'unverified token usage or serving tier', **metrics}
    token_prefix = 'generated' if phase == 'generation' else 'judge'
    metrics.update({f'{token_prefix}_input_tokens': usage['input_tokens'],
                    f'{token_prefix}_output_tokens': usage['output_tokens']})
    try:
        text = gemini_text(data)
    except InferenceError as exc:
        if phase == 'judge' and exc.code == 'output_token_limit':
            return {'state': 'judge_truncated', 'reason': 'judge output token limit reached', **metrics}
        return {'state': f'{phase}_failed', 'reason': 'incomplete or invalid response', **metrics}
    except (AttributeError, TypeError, ValueError):
        return {'state': f'{phase}_failed', 'reason': 'incomplete or invalid response', **metrics}
    return {'state': 'received', 'answer': text, **metrics}


def document_evidence(corpus, ids):
    evidence = []
    for pid in ids:
        row = corpus[pid]
        meta = row['metadata']
        evidence.append(Passage(id=pid, paper_id=meta['paper_id'], pdf_page_number=meta['pdf_page_number'],
                                text=row['text']))
    return evidence


def outcome_packet(generation, receipts):
    verify(generation, 'rag-m5-generation-requests-v1')
    indexed = load_receipts(generation, receipts)
    cases = []
    for req in generation['requests']:
        result = receipt_result(indexed.get(req['id']), generation['environment'], 'generation', req)
        if result['state'] == 'received':
            prompt = json.loads(req['body'])['contents'][0]['parts'][0]['text']
            cases.append({
                'id': req['id'], 'prompt': prompt, 'answer': result['answer'],
                'answer_sha256': sha256(result['answer'].encode()).hexdigest(), 'outcome': None,
            })
    return {'schema': 'rag-m5-outcome-review-v1', 'generation_receipts_sha256': digest(receipts),
            'reviewer': '', 'rows': cases}


def judge_packets(cohort, generation, mapping, receipts, outcomes, corpus, plan, environment):
    verify(cohort, 'rag-m5-blind-cohort-v1')
    verify(generation, 'rag-m5-generation-requests-v1')
    verify(mapping, 'rag-m5-generation-map-v1')
    if (generation['cohort_identity'] != cohort['identity'] or mapping['request_identity'] != generation['identity']
            or digest(plan) != cohort['analysis_plan_sha256']):
        raise ValueError('Generation artifacts do not match the blind cohort and plan')
    if environment != cloud_environment(generation['environment']['project'], JUDGE_MODEL, JUDGE_MODEL):
        raise ValueError('M5 judging must match the qualified Global Standard Flash configuration')
    receipt_rows = load_receipts(generation, receipts)
    if (outcomes.get('schema') != 'rag-m5-outcome-review-v1'
            or outcomes.get('generation_receipts_sha256') != digest(receipts)):
        raise ValueError('Answer disposition review does not bind the exact generation receipts')
    outcome_by_id = unique(outcomes['rows'], 'id')
    questions = unique(cohort['rows'], 'query_id')
    gen_requests = unique(generation['requests'], 'id')
    links = unique(mapping['rows'], 'id')
    expected = {(qid, arm) for qid in questions for arm in ARMS}
    if (set(links) != set(gen_requests) or len(links) != len(expected)
            or {(row['query_id'], row['arm']) for row in links.values()} != expected):
        raise ValueError('Expected exactly two generation requests per blind question')
    requests, states, reviewed = [], [], set()
    for gid, row in links.items():
        q = questions[row['query_id']]
        ref = Reference.model_validate(q['reference'])
        evidence = document_evidence(corpus, row['context_ids'])
        context = '\n\n'.join(f'[SOURCE {citation_label(p.model_dump())}]\n{p.text}' for p in evidence)
        body = gen_requests[gid]['body']
        if (sha256(body.encode()).hexdigest() != gen_requests[gid]['body_sha256']
                or sha256(context.encode()).hexdigest() != row['context_sha256']
                or json.loads(body)['contents'][0]['parts'][0]['text']
                != plan['prompt_template'].format(context=context, question=ref.question)):
            raise ValueError('Exact synthesis prompt failed evidence linkage')
        outcome = receipt_result(receipt_rows.get(gid), generation['environment'], 'generation', gen_requests[gid])
        states.append({'query_id': row['query_id'], 'arm': row['arm'], 'generation_id': gid,
                       'retrieval_latency_ms': row.get('retrieval_latency_ms'),
                       'candidate_facet_coverage': coverage(ref, set(row['candidate_ids'])),
                       'retrieval_facet_coverage': coverage(ref, set(row['context_ids'])),
                       'candidate_ids': row['candidate_ids'], **{key: value for key, value in outcome.items() if key != 'answer'}})
        if outcome['state'] != 'received':
            continue
        reviewed.add(gid)
        item = outcome_by_id.get(gid, {})
        disposition = item.get('outcome')
        if (disposition not in ('answered', 'abstained')
                or item.get('answer_sha256') != sha256(outcome['answer'].encode()).hexdigest()):
            raise ValueError('A successful generation needs an outcome review bound to its exact answer text')
        case_id = token_hex(16)
        case = Case(id=case_id, generation_sha256=digest(receipt_rows[gid]), outcome=disposition,
                    answer=outcome['answer'], visibility='exact_synthesis', evidence=evidence, reference=ref)
        verify_sources(case, corpus)
        judge_body = request_bytes(build_request(case, compact=True, verified=True))
        requests.append({'id': case_id, 'body_sha256': sha256(judge_body).hexdigest(), 'body': judge_body.decode()})
        states[-1].update(case=case.model_dump(), judge_id=case_id, state='judge_pending')
    reviewer = outcomes.get('reviewer')
    if (set(outcome_by_id) != reviewed
            or (reviewed and (not isinstance(reviewer, str) or not reviewer.strip()))):
        raise ValueError('Outcome review needs complete answer-bound decisions and an identified reviewer')
    SystemRandom().shuffle(requests)
    packet = seal('rag-m5-judge-requests-v1', {
        'generation_identity': generation['identity'], 'cohort_identity': cohort['identity'],
        'environment': environment, 'requests': requests,
    })
    return packet, seal('rag-m5-judge-map-v1', {
        'request_identity': packet['identity'], 'generation_receipts_sha256': digest(receipts), 'rows': states,
    })


def coverage(reference, ids):
    spans = {span.id: set(span.passage_ids) for span in reference.spans}
    return (sum(any(all(ids & spans[s] for s in group) for group in facet.sufficient_sets)
                for facet in reference.facets) / len(reference.facets)) if reference.facets else None


def score_study(cohort, packet, mapping, receipts):
    verify(cohort, 'rag-m5-blind-cohort-v1')
    verify(packet, 'rag-m5-judge-requests-v1')
    verify(mapping, 'rag-m5-judge-map-v1')
    if packet['cohort_identity'] != cohort['identity'] or mapping['request_identity'] != packet['identity']:
        raise ValueError('Judge artifacts are not linked to the frozen cohort')
    received = load_receipts(packet, receipts)
    requests = unique(packet['requests'], 'id')
    if set(requests) != {row['judge_id'] for row in mapping['rows'] if 'judge_id' in row}:
        raise ValueError('Judge cases and requests do not match')
    questions = unique(cohort['rows'], 'query_id')
    rows = {}
    for link in mapping['rows']:
        q = questions[link['query_id']]
        target = rows.setdefault(link['query_id'], {
            'question_id': q['question_id'], 'paper_ids': q['paper_ids'], 'premise_reversal': q['premise_reversal'],
            'answerability': q['reference']['answerability'], 'arms': {},
        })
        if link['arm'] in target['arms']:
            raise ValueError('Duplicate assessment arm for one question')
        score = {key: value for key, value in link.items()
                 if key not in ('case', 'judge_id', 'query_id', 'arm', 'candidate_ids')}
        target['arms'][link['arm']] = score
        if 'judge_id' not in link:
            continue
        key = link['judge_id']
        case = Case.model_validate(link['case'])
        body = requests[key]['body']
        if (case.reference.model_dump() != q['reference']
                or case.id != key or sha256(body.encode()).hexdigest() != requests[key]['body_sha256']
                or body.encode() != request_bytes(build_request(case, compact=True, verified=True))):
            raise ValueError('Frozen judge request does not match the retained evidence case')
        result = receipt_result(received.get(key), packet['environment'], 'judge', requests[key])
        score.update({field: value for field, value in result.items() if field != 'answer'})
        if result['state'] != 'received':
            continue
        try:
            assessment, metrics = validate_assessment(case, result['answer'], compact=True, verified=True)
            flags = material_facet_errors(case, assessment)
        except (ValueError, TypeError, KeyError, AttributeError):
            score.update(state='judge_invalid', reason='invalid scientific assessment')
            continue
        metrics['critical_error'] = bool(metrics['critical_error'] or flags)
        if case.outcome == 'abstained':
            metrics['abstention_appropriate'] = metrics['disposition'] == 'appropriate_abstention'
            if case.reference.answerability == 'answerable':
                metrics['facet_correctness'] = 0.0
        score.update(state='scored', **metrics, derived_critical_facet_ids=flags)
    if set(rows) != set(questions):
        raise ValueError('Study report omitted frozen questions')
    results = list(rows.values())
    return seal('rag-m5-report-v1', {
        'cohort_identity': cohort['identity'], 'judge_request_identity': packet['identity'],
        'judge_receipts_sha256': digest(receipts), 'report': analyze(results), 'rows': results,
    })
