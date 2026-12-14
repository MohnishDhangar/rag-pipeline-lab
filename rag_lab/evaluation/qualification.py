"""Bounded online scientific-judge qualification with durable receipt recovery."""
import argparse
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import time
from typing import Annotated, Literal

from pydantic import Field
import requests

from rag_lab.llms.cloud import CloudSettings, cloud_quota_failure, cloud_session, gemini_text, gemini_usage
from rag_lab.llms.gpt_adapter import InferenceError

from .experiment import digest, require_sha256
from .jsonl_io import _invalid_constant, _unique_object
from .judge_cache import JudgeCache, JudgeContract
from .judge_v2 import (Assessment, Case, COMPACT_OUTPUT_TOKENS, INPUT_TOKENS, OUTPUT_TOKENS, VERIFIED_OUTPUT_TOKENS, StrictModel, Text,
                       build_request, contract_fields, validate_assessment, verify_sources)
from .project_budget import ProjectBudget
from .spend import output_lock


ACTIVITY = 'qualification'
LIMIT = 2_850_000
MODELS = ('gemini-3.8-flash', 'gemini-4-hydrogen')
RATES = dict(zip(MODELS, (Decimal('1.50'), Decimal('1.875'))))
TIMEOUT = (20, 120)
_JOURNAL = """
CREATE TABLE IF NOT EXISTS qualification_attempts_v1 (
    request TEXT PRIMARY KEY REFERENCES attempts(request),
    phase TEXT NOT NULL,
    model TEXT NOT NULL,
    case_id TEXT NOT NULL,
    source_family TEXT NOT NULL,
    state TEXT NOT NULL,
    receipt TEXT,
    detail TEXT,
    UNIQUE (phase, model, case_id)
)
"""


class Entry(StrictModel):
    case: Case
    model: Literal['gemini-3.8-flash', 'gemini-4-hydrogen']
    expected_revision: Text | None
    input_token_bound: Annotated[int, Field(gt=0, le=INPUT_TOKENS)]
    token_audit_sha256: Text


class Cohort(StrictModel):
    compact_flash: bool = False
    verified_flash: bool = False
    trial_opening_approval: Text | None = None
    confirmation_development_model: Literal['gemini-3.8-flash'] | None = None
    supersedes_opening_request: Text | None = None
    project: Text
    phase: Literal['development', 'confirmation']
    corpus_sha256: Text
    price_record_sha256: Text
    development_decision_sha256: Text | None
    entries: Annotated[list[Entry], Field(min_length=1, max_length=48)]


@dataclass(frozen=True)
class Prepared:
    request_id: str
    model: str
    body: bytes
    endpoint: str
    headers: dict
    contract: JudgeContract
    entry: Entry
    compact: bool = False
    verified: bool = False

    @property
    def output_tokens(self):
        if self.verified:
            return VERIFIED_OUTPUT_TOKENS
        return COMPACT_OUTPUT_TOKENS if self.compact else OUTPUT_TOKENS

    @property
    def ceiling(self):
        return _cost(self.model, INPUT_TOKENS, self.output_tokens)


def _cost(model, input_tokens, output_tokens):
    amount = input_tokens * RATES[model] + output_tokens * Decimal('7.50')
    return int(amount.to_integral_value(rounding=ROUND_CEILING))


def prepare(cohort, corpus_path):
    """Freeze exact serialized requests and conservative limits without network calls."""
    require_sha256(cohort.price_record_sha256)
    require_sha256(cohort.corpus_sha256)
    if cohort.verified_flash and not cohort.compact_flash:
        raise ValueError('Verified Flash requires the compact assessment schema')
    if cohort.trial_opening_approval is not None:
        if not cohort.verified_flash:
            raise ValueError('Only the verified Flash trial can reuse its opening block')
        require_sha256(cohort.trial_opening_approval)
    corpus_data = Path(corpus_path).read_bytes()
    if sha256(corpus_data).hexdigest() != cohort.corpus_sha256:
        raise ValueError('Corpus differs from the frozen cohort')
    corpus = {}
    for line in corpus_data.decode().splitlines():
        if not line.strip():
            continue
        item = json.loads(line, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
        canonical_id = item['metadata']['id']
        if canonical_id in corpus:
            raise ValueError('Corpus contains duplicate passage IDs')
        corpus[canonical_id] = item
    scopes = {}
    for entry in cohort.entries:
        require_sha256(entry.token_audit_sha256)
        if entry.expected_revision == entry.model:
            raise ValueError('A bare model alias cannot be an exact expected revision')
        key = (entry.model, entry.case.id)
        if key in scopes:
            raise ValueError('Duplicate qualification case and judge')
        verify_sources(entry.case, corpus)
        scopes[key] = entry.case.model_dump()
    case_sets = [{case_id: case for (model, case_id), case in scopes.items() if model == candidate}
                 for candidate in MODELS]
    if cohort.confirmation_development_model and (
            cohort.phase != 'confirmation' or any(e.model != cohort.confirmation_development_model for e in cohort.entries)):
        raise ValueError('Single-candidate confirmation requires the authorized development model')
    if cohort.compact_flash:
        if cohort.supersedes_opening_request or case_sets[1] or len(case_sets[0]) > 24:
            raise ValueError('The compact trial requires a Flash-only cohort of at most 24 cases')
        if cohort.phase == 'development' and cohort.development_decision_sha256 is not None:
            raise ValueError('Development cannot supply a confirmation decision')
        if cohort.phase == 'confirmation':
            require_sha256(cohort.development_decision_sha256)
    elif cohort.phase == 'development':
        if case_sets[0] != case_sets[1] or len(case_sets[0]) > 24 or cohort.development_decision_sha256 is not None:
            raise ValueError('Development requires the same set of at most 24 cases per candidate')
        if [e.model for e in cohort.entries[:4]].count(MODELS[0]) != min(2, len(case_sets[0])):
            raise ValueError('Run two opening development requests per candidate first')
    else:
        require_sha256(cohort.development_decision_sha256)
        if sum(bool(cases) for cases in case_sets) != 1 or len(cohort.entries) > 24:
            raise ValueError('Confirmation requires at most 24 cases for the selected candidate')

    settings = CloudSettings(cohort.project, 'global', 'standard', 115)
    headers = {**settings.headers(), 'Content-Type': 'application/json'}
    prepared = []
    revision = cohort.supersedes_opening_request
    if revision is not None:
        require_sha256(revision)
    excluded = set() if revision else {'supersedes_opening_request'}
    if cohort.confirmation_development_model is None:
        excluded.add('confirmation_development_model')
    if not cohort.compact_flash:
        excluded.add('compact_flash')
    if not cohort.verified_flash:
        excluded.add('verified_flash')
    if cohort.trial_opening_approval is None:
        excluded.add('trial_opening_approval')
    cohort_sha = digest(cohort.model_dump(exclude=excluded))
    for entry in cohort.entries:
        request = build_request(entry.case, short_quotes=revision is not None, compact=cohort.compact_flash,
                                verified=cohort.verified_flash)
        body = json.dumps(request, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()
        if len(body) > 32 * 1024:
            raise ValueError('Serialized request exceeds the qualification transport size limit')
        endpoint = f'{settings.endpoint}/{settings.resource}/publishers/google/models/{entry.model}:generateContent'
        request_digest = digest({'body': body.decode(), 'endpoint': endpoint, 'headers': headers,
                                 'timeouts': TIMEOUT, 'redirects': False, 'post_attempts': 1})
        contract = JudgeContract(**contract_fields(entry.case, request), provider='gemini_cloud',
                                 model=entry.model, model_revision=entry.expected_revision,
                                 tier='standard', location='global', request_sha256=request_digest)
        request_id = digest({
            'schema': 'judge-qualification-request-v1', 'contract': contract.key, 'phase': cohort.phase,
            'case': entry.case.id, 'token_audit': entry.token_audit_sha256,
            'input_bound': entry.input_token_bound, 'price_record': cohort.price_record_sha256,
            'cohort_sha256': cohort_sha,
        })
        prepared.append(Prepared(request_id, entry.model, body, endpoint, headers, contract, entry,
                                 compact=cohort.compact_flash, verified=cohort.verified_flash))
    return prepared


def _send(prepared, project):
    # session initialization is deferred until the reservation has committed.
    from google.auth.exceptions import GoogleAuthError

    try:
        with cloud_session(project) as session:
            return session.post(prepared.endpoint, data=prepared.body, headers=prepared.headers,
                                timeout=TIMEOUT, allow_redirects=False)
    except GoogleAuthError:
        raise InferenceError('Cloud request credentials could not be refreshed', code='authentication') from None


def _receive(response, elapsed_ms):
    code = response.status_code
    record = {'http_status': code, 'elapsed_ms': elapsed_ms}
    if code != 200:
        if code == 408 or code >= 500 or code < 400:
            return 'ambiguous', {**record, 'error': 'ambiguous_http'}
        error = {401: 'authentication', 403: 'permission', 429: 'capacity'}.get(code, 'http_error')
        if code in (403, 429) and cloud_quota_failure(response):
            error = 'quota'
        return 'failed', {**record, 'error': error}
    if len(response.content) > 1024 * 1024:
        return 'failed', {**record, 'error': 'response_size'}
    try:
        value = json.loads(response.content, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
        if not isinstance(value, dict):
            raise ValueError('Expected a provider response object')
    except (ValueError, UnicodeError):
        return 'failed', {**record, 'error': 'invalid_provider_json'}
    return 'received', {**record, 'response': value}


def _assessment(prepared, receipt):
    data = receipt['response']
    request_id = data.get('responseId')
    if not isinstance(request_id, str) or not request_id.strip():
        raise ValueError('Missing provider response ID')
    revision = data.get('modelVersion')
    expected = prepared.entry.expected_revision
    if not isinstance(revision, str) or not revision.strip() or (expected and revision != expected):
        raise InferenceError('Unexpected model version', code='wrong_model_revision')
    if not expected and revision != prepared.model and not revision.startswith(prepared.model + '-'):
        raise InferenceError('Observed model version does not match the requested model', code='wrong_model_revision')
    raw = data.get('usageMetadata')
    if not isinstance(raw, dict) or raw.get('trafficType') != 'ON_DEMAND':
        raise InferenceError('Standard traffic type was not confirmed', code='wrong_traffic_type')
    fields = ('promptTokenCount', 'totalTokenCount', 'candidatesTokenCount',
              'thoughtsTokenCount', 'cachedContentTokenCount', 'toolUsePromptTokenCount')
    if any(type(raw.get(key, 0)) is not int or raw.get(key, 0) < 0 for key in fields):
        raise ValueError('Invalid usage token count')
    usage = gemini_usage(data)
    if (not usage['input_tokens'] or not usage['total_tokens']
            or usage['cached_input_tokens'] > usage['input_tokens']
            or raw.get('toolUsePromptTokenCount', 0)
            or usage['input_tokens'] + usage['output_tokens'] != usage['total_tokens']):
        raise InferenceError('Incomplete or inconsistent provider usage', code='invalid_usage')
    if usage['input_tokens'] > prepared.entry.input_token_bound or usage['output_tokens'] > prepared.output_tokens:
        raise InferenceError('Provider exceeded the request token bound', code='token_bound_exceeded')
    candidates = data.get('candidates')
    if not isinstance(candidates, list) or len(candidates) != 1:
        raise ValueError('Expected exactly one provider candidate')
    response, scores = validate_assessment(prepared.entry.case, gemini_text(data), compact=prepared.compact,
                                           verified=prepared.verified)
    usage.update(observed_model_version=revision, elapsed_ms=receipt['elapsed_ms'],
                 estimated_gross_micro_usd=_cost(prepared.model, usage['input_tokens'], usage['output_tokens']))
    return response, scores, usage, request_id


class Runner:
    journal = 'qualification_attempts_v1'

    def __init__(self, ledger, cache, *, send=_send):
        self.ledger = ledger
        self.cache = cache
        self.send = send
        with self.ledger._transaction(write=True) as (conn, _):
            conn.execute(_JOURNAL)

    def _reserve(self, cohort, workload, request):
        with self.ledger._transaction(write=True) as (conn, budget):
            rows = conn.execute(
                """SELECT q.phase, q.model, q.state, q.source_family, a.ceiling, a.settled
                   FROM qualification_attempts_v1 q JOIN attempts a ON a.request = q.request"""
            ).fetchall()
            total_ceiling = sum(row[4] for row in rows)
            total_attempts = len(rows)
            case_id = request.entry.case.id
            if cohort.compact_flash:
                rows, case_id = self._compact_admission(conn, workload, request, cohort.trial_opening_approval)
            if cohort.supersedes_opening_request:
                prior = conn.execute(
                    """SELECT q.phase, q.model, q.state, q.source_family, a.ceiling, a.settled,
                              q.receipt, q.detail, w.approval, current.approval,
                              (SELECT COUNT(*) FROM qualification_attempts_v1 other
                               JOIN attempts b ON other.request = b.request WHERE b.workload = a.workload)
                       FROM qualification_attempts_v1 q JOIN attempts a ON a.request = q.request
                       JOIN workloads w ON w.identity = a.workload JOIN workloads current ON current.identity = ?
                       WHERE q.request = ?""", (workload, cohort.supersedes_opening_request)
                ).fetchone()
                if (prior is None or prior[0] != 'development' or prior[2] != 'failed'
                        or prior[7] != 'invalid_assessment' or prior[8] == prior[9] or prior[10] != 1
                        or not prior[6] or json.loads(prior[6]).get('http_status') != 200
                        or getattr(request.entry.case.reference, 'owner_approval_sha256', None) != prior[9]):
                    raise ValueError('Revised trial requires a separately approved, receipted opening stop')
                rows.remove(prior[:6])
                case_id = digest([cohort.supersedes_opening_request, case_id])
            if any(state in ('dispatching', 'received', 'ambiguous', 'failed') and settled is None
                   for _, _, state, _, _, settled in rows):
                raise ValueError('Prior qualification attempt needs replay or billing reconciliation')
            if (total_attempts if cohort.compact_flash else len(rows)) >= 72 or total_ceiling + request.ceiling > LIMIT:
                raise ValueError('Qualification request or reservation ceiling exceeded')
            if cohort.phase == 'confirmation':
                counts = Counter(model for phase, model, state, *_ in rows
                                 if phase == 'development' and state == 'accepted')
                required_models = (request.model,) if cohort.compact_flash else (
                    (cohort.confirmation_development_model,) if cohort.confirmation_development_model else MODELS)
                if any(counts[model] < 23 for model in required_models):
                    raise ValueError('Confirmation requires at least 23 accepted development responses per candidate')
                if any((phase == 'development' and family == request.entry.case.reference.source_family)
                       or (phase == 'confirmation' and model != request.model)
                       for phase, model, _, family, *_ in rows):
                    raise ValueError('Confirmation source family or selected model conflicts with prior work')
            elif any(row[0] == 'confirmation' for row in rows):
                raise ValueError('Development is closed after confirmation starts')
            phase_count = sum(phase == cohort.phase and model == request.model for phase, model, *_ in rows)
            if phase_count >= 24:
                raise ValueError('Qualification phase/model request limit exceeded')
            self.ledger._reserve(conn, budget, workload, request.request_id,
                                 activity_required=ACTIVITY, expected_ceiling=request.ceiling)
            conn.execute(
                """INSERT INTO qualification_attempts_v1
                   (request, phase, model, case_id, source_family, state) VALUES (?, ?, ?, ?, ?, 'dispatching')""",
                (request.request_id, cohort.phase, request.model, case_id,
                 request.entry.case.reference.source_family))

    @staticmethod
    def _compact_admission(conn, workload, request, opening_approval):
        approval, = conn.execute('SELECT approval FROM workloads WHERE identity = ?', (workload,)).fetchone()
        if getattr(request.entry.case.reference, 'owner_approval_sha256', None) != approval:
            raise ValueError('The compact trial needs an explicit approval bound to its workload')
        records = conn.execute(
            """SELECT q.phase, q.model, q.state, q.source_family, a.ceiling, a.settled,
                      q.receipt, q.detail, w.approval
               FROM qualification_attempts_v1 q JOIN attempts a ON a.request = q.request
               JOIN workloads w ON w.identity = a.workload"""
        )
        current = []
        opening = []
        for *row, receipt, detail, prior_approval in records:
            if prior_approval == opening_approval:
                opening.append(tuple(row))
            elif prior_approval == approval:
                current.append(tuple(row))
                continue
            state, settled = row[2], row[5]
            completed_invalid = (state == 'failed' and detail in ('invalid_assessment', 'output_token_limit')
                                 and receipt and json.loads(receipt).get('http_status') == 200)
            # Earlier terminal HTTP 200 receipts retain their full reservations.
            if settled is None and state not in ('accepted', 'truncated') and not completed_invalid:
                raise ValueError('Prior qualification attempt needs replay or billing reconciliation')
        if opening_approval and (len(opening) != 4 or any(row[:3] != (
                'development', request.model, 'accepted') for row in opening)):
            raise ValueError('Continuation requires four accepted opening receipts')
        return opening + current, digest([opening_approval or approval, request.entry.case.id])

    def _state(self, request_id):
        with self.ledger._transaction() as (conn, _):
            return conn.execute(
                f"""SELECT q.state, q.receipt, q.detail, a.settled
                   FROM {self.journal} q JOIN attempts a ON a.request = q.request
                   WHERE q.request = ?""", (request_id,)
            ).fetchone()

    def _record(self, request_id, state, receipt=None, detail=None):
        with self.ledger._transaction(write=True) as (conn, _):
            if receipt is None:
                conn.execute(f'UPDATE {self.journal} SET state = ?, detail = ? WHERE request = ?',
                             (state, detail, request_id))
            else:
                conn.execute(f'UPDATE {self.journal} SET state = ?, receipt = ?, detail = ? WHERE request = ?',
                             (state, json.dumps(receipt, allow_nan=False), detail, request_id))

    def _finish(self, request, receipt):
        try:
            response, scores, usage, request_id = _assessment(request, receipt)
        except (InferenceError, ValueError, TypeError, KeyError, AttributeError) as exc:
            error = exc.code if isinstance(exc, InferenceError) else 'invalid_assessment'
            self._record(request.request_id, 'failed', detail=error)
            return 'failed', error
        key = self.cache.archive(request.contract, response_model=Assessment, response=response,
                                 scores=scores, usage=usage, request_id=request_id,
                                 observed_revision=request.entry.expected_revision)
        self._record(request.request_id, 'accepted', detail=key)
        # The usage estimate stays in the receipt/cache. Authoritative billing
        # evidence, rather than token estimates, releases the reservation.
        return 'accepted', key

    def acknowledge_truncation(self, request):
        """Keep the full reservation for a verified terminal, unscorable response."""
        with self.ledger._transaction(write=True) as (conn, _):
            row = conn.execute(
                'SELECT state, detail, receipt FROM qualification_attempts_v1 WHERE request = ?',
                (request.request_id,)
            ).fetchone()
            if row is None or row[0] not in ('failed', 'truncated') or row[1] != 'output_token_limit':
                raise ValueError('Expected a failed output-limit receipt')
            receipt = json.loads(row[2])
            if receipt.get('http_status') != 200:
                raise ValueError('Expected a completed provider response')
            try:
                _assessment(request, receipt)
            except InferenceError as exc:
                if exc.code != 'output_token_limit':
                    raise
            else:
                raise ValueError('Receipt did not reproduce the reported truncation')
            conn.execute("UPDATE qualification_attempts_v1 SET state = 'truncated' WHERE request = ?",
                         (request.request_id,))

    def acknowledge_invalid_excerpt(self, request):
        """Mark a known, accounted-for provider response as unscorable."""
        with self.ledger._transaction(write=True) as (conn, _):
            row = conn.execute(
                'SELECT state, detail, receipt FROM qualification_attempts_v1 WHERE request = ?',
                (request.request_id,)
            ).fetchone()
            if row is None or row[0] not in ('failed', 'invalid_excerpt') or row[1] != 'invalid_assessment':
                raise ValueError('Expected a failed assessment receipt')
            receipt = json.loads(row[2])
            if receipt.get('http_status') != 200:
                raise ValueError('Expected a completed provider response')
            try:
                _assessment(request, receipt)
            except ValueError as exc:
                if str(exc) != 'Missing, foreign or duplicate answer excerpt':
                    raise
            else:
                raise ValueError('Receipt did not reproduce the reported excerpt failure')
            conn.execute("UPDATE qualification_attempts_v1 SET state = 'invalid_excerpt' WHERE request = ?",
                         (request.request_id,))

    def _run_one(self, cohort, workload, request):
        row = self._state(request.request_id)
        if row is not None:
            state, receipt, detail, _ = row
            if state == 'received' or (state == 'accepted' and self.cache.read_archive(detail) is None):
                return self._finish(request, json.loads(receipt))
            if state == 'dispatching':
                self._record(request.request_id, 'ambiguous', detail='interrupted_dispatch')
                return 'ambiguous', 'interrupted_dispatch'
            return state, detail
        self._reserve(cohort, workload, request)
        start = time.monotonic()
        try:
            response = self.send(request, cohort.project)
        except requests.RequestException:
            self._record(request.request_id, 'ambiguous', detail='transport')
            return 'ambiguous', 'transport'
        except InferenceError as exc:
            self._record(request.request_id, 'failed', detail=exc.code)
            return 'failed', exc.code
        state, receipt = _receive(response, round((time.monotonic() - start) * 1000))
        detail = receipt.get('error')
        self._record(request.request_id, state, receipt, detail)
        if state == 'received':
            return self._finish(request, receipt)
        return state, detail

    def run(self, cohort, workload, corpus_path, *, allow_one_truncation=False, reconciled_invalid_excerpt=None):
        if cohort.project != self.ledger.project:
            raise ValueError('Cohort and ledger must bind the same project')
        requests_to_run = prepare(cohort, corpus_path)
        expected = {request.request_id: request.ceiling for request in requests_to_run}
        with self.ledger._transaction() as (conn, _):
            approved = dict(conn.execute(
                """SELECT a.request, a.ceiling FROM attempts a JOIN workloads w ON w.identity = a.workload
                   WHERE w.identity = ? AND w.activity = ?""", (workload, ACTIVITY)
            ))
            if approved != expected:
                raise ValueError('Approved workload does not match the complete frozen cohort')
        results = []
        with output_lock(self.ledger.path.with_suffix('.qualification')):
            for request in requests_to_run:
                state, detail = self._run_one(cohort, workload, request)
                if (allow_one_truncation and len(results) >= 4 and detail == 'output_token_limit'
                        and all(result['state'] == 'accepted' for result in results)):
                    self.acknowledge_truncation(request)
                    state = 'truncated'
                    results.append({'request': request.request_id, 'state': state, 'detail': detail})
                    continue
                if (request.request_id == reconciled_invalid_excerpt
                        and all(result['state'] == 'accepted' for result in results)):
                    self.acknowledge_invalid_excerpt(request)
                    results.append({'request': request.request_id, 'state': 'invalid_excerpt', 'detail': detail})
                    continue
                results.append({'request': request.request_id, 'state': state, 'detail': detail})
                if state != 'accepted' and self._state(request.request_id)[3] is None:
                    break
        return {'planned': len(requests_to_run), 'results': results,
                'incomplete': len(results) != len(requests_to_run) or any(r['state'] != 'accepted' for r in results)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('inspect', 'run'))
    parser.add_argument('--cohort', type=Path, required=True)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--ledger', type=Path)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--workload')
    args = parser.parse_args(argv)
    try:
        value = json.loads(args.cohort.read_text(), object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
        cohort = Cohort.model_validate(value, strict=True)
        if args.action == 'inspect':
            prepared = prepare(cohort, args.corpus)
            report = {
                'phase': cohort.phase,
                'reserved_micro_usd': sum(p.ceiling for p in prepared),
                'requests': [
                    {'request': p.request_id, 'case': p.entry.case.id, 'model': p.model,
                     'request_sha256': p.contract.request_sha256, 'input_bound': p.entry.input_token_bound,
                     'reservation_micro_usd': p.ceiling} for p in prepared
                ],
            }
        else:
            if not args.ledger or not args.cache or not args.workload:
                raise ValueError('Run requires the reconciled ledger, private cache and approved workload ID')
            require_sha256(args.workload)
            report = Runner(ProjectBudget(args.ledger, cohort.project), JudgeCache(args.cache)).run(
                cohort, args.workload, args.corpus)
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.exit(1, f'{parser.prog}: {exc}\n')
    print(json.dumps(report, indent=2))
    return 2 if report.get('incomplete') else 0


if __name__ == '__main__':
    raise SystemExit(main())
