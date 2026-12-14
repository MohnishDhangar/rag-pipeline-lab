"""Dispatch a frozen historical v2 study with the shared budget and receipt checks."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
from types import SimpleNamespace

from .qualification import Runner, _send
from .spend import output_lock

ACTIVITY = 'historical_evaluation'
ACCOUNTED_ASSESSMENT_ERRORS = {
    'invalid_assessment', 'output_token_limit', 'incomplete_response', 'empty_response',
}
_JOURNAL = """
CREATE TABLE IF NOT EXISTS historical_judge_attempts_v1 (
    request TEXT PRIMARY KEY REFERENCES attempts(request),
    state TEXT NOT NULL,
    receipt TEXT,
    detail TEXT
)
"""


class HistoricalRunner(Runner):
    journal = 'historical_judge_attempts_v1'

    def __init__(self, ledger, cache, *, send=_send):
        self.ledger = ledger
        self.cache = cache
        self.send = send
        with ledger._transaction(write=True) as (conn, _):
            conn.execute(_JOURNAL)

    def _reserve(self, cohort, workload, request):
        with self.ledger._transaction(write=True) as (conn, budget):
            self.ledger._reserve(conn, budget, workload, request.request_id,
                                 activity_required=ACTIVITY, expected_ceiling=request.ceiling)
            conn.execute(f"INSERT INTO {self.journal} (request, state) VALUES (?, 'dispatching')",
                         (request.request_id,))

    def _may_continue(self, request, result):
        state, detail = result
        if state == 'accepted':
            _, recorded, _, _ = self._state(request.request_id)
            return json.loads(recorded)['response']['modelVersion'] == request.model
        _, recorded, _, settled = self._state(request.request_id)
        if settled is not None and detail in ('capacity', 'transport', 'ambiguous_http', 'interrupted_dispatch'):
            return True
        if not recorded or detail not in ACCOUNTED_ASSESSMENT_ERRORS:
            return False
        receipt = json.loads(recorded)
        response = receipt.get('response', {})
        usage = response.get('usageMetadata', {})
        fields = [usage.get(key, 0) for key in ('promptTokenCount', 'candidatesTokenCount', 'thoughtsTokenCount')]
        if any(type(n) is not int or n < 0 for n in fields):
            return False
        prompt, candidate, thinking = fields
        cached = usage.get('cachedContentTokenCount', 0)
        return (receipt['http_status'] == 200 and response.get('modelVersion') == request.model
                and isinstance(response.get('responseId'), str) and bool(response['responseId'].strip())
                and usage.get('trafficType') == 'ON_DEMAND' and 0 < prompt <= request.entry.input_token_bound
                and candidate + thinking <= request.output_tokens
                and type(cached) is int and 0 <= cached <= prompt and usage.get('toolUsePromptTokenCount', 0) == 0
                and type(usage.get('totalTokenCount')) is int and usage['totalTokenCount'] == sum(fields))

    def run_requests(self, requests_to_run, workload, *, workers=6, on_complete=None):
        """Validate the full workload, then send only unused requests in bounded order."""
        requests_to_run = list(requests_to_run)
        expected = {req.request_id: req.ceiling for req in requests_to_run}
        if not requests_to_run or len(expected) != len(requests_to_run) or not 1 <= workers <= 6:
            raise ValueError('Expected unique historical requests and at most six workers')
        with self.ledger._transaction() as (conn, _):
            approved = dict(conn.execute(
                """SELECT a.request, a.ceiling FROM attempts a JOIN workloads w ON w.identity = a.workload
                   WHERE w.identity = ? AND w.activity = ?""", (workload, ACTIVITY)
            ))
        if approved != expected:
            raise ValueError('Historical workload differs from the approved request identities')

        cohort = SimpleNamespace(project=self.ledger.project)
        results = {}
        def run_one(req):
            return self._run_one(cohort, workload, req)

        def completed(req, result):
            results[req.request_id] = result
            if on_complete is not None:
                on_complete(len(results), req, result)
            return self._may_continue(req, result)

        with output_lock(self.ledger.path.with_suffix('.qualification')):
            # Recheck the opening calls one at a time, then bound the in-flight work.
            stopped = False
            for req in requests_to_run[:4]:
                if not completed(req, run_one(req)):
                    stopped = True
                    break
            if not stopped:
                # Inspect saved stop states before starting any fresh work after a crash.
                remaining = []
                for req in requests_to_run[4:]:
                    if self._state(req.request_id) is None:
                        remaining.append(req)
                    elif not completed(req, run_one(req)):
                        stopped = True
                if not stopped:
                    with ThreadPoolExecutor(max_workers=workers) as executor:
                        pending_requests = iter(remaining)
                        in_flight = {}

                        def dispatch_next():
                            req = next(pending_requests, None)
                            if req is not None:
                                in_flight[executor.submit(run_one, req)] = req

                        for _ in range(workers):
                            dispatch_next()
                        while in_flight:
                            done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                            for future in done:
                                req = in_flight.pop(future)
                                if not completed(req, future.result()):
                                    stopped = True
                            if not stopped:
                                for _ in done:
                                    dispatch_next()
        return {
            'planned': len(requests_to_run),
            'stopped': stopped,
            'results': [
                dict(request=req.request_id, state=results[req.request_id][0], detail=results[req.request_id][1])
                for req in requests_to_run if req.request_id in results
            ],
        }
