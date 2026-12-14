"""Local-only synthetic capacity fixtures. No import of an SDK or account settings."""
from __future__ import annotations

from collections import deque
from hashlib import sha256
import json
from secrets import token_hex

from rag_lab.evaluation.experiment import digest
from rag_lab.evaluation.project_budget import ProjectBudget

from .admission import Authority
from .contracts import ACTIVITY, Approval, Capacity, FLASH, HYDROGEN, Policy, preflight, quote


class Clock:
    def __init__(self, now=1_800_000_000.0):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class Reply:
    def __init__(self, status=200, data=None, *, retry_after=None):
        self.status_code = status
        self.headers = {'Retry-After': str(retry_after)} if retry_after is not None else {}
        self.content = json.dumps(data or {}).encode()

    def json(self):
        return json.loads(self.content)


def success(text='{"cells":[]}', *, model=FLASH, finish='STOP', identity=None, inputs=80,
            outputs=20, thoughts=10):
    return Reply(data=dict(modelVersion=model, responseId=identity or token_hex(12),
        usageMetadata=dict(trafficType='ON_DEMAND', promptTokenCount=inputs,
                           candidatesTokenCount=outputs, thoughtsTokenCount=thoughts,
                           totalTokenCount=inputs + outputs + thoughts),
        candidates=[dict(finishReason=finish, content=dict(parts=[dict(text=text)]))]))


class Simulated:
    mode = 'simulation'

    def __init__(self, *replies):
        self.replies = deque(replies)
        self.sent = []

    def count(self, raw, model, revision):
        # A synthetic token-count callback, never authoritative for a live body.
        return dict(sha256=sha256(raw).hexdigest(), model=model, revision=revision, mode=self.mode,
                    tokens=max(1, len(raw) // 4))

    def send(self, env, call, timeout):
        self.sent.append(call.identity)
        response = self.replies.popleft()
        if isinstance(response, BaseException):
            raise response
        return response


def mock_policy(clock, *, hydrogen=False, adjusted=200_000, **overrides):
    def capacity(model):
        return Capacity(model=model, revision=model, adjusted_per_minute=adjusted,
                        spacing_seconds=1., input_rate='1.50', output_rate='7.50',
                        verification_sha256=digest('synthetic-capacity'),
                        hydrogen_trial_sha256=digest('synthetic-trial') if model == HYDROGEN else None)
    values = dict(project='synthetic-copilot', mode='simulation',
                  models=tuple(capacity(m) for m in ([FLASH, HYDROGEN] if hydrogen else [FLASH])),
                  phases=('generation', 'judge', 'interactive') + (('hydrogen-trial',) if hydrogen else ()),
                  billing_checked_at=clock(), billing_valid_until=clock()+86_400,
                  credit_expires_at=clock()+172_800, allowance_expires_at=clock()+172_800,
                  billing_sha256=digest('simulated-billing'), authorization_sha256=digest('synthetic-permissions'),
                  per_user=10_000_000, per_day=20_000_000, per_request=50_000,
                  interactive_approval=digest('synthetic-operations'), max_interactive_posts=100,
                  max_trial_posts=4 if hydrogen else 0)
    return Policy(**{**values, **overrides})


def temporary_authority(directory, policy, clock, *, ceiling=30_000_000, carried=0, allocations=None):
    if policy.mode != 'simulation' or policy.project != 'synthetic-copilot':
        raise ValueError('Synthetic projects only')
    activities = {ACTIVITY[p]: (allocations or {}).get(p, 5_000_000) for p in policy.phases}
    # Exclusive creation in a fresh test directory. Never open an existing study or ledger.
    ledger = ProjectBudget.initialize(directory / 'simulation-only.sqlite', policy.project,
        ceiling=ceiling, activities=activities, carried_settled=0, carried_reserved=carried,
        reconciliation=digest('synthetic-reconciliation'))
    service = Authority(ledger, policy, clock=clock, jitter=lambda: .25)
    service.install()
    return service


def fixture_call(policy, attempt, body, *, phase='generation', principal='synthetic'):
    return preflight(policy, phase, attempt, body, principal=principal,
                     authorization=policy.authorization_sha256, counter=Simulated().count)


def enqueue(authority, calls):
    policy = authority.policy
    if policy.mode != 'simulation':
        raise ValueError('No live approvals')
    manifest = quote(policy, calls)
    proof = policy.interactive_approval if calls[0].phase == 'interactive' else digest('synthetic-quote')
    return authority.enqueue(calls, Approval(digest(manifest), proof, policy.allowance_expires_at, policy.mode))
