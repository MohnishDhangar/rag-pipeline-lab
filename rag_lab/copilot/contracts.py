"""Versioned Cloud request and pricing contracts. All amounts are integer micro-USD."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation, ROUND_CEILING
from hashlib import sha256
import json
import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from rag_lab.evaluation.experiment import digest, require_sha256
from rag_lab.evaluation.jsonl_io import _invalid_constant, _unique_object
from rag_lab.evaluation.m5 import cloud_environment, request_bytes

FLASH = 'gemini-3.8-flash'
HYDROGEN = 'gemini-4-hydrogen'
ACTIVITY = {phase: f'copilot-{phase}-v1' for phase in (
    'generation', 'judge', 'interactive', 'hydrogen-trial', 'evidence-review')}
CAPS = {'generation': (4096, 3072, 'LOW'), 'judge': (8192, 4864, 'MEDIUM'),
        'evidence-review': (8192, 4864, 'MEDIUM'),
        'interactive': (4096, 3072, 'LOW'), 'hydrogen-trial': (4096, 3072, 'LOW')}


class Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, frozen=True, allow_inf_nan=False)


class Capacity(Strict):
    model: Literal['gemini-3.8-flash', 'gemini-4-hydrogen']
    revision: str = Field(min_length=1)
    # This is the local share *after* headroom for other workloads.
    adjusted_per_minute: int = Field(gt=0)
    spacing_seconds: float = Field(gt=0)
    tier_verified: bool = False
    input_rate: str
    output_rate: str
    verification_sha256: str
    hydrogen_trial_sha256: str | None = None

    @model_validator(mode='after')
    def verified(self):
        require_sha256(self.verification_sha256)
        if self.model == HYDROGEN:
            require_sha256(self.hydrogen_trial_sha256)
        if self.revision != self.model and not self.revision.startswith(self.model + '-'):
            raise ValueError('Mismatched revision')
        try:
            for price in (self.input_rate, self.output_rate):
                amount = Decimal(price)
                if not amount.is_finite() or not Decimal('0.000001') <= amount < 1_000_000:
                    raise ValueError('Invalid rate')
        except InvalidOperation as exc:
            raise ValueError('Invalid rate') from exc
        return self

    @property
    def interval(self):
        return self.spacing_seconds if self.tier_verified else max(10., self.spacing_seconds)

    def price(self, inputs, outputs):
        return int((inputs * Decimal(self.input_rate) + outputs * Decimal(self.output_rate))
                   .to_integral_value(rounding=ROUND_CEILING))


class Policy(Strict):
    """No implicit model, activity, budget, account, allocation or live approval."""
    project: str
    mode: Literal['simulation', 'approved']
    models: tuple[Capacity, ...]
    phases: tuple[str, ...] = ()
    billing_checked_at: float
    billing_valid_until: float
    credit_expires_at: float
    allowance_expires_at: float
    billing_sha256: str
    # Binds the external evidence of operator checks, data rights, scientific and release gates.
    authorization_sha256: str
    per_user: int = Field(gt=0)
    per_day: int = Field(gt=0)
    per_request: int = Field(gt=0)
    interactive_approval: str | None = None
    max_interactive_posts: int = Field(ge=0, default=0)
    max_trial_posts: int = Field(ge=0, default=0)
    max_evidence_posts: int = Field(ge=0, le=64, default=0)
    evidence_qualification_sha256: str | None = None

    @model_validator(mode='after')
    def verified(self):
        require_sha256(self.billing_sha256)
        require_sha256(self.authorization_sha256)
        if (not self.models or len({m.model for m in self.models}) != len(self.models)
                or not set(self.phases) <= ACTIVITY.keys() or len(set(self.phases)) != len(self.phases)
                or self.billing_checked_at >= self.billing_valid_until):
            raise ValueError('Invalid model, activity or verification window')
        for phase in self.phases:
            model = self.capacity(phase)
            cloud_environment(self.project, model.model, model.revision)
            if self.mode == 'approved' and not model.tier_verified:
                raise ValueError('Live use requires independently verified capacity')
        if 'interactive' in self.phases:
            require_sha256(self.interactive_approval)
            if not self.max_interactive_posts:
                raise ValueError('Missing operating allowance')
        if 'hydrogen-trial' in self.phases and not self.max_trial_posts:
            raise ValueError('No separate Hydrogen trial limit')
        if 'evidence-review' in self.phases:
            if not self.max_evidence_posts:
                raise ValueError('No separate evidence review allocation')
            if self.mode == 'approved':
                require_sha256(self.evidence_qualification_sha256)
        elif self.max_evidence_posts or self.evidence_qualification_sha256 is not None:
            raise ValueError('Evidence review disabled')
        return self

    @property
    def identity(self):
        # Preserve approved historical policy digests when review is disabled.
        excluded = set() if 'evidence-review' in self.phases else {
            'max_evidence_posts', 'evidence_qualification_sha256'}
        return digest(self.model_dump(exclude=excluded))

    def capacity(self, phase):
        if phase not in self.phases or phase not in CAPS:
            raise ValueError('Activity disabled')
        key = HYDROGEN if phase == 'hydrogen-trial' else FLASH
        for model in self.models:
            if model.model == key:
                return model
        raise ValueError('Model unavailable')

    def posts(self, phase):
        return {'interactive': self.max_interactive_posts,
                'evidence-review': self.max_evidence_posts,
                'hydrogen-trial': self.max_trial_posts}.get(phase, 64)

    def valid_at(self, timestamp):
        return (math.isfinite(timestamp) and self.billing_checked_at <= timestamp <
                min(self.billing_valid_until, self.credit_expires_at, self.allowance_expires_at))


@dataclass(frozen=True)
class FrozenCall:
    """Body and raw credentials never enter the scheduler tables."""
    attempt: str
    phase: str
    principal_hash: str
    authority: str
    policy: str
    environment: str
    body: bytes
    prompt_tokens: int
    framing: int
    ceiling: int
    adjusted: int

    @property
    def body_sha256(self):
        return sha256(self.body).hexdigest()

    @property
    def identity(self):
        return digest({**asdict(self), 'body': self.body_sha256})

    def check(self, policy):
        require_sha256(self.principal_hash)
        require_sha256(self.authority)
        item = json.loads(self.body, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
        if self != freeze_call(policy, self.phase, self.attempt, item, self.prompt_tokens,
                              principal_hash=self.principal_hash, authority=self.authority):
            raise ValueError('Call differs from the approved contract')


def freeze_call(policy, phase, attempt, body, prompt_tokens, *, principal_hash, authority):
    capacity = policy.capacity(phase)
    inputs, outputs, level = CAPS[phase]
    if (not isinstance(attempt, str) or not attempt.strip() or len(attempt) > 128
            or type(prompt_tokens) is not int or prompt_tokens <= 0):
        raise ValueError('Missing attempt ID or verified prompt count')
    require_sha256(principal_hash)
    require_sha256(authority)
    if authority != policy.authorization_sha256:
        raise ValueError('Permission record changed')
    config = body.get('generationConfig', {})
    if (set(body) != {'contents', 'systemInstruction', 'generationConfig'}
            or set(config) != {'maxOutputTokens', 'thinkingConfig', 'responseMimeType', 'responseJsonSchema'}
            or config.get('maxOutputTokens') != outputs or type(config.get('maxOutputTokens')) is not int
            or config.get('thinkingConfig') != {'thinkingLevel': level, 'includeThoughts': False}
            or config.get('responseMimeType') != 'application/json'
            or not isinstance(config.get('responseJsonSchema'), dict)):
        raise ValueError('Unexpected generation, toolkit or sampling contract')
    messages = body['contents']
    if (not isinstance(messages, list) or len(messages) != 1 or set(messages[0]) != {'role', 'parts'}
            or messages[0]['role'] != 'user' or set(body['systemInstruction']) != {'parts'}):
        raise ValueError('Expected a single text-only turn')
    for row in (messages[0], body['systemInstruction']):
        if (len(row['parts']) != 1 or set(row['parts'][0]) != {'text'}
                or not isinstance(row['parts'][0]['text'], str) or not row['parts'][0]['text'].strip()):
            raise ValueError('Invalid text input')
    if phase == 'judge':
        from rag_lab.evaluation.judge_v2 import (CompactAssessment, SYSTEM, SHORT_QUOTE_INSTRUCTION,
            FACET_GRADE_INSTRUCTION, REFERENCE_COMPARISON_INSTRUCTION)
        instructions = '\n'.join((SYSTEM, SHORT_QUOTE_INSTRUCTION, FACET_GRADE_INSTRUCTION,
                                   REFERENCE_COMPARISON_INSTRUCTION))
        schema = CompactAssessment.model_json_schema()
    elif phase == 'evidence-review':
        from rag_lab.evaluation.evidence_review import Assessment, Packet, SYSTEM, decode
        Packet.model_validate(decode(messages[0]['parts'][0]['text']))
        instructions, schema = SYSTEM, Assessment.model_json_schema()
    else:
        from .answers import INSTRUCTIONS, ProposedAnswer
        instructions, schema = INSTRUCTIONS, ProposedAnswer.model_json_schema()
    if (config['responseJsonSchema'] != schema
            or body['systemInstruction']['parts'][0]['text'] != instructions):
        raise ValueError('Changed prompt or schema requires requalification')
    framing = len(json.dumps(config, ensure_ascii=False).encode()) + 256
    if prompt_tokens + framing > inputs:
        raise ValueError('Input exceeds the frozen allowance including framing')
    env = cloud_environment(policy.project, capacity.model, capacity.revision)
    return FrozenCall(attempt, phase, principal_hash, authority, policy.identity, digest(env),
                      request_bytes(body), prompt_tokens, framing, capacity.price(inputs, outputs),
                      inputs + 5 * outputs)


def preflight(policy, phase, attempt, body, *, principal, authorization, counter):
    """Count only validated bytes. An approved counter must use the same durable authority."""
    if not isinstance(principal, str) or not principal.strip():
        raise ValueError('Missing authorized principal')
    role = policy.capacity(phase)
    # Reject unexpected tools, schema changes and model switches locally before
    # even an explicitly authorized counter receives data.
    initial = freeze_call(policy, phase, attempt, body, 1, principal_hash=digest(principal),
                          authority=authorization)
    raw = initial.body
    if policy.mode == 'approved':
        from .dispatch import StandardCloud
        if type(counter) is not StandardCloud or counter.authority.policy != policy:
            raise ValueError('Expected the authorized project counter')
        audit = counter.count(initial)
    else:
        audit = counter(raw, role.model, role.revision)
    if (audit.get('sha256') != sha256(raw).hexdigest() or audit.get('mode') != policy.mode
            or audit.get('model') != role.model or audit.get('revision') != role.revision):
        raise ValueError('Unbound token count')
    return freeze_call(policy, phase, attempt, json.loads(raw), audit['tokens'],
                       principal_hash=digest(principal), authority=authorization)


def quote(policy, calls):
    calls = tuple(calls)
    if (not calls or len({r.attempt for r in calls}) != len(calls)
            or len({r.phase for r in calls}) != 1 or len(calls) > policy.posts(calls[0].phase)):
        raise ValueError('Quote one bounded phase with unique attempt IDs')
    for row in calls:
        row.check(policy)
    return dict(schema='copilot-quote-v1', policy=policy.identity, phase=calls[0].phase,
                requests=[c.identity for c in calls], gross_micro_usd=sum(c.ceiling for c in calls),
                posts=len(calls), mode=policy.mode)


@dataclass(frozen=True)
class Approval:
    quote_sha256: str
    evidence_sha256: str
    expires: float
    mode: str
