"""Classify a single Gemini response without leaking bodies or free-form errors."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
import math
import re

from rag_lab.evaluation.experiment import digest
from rag_lab.evaluation.qualification import _receive
from rag_lab.llms.cloud import gemini_text, gemini_usage

from .contracts import CAPS


@dataclass(frozen=True)
class Receipt:
    state: str
    reason: str
    status: int | None = None
    retry_seconds: int = 0
    quota_scope: str | None = None
    quota_digest: str | None = None
    adjusted: int | None = None
    estimate: int | None = None
    response_sha256: str | None = None
    response_id_sha256: str | None = None
    text: str | None = None
    request: str | None = None

    def sanitized(self):
        return {k: v for k, v in vars(self).items() if k != 'text'}


def details(response):
    try:
        entries = response.json()['error']['details']
    except (KeyError, ValueError, TypeError, AttributeError):
        return []
    return [e for e in entries if isinstance(e, dict)] if isinstance(entries, list) else []


def retry_seconds(response, now):
    header = str(getattr(response, 'headers', {}).get('Retry-After', '')).strip()
    values = [0]
    if re.fullmatch('[0-9]+', header):
        values.append(int(header))
    else:
        try:
            reset = parsedate_to_datetime(header)
            if reset.tzinfo is not None:
                values.append(math.ceil(reset.astimezone(timezone.utc).timestamp() - now))
        except (ValueError, TypeError, OverflowError, OSError):
            pass
    for item in details(response):
        if item.get('@type') != 'type.googleapis.com/google.rpc.RetryInfo':
            continue
        hint = str(item.get('retryDelay', ''))
        if re.fullmatch(r'[0-9]+(?:\.[0-9]{1,9})?s', hint):
            values.append(math.ceil(float(hint[:-1])))
    return max(values)


def quota(response, model):
    violations = []
    for item in details(response):
        if item.get('@type') == 'type.googleapis.com/google.rpc.QuotaFailure':
            violations.extend(item.get('violations') or [])
    # A provider-free-text error or unknown dimension must not narrow a shared limit.
    restricted = bool(violations) and all(
        isinstance(v, dict) and isinstance(v.get('quotaDimensions'), dict)
        and v['quotaDimensions'].get('model') == model
        and v.get('scope') not in ('organization', 'project', 'shared') for v in violations)
    return ('model' if restricted else 'shared'), digest(violations)


def classify(response, call, policy, now):
    """Require an exact observed model, Standard traffic, one candidate and full usage."""
    capacity = policy.capacity(call.phase)
    if len(response.content) > 1 << 20:
        return Receipt('uncertain', 'response_size')
    state, record = _receive(response, 0)
    status = record['http_status']
    if state == 'ambiguous' or (state != 'received' and status == 200):
        return Receipt('uncertain', record['error'], status)
    if state == 'failed':
        hint = retry_seconds(response, now)
        if record['error'] == 'quota':
            scope, metric = quota(response, capacity.model)
            return Receipt('rejected', 'quota', status, hint, scope, metric)
        return Receipt('rejected', record['error'], status, hint)
    data = record['response']
    if data.get('modelVersion') != capacity.revision:
        return Receipt('uncertain', 'revision', status)
    raw = data.get('usageMetadata')
    if not isinstance(raw, dict) or raw.get('trafficType') != 'ON_DEMAND':
        return Receipt('uncertain', 'tier', status)
    fields = ('promptTokenCount', 'candidatesTokenCount', 'totalTokenCount', 'thoughtsTokenCount',
              'cachedContentTokenCount', 'toolUsePromptTokenCount')
    if (any(type(raw.get(k, 0)) is not int or raw.get(k, 0) < 0 for k in fields)
            or raw.get('toolUsePromptTokenCount') or raw.get('cachedContentTokenCount')):
        return Receipt('uncertain', 'usage', status)
    usage = gemini_usage(data)
    inputs, outputs = usage['input_tokens'], usage['output_tokens']
    cap_in, cap_out, _ = CAPS[call.phase]
    if (not 0 < inputs <= cap_in or not 0 < outputs <= cap_out
            or inputs + outputs != usage['total_tokens']):
        return Receipt('uncertain', 'usage', status)
    rid, candidates = data.get('responseId'), data.get('candidates')
    if (not isinstance(rid, str) or not rid.strip() or not isinstance(candidates, list)
            or len(candidates) != 1 or not isinstance(candidates[0], dict)):
        return Receipt('uncertain', 'malformed', status)
    stats = dict(status=status, adjusted=inputs + 5 * outputs, estimate=capacity.price(inputs, outputs),
                 response_sha256=sha256(response.content).hexdigest(), response_id_sha256=digest(rid))
    if candidates[0].get('finishReason') == 'MAX_TOKENS':
        return Receipt('truncated', 'output_limit', **stats)
    parts = candidates[0].get('content', {}).get('parts', [])
    if (candidates[0].get('finishReason') != 'STOP' or not raw.get('candidatesTokenCount') or not parts
            or any(not isinstance(part, dict) or not isinstance(part.get('text'), str)
                   or set(part) - {'text', 'thought', 'thoughtSignature'} for part in parts)):
        return Receipt('uncertain', 'incomplete', status)
    return Receipt('received', 'ok', text=gemini_text(data), **stats)
