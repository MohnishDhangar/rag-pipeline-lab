"""Shared measured quality/cost objective for router training and reporting."""
import math
from .identity import row_fingerprint, RUBRIC_VERSION


def score_index(scores):
    result = {}
    for row in scores:
        if row.get('judge_version') != RUBRIC_VERSION:
            continue
        key = (row.get('id'), row.get('backend'), row.get('strategy'), row.get('input_fingerprint'))
        if not key[-1]:
            continue
        if key in result:
            raise ValueError(f'Duplicate judge score: {key}')
        result[key] = row
    return result


def linked_score(row, index):
    return index.get((row.get('id'), row.get('backend'), row.get('strategy'), row_fingerprint(row)))


def utility(row, quality, *, lambda_calls=0.025, lambda_seconds=0.0):
    calls = (row.get('trace') or {}).get('gpt_requests')
    if isinstance(calls, bool) or not isinstance(calls, (int, float)) or not math.isfinite(calls) or calls < 0:
        raise ValueError('Measured gpt_requests required for utility')
    latency = row.get('latency_ms')
    if lambda_seconds and (not isinstance(latency, (int, float)) or not math.isfinite(latency) or latency < 0):
        raise ValueError('Measured latency_ms required for latency penalty')
    if isinstance(quality, bool) or not isinstance(quality, (int, float)) or not math.isfinite(quality) or not 0 <= quality <= 1:
        raise ValueError('Quality must be a finite score in [0, 1]')
    if not all(math.isfinite(x) and x >= 0 for x in (lambda_calls, lambda_seconds)):
        raise ValueError('Cost penalties must be finite and nonnegative')
    return quality - lambda_calls * calls - lambda_seconds * (latency or 0) / 1000
