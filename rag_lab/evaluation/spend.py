"""Durable local estimates for a benchmark. Cloud billing remains authoritative."""
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation, ROUND_CEILING
import json
import os
from pathlib import Path
from uuid import uuid4

from rag_lab.llms.gpt_adapter import InferenceError


# Global text rates in USD per million tokens, numerically equal to µUSD/token.
RATES = {('gemini-3.5-flash-lite', 'flex'): ('0.15', '1.25'),
         ('gemini-3.5-flash-lite', 'standard'): ('0.30', '2.50'),
         ('gemini-4-hydrogen', 'batch'): ('0.75', '3.75')}


def _nonnegative_integer(value):
    return type(value) is int and value >= 0


def estimate(model, tier, input_tokens, output_tokens):
    if not all(_nonnegative_integer(value) for value in (input_tokens, output_tokens)):
        raise ValueError('Token counts must be nonnegative integers')
    try:
        input_rate, output_rate = RATES[model, tier]
    except KeyError:
        raise ValueError(f'No benchmark price configured for {model} on {tier}') from None
    amount = input_tokens * Decimal(input_rate) + output_tokens * Decimal(output_rate)
    return int(amount.to_integral_value(rounding=ROUND_CEILING))


def request_estimate(model, tier, request):
    # Serialized UTF-8 length plus framing is a deliberately conservative proxy.
    prompt_bytes = len(json.dumps(request, ensure_ascii=False).encode('utf-8'))
    return estimate(model, tier, prompt_bytes + 64, request['generationConfig']['maxOutputTokens'])


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    try:
        with temp.open('x', encoding='utf-8') as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


@contextmanager
def output_lock(path):
    try:
        import fcntl
    except ImportError:
        raise ValueError('Benchmark checkpoint locking currently requires a POSIX environment') from None

    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(path.name + '.lock').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f'Another process is operating on {path}') from None
        yield


class BenchmarkSpend:
    def __init__(self, generation, max_usd):
        try:
            limit = Decimal(str(max_usd))
            if not limit.is_finite() or limit < Decimal('0.000001'):
                raise ValueError
        except (InvalidOperation, ValueError):
            raise ValueError('Supply a positive --max-estimated-usd for live Cloud benchmark work') from None
        self.limit = int(limit * 1_000_000)
        generation = Path(generation)
        self.path = generation.with_name(generation.name + '.spend.json')

    def _read(self):
        if not self.path.exists():
            return {'schema': 'benchmark-estimates-v1', 'charges': {}}
        data = json.loads(self.path.read_text())
        if data.get('schema') != 'benchmark-estimates-v1':
            raise ValueError('Unsupported benchmark spend ledger')
        charges = data.get('charges')
        if not isinstance(charges, dict) or not all(_nonnegative_integer(cost) for cost in charges.values()):
            raise ValueError('Invalid charge in benchmark spend ledger')
        return data

    def reserve(self, micro_usd, *, key=None, reuse=False):
        if not _nonnegative_integer(micro_usd):
            raise ValueError('Reservation must be a nonnegative integer in microdollars')
        key = key or uuid4().hex
        with output_lock(self.path):
            data = self._read()
            charges = data['charges']
            if key in charges:
                if reuse and charges[key] == micro_usd and sum(charges.values()) <= self.limit:
                    return key
                raise ValueError(f'Potential Cloud spend is already reserved for {key}')
            if sum(charges.values()) + micro_usd > self.limit:
                raise InferenceError('Local Cloud benchmark estimate would exceed the authorized ceiling',
                                     code='estimated_budget_exceeded')
            charges[key] = micro_usd
            atomic_json(self.path, data)
        return key

    def available(self):
        return max(0, self.limit - sum(self._read()['charges'].values()))

    def settle(self, key, micro_usd):
        if not _nonnegative_integer(micro_usd):
            raise ValueError('Settlement must be a nonnegative integer in microdollars')
        with output_lock(self.path):
            data = self._read()
            if key not in data['charges']:
                raise ValueError('Missing Cloud spend reservation')
            data['charges'][key] = micro_usd
            atomic_json(self.path, data)

    def release(self, key):
        with output_lock(self.path):
            data = self._read()
            if key in data['charges']:
                del data['charges'][key]
                atomic_json(self.path, data)
