"""JSONL checkpoint reader with no model, network or OAuth dependencies."""
import json
from pathlib import Path


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON field')
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f'Invalid JSON constant {value}')


def read_jsonl(path):
    if not Path(path).exists():
        return []
    rows=[]
    for number,line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(),1):
        if line.strip():
            try:
                rows.append(json.loads(line, object_pairs_hook=_unique_object, parse_constant=_invalid_constant))
            except ValueError as exc:
                raise ValueError(f"Malformed JSONL at {path}:{number}; repair the interrupted record before resuming") from exc
            if not isinstance(rows[-1],dict):
                raise ValueError(f"Expected JSON object at {path}:{number}")
    return rows
