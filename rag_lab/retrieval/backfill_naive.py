"""Explicit offline migration of historical naive/ColBERT answer rows.

Importing this module has no filesystem side effects. Preserve the original input.
"""
import argparse
from pathlib import Path
from rag_lab.evaluation.jsonl_io import read_jsonl
from rag_lab.utils import append_jsonl


def migrate(source, destination):
    if Path(source).resolve() == Path(destination).resolve():
        raise ValueError('Source and destination must differ')
    rows = read_jsonl(source)
    existing = {(r.get('strategy'), r.get('backend'), r.get('id')) for r in read_jsonl(destination)}
    count = 0
    for row in rows:
        backend = {'naive': 'dense', 'colbert': 'colbert'}.get(row.get('strategy'))
        key = ('naive', backend, row.get('id'))
        if backend is None or not row.get('answer') or key in existing:
            continue
        append_jsonl(destination, {**row, 'strategy': 'naive', 'backend': backend,
                                   'migration': 'historical-backend-schema-v1'})
        existing.add(key)
        count += 1
    return count


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--destination', type=Path, required=True)
    a = p.parse_args()
    print('Migrated rows:', migrate(a.source, a.destination))


if __name__ == '__main__':
    main()
