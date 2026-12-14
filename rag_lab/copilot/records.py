"""Portable, unsigned source records for the operator. No network or answer model."""
from __future__ import annotations

from dataclasses import asdict
import json
import os

from rag_lab.copilot.local_modes import RECORD_BACKENDS, RECORD_WINDOWS
from rag_lab.copilot.bundles import active_root, read
from rag_lab.copilot.reading import _pieces, guide
from rag_lab.copilot.scope import Query
from rag_lab.copilot.search import Search, sha
from rag_lab.evaluation.experiment import digest
from rag_lab.knowledge.citations import format_context

SCHEMA = 'rag-source-record-v1'
KEYS = {'schema', 'bundle', 'backend', 'question', 'passages', 'highlights', 'context_sha256',
        'context_wordpieces', 'checksum'}


def _source(p):
    fields = asdict(p)
    del fields['quotation_edges']
    return fields


def make_record(engine, result):
    """Only a displayed result is eligible. Keep retrieval internals out of exports."""
    if not result.passages or result.request.unresolved_scope:
        raise ValueError('Search before saving a source record.')
    record = dict(schema=SCHEMA, bundle=result.trace['bundle'], backend=result.trace['backend'],
                  question=result.request.question, passages=[_source(p) for p in result.passages],
                  highlights=[asdict(h) for h in dict.fromkeys(h for item in guide(result) for h in item.leads)],
                  context_sha256=result.trace['context_sha256'], context_wordpieces=result.trace['context_wordpieces'])
    record['checksum'] = digest(record)
    verify_record(engine, record)
    return record


def verify_record(engine, record):
    """Verify against local source bytes, even if a checksum has been recomputed."""
    try:
        if (not isinstance(record, dict) or record.keys() != KEYS or record['schema'] != SCHEMA
                or record['bundle'] != engine.record['identity'] or record['backend'] not in RECORD_BACKENDS
                or not isinstance(record['passages'], list) or not 1 <= len(record['passages']) <= 6
                or not isinstance(record['highlights'], list)
                or record['checksum'] != digest({k: v for k, v in record.items() if k != 'checksum'})):
            raise ValueError()
        Query(question=record['question'])
        ids = [p['id'] for p in record['passages']]
        if len(set(ids)) != len(ids):
            raise ValueError()
        checked, possible = set(), set()
        for given in record['passages']:
            p = engine.passage(given['id'])
            if digest(_source(p)) != digest(given):
                raise ValueError()
            if p.edition not in checked:
                engine.pdf_path(p.edition)
                checked.add(p.edition)
            engine.page(p)
            possible.update(digest(asdict(h)) for h, _ in _pieces(p))
        for h in record['highlights']:
            possible.remove(digest(h))
        context = '\n\n'.join(format_context(engine.docs[key]) for key in ids)
        cost = engine.count(context)
        if (sha(context) != record['context_sha256'] or type(record['context_wordpieces']) is not int
                or cost != record['context_wordpieces'] or cost > 4000):
            raise ValueError()
        return dict(verified_passages=len(ids), verified_highlights=len(record['highlights']),
                    verified_editions=len(checked), context_sha256=sha(context),
                    scientific_support='not assessed', authorship='unsigned',
                    ranking_and_question='not authenticated')
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, RecursionError):
        raise ValueError('Record does not match the verified source collection.') from None


def verify_file(store, path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 2_000_000:
        raise ValueError('Choose a local source record of at most 2 MB.')
    try:
        data = read(path)
    except (ValueError, RecursionError):
        raise ValueError('Invalid source record.') from None
    root, identity = active_root(store)
    windows = isinstance(data, dict) and data.get('backend') in RECORD_WINDOWS
    engine = Search(root, 'bm25-windows' if windows else 'bm25', expected=identity)
    summary = verify_record(engine, data)
    if active_root(store) != (root, identity):
        raise ValueError('Active collection changed during verification.')
    return summary


def save_record(path, record):
    with open(path, 'x', encoding='utf-8',
              opener=lambda name, flags: os.open(name, flags | os.O_NOFOLLOW, 0o600)) as f:
        json.dump(record, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
