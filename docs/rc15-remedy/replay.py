"""Rebuild the live Collection.prepare inputs without loading papers or gold answers."""
import csv
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from rag_lab.copilot.science_search import Collection, PaperRegistry
from rag_lab.evaluation.personal_contract import _location


def prepare(papers, question):
    collection = Collection.__new__(Collection)
    collection.entries = {p['id']: SimpleNamespace(**p) for p in papers}
    collection.editions = {p['id']: p['edition'] for p in papers}
    collection.registry = PaperRegistry([dict(short_id=p['id'], file=p['id']+'.pdf', aliases=[p['title']]) for p in papers])
    return collection.prepare(question)


def replay(path, dest, baseline):
    counts = Counter()
    rows = []
    for line in path.read_text().splitlines():
        sample = json.loads(line)
        old, raw = sample['answer'], sample['request']
        if raw['policy'] != 'bm25':
            continue
        assert [p['id'] for p in old['papers']] == raw['papers']
        req = prepare(old['papers'], raw['question'])
        fields = [json.loads(json.dumps(asdict(n))) for n in req.needs]
        expected = [f['requirement'] for f in old['fields']]
        if baseline and fields != expected:
            print(raw['id'], fields[:1], expected[:1])
            raise AssertionError('baseline drift')
        counts['same_requirements'] += fields == expected
        counts['clarify'] += bool(req.unresolved_scope)
        counts['fields'] += len(fields)
        counts['unlocated_fields'] += sum(not _location(raw['question'],n) for n in fields)
        counts['unparsed_fields'] += sum(n.unparsed for n in req.needs)
        counts['any_unparsed'] += any(n.unparsed for n in req.needs)
        counts['only_unparsed'] += bool(fields) and all(n.unparsed for n in req.needs)
        counts['all_recognized'] += bool(fields) and all(not n.unparsed for n in req.needs)
        titles = {p['id']: p['title'] for p in old['papers']}
        def summary(items):
            return ' | '.join(titles[n['paper_id']]+' / '+('?' if n['unparsed'] else '')+n['heading'] for n in items)
        rows.append((raw['id'], raw['question'], summary(expected), summary(fields), int(fields != expected)))
    assert len(rows) == len({r[0] for r in rows}) == 200
    with dest.open('w') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['id','question','archived','replayed','requirement_changed'])
        w.writerows(sorted(rows))
    print(json.dumps(counts, indent=2, sort_keys=True))


if __name__ == '__main__':
    replay(Path(sys.argv[1])/'analysis/first-responses.jsonl', Path(sys.argv[2]), '--baseline' in sys.argv)
