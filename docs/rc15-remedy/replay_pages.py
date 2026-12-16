"""Verify exact full-page exports, then reassess only the archived final packets.

This deliberately does not re-create unobserved candidates or the full-pool veto.
Use the JSON for private inspection. No inferred accuracy grades.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from rag_lab.copilot.assistant import describe
from rag_lab.copilot.bundles import quotation_edges
from rag_lab.copilot.facts import assess
from rag_lab.copilot.search import Passage
from replay import prepare


@dataclass
class Edition:
    id: str
    title: str
    edition: str
    pages: int
    missing: list
    identity: str


def digest(data):
    return sha256(data).hexdigest()


def recover(root, folder):
    # Native pages/<edition SHA-256>.json is a JSON array of physical pages.
    cache = {}
    for path in (root/'evaluation/imports').glob('P*.json'):
        meta = json.loads(path.read_bytes())
        entry = meta['entry']
        pages = json.loads((folder/(entry['edition']+'.json')).read_bytes())
        assert len(pages)==entry['pages'] and all(type(t) is str for t in pages)
        cache[entry['id']] = pages
    assert len(cache)==20 and sum(map(len,cache.values()))==452
    hashes = {name:h for h,name in (line.split('  ',1) for line in
              (root/'evaluation/FIRST.sha256').read_text().splitlines()) if name.startswith('first/')}
    records = []
    spans = 0

    def restore(item, paper):
        nonlocal spans
        page = cache[paper][item['page']-1]
        assert 0<=item['start']<item['end']<=len(page)
        text = page[item['start']:item['end']]
        assert item['text']==dict(sha256=digest(text.encode('utf-8'))), (paper,item['page'],item['start'])
        item['text'] = text
        spans += 1

    for line in (root/'analysis/first-responses.jsonl').read_text().splitlines():
        r = json.loads(line)
        a = r['answer']
        for p in a['passages']:
            restore(p,p['paper'])
        for f in a['fields']:
            for lead in f['leads']:
                restore(lead,f['paper'])
            for group in f['evidence_sets']:
                for lead in group:
                    restore(lead,f['paper'])
        key = 'first/'+r['request']['id']+'-'+r['request']['policy']+'.json'
        assert digest(json.dumps(r,ensure_ascii=False).encode())==hashes.pop(key),key
        records.append(r)
    assert not hashes and len(records)==800 and spans==4783
    return records,cache


def reassess(a, cache):
    req = prepare(a['papers'],a['question'])
    titles = {p['id']:p['title'] for p in a['papers']}
    passages = []
    for p in a['passages']:
        page = cache[p['paper']][p['page']-1]
        edges = quotation_edges(page,p['start'],p['end'],first_page=p['page']==1)
        passages.append(Passage(p['id'],p['paper'],titles[p['paper']],p['edition'],p['page'],
                                p['start'],p['end'],p['text'],edges))
    rows = assess(req,passages)
    trace = dict(backend=a['backend'],policy=a['policy'],routing=a['routing'],action='fixed packets',
                 stop='diagnostic',context_sha256=a['context_sha256'],context_wordpieces=a['wordpieces'],
                 lookups=[dict(requested=a['requested'])])
    result = SimpleNamespace(request=req,passages=passages,trace=trace,notice=None)
    report = describe(result,rows,[Edition(**p) for p in a['papers']],'local')
    return {k:report[k] for k in ('fields','comparison','comparison_decision','unresolved')}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('pages',type=Path)
    ap.add_argument('private_output',type=Path)
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError('Run without -O to enforce integrity checks')
    data,cache = recover(args.root,args.pages)
    print('Verified 800 responses and 4,781 primary span hashes plus 2 repeated evidence spans.',flush=True)
    counters = defaultdict(Counter)
    with args.private_output.open('x',encoding='utf8') as out:
        for r in data:
            request,a = r['request'],r['answer']
            result = reassess(a,cache)
            c = counters[request['policy']]
            c['questions'] += 1
            c.update(f['support'] for f in result['fields'])
            c['all_fields_value'] += bool(result['fields'] and not result['unresolved'])
            c['same_status_sequence'] += ([f['support'] for f in result['fields']]==
                                          [f['support'] for f in a['fields']])
            out.write(json.dumps(dict(request=request,**result),ensure_ascii=False)+'\n')
    print(json.dumps(counters,indent=2,sort_keys=True))


if __name__=='__main__':
    import os
    os.umask(0o077)
    main()
