"""Independent structural cross-check of first responses and supplied review decisions."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

root = Path(sys.argv[1])
def rows(name):
    with (root/'evaluation'/name).open(encoding='utf8') as f:
        return list(csv.DictReader(f))

raw = {}
for line in (root/'analysis/first-responses.jsonl').read_text().splitlines():
    record = json.loads(line)
    request = record['request']
    key = request['policy'], request['id']
    assert key not in raw
    raw[key] = record['answer']
scores = rows('scores.csv')
assert len(scores)==len(raw)==800
out = {}
for policy in sorted({p for p,_ in raw}):
    counts = Counter()
    for r in scores:
        if r['policy']!=policy:
            continue
        a = raw.pop((policy,r['id']))
        fields, passages = a['fields'], a['passages']
        statuses = Counter(f['support'] for f in fields)
        assert a['question']==r['question'] and a['disposition']==r['disposition']
        assert int(r['rows'])==len(fields) and int(r['passages'])==len(passages)
        assert all(statuses[k]==int(r[k]) for k in ('missing','partial','ambiguous','conflicting'))
        assert a['requested']==int(r['positions']) and a['wordpieces']==int(r['wordpieces'])
        assert int(r['any_unparsed'])==any(f['requirement']['unparsed'] for f in fields)
        assert bool(int(r['fully_unparsed']))==(bool(fields) and all(f['requirement']['unparsed'] for f in fields))
        counts['questions'] += 1
        counts['supported_fields'] += statuses['supported']
        counts['all_lines_but_nothing_recognized'] += int(r['fully_unparsed'])*int(r['all_lines'])
        counts['all_lines_answerable'] += int(r['answerable'])*int(r['all_lines'])
        counts['all_lines_fully_recognized_no_value'] += int(r['all_lines'])*int(r['recognized_all'])*(statuses['supported']==0)
        counts['over_budget'] += a['requested']>20 or len(passages)>6 or a['wordpieces']>4000
        for f in fields:
            for lead in f['leads']:
                p = passages[lead['ref']-1]
                assert (f['paper'],f['requirement']['edition'],lead['page'])==(p['paper'],p['edition'],p['page'])
                assert p['start']<=lead['start']<lead['end']<=p['end']
        for k in ('answerable','facts','recovered','complete','withhold','no_value_on_negative','justified',
                  'critical','false_attribution','false_characterization','requested_conclusion','conclusion_supplied',
                  'any_unparsed','fully_unparsed','scope_clarify','empty','rows','missing','partial','ambiguous',
                  'conflicting','all_pages','all_locators','all_lines','citations','passages','no_direct_match'):
            counts[k] += int(r[k])
    assert counts['questions']==200
    out[policy] = counts
assert not raw
opinions = list(json.loads((root/'evaluation/opinions.json').read_text()).values())
controls = rows('judge-controls.csv')
out['judge'] = dict(projections=len(opinions), invalid=sum(v['preregistered']=='invalid' for v in opinions),
                    suspect=sum(not v['encoding_ok'] and v['preregistered']!='invalid' for v in opinions),
                    controls=len(controls), correct=sum(int(r['match']) for r in controls))
print(json.dumps(out,indent=2,sort_keys=True))
