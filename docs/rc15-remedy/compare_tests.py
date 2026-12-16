"""Compare pytest JUnit XML by exact node instead of relying on totals."""
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET


def read(path):
    records = {}
    for c in ET.parse(path).iter('testcase'):
        name = c.get('classname')+'::'+c.get('name')
        if name in records:
            raise ValueError('Nonunique test '+name)
        status = next((child.tag for child in c if child.tag in ('failure','error','skipped')),'pass')
        records[name] = status
    return records


def compare(before, after):
    baseline, patched = read(before), read(after)
    return dict(before=Counter(baseline.values()),after=Counter(patched.values()),
                changed={k:[v,patched.get(k)] for k,v in baseline.items() if patched.get(k)!=v},
                added=Counter(v for k,v in patched.items() if k not in baseline))


if __name__=='__main__':
    a,b,c,d = sys.argv[1:]
    result = dict(full=compare(a,b), synthetic_existing=compare(c,d),
                  python=sys.version.split()[0], packages={k:version(k) for k in
                  ('pytest','pydantic','httpx','langchain-core','starlette','tokenizers','uvicorn')})
    print(json.dumps(result,indent=2,sort_keys=True))
