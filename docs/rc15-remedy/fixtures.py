"""Local API replay on new English fixtures. Usage: PYTHONPATH=source python fixtures.py dest.csv"""
import csv
import json
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from starlette.testclient import TestClient
from rag_lab.application.workspace import create_workspace
from rag_lab.copilot.fixture import _pdf
from rag_lab.copilot.library import Library
from rag_lab.evaluation.personal_contract import envelope, field_contract


POLICIES = ('bm25', 'select', 'refine', 'balanced-formats')


@contextmanager
def fixtures(titles):
    # This adapter accepts only the bytes generated here. Never read outside material.
    files = {title:_pdf(title, body) for title,body in titles.items()}

    def extract(pdf, command, **kw):
        data = Path(pdf).read_bytes()
        if (data not in files.values() or command[0] not in ('/usr/bin/pdftotext','/usr/bin/pdfinfo')
                or command[-1]!='-'):
            raise RuntimeError('Only the fixed, generated fixtures may be processed')
        return subprocess.run(command, input=data, capture_output=True, timeout=10, check=True,
                              env={'LC_ALL':'C','PATH':'/usr/bin'}).stdout

    with (patch('http.client.HTTPSConnection.request',side_effect=AssertionError),
          patch('rag_lab.copilot.pages.poppler',extract), tempfile.TemporaryDirectory() as t):
        lib = Library(Path(t)/'books')
        entries = [lib.add(k+'.pdf',p)[0] for k,p in files.items()]
        app = create_workspace(lib,8765,'fixture',api=True)
        with TestClient(app,base_url='http://127.0.0.1:8765',client=('127.0.0.1',22942),
                        headers={'Authorization':'Bearer fixture'}) as api:
            yield api, entries


def query(api, books, q, policy):
    ids = [p.id for p in books]
    args = dict(papers=ids,question=q,policy=policy)
    result = api.post('/v1/ask',json=dict(args,mode='hybrid',provider='gemini',model='simulation-only'))
    assert result.status_code==200,(result.text,q)
    r = result.json()
    packet = r.pop('preview',None)
    if packet:
        assert api.post('/v1/cancel',json={'token':packet['token']}).status_code==200
    a = api.post('/v1/ask',json=dict(args,mode='local')).json()
    assert all(a[k]==r[k] for k in ['fields','passages','stop','unresolved','context_sha256','comparison'])
    assert r['wordpieces']<=4000 and r['requested']<=20 and len(r['passages'])<=6
    for f in r['fields']:
        for lead in f['leads']:
            p = r['passages'][lead['ref']-1]
            assert p['paper']==f['paper'] and p['edition']==books[ids.index(f['paper'])].edition and p['page']==lead['page']
            assert p['text'][lead['start']-p['start']:lead['end']-p['start']]==lead['text']
    valid = envelope(a) and envelope(r) and all(field_contract(f,q,r['passages']) for f in r['fields'])
    return a, bool(packet), valid


OPT = 'Which optimizer did the authors use?'
PAIR = 'Which optimizer and batch size were used for fine-tuning?'
BOTH = 'Which optimizer and learning rate decay schedule did the authors use?'
SCORE = 'What single English to Italian BLEU score is shared by Table 7 and Section 5.2 for the small model?'
TABLE = 'Table 7 reports that the small model English to Italian BLEU score was 28.4.'
PROSE = 'Section 5.2 reports that the small model English to Italian BLEU score was 29.7.'
CASES = [
    ('cited method',OPT,['We used the RMSprop optimizer [14] with default settings.'],['RMSprop']),
    ('joint decay',BOTH,['We used the Lion optimizer [11] with an exponential learning rate decay of 0.6 every 80 iterations.'],['Lion','0.6 every 80 iterations']),
    ('different stages',PAIR,['For pre-training we used Adam with a batch size of 64.',
                              'For fine-tuning we used SGD with a batch size of 72.'],['SGD','72']),
    ('appendix','What batch size was used for pre-training in Appendix A.4?',
     ['Appendix A.4 reports a pre-training batch size of 84 sequences.'],['84']),
    ('activation','What was the activation function?',['We used tanh as the activation function.'],['tanh']),
    ('weight decay','What was the weight decay?',['Weight decay was 0.002.'],['0.002']),
    ('momentum','What momentum did the authors use?',['We used momentum of 0.82.'],['0.82']),
    ('epochs','How many epochs did training take?',['We trained for 28 epochs.'],['28 epochs']),
    ('iteration count','How many training iterations were used?',['We trained for 65 iterations.'],['65 iterations']),
    ('update','What was the update time?',['The update time was 9 ms per minibatch.'],['9 ms per minibatch']),
    ('warmup','How many warmup steps were used?',['We used 20 warmup steps.'],['20 warmup steps']),
    ('two owners','What optimizer was used in Juniper training and in Rowan pre-training?',
     {'Juniper':['We used Adam during training.'],'Rowan':['We used SGD during pre-training.']},['Adam','SGD']),
    ('direct control',OPT,['We used the RMSprop optimizer for fitting.'],['RMSprop']),
    ('location disagreement',SCORE,[TABLE,PROSE],'conflicting'),
    ('same metric other model',SCORE,[TABLE,PROSE.replace('small','large')],None),
    ('prior author',OPT,['Kite et al. used the Adam optimizer [14].'],None),
    ('planned',OPT,['We plan to use the Adam optimizer.'],None),
    ('retracted',OPT,['We used the Lion optimizer [8]. This result was withdrawn.'],None),
    ('unsupported group','Which optimizer was used to train all models?',['We used Adam to train one model.'],None),
    ('wrong phase',PAIR,['For pre-training we used Adam with a batch size of 96.'],None),
    ('missing order','Which optimizer was used first for Delta?',['We used RMSprop for Delta.'],None),
    ('two unaligned clauses','What was the test accuracy?',
     ['We measured a development accuracy of 77%. The test set was reserved.'],None),
    ('wrong denominator','What was the total training time?',['Training time was 5 ms per batch.'],None),
    ('two timings','Give the mean training time from Rowan Table 3 and the update time from Juniper Figure 2. Can these times rank total training speed?',
     {'Juniper':['Figure 2 reports that update time was 15 ms per minibatch.'],
      'Rowan':['Table 3 reports that mean training time was 32 s.']},'time basis'),
]


def run(dest):
    with dest.open('w') as out:
        w = csv.writer(out, lineterminator='\n')
        w.writerow(['case','expectation','policy','field_support','paper_and_heading','values','preview','contract','passed'])
        for name,question,texts,expect in CASES:
            group = texts if isinstance(texts,dict) else {'Juniper':texts}
            with fixtures(group) as (api, books):
                for policy in POLICIES:
                    a, preview, valid = query(api,books,question,policy)
                    fields = a['fields']
                    labels = {p.id:p.title for p in books}
                    values = [' '.join(' '.join(l['text'].split()) for l in f['leads'])
                              if f['state']=='value' else '' for f in fields]
                    passed = bool(fields) and valid
                    if isinstance(expect,list):
                        target = 'support'
                        passed &= len(values)==len(expect) and all(
                            key in val for key,val in zip(expect,values))
                        if name=='two owners':
                            passed &= [labels[f['paper']] for f in fields]==['Juniper','Rowan']
                    elif expect=='time basis':
                        target = expect
                        passed &= a['comparison_decision']['differences']==[expect] and not preview
                        passed &= {labels[f['paper']]:f['label'] for f in fields}=={'Juniper':'update time','Rowan':'training time'}
                    else:
                        target = expect or 'withhold'
                        passed &= not any(values) and not preview
                        passed &= all(l['role'] not in ('prior','target') for f in fields for l in f['leads'])
                        if expect:
                            passed &= len(fields)==1 and fields[0]['support']==expect and len(fields[0]['leads'])==2
                        else:
                            passed &= all(f['support']!='conflicting' for f in fields)
                    w.writerow([name,target,policy,'|'.join(f['support'] for f in fields),
                                ' | '.join(labels[f['paper']]+' / '+f['heading'] for f in fields),
                                ' | '.join(values),int(preview),int(valid),int(passed)])
                    out.flush()


if __name__=='__main__':
    run(Path(sys.argv[1]))
