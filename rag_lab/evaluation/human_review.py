"""Offline reference and answer review packets with hash-bound human decisions."""
import argparse
import copy
import json
import random
from pathlib import Path
from .experiment import digest, file_digest
from .jsonl_io import read_jsonl
from .identity import row_fingerprint
from .utility import score_index, linked_score
from rag_lab.core.outcomes import answered


def validate_evidence(dataset, corpus):
    by_page={}
    for row in read_jsonl(corpus):
        meta=row['metadata']
        by_page.setdefault((meta.get('paper_id'),meta.get('pdf_page_number')),[]).append(row)
    for q in dataset['questions']:
        evidence=q.get('evidence',[])
        if {e.get('paper_id') for e in evidence}!=set(q['source_documents']):
            raise ValueError(f"Evidence must cover every source: {q['id']}")
        for e in evidence:
            rows=by_page.get((e['paper_id'],e['pdf_page_number']),[])
            if not isinstance(e.get('quote'),str) or not e['quote'].strip() or not any(
                e['quote'] in r['text'] and (not e.get('source_sha256') or
                r['metadata'].get('pdf_sha256')==e['source_sha256']) for r in rows
            ):
                raise ValueError(f"Evidence quote/page/source hash does not match corpus: {q['id']}")


def reference_packet(dataset_path, corpus, output):
    data=json.loads(Path(dataset_path).read_text())
    validate_evidence(data,corpus)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    registry={p['short_id']:p for p in data['metadata']['papers']}
    decisions={'schema':'reference-review-v1','dataset_sha256':digest(data),
               'corpus_sha256':file_digest(corpus),'reviewer':'','reviewed_at':'','questions':[]}
    lines=['# Reference review before freezing', '',
           'Read the original PDF pages. Confirm the full answer, not only the short quotation anchors.',
           'No RAG answers are included. References are assistant drafts and may need correction.',
           'For each item, edit decisions.json: set all three checks to true only after review.',
           'If an answer needs correction, edit the candidate dataset, regenerate this packet into a new directory, and review the changed version.',
           'Fill in reviewer and reviewed_at. The apply command refuses missing or rejected checks.', '']
    for q in data['questions']:
        decisions['questions'].append({'id':q['id'],'reference_correct':None,
                                      'evidence_sufficient':None,'question_unambiguous':None,'notes':''})
        lines += [f"## {q['id']}", '',q['question'],'',f"Draft reference: {q['ground_truth']}",'']
        for e in q['evidence']:
            paper=registry[e['paper_id']]
            lines += [f"- {paper['title']} — PDF page {e['pdf_page_number']}; anchor: `{e['quote']}`.",
                      f"  Local PDF: `data/papers/{paper['file']}`. [Official version]({paper['source_url']})"]
        lines += ['', '- [ ] Reference is scientifically correct and appropriately limited.',
                  '- [ ] Full cited passages support every substantive reference claim.',
                  '- [ ] Question is standalone and unambiguous.', '']
    (output/'reference_review.md').write_text('\n'.join(lines)+'\n')
    (output/'decisions.json').write_text(json.dumps(decisions,indent=2)+'\n')
    return {'questions':len(data['questions']),'packet':str(output)}


def apply_reference_review(dataset_path, corpus, decisions_path, output):
    data=json.loads(Path(dataset_path).read_text())
    decisions=json.loads(Path(decisions_path).read_text())
    if (decisions.get('schema')!='reference-review-v1' or decisions.get('dataset_sha256')!=digest(data)
            or decisions.get('corpus_sha256')!=file_digest(corpus)):
        raise ValueError('Review refers to a different dataset or corpus')
    if not isinstance(decisions.get('reviewer'),str) or not decisions['reviewer'].strip() or not decisions.get('reviewed_at'):
        raise ValueError('Reviewer identity and review date are required')
    entries=decisions.get('questions',[])
    by_id={r['id']:r for r in entries}
    if len(by_id)!=len(entries) or set(by_id)!={q['id'] for q in data['questions']}:
        raise ValueError('Review question set differs from dataset')
    for qid,r in by_id.items():
        if any(r.get(k) is not True for k in ('reference_correct','evidence_sufficient','question_unambiguous')):
            raise ValueError(f'Unapproved reference: {qid}')
    validate_evidence(data,corpus)
    reviewed=copy.deepcopy(data)
    reviewed['metadata'].update(human_reference_reviewed=True,reviewer=decisions['reviewer'],
                               candidate_status='HUMAN_REVIEWED_PENDING_FREEZE',
                               reviewed_at=decisions['reviewed_at'],review_sha256=digest(decisions),
                               reviewed_corpus_sha256=file_digest(corpus))
    for q in reviewed['questions']:
        q['reference_status']='human_reviewed_self_declared'
    with Path(output).open('x') as f:
        json.dump(reviewed,f,ensure_ascii=False,indent=2);f.write('\n')
    return {'reviewed_questions':len(by_id),'output':str(output)}


def answer_packet(generated, judged, output, limit=12):
    if limit<1:raise ValueError('Review sample size must be positive')
    rows=read_jsonl(generated)
    scores=score_index(read_jsonl(judged))
    seen=set()
    for row in rows:
        key=(row['id'],row['backend'],row['strategy'])
        if key in seen:raise ValueError(f'Duplicate generation: {key}')
        seen.add(key)
    def risk(row):
        expected=set(row.get('source_documents') or [])
        observed={s.get('paper_id') for s in row.get('sources',[])}
        j=linked_score(row,scores)
        return (answered(row), expected.issubset(observed), j['answer_correctness'] if j else -1)
    ranked=sorted(rows,key=risk)
    risk_count=min(len(ranked),max(1,limit*2//3))
    selected=ranked[:risk_count]
    rng=random.Random(42)
    selected+=rng.sample(ranked[risk_count:],min(limit-len(selected),len(ranked)-risk_count))
    rng.shuffle(selected)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    decisions={'schema':'answer-review-v1','reviewer':'','reviewed_at':'','cases':[]}
    mapping={}
    lines=['# Blinded answer review', '',
           'Review this document before opening case_map.json. Strategy names and GPT judge scores are hidden.',
           'This is a risk-enriched sample with random controls, not an unbiased estimate of overall accuracy.',
           'Rate correctness, support and completeness from 0 to 1; judge whether abstention was appropriate.',
           'A valid citation can still point to the wrong paper. Verify the original PDF when equations or numerical claims matter.', '']
    for i,row in enumerate(selected,1):
        ident=f'case_{i:03}'
        mapping[ident]={'id':row['id'],'backend':row['backend'],'strategy':row['strategy'],
                        'input_fingerprint':row_fingerprint(row)}
        decisions['cases'].append({'case':ident,'correctness':None,'claim_support':None,'completeness':None,
                                   'correct_sources':None,'abstention_appropriate':None,'notes':''})
        lines += [f'## {ident}','',row['question'],'','Answer:','',row.get('answer',''),'','Retrieved evidence:','']
        if not row.get('contexts'):lines += ['No final evidence retained; inspect the source PDF before deciding whether abstention was necessary.','']
        for source,text in zip(row.get('sources',[]),row.get('contexts',[])):
            lines += [f"Source {source.get('paper_id')}; PDF page {source.get('pdf_page_number')}; ID {source.get('id')}",
                      '', '```text',text,'```','']
    (output/'answer_review.md').write_text('\n'.join(lines)+'\n')
    (output/'decisions.json').write_text(json.dumps(decisions,indent=2)+'\n')
    (output/'case_map.json').write_text(json.dumps(mapping,indent=2)+'\n')
    return {'cases':len(selected),'packet':str(output),'purpose':'risk_enriched_human_diagnostics'}


def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest='mode',required=True)
    for name in ('references','apply'):
        q=sub.add_parser(name)
        q.add_argument('--dataset',required=True);q.add_argument('--corpus',required=True)
        q.add_argument('--output',required=True)
        if name=='apply':q.add_argument('--decisions',required=True)
    q=sub.add_parser('answers')
    q.add_argument('--generated',required=True);q.add_argument('--judged',required=True)
    q.add_argument('--output',required=True);q.add_argument('--limit',type=int,default=12)
    a=p.parse_args()
    if a.mode=='references':result=reference_packet(a.dataset,a.corpus,a.output)
    elif a.mode=='apply':result=apply_reference_review(a.dataset,a.corpus,a.decisions,a.output)
    else:result=answer_packet(a.generated,a.judged,a.output,a.limit)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
