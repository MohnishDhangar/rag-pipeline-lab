"""Build a private blinded M5 discrepancy audit, with local simulation only."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

from rag_lab.copilot.bundles import read
from rag_lab.copilot.contracts import quote
from rag_lab.copilot.search import Search
from rag_lab.copilot.simulation import Clock, fixture_call, mock_policy
from rag_lab.evaluation.evidence_review import PHASE, audit, body_for, prepare, reconcile, rehearse, revision
from rag_lab.evaluation.judge_v2 import ReferenceContents
from rag_lab.evaluation.m5 import coverage, seal, unique
from scripts.copilot.audit import check, inputs
from scripts.copilot.runs import fresh, write


def build(store, output, seed=20261213):
    frozen, mapping, report, _ = inputs('m5')
    engine = Search(store / 'versions' / 'm5')
    fresh(output, seed=seed, inputs=engine.record['identity'], study=report['identity'], policy=PHASE,
          prompt='blinded retrieval support only')
    refs = unique(frozen['rows'], 'question_id')
    links = unique(mapping['rows'], 'generation_id')
    groups = defaultdict(list)
    rng = Random(seed)
    for row in report['rows']:
        raw = refs[row['question_id']]['reference']
        ref = ReferenceContents.model_validate({k: raw[k] for k in ReferenceContents.model_fields})
        for arm, grades in row['arms'].items():
            if grades.get('facet_correctness') is None:
                continue
            link = links[grades['generation_id']]
            evidence = link['case']['evidence']
            ids = [p['id'] for p in evidence]
            check(link['arm'] == arm and link['query_id'] == refs[ref.question_id]['query_id']
                  and all(engine.passage(p['id']).text == p['text']
                          and engine.passage(p['id']).paper_id == p['paper_id']
                          and engine.passage(p['id']).page == p['pdf_page_number'] for p in evidence)
                  and coverage(ref, set(ids)) == grades['retrieval_facet_coverage'], 'Archived evidence drift')
            group = ('complete' if grades['retrieval_facet_coverage'] == 1 else
                     'discrepancy' if grades['facet_correctness'] == 1 else 'incomplete')
            groups[group].append((ref, ids, group, arm, grades))
    selected = list(groups['discrepancy'])
    for group in ('complete', 'incomplete'):
        selected.extend(rng.sample(groups[group], len(groups['discrepancy']) // 2))
    rng.shuffle(selected)
    packets, keys, forms, calls = [], {}, [], []
    policy = mock_policy(Clock(), phases=(PHASE,), max_evidence_posts=len(selected))
    for ref, ids, group, arm, grades in selected:
        packet, private = prepare(engine, ref, ids, rng=rng)
        check(packet.case not in keys, 'Repeated review identity')
        packets.append(packet.model_dump())
        keys[packet.case] = dict(**private, group=group, arm=arm,
            historical={k: grades[k] for k in ('retrieval_facet_coverage', 'facet_correctness',
                                                'grounding_exact', 'citation_precision')})
        forms.append(dict(case=packet.case, findings=[dict(fact=f.key, verdict=None, citations=[])
                                                      for f in packet.facts]))
        calls.append(fixture_call(policy, packet.case, body_for(packet), phase=PHASE))
    blind = seal('copilot-evidence-packets-v1', dict(packets=packets))
    write(output / 'blind.private.json', blind)
    write(output / 'form.private.json', dict(packet_sha256=blind['identity'], reviewer='', reviewed_at='',
                                            reviews=forms))
    write(output / 'key.private.json', seal('copilot-evidence-map-v1',
          dict(packet_sha256=blind['identity'], cases=keys)))
    write(output / 'simulation.private.json', quote(policy, calls))
    result = dict(eligible={k: len(v) for k, v in groups.items()},
                  selected=dict(Counter(v['group'] for v in keys.values())), facts=sum(len(p['facts']) for p in packets),
                  local_preflights=len(calls), provider_requests=0, human_reviews=0)
    write(output / 'summary.json', result)
    print(result)


def load_receipts(path, identity):
    """Read only archived calls and responses, with no counter, credentials or transport."""
    from rag_lab.copilot.contracts import FrozenCall, Policy
    from rag_lab.copilot.receipts import Receipt
    from rag_lab.evaluation.m5 import verify
    if path is None:
        return {}, None
    data = read(path)
    verify(data, 'copilot-archived-reviews-v1')
    policy = Policy.model_validate_json(json.dumps(data['policy']))
    check(data['packet'] == identity and policy.mode == 'approved', 'Wrong packet or simulated receipts')
    rows = unique(data['rows'], 'case')
    results = {}
    for cid, item in rows.items():
        call = FrozenCall(**{**item['call'], 'body': item['call']['body'].encode()})
        receipt = Receipt(**item['receipt']) if item.get('receipt') else None
        results[cid] = (call, receipt)
    return results, policy


def screening_queue(engine, result, screening):
    """Keep assistant leads in a separate operator-only artifact. They cannot change the audit."""
    cases = defaultdict(list)
    for row in result['rows']:
        if row['group'] == 'discrepancy':
            cases[row['case']].append(row)
    notes = unique(screening['rows'], 'case')
    check(screening['packet'] == result['packet'] and screening['independent'] is False
          and screening['approved'] is False and cases.keys() == notes.keys(), 'Wrong screening packet')
    entries = []
    for cid, facts in cases.items():
        first, note = facts[0], notes[cid]
        for excerpt in note['excerpts']:
            p = engine.passage(excerpt['passage'])
            start, end = excerpt['start'], excerpt['end']
            check(p.id in {s['id'] for s in first['evidence']} and excerpt['edition'] == p.edition
                  and excerpt['page'] == p.page and p.start <= start < end <= p.end
                  and engine.page(p)[start:end] == excerpt['text'], 'Changed screening excerpt')
        entries.append(dict(**note, question_id=first['question_id'], arm=first['arm'],
                            historical=first['historical'], missing=[r['fact'] for r in facts if not r['strict']],
                            bindings=[r['binding'] for r in facts], categories=[r['category'] for r in facts]))
    return dict(audit=result['identity'], independent=False, approved=False, rows=entries,
                summary=dict(cases=len(cases), priorities=dict(Counter(r['priority'] for r in entries)),
                    perfect_precision=sum(r['historical']['citation_precision'] == 1 for r in entries),
                    exact_grounding=sum(r['historical']['grounding_exact'] == 1 for r in entries)))


def compare(store, packet_dir, output, forms=(), receipts=None, adjudication=None, simulate=False, screening=None):
    engine = Search(store / 'versions' / 'm5')
    frozen, mapping, report, _ = inputs('m5')
    refs = {q['question_id']: ReferenceContents.model_validate(
            {k: q['reference'][k] for k in ReferenceContents.model_fields}) for q in frozen['rows']}
    questions = unique(frozen['rows'], 'query_id')
    grades = unique(report['rows'], 'question_id')
    contexts = defaultdict(dict)
    for link in mapping['rows']:
        qid = questions[link['query_id']]['question_id']
        contexts[qid][link['arm']] = [p['id'] for p in link['case']['evidence']]
    packets = read(packet_dir / 'blind.private.json')
    index = read(packet_dir / 'key.private.json')
    for key in index['cases'].values():
        qid, arm = key['question_id'], key['arm']
        old = grades[qid]['arms'][arm]
        check(set(contexts[qid][arm]) == set(key['passages'].values())
              and all(old[k] == v for k, v in key['historical'].items()), 'Changed arm, grade or context')
    forms = [read(f) for f in forms]
    if adjudication and receipts:
        raise ValueError('Use the independent human-only audit for adjudication')
    bound, policy = load_receipts(receipts, packets['identity'])
    args = engine, refs, packets, index
    result = audit(*args, forms=forms, receipts=bound, policy=policy)
    fresh(output, inputs=packets['identity'], policy=PHASE, study=report['identity'], prompt='operator audit')
    write(output / 'audit.private.json', result)
    write(output / 'summary.json', result['summary'])
    print(result['summary'])
    if screening:
        queue = screening_queue(engine, result, read(screening))
        write(output / 'screening.private.json', queue)
        print(queue['summary'])
    if adjudication:
        new = revision(*args, forms, read(adjudication), contexts)
        write(output / 'adjudicated.private.json', new)
    if simulate:
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(dir=output) as directory:
            run = rehearse(packets, Path(directory))
        write(output / 'simulation.json', run)
        print(run)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    make = sub.add_parser('prepare')
    make.add_argument('--store', type=Path, required=True)
    make.add_argument('--output', type=Path, required=True)
    review = sub.add_parser('reconcile')
    review.add_argument('--packets', type=Path, required=True)
    review.add_argument('--forms', type=Path, nargs=2, required=True)
    review.add_argument('--output', type=Path, required=True)
    review = sub.add_parser('audit')
    for name in ('store', 'packet-dir', 'output'):
        review.add_argument('--' + name, type=Path, required=True)
    review.add_argument('--forms', type=Path, nargs=2, default=[])
    review.add_argument('--receipts', type=Path)
    review.add_argument('--screening', type=Path)
    review.add_argument('--adjudication', type=Path)
    review.add_argument('--simulate', action='store_true')
    args = parser.parse_args()
    if args.action == 'audit':
        compare(**{k: v for k, v in vars(args).items() if k != 'action'})
    elif args.action == 'prepare':
        build(args.store, args.output)
    else:
        result = reconcile(read(args.packets), [read(f) for f in args.forms])
        fresh(args.output, inputs=result['packet_sha256'], policy=PHASE)
        write(args.output / 'decisions.private.json', result)
