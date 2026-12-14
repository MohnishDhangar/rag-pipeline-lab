"""Recompute the exposed, sealed studies. No network, inference, new judgments or ledger."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

from rag_lab.core.pipeline import EvidenceAwarePipeline
from rag_lab.core.trace import RAGResult
from rag_lab.evaluation.experiment import digest, file_digest, snapshot
from rag_lab.evaluation.jsonl_io import read_jsonl
from rag_lab.evaluation.judge_v2 import ReferenceContents
from rag_lab.evaluation.m5 import coverage, parse, score_study, unique, verify
from rag_lab.knowledge.citations import format_context
from rag_lab.knowledge.paper_registry import PaperRegistry
from rag_lab.retrieval.query_router import classify_question
from rag_lab.retrieval.source_aware import requested_sources
from scripts.copilot.runs import CHECKPOINT, CORPORA, M5, PILOT, SIX, fresh, inventory, write

AUDIT = Path('docs/copilot_audit_evidence.json')


def check(ok, message):
    if not ok:
        raise ValueError(message)


def inputs(name):
    root = M5 if name == 'm5' else PILOT
    cohort = parse(root / ('freeze' if name == 'm5' else 'generation') / 'cohort.private.json')
    mapping = parse(root / 'judge/mapping.private.json')
    receipt_path = 'receipts.json' if name == 'm5' else 'resumed-receipts.json'
    report = parse(root / 'results.private.json')
    verify(report, 'rag-m5-report-v1')
    recomputed = score_study(cohort, parse(root / 'judge/requests.json'), mapping,
                             parse(root / 'judge' / receipt_path))
    check(report == recomputed, 'Sealed study failed exact recomputation')
    generation = parse(root / 'generation/requests.json')
    saved = parse(root / 'generation/mapping.private.json')
    verify(generation, 'rag-m5-generation-requests-v1')
    verify(saved, 'rag-m5-generation-map-v1')
    check(saved['request_identity'] == generation['identity']
          and generation['cohort_identity'] == cohort['identity']
          and mapping['generation_receipts_sha256'] == digest(parse(root / 'generation/receipts.json')),
          'Mismatched generation artifacts')
    return cohort, mapping, report, saved


def legacy(case):
    evidence = case['evidence']
    sources = [{k: p[k] for k in ('id', 'paper_id', 'pdf_page_number')} for p in evidence]

    def recorded(question):
        return RAGResult(question, case['answer'], 'archived', [p['text'] for p in evidence], sources, 0)

    strategy = SimpleNamespace(run_with_trace=recorded)
    return EvidenceAwarePipeline(strategy, legacy_scope=True).run_with_trace(case['reference']['question'])


def recorded(name, expected, versions):
    cohort, mapping, report, saved = inputs(name)
    check(expected['identity'] == report['identity'], 'Unexpected historical study')
    check(all(versions[k] == cohort[k] for k in versions if k.endswith('_sha256')), 'Changed input')
    registry = PaperRegistry(parse(CORPORA[name] / 'config/papers.json'))
    questions = unique(cohort['rows'], 'query_id')
    decisions = unique(report['rows'], 'question_id')
    generated = unique(saved['rows'], 'id')
    counts, rows, gaps = Counter(), [], []
    for q in questions.values():
        question = q['reference']['question']
        request = requested_sources(question, registry)
        multi = len(q['paper_ids']) > 1
        cross = classify_question(question).question_type == 'cross_document'
        counts['comparisons'] += multi
        counts['classifier_multi'] += multi and cross
        counts['registry_exact'] += multi and set(request.paper_ids) == set(q['paper_ids'])
        counts['false_comparisons'] += not multi and (cross or len(request.paper_ids) > 1)
    for link in mapping['rows']:
        q, case = questions[link['query_id']], link['case']
        score = decisions[q['question_id']]['arms'][link['arm']]
        result = legacy(case)
        prompt = '\n\n'.join(format_context(SimpleNamespace(page_content=p['text'], metadata=p))
                             for p in case['evidence'])
        gen = generated[link['generation_id']]
        check(gen['context_sha256'] == sha256(prompt.encode()).hexdigest() and
              gen['context_ids'] == [p['id'] for p in case['evidence']], 'Exact evidence mismatch')
        valid = score['state'] == 'scored'
        answered = valid and case['outcome'] == 'answered'
        accepted = answered and result.trace['reliability']['action'] == 'accept'
        bad = accepted and score['citation_precision'] is not None and score['citation_precision'] < 1
        seen = {p['paper_id'] for p in case['evidence']}
        missing = set(q['paper_ids']) - seen if len(q['paper_ids']) > 1 else set()
        if missing and accepted:
            gaps.append(len(seen))
        counts.update(outputs=1, valid=valid, answered=answered, accepted=accepted, imperfect=bad,
                      grounded_bad=bad and score['grounding_exact'] == 1,
                      incomplete=accepted and score['citation_completeness'] is not None
                      and score['citation_completeness'] < 1, missing_sources=bool(missing))
        rows.append(dict(question_id=q['question_id'], arm=link['arm'], accepted=accepted, bad=bad,
                         missing=sorted(missing), distinct_papers=len(seen), state=score['state'],
                         outcome=case['outcome'], context_sha256=gen['context_sha256']))
    a = expected['by_arm']['all']
    d = expected['detection']
    check(counts == Counter(outputs=a['outputs'], valid=a['scored'], answered=a['scored_answers'],
                            accepted=a['answered_accepted'], imperfect=a['imperfect_precision'],
                            grounded_bad=a['imperfect_precision_but_grounded_in_full_context'],
                            incomplete=a['incomplete_citation_support_in_accepted'],
                            missing_sources=d['missing_expected_papers'], comparisons=d['questions'],
                            registry_exact=d['exact_request'], classifier_multi=d['detected'])
          and sorted(gaps) == ([1, 2, 5] if name == 'm5' else []), f'Counts drifted {counts} {gaps}')
    return dict(identity=report['identity'], counts=dict(counts), accepted_missing_sizes=sorted(gaps),
                generation_map=saved['identity'], judge_map=mapping['identity'],
                plan_digest=cohort['analysis_plan_sha256']), rows


def evidence(name, versions):
    phase = 'development' if name == 'm5' else 'confirmation'
    replay = parse(SIX / f'{phase}-comparison-evidence-final.json')
    verify(replay, 'rag-comparison-evidence-replay-v1')
    check(replay['index_sha256'] == versions['colbert_index_sha256'] and
          all(replay[k] == versions[k] for k in ('corpus_sha256', 'registry_sha256', 'tokenizer_sha256')),
          'Replay dependencies changed')
    if name == 'm5':
        refs = [q['reference'] for q in parse(M5 / 'freeze/cohort.private.json')['rows']]
    else:
        frozen = parse(SIX / 'references.private.json')
        verify(frozen, 'rag-context-selection-references-v1')
        refs = frozen['references']
    refs = unique(refs, 'question_id')
    docs = {r['metadata']['id']: SimpleNamespace(page_content=r['text'], metadata=r['metadata'])
            for r in read_jsonl(CORPORA[name] / 'data/corpus.jsonl')}
    summary = {}
    check(refs.keys() == unique(replay['rows'], 'question_id').keys(), 'Missing replay cases')
    for row in replay['rows']:
        ref = ReferenceContents.model_validate({k: refs[row['question_id']][k] for k in ReferenceContents.model_fields})
        union = set()
        for arm in ('budgeted_bm25', 'comparison'):
            case = row['arms'][arm]
            trace = case['trace']
            candidates = set(trace['candidate_ids'])
            selected = trace['context_ids']
            context = '\n\n'.join(format_context(docs[i]) for i in selected)
            check(coverage(ref, candidates) == case['candidate_coverage'] and
                  coverage(ref, set(selected)) == case['coverage'] and candidates <= docs.keys() and
                  set(selected) <= candidates and sum(l['requested'] for l in trace['lookups']) <= 20,
                  'Coverage mismatch')
            if 'context_sha256' in trace:
                check(sha256(context.encode()).hexdigest() == trace['context_sha256'], 'Context mismatch')
            union.update(candidates)
            if row['stratum'] == 'cross':
                summary.setdefault(arm, []).append((case['candidate_coverage'], case['coverage']))
        if row['stratum'] == 'cross':
            summary.setdefault('pooled_diagnostic', []).append((coverage(ref, union), None))
    return dict(identity=replay['identity'], count=len(refs), archived_code=replay['code_sha256'],
                cross={arm: dict(candidate_mean=mean(x for x, _ in values),
                                 candidate_complete=sum(x == 1 for x, _ in values),
                                 final_complete=sum(y == 1 for _, y in values) if arm != 'pooled_diagnostic' else None)
                       for arm, values in summary.items()})


def run(output):
    versions = {k: inventory(root) for k, root in CORPORA.items()}
    model = Path.home() / '.cache/huggingface/hub/models--lightonai--colbertv2.0/snapshots' / CHECKPOINT
    fresh(output, inputs=versions, checkpoint_files=snapshot(model), package=snapshot('rag_lab'),
          policy=file_digest(SIX / 'policy.json'), method='Recorded ID and answer replay')
    audit = parse(AUDIT)
    result = {'audit_source_changes': [p for p, h in audit['local']['sha256'].items() if file_digest(p) != h]}
    for name in ('m5', 'pilot'):
        result[name], rows = recorded(name, audit['measurements'][name], versions[name])
        write(output / (name + '.private.json'), rows)
    for name in ('m5', 'six'):
        result[name + '_replay'] = evidence(name, versions[name])
    check(result['m5_replay']['identity'] == audit['measurements']['cross_paper']['identity'],
          'Wrong development replay')
    write(output / 'summary.json', result)
    for name in ('m5', 'pilot'):
        print(name, result[name]['counts'])
    print(result['m5_replay']['cross'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
