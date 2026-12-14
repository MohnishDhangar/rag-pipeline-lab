"""Freeze a local feasibility pilot, or prepare blinded request bodies after reference review."""
import argparse
from contextlib import closing
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from langchain_core.documents import Document

from compare_budgeted_evidence import BudgetedBM25Control
from compare_context_selection import BASE, COLBERT_REVISION, M5, load_colbert
from m5_study import checked_plan, corpus_rows, development_inventory, index_bindings, output_file, output_pair
from rag_lab.core.factory import build_pipeline
from rag_lab.evaluation.experiment import digest, file_digest, snapshot
from rag_lab.evaluation.judge_v2 import ReferenceContents, verify_sources
from rag_lab.evaluation.m5 import (
    Generator, family_ids, freeze_cohort, generation_packets, merge_reference_reviews, normalized,
    parse, seal, verify,
)
from rag_lab.knowledge.paper_registry import PaperRegistry
from rag_lab.retrieval.context_selection import select_context
from rag_lab.strategies.bounded_repair import SelectedEvidenceStrategy

EXPOSED = Path('data/benchmarks/context-selection-20261211')
ROOT = Path('data/benchmarks/pre-m6-review')
SCHEMA = 'rag-comparison-feasibility-plan-v1'


def development():
    inventory, _ = development_inventory()
    old = parse(M5 / 'freeze/cohort.private.json')
    other = parse(EXPOSED / 'references.private.json')
    verify(old, 'rag-m5-blind-cohort-v1')
    verify(other, 'rag-context-selection-references-v1')
    inventory['papers'].extend(parse(EXPOSED / 'config/papers.json'))
    inventory['pdf_sha256s'].update(r['metadata']['pdf_sha256'] for r in corpus_rows(EXPOSED)[0])
    inventory['question_texts'].update(normalized(r['reference']['question']) for r in old['rows'])
    inventory['question_texts'].update(normalized(r['question']) for r in other['references'])
    return inventory


def pilot_plan(root):
    historical = checked_plan()
    drafts = parse(root / 'review/reference-drafts.json')
    sources = parse(root / 'data/corpus.manifest.json')
    extension = parse(root / 'data/index-extension.json')
    corpus, by_id = corpus_rows(root)
    bindings = index_bindings(root, historical)
    for key in ('corpus_sha256', 'registry_sha256'):
        if bindings[key] != sources[key]:
            raise ValueError('Pilot source inventory differs from corpus or registry')
    if (drafts['corpus_sha256'] != bindings['corpus_sha256']
            or extension['colbert_index_sha256'] != bindings['colbert_index_sha256']
            or extension['colbert_manifest_sha256'] != bindings['colbert_manifest_sha256']
            or extension['old_passages'] + extension['added_passages'] != len(corpus)):
        raise ValueError('Pilot references or index disagree with the frozen corpus')
    inventory = development()
    previous_families = set().union(*(family_ids(paper) for paper in inventory['papers']))
    for paper in sources['sources']:
        if (file_digest(root / 'papers' / paper['file']) != paper['sha256']
                or paper['sha256'] in inventory['pdf_sha256s'] or previous_families & family_ids(paper)):
            raise ValueError('Expected pinned PDFs from previously unevaluated paper families')
    fresh_texts = set()
    for item in drafts['questions']:
        ref = ReferenceContents.model_validate(item['reference'])
        if item['reference_sha256'] != digest(ref.model_dump()):
            raise ValueError('Draft digest differs from reference')
        verify_sources(SimpleNamespace(reference=ref, evidence=[]), by_id)
        question = normalized(ref.question)
        if question in inventory['question_texts'] or question in fresh_texts:
            raise ValueError('Pilot question repeats exposed wording')
        fresh_texts.add(question)
    prompt = SelectedEvidenceStrategy(None, None, 'comparison_evidence').prompt
    return seal(SCHEMA, {
        'design': 'Feasibility pilot only. Report effects and failure cases. A larger independent study is required for promotion.',
        'arms': {'colbert': 'comparison_evidence', 'bm25': 'budgeted scoped SQLite FTS5 BM25'},
        'questions': len(fresh_texts), 'families': [p['short_id'] for p in sources['sources']],
        'neutral_reversed_pairs': [['pilot11', 'pr12'], ['pilot13', 'pr14']],
        'primary': historical['primary_endpoint'], 'eligible': 'Independently accepted answerable questions',
        'analysis': historical['analysis'], 'larger_study_gate': historical['decision'],
        'disposition_review': historical['response_outcome'],
        'audit': 'Arm-blind review of all critical flags, all invalid assessments and all substantive pilot answers.',
        'judging': historical['judging'], 'judge_policy_sha256': historical['m0_judge_policy_sha256'],
        'limits': historical['limits'], 'requested_hits_across_calls': 20,
        'empty_context': 'Present an empty evidence field to the same generator in either arm and score its disposition.',
        'prompt_template': prompt.messages[0].prompt.template, 'generator': parse(M5 / 'generator.json'),
        'expected_generation_calls': 2 * len(fresh_texts), 'max_judge_calls': 2 * len(fresh_texts),
        'spend': 'Quote exact payloads for each phase, reconcile the ledger, and obtain workload approval before dispatch.',
        'reference_drafts_sha256': file_digest(root / 'review/reference-drafts.json'),
        'input_bindings': {k: v for k, v in bindings.items() if k != 'analysis_plan_sha256'},
        'source_manifest_sha256': file_digest(root / 'data/corpus.manifest.json'),
        'code_sha256': snapshot('rag_lab'), 'replay_runner_sha256': file_digest(Path(__file__).with_name('compare_budgeted_evidence.py')),
        'pilot_runner_sha256': file_digest(Path(__file__)),
    })


def prepare_reviewed(root, plan, reviews, output):
    verify(plan, SCHEMA)
    if plan != pilot_plan(root):
        raise ValueError('Inputs differ from the frozen pilot plan')
    drafts = parse(root / 'review/reference-drafts.json')
    intake = merge_reference_reviews(drafts, plan['reference_drafts_sha256'], reviews)
    rows, by_id = corpus_rows(root)
    papers = parse(root / 'config/papers.json')
    bindings = {**plan['input_bindings'], 'analysis_plan_sha256': digest(plan)}
    cohort, public = freeze_cohort(intake, papers, by_id, development(), bindings)
    store, _ = load_colbert(root, rows, bindings['corpus_sha256'], COLBERT_REVISION)
    registry = PaperRegistry(papers)
    pipeline = build_pipeline('comparison_evidence', store, None, registry, root=BASE, backend='colbert')
    retriever = pipeline.strategy.retriever
    docs = {i: Document(page_content=r['text'], metadata=r['metadata']) for i, r in by_id.items()}
    with closing(BudgetedBM25Control(rows, registry)) as sparse:
        def prepare(question):
            start = perf_counter()
            selected = retriever.retrieve(question)
            dense_ms = 1000 * (perf_counter() - start)
            start = perf_counter()
            ids, calls = sparse.lookup(question, 20)
            packed, context = select_context(question, [docs[i] for i in ids], registry, retriever.count,
                                             passages=6, tokens=4000)
            if any(sum(c['requested'] for c in group) > 20 for group in [calls, selected.trace['lookups']]):
                raise ValueError('Pilot retrieval exceeded its upstream budget')
            return {
                'colbert': {**selected.trace, 'context': selected.prompt_context, 'retrieval_latency_ms': dense_ms},
                'bm25': dict(candidate_ids=ids, context_ids=[d.metadata['id'] for d in packed],
                             context=context, context_wordpieces=retriever.count(context),
                             retrieval_latency_ms=1000 * (perf_counter() - start)),
            }

        packet, mapping = generation_packets(public, plan, Generator.model_validate(plan['generator']), prepare)
    output_pair(output, ('cohort.private.json', 'queries.json', 'requests.json', 'mapping.private.json'),
                (cohort, public, packet, mapping))


if __name__ == '__main__':
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    sub = parser.add_subparsers(dest='action', required=True)
    freeze = sub.add_parser('plan')
    freeze.add_argument('--output', type=Path, required=True)
    prepare = sub.add_parser('prepare')
    prepare.add_argument('--plan', type=Path, required=True)
    prepare.add_argument('--reviews', type=Path, nargs=2, required=True)
    prepare.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'plan':
        output_file(args.output, pilot_plan(args.root))
    else:
        prepare_reviewed(args.root, parse(args.plan), [parse(p) for p in args.reviews], args.output)
