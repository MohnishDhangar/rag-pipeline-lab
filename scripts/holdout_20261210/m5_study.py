"""Prepare, approve and run the fixed-arm M5 blind study."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
from time import perf_counter_ns

from compare_repair import HOLDOUT_SHA256
from compare_retrieval import BASE, BM25, colbert_search
from m5_corpus import StoredBM25
from m5_preflight import M0_POLICY
from rag_lab.evaluation.experiment import digest, file_digest, snapshot
from rag_lab.evaluation.jsonl_io import read_jsonl
from rag_lab.evaluation.m5 import (
    JUDGE_MODEL, Generator, cloud_environment, freeze_cohort, generation_packets, judge_packets,
    merge_reference_reviews, normalized, outcome_packet, parse, score_study, seal, verify,
)
from rag_lab.evaluation.m5_dispatch import count_inputs, dispatch, quote_requests, register_approval
from rag_lab.evaluation.project_budget import ProjectBudget
from rag_lab.evaluation.spend import atomic_json
from rag_lab.retrieval.validate_local import validate_pdf_provenance
from rag_lab.strategies.bounded_repair import TOKENIZER_PATH


PLAN = Path('data/benchmarks/m5-preflight-20261210/analysis-plan.json')
PLAN_SHA = '82577741a1a65e4823b33fcdfce9e67a6d23b5ef8d4fe525c15e306f7a4f64ce'
DEVELOPMENT = Path('data/benchmarks/m2-m3-20261210')
COLBERT_REVISION = '0b9b1e380096a3b72b6b4877f68d59effb62e0f2'


def checked_plan():
    if file_digest(PLAN) != PLAN_SHA:
        raise ValueError('The M5 analysis plan has changed since preregistration')
    plan = parse(PLAN)
    if file_digest(M0_POLICY) != plan['m0_judge_policy_sha256']:
        raise ValueError('The qualified judge policy differs from the preregistered policy')
    return plan


def output_file(path, value):
    from rag_lab.evaluation.spend import output_lock

    with output_lock(path):
        if path.exists():
            raise FileExistsError(path)
        atomic_json(path, value)
        path.chmod(0o600)


def output_pair(path, names, records):
    path.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, record in zip(names, records, strict=True):
        atomic_json(path / name, record)


def development_inventory():
    holdout_file = DEVELOPMENT / 'holdout.frozen.json'
    holdout = parse(holdout_file)
    registry_file = DEVELOPMENT / 'config/papers.json'
    data = DEVELOPMENT / 'data'
    corpus_file = data / 'corpus.jsonl'
    if (file_digest(holdout_file) != HOLDOUT_SHA256 or file_digest(corpus_file) != holdout['corpus_sha256']
            or file_digest(registry_file) != parse(data / 'corpus.manifest.json')['registry_sha256']):
        raise ValueError('The original M3/M4 development inventory no longer matches its freeze')
    papers = parse(registry_file)
    questions = holdout['questions'][:]
    for path in ('eval/eval_set.json', 'eval/new_papers_reviewed_pages_v2.json'):
        dataset = parse(Path(path))
        papers.extend(dataset['metadata']['papers'])
        questions.extend(dataset['questions'])
    rows = read_jsonl(corpus_file)
    return {
        'papers': papers, 'pdf_sha256s': {row['metadata']['pdf_sha256'] for row in rows},
        'question_texts': {normalized(row['question']) for row in questions},
    }, rows


def corpus_rows(root):
    file = root / 'data/corpus.jsonl'
    if not file.is_file():
        raise FileNotFoundError(file)
    rows = read_jsonl(file)
    by_id = {r['metadata']['id']: r for r in rows}
    if not rows or len(rows) != len(by_id):
        raise ValueError('Expected a nonempty corpus with unique canonical passage IDs')
    return rows, by_id


def index_bindings(root, plan):
    data = root / 'data'
    colbert = parse(data / 'colbert_manifest.json')
    corpus_hash = file_digest(data / 'corpus.jsonl')
    if (colbert.get('corpus_sha256') != corpus_hash or colbert.get('revision') != COLBERT_REVISION
            or not any((data / 'colbert_index').iterdir())):
        raise ValueError('M5 requires the pinned ColBERT build over the blind runtime corpus')
    bindings = {
        'analysis_plan_sha256': digest(plan), 'corpus_sha256': corpus_hash,
        'registry_sha256': file_digest(root / 'config/papers.json'),
        'tokenizer_sha256': file_digest(BASE / TOKENIZER_PATH),
        'colbert_manifest_sha256': file_digest(data / 'colbert_manifest.json'),
        'colbert_index_sha256': snapshot(data / 'colbert_index'),
    }
    sparse_index = data / 'bm25.sqlite3'
    sparse_manifest = data / 'bm25.manifest.json'
    if sparse_index.exists() or sparse_manifest.exists():
        stored = StoredBM25(data, corpus_hash)
        stored.db.close()
        bindings.update(bm25_index_sha256=file_digest(sparse_index),
                        bm25_manifest_sha256=file_digest(sparse_manifest))
    return bindings


def freeze_inputs(args):
    plan = checked_plan()
    registry = parse(args.root / 'config/papers.json')
    intake = parse(args.intake)
    previous, seen_rows = development_inventory()
    _, corpus = corpus_rows(args.root)
    prior = {row['metadata']['id']: row for row in seen_rows}
    if any(corpus.get(pid) != row for pid, row in prior.items()):
        raise ValueError('The runtime corpus must preserve the frozen M3 passages exactly')
    new_rows = [row for pid, row in corpus.items() if pid not in prior]
    if not new_rows:
        raise ValueError('The runtime corpus does not contain any fresh paper passages')
    for row in new_rows:
        source = row['metadata']['source']
        if Path(source).name != source:
            raise ValueError('Fresh PDFs must use local filenames in the paper directory')
    validate_pdf_provenance(new_rows, args.papers)
    return freeze_cohort(intake, registry, corpus, previous, index_bindings(args.root, plan))


@contextmanager
def paired_retrieval(root, plan, bindings):
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    if any(bindings.get(key) != value for key, value in index_bindings(root, plan).items()):
        raise ValueError('Blind runtime artifacts differ from the cohort freeze')

    from langchain_core.documents import Document
    from tokenizers import Tokenizer
    from rag_lab.retrieval.bounded_repair import pack_context

    corpus, by_id = corpus_rows(root)
    colbert = colbert_search(root, corpus, bindings['corpus_sha256'], COLBERT_REVISION)
    bm25 = (StoredBM25(root / 'data', bindings['corpus_sha256'])
            if 'bm25_index_sha256' in bindings else BM25(corpus))
    tokenizer = Tokenizer.from_file(str(BASE / TOKENIZER_PATH))
    limits = plan['limits']

    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    def prepare(question):
        prepared = {}
        for arm, search in (('colbert', colbert), ('bm25', bm25.search)):
            start = perf_counter_ns()
            ids = search(question, limits['candidates'])
            docs = [Document(page_content=by_id[pid]['text'], metadata=by_id[pid]['metadata']) for pid in ids]
            chosen, text = pack_context(docs, count, passages=limits['context_passages'], tokens=limits['bge_wordpieces'])
            prepared[arm] = {
                'context': text, 'context_ids': [doc.metadata['id'] for doc in chosen],
                'candidate_ids': ids, 'context_wordpieces': count(text),
                'retrieval_latency_ms': (perf_counter_ns() - start) / 1_000_000,
            }
        return prepared

    try:
        yield prepare
    finally:
        bm25.db.close()


def prepare_runtime(args):
    plan = checked_plan()
    public = parse(args.queries)
    verify(public, 'rag-m5-runtime-queries-v1')
    generator = Generator.model_validate(parse(args.generator))
    with paired_retrieval(args.root, plan, public) as prepare:
        return generation_packets(public, plan, generator, prepare)


def stage_candidate(root, drafts_path):
    """Pack the complete candidate cohort without creating dispatchable requests."""
    plan = checked_plan()
    bindings = index_bindings(root, plan)
    drafts = parse(drafts_path)
    if (drafts.get('schema') != 'rag-m5-reference-drafts-v1' or not drafts.get('questions')
            or drafts['corpus_sha256'] != bindings['corpus_sha256']):
        raise ValueError('The staged draft must match the current candidate corpus')
    queries = [(r['reference']['question_id'], r['reference']['question']) for r in drafts['questions']]
    if len({qid for qid, _ in queries}) != len(queries):
        raise ValueError('Duplicate draft question ID')
    limits = plan['limits']
    rows = []
    with paired_retrieval(root, plan, bindings) as prepare:
        for qid, question in queries:
            for arm, view in prepare(question).items():
                candidates, selected = view['candidate_ids'], view['context_ids']
                if (len(candidates) > limits['candidates'] or len(candidates) != len(set(candidates))
                        or len(selected) > limits['context_passages'] or not set(selected) <= set(candidates)
                        or view['context_wordpieces'] > limits['bge_wordpieces']):
                    raise ValueError(f'{qid}: preview is outside the frozen limits')
                rows.append({
                    'question_id': qid, 'arm': arm, 'context_ids': selected,
                    'context_wordpieces': view['context_wordpieces'], 'candidate_count': len(candidates),
                    'context_sha256': digest(view['context']),
                    'prompt_sha256': digest(plan['prompt_template'].format(context=view['context'], question=question)),
                })
    return seal('rag-m5-non-dispatchable-candidate-preflight-v1', {
        **bindings, 'candidate_references_sha256': file_digest(drafts_path),
        'questions': len(queries), 'paired_prompt_count': len(rows),
        'independent_reviews_received': 0, 'cloud_inference_calls': 0, 'rows': rows,
    })


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='stage', required=True)

    def paths(name, *arguments):
        command = commands.add_parser(name)
        for argument in (*arguments, 'output'):
            command.add_argument('--' + argument.replace('_', '-'), required=True, type=Path)
        return command

    paths('init-intake')
    merge = paths('merge-reference-reviews', 'drafts')
    merge.add_argument('--reviews', type=Path, nargs=2, required=True)
    paths('stage-candidate', 'root', 'drafts')
    paths('freeze', 'root', 'intake', 'papers')
    paths('prepare-generation', 'root', 'queries', 'generator')
    paths('prepare-outcome-review', 'packet', 'receipts')
    paths('prepare-judge', 'root', 'cohort', 'packet', 'mapping', 'receipts', 'outcomes')
    paths('count-inputs', 'packet')
    paths('quote', 'packet', 'audit', 'prices')
    paths('register-workload', 'packet', 'quote', 'approval', 'ledger')
    submit = paths('dispatch', 'packet', 'quote')
    submit.add_argument('--ledger', type=Path)
    submit.add_argument('--approved-workload')
    reporter = paths('report', 'cohort', 'packet', 'mapping')
    reporter.add_argument('--receipts', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.stage == 'init-intake':
        output_file(args.output, {'schema': 'rag-m5-reference-intake-v1', 'questions': []})
    elif args.stage == 'merge-reference-reviews':
        output_file(args.output, merge_reference_reviews(
            parse(args.drafts), file_digest(args.drafts), [parse(path) for path in args.reviews],
        ))
    elif args.stage == 'stage-candidate':
        output_file(args.output, stage_candidate(args.root, args.drafts))
    elif args.stage == 'freeze':
        output_pair(args.output, ('cohort.private.json', 'queries.json'), freeze_inputs(args))
    elif args.stage == 'prepare-generation':
        packet, mapping = prepare_runtime(args)
        output_pair(args.output, ('mapping.private.json', 'requests.json'), (mapping, packet))
    elif args.stage == 'prepare-outcome-review':
        output_file(args.output, outcome_packet(parse(args.packet), parse(args.receipts)))
    elif args.stage == 'prepare-judge':
        cohort, generation = parse(args.cohort), parse(args.packet)
        if file_digest(args.root / 'data/corpus.jsonl') != cohort['corpus_sha256']:
            raise ValueError('Blind corpus changed before judge preparation')
        project = generation['environment']['project']
        packet, mapping = judge_packets(cohort, generation, parse(args.mapping), parse(args.receipts),
                                        parse(args.outcomes), corpus_rows(args.root)[1], checked_plan(),
                                        cloud_environment(project, JUDGE_MODEL, JUDGE_MODEL))
        output_pair(args.output, ('mapping.private.json', 'requests.json'), (mapping, packet))
    elif args.stage == 'count-inputs':
        output_file(args.output, count_inputs(parse(args.packet)))
    elif args.stage == 'quote':
        output_file(args.output, quote_requests(parse(args.packet), parse(args.audit), parse(args.prices)))
    elif args.stage == 'register-workload':
        packet = parse(args.packet)
        ledger = ProjectBudget(args.ledger, packet['environment']['project'])
        workload = register_approval(packet, parse(args.quote), parse(args.approval), ledger)
        output_file(args.output, {'approved_workload': workload})
    elif args.stage == 'dispatch':
        packet = parse(args.packet)
        ledger = ProjectBudget(args.ledger, packet['environment']['project']) if args.ledger else None
        result = dispatch(packet, parse(args.quote), ledger, args.approved_workload)
        output_file(args.output, result)
        if result['stopped']:
            print(result['stopped'])
            raise SystemExit(2)
    elif args.stage == 'report':
        packet = parse(args.packet)
        receipts = parse(args.receipts) if args.receipts else {'request_identity': packet['identity'], 'rows': []}
        output_file(args.output, score_study(parse(args.cohort), packet, parse(args.mapping), receipts))
    print(args.output)


if __name__ == '__main__':
    main()
