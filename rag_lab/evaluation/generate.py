"""Manifest-bound generation using the same pipelines as the dashboard."""
import argparse
import json
import os
import sys
from pathlib import Path

from rag_lab.llms.gpt_adapter import InferenceError
from rag_lab.llms.factory import PROVIDERS, build_chat_model, resolve_model, resolve_provider, inference_identity, usage_snapshot, usage_delta
from rag_lab.utils import append_jsonl
from rag_lab.evaluation.jsonl_io import read_jsonl
from rag_lab.knowledge.paper_registry import PaperRegistry
from rag_lab.retrieval.backend_factory import create_backend
from rag_lab.retrieval.query_router import classify_question
from rag_lab.core.factory import make_strategy, build_pipeline, STRATEGIES, ALIASES
from rag_lab.core.outcomes import answered, status
from rag_lab.evaluation.experiment import manifest, bind, digest

DEFAULT_STRATEGIES = ('naive', 'multi_query', 'rag_fusion', 'hyde', 'step_back', 'decomposition')

def usable_generation(row):
    return status(row) == "abstained" or answered(row)


def generate(root, results, strategies, backends, model=None, limit=None, graph_path=None,
             verify_on_warning=False, chroma_path=None, chroma_collection=None,
             adaptive_k=4, adaptive_fetch_k=20, adaptive_lambda=.5, ids=None,
             crag_max_grades=2, crag_pool_k=28, controller_grader_budget=1,
             controller_require_colbert=False, eval_set=None, router_model=None,
             registry_path=None, frozen_eval=None, provider=None, *, work_first=None,
             opening_ids=None, opening_only=False, judge_max_output_tokens=None,
             preflight=False, strict=False, max_estimated_usd=None):
    root, results = Path(root), Path(results)
    strategies, backends = list(strategies), list(backends)
    if not strategies or not backends or len(set(strategies)) != len(strategies) or len(set(backends)) != len(backends):
        raise ValueError("Specify nonempty, distinct strategies and backends")
    canonical = [ALIASES.get(n, n) for n in strategies]
    if len(set(canonical)) != len(canonical) or any(n not in STRATEGIES for n in canonical):
        raise ValueError("Unknown strategy or duplicate strategy aliases")
    if any(n in ('dense_mmr', 'heuristic_controller') for n in canonical) and (backends != ['dense'] or graph_path):
        raise ValueError("Adaptive retrieval/controllers require plain dense backend")
    if 'comparison_evidence' in canonical and (backends != ['colbert'] or graph_path):
        raise ValueError('comparison_evidence requires plain ColBERT')
    if 'bounded_repair' in canonical and graph_path:
        raise ValueError('bounded_repair requires a plain retrieval backend')
    if crag_max_grades not in (1, 2) or controller_grader_budget not in (0, 1, 2):
        raise ValueError("CRAG grades must be 1-2; controller budget must be 0-2")
    if crag_pool_k < 4 or adaptive_k < 1 or adaptive_fetch_k < adaptive_k or not 0 <= adaptive_lambda <= 1:
        raise ValueError("Invalid retrieval budget")
    if router_model is not None and not Path(router_model).is_file():
        raise FileNotFoundError(router_model)
    eval_path = Path(eval_set) if eval_set is not None else root/'eval/eval_set.json'
    dataset = json.loads(eval_path.read_text(encoding='utf-8'))
    if frozen_eval:
        frozen=json.loads(Path(frozen_eval).read_text())
        if (frozen.get('schema')!='frozen-evaluation-v1' or not frozen.get('review_declaration')
                or frozen.get('canonical_sha256')!=digest(dataset)):
            raise ValueError('Frozen evaluation hash or review declaration does not match dataset')
    questions = dataset['questions']
    if len({q['id'] for q in questions}) != len(questions):
        raise ValueError("Duplicate dataset question IDs")
    registry_file = Path(registry_path) if registry_path else root/'config/papers.json'
    registry_data = json.loads(registry_file.read_text()) if registry_file.exists() else dataset['metadata']['papers']
    if registry_path and not registry_file.exists():
        raise FileNotFoundError(registry_file)
    registry = PaperRegistry(registry_data)
    if ids is not None:
        requested = set(ids)
        unknown = requested - {q['id'] for q in questions}
        if unknown:
            raise ValueError(f"Unknown evaluation IDs: {sorted(unknown)}")
        questions = [q for q in questions if q['id'] in requested]
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        questions = questions[:limit]
    if not questions:
        raise ValueError("No evaluation questions selected")
    if work_first is not None and not 1 <= work_first <= len(questions):
        raise ValueError('--work-first must select at least one and at most the full question set')
    if opening_only and (not opening_ids or work_first is not None):
        raise ValueError('--opening-only requires --opening-ids and cannot be combined with --work-first')
    by_id = {q['id']: q for q in questions}
    if opening_ids is not None:
        opening_ids = list(opening_ids)
        if not opening_ids or len(opening_ids) != len(set(opening_ids)) or set(opening_ids) - by_id.keys():
            raise ValueError('--opening-ids must be distinct IDs within the frozen question set')
    work = [by_id[qid] for qid in opening_ids] if opening_only else questions[:work_first]
    from rag_lab.core.settings import index_locations,require_aligned_indexes
    _,colbert_root=index_locations(root,chroma_path)
    if set(backends)=={'dense','colbert'} or (
        'heuristic_controller' in canonical and (colbert_root/'data/colbert_index').exists()
    ):
        require_aligned_indexes(root,chroma_path)
    selected_provider = resolve_provider(provider)
    cloud_config = {}
    spend = None
    if selected_provider == 'gemini_cloud':
        from .batch_judge import DEFAULT_OUTPUT_TOKENS, judge_identity
        from .spend import BenchmarkSpend, estimate
        from rag_lab.llms.cloud import CloudSettings

        settings = CloudSettings.from_env()
        if settings.location != 'global':
            raise ValueError('Cloud benchmark cost estimates require the global endpoint')
        from rag_lab.retrieval.bundle import verify_bundle
        bundle = verify_bundle(root)
        if chroma_path or os.getenv('RAG_CHROMA_PATH') or os.getenv('RAG_COLBERT_ROOT'):
            raise ValueError('Use the sealed bundle index paths for the Cloud benchmark')
        judge_tokens = DEFAULT_OUTPUT_TOKENS if judge_max_output_tokens is None else judge_max_output_tokens
        if judge_tokens < 1:
            raise ValueError('--judge-max-output-tokens must be positive')
        generation_model = resolve_model(selected_provider, model)
        for tier in {settings.tier, 'standard'}:
            estimate(generation_model, tier, 0, 0)
        cloud_config = {'bundle_sha256': digest(bundle), 'batch_judge': judge_identity(judge_tokens)}
        if max_estimated_usd is not None or not preflight:
            spend = BenchmarkSpend(results, max_estimated_usd)
    elif judge_max_output_tokens is not None:
        raise ValueError('--judge-max-output-tokens applies to a Cloud benchmark')
    if preflight:
        resolved_model = resolve_model(selected_provider, model)
    else:
        llm = build_chat_model(model=model, provider=provider) if provider else build_chat_model(model=model)
        resolved_model = llm.model_name
    if spend and not preflight:
        llm._transport.spend = spend
    dense_path,_=index_locations(root,chroma_path)
    config = dict(strategies=strategies, backends=backends, model=resolved_model,
                  question_ids=[q['id'] for q in questions],
                  registry_sha256=digest(registry_data),
                  chroma_path=str(dense_path),
                  chroma_collection=chroma_collection or os.environ.get('RAG_CHROMA_COLLECTION', 'langchain'),
                  graph_path=str(Path(graph_path).resolve()) if graph_path else None,
                  router_model=str(Path(router_model).resolve()) if router_model else None,
                  verify_on_warning=verify_on_warning, adaptive_k=adaptive_k,
                  adaptive_fetch_k=adaptive_fetch_k, adaptive_lambda=adaptive_lambda,
                  crag_max_grades=crag_max_grades, crag_pool_k=crag_pool_k,
                  controller_grader_budget=controller_grader_budget,
                  controller_require_colbert=controller_require_colbert,
                  response_cache_enabled=bool(os.environ.get('RAG_GPT_CACHE')))
    config['inference'] = inference_identity(selected_provider, config['model'])
    config.update(cloud_config)
    if opening_ids is not None:
        config['opening_question_ids'] = opening_ids
    config['frozen_eval_sha256']=digest(json.loads(Path(frozen_eval).read_text())) if frozen_eval else None
    experiment=manifest(root, dataset, config)
    experiment_id = bind(results, experiment)
    if preflight:
        return {'experiment_id': experiment_id, 'questions': len(questions),
                'expected_rows': len(questions) * len(backends) * len(strategies),
                'work_rows': len(work) * len(backends) * len(strategies),
                'inference': config['inference'],
                **({'opening_question_ids': opening_ids} if opening_ids is not None else {}),
                **({'batch_judge': cloud_config['batch_judge']} if cloud_config else {}),
                **({'available_estimated_usd': spend.available() / 1_000_000} if spend else {})}
    corpus_id=digest({'artifacts':{k:v for k,v in experiment['artifacts'].items() if k!='router_model'},
                      'registry':config['registry_sha256']})
    expected = {(strategy, backend + ('+graph' if graph_path else ''), question['id'])
                for strategy in strategies for backend in backends for question in questions}
    done = set()
    for row in read_jsonl(results):
        if row.get('experiment_id') != experiment_id:
            raise ValueError("Checkpoint row belongs to another experiment")
        key = (row['strategy'], row['backend'], row['id'])
        if key not in expected:
            raise ValueError(f'Unexpected checkpoint row: {key}')
        if key in done:
            raise ValueError(f"Duplicate checkpoint row: {key}")
        if not usable_generation(row):
            raise ValueError("Invalid checkpoint outcome; use a new output filename")
        done.add(key)
    questions = work
    count = 0
    for backend_name in backends:
        backend_key = backend_name + '+graph' if graph_path else backend_name
        if all((n, backend_key, q['id']) in done for n in strategies for q in questions):
            continue
        raw_store = create_backend(backend_name, root, chroma_path, chroma_collection)
        for name in strategies:
            pipeline = build_pipeline(name, raw_store, llm, registry, root=root, backend=backend_name,
                                      graph_path=graph_path, verify_on_warning=verify_on_warning,
                                      adaptive_k=adaptive_k, adaptive_fetch_k=adaptive_fetch_k,
                                      adaptive_lambda=adaptive_lambda, crag_max_grades=crag_max_grades,
                                      crag_pool_k=crag_pool_k, controller_grader_budget=controller_grader_budget,
                                      controller_require_colbert=controller_require_colbert,
                                      router_model=router_model, backend_loader=create_backend)
            for q in questions:
                key = (name, backend_key, q['id'])
                if key in done:
                    continue
                # Runtime receives question text only; labels are attached after inference.
                before = usage_snapshot(llm)
                predicted = classify_question(q['question'])
                try:
                    result = pipeline.run_with_trace(q['question'])
                except (InferenceError, ConnectionError, TimeoutError) as exc:
                    append_jsonl(results.with_suffix(results.suffix + '.events.jsonl'), {
                        'experiment_id': experiment_id, 'strategy': name, 'backend': backend_key,
                        'id': q['id'], 'status': 'interrupted', 'error_code': getattr(exc, 'code', type(exc).__name__),
                        'inference_usage': usage_delta(llm, before),
                    })
                    print(f"Inference interrupted at {backend_key}/{name}/{q['id']}; "
                          f"{count} completed rows preserved: {exc}", file=sys.stderr)
                    if strict:
                        raise
                    return count
                row = {**result.to_dict(), 'id': q['id'], 'strategy': name, 'backend': backend_key,
                       'question_type': q.get('question_type'), 'ground_truth': q.get('ground_truth'),
                       'source_documents': q.get('source_documents'), 'model': config['model'],
                       'runtime_question_type': predicted.question_type,
                       'provider': selected_provider, 'inference': config['inference'],
                       'inference_usage': usage_delta(llm, before),
                       'experiment_id': experiment_id, 'corpus_id':corpus_id,
                       'index_fingerprints':{k:v for k,v in experiment['artifacts'].items() if k!='router_model'},
                       'retrieval_config': config}
                append_jsonl(results, row)
                done.add(key)
                count += 1
    return count

def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path(os.environ.get('RAG_ARTIFACT_ROOT', '.')))
    p.add_argument("--output",type=Path,default=Path("eval/generated_gpt.jsonl"))
    p.add_argument("--eval-set",type=Path,default=None,
                   help="JSON evaluation split; default eval/eval_set.json")
    p.add_argument("--model")
    p.add_argument("--provider", choices=PROVIDERS)
    p.add_argument("--router-model",type=Path)
    p.add_argument("--registry",type=Path,help="Corpus paper registry, independent of evaluation labels")
    p.add_argument("--frozen-eval",type=Path,help="Verify a reviewed evaluation freeze before inference")
    p.add_argument("--strategies",nargs="+",default=DEFAULT_STRATEGIES)
    p.add_argument("--backends",nargs="+",default=["dense"],choices=["dense","colbert"])
    p.add_argument("--limit",type=int)
    p.add_argument("--ids",nargs="+",help="Select specific evaluation IDs for matched paired generation")
    p.add_argument('--work-first', type=int, help='Execute only this many of the frozen question IDs')
    p.add_argument('--opening-ids', nargs='+', help='Bind the opening cohort while preserving the full question set')
    p.add_argument('--opening-only', action='store_true', help='Execute only the bound opening cohort')
    p.add_argument('--judge-max-output-tokens', type=int, help='Freeze a Cloud Batch judge output token limit')
    p.add_argument('--preflight', action='store_true', help='Bind and print the experiment without inference')
    p.add_argument('--max-estimated-usd', help='Local estimate ceiling shared by Cloud generation and Batch jobs')
    p.add_argument("--chroma-path",type=Path,help="Existing, nonempty Chroma index")
    p.add_argument("--chroma-collection",help="Collection name (default: langchain)")
    p.add_argument("--graph",type=Path,help="Optional built scientific evidence graph")
    p.add_argument("--verify-on-warning",action="store_true",help="Spend one additional GPT call for uncertain answers")
    p.add_argument("--crag-max-grades",type=int,choices=[1,2],default=2)
    p.add_argument("--crag-pool-k",type=int,default=28)
    p.add_argument("--controller-grader-budget",type=int,choices=[0,1,2],default=1)
    p.add_argument("--controller-require-colbert",action="store_true")
    p.add_argument("--adaptive-k",type=int,default=4)
    p.add_argument("--adaptive-fetch-k",type=int,default=20)
    p.add_argument("--adaptive-lambda",type=float,default=.5,
                   help="MMR relevance weight for adaptive cross-paper questions")
    a=p.parse_args(argv)
    if a.adaptive_k < 1 or a.adaptive_fetch_k < a.adaptive_k or not 0 <= a.adaptive_lambda <= 1:
        p.error("require adaptive_k >= 1, adaptive_fetch_k >= adaptive_k, lambda in [0,1]")
    from .spend import output_lock
    try:
        with output_lock(a.output):
            result = generate(a.root,a.output,a.strategies,a.backends,a.model,a.limit,a.graph,
                              a.verify_on_warning,a.chroma_path,a.chroma_collection,
                              a.adaptive_k,a.adaptive_fetch_k,a.adaptive_lambda,a.ids,
                              a.crag_max_grades,a.crag_pool_k,
                              a.controller_grader_budget,a.controller_require_colbert,
                              a.eval_set, a.router_model, a.registry, a.frozen_eval, provider=a.provider,
                              work_first=a.work_first, opening_ids=a.opening_ids, opening_only=a.opening_only,
                              judge_max_output_tokens=a.judge_max_output_tokens, preflight=a.preflight, strict=True,
                              max_estimated_usd=a.max_estimated_usd)
    except (InferenceError, OSError, ValueError, ConnectionError, TimeoutError) as exc:
        p.exit(1, f'{p.prog}: {exc}\n')
    print(json.dumps(result, indent=2) if a.preflight else f'Generated: {result}')
    return 0

if __name__=="__main__": raise SystemExit(main())
