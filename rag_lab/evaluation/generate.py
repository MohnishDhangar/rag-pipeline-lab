"""Manifest-bound generation using the same pipelines as the dashboard."""
import argparse
import json
import os
from pathlib import Path

from rag_lab.llms.gpt_adapter import build_chat_model, InferenceError
from rag_lab.utils import append_jsonl
from rag_lab.evaluation.jsonl_io import read_jsonl
from rag_lab.knowledge.paper_registry import PaperRegistry
from rag_lab.retrieval.backend_factory import create_backend
from rag_lab.retrieval.query_router import classify_question
from rag_lab.core.factory import make_strategy, build_pipeline, STRATEGIES, ALIASES
from rag_lab.core.outcomes import answered, status
from rag_lab.evaluation.experiment import manifest, bind, digest


def usable_generation(row):
    return status(row) == "abstained" or answered(row)


def generate(root, results, strategies, backends, model=None, limit=None, graph_path=None,
             verify_on_warning=False, chroma_path=None, chroma_collection=None,
             adaptive_k=4, adaptive_fetch_k=20, adaptive_lambda=.5, ids=None,
             crag_max_grades=2, crag_pool_k=28, controller_grader_budget=1,
             controller_require_colbert=False, eval_set=None, router_model=None,
             registry_path=None, frozen_eval=None):
    root, results = Path(root), Path(results)
    strategies, backends = list(strategies), list(backends)
    if not strategies or not backends or len(set(strategies)) != len(strategies) or len(set(backends)) != len(backends):
        raise ValueError("Specify nonempty, distinct strategies and backends")
    canonical = [ALIASES.get(n, n) for n in strategies]
    if len(set(canonical)) != len(canonical) or any(n not in STRATEGIES for n in canonical):
        raise ValueError("Unknown strategy or duplicate strategy aliases")
    if any(n in ('dense_mmr', 'heuristic_controller') for n in canonical) and (backends != ['dense'] or graph_path):
        raise ValueError("Adaptive retrieval/controllers require plain dense backend")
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
    from rag_lab.core.settings import index_locations,require_aligned_indexes
    _,colbert_root=index_locations(root,chroma_path)
    if set(backends)=={'dense','colbert'} or (
        'heuristic_controller' in canonical and (colbert_root/'data/colbert_index').exists()
    ):
        require_aligned_indexes(root,chroma_path)
    llm = build_chat_model(model=model)
    dense_path,_=index_locations(root,chroma_path)
    config = dict(strategies=strategies, backends=backends, model=model or llm.model_name,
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
    config['frozen_eval_sha256']=digest(json.loads(Path(frozen_eval).read_text())) if frozen_eval else None
    experiment=manifest(root, dataset, config)
    experiment_id = bind(results, experiment)
    corpus_id=digest({'artifacts':{k:v for k,v in experiment['artifacts'].items() if k!='router_model'},
                      'registry':config['registry_sha256']})
    done = set()
    for row in read_jsonl(results):
        if row.get('experiment_id') != experiment_id:
            raise ValueError("Checkpoint row belongs to another experiment")
        key = (row['strategy'], row['backend'], row['id'])
        if key in done:
            raise ValueError(f"Duplicate checkpoint row: {key}")
        if not usable_generation(row):
            raise ValueError("Invalid checkpoint outcome; use a new output filename")
        done.add(key)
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
                predicted = classify_question(q['question'])
                result = pipeline.run_with_trace(q['question'])
                row = {**result.to_dict(), 'id': q['id'], 'strategy': name, 'backend': backend_key,
                       'question_type': q.get('question_type'), 'ground_truth': q.get('ground_truth'),
                       'source_documents': q.get('source_documents'), 'model': config['model'],
                       'runtime_question_type': predicted.question_type,
                       'experiment_id': experiment_id, 'corpus_id':corpus_id,
                       'index_fingerprints':{k:v for k,v in experiment['artifacts'].items() if k!='router_model'},
                       'retrieval_config': config}
                append_jsonl(results, row)
                done.add(key)
                count += 1
    return count

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("."))
    p.add_argument("--output",type=Path,default=Path("eval/generated_gpt.jsonl"))
    p.add_argument("--eval-set",type=Path,default=None,
                   help="JSON evaluation split; default eval/eval_set.json")
    p.add_argument("--model")
    p.add_argument("--router-model",type=Path)
    p.add_argument("--registry",type=Path,help="Corpus paper registry, independent of evaluation labels")
    p.add_argument("--frozen-eval",type=Path,help="Verify a reviewed evaluation freeze before inference")
    p.add_argument("--strategies",nargs="+",default=["naive","multi_query","rag_fusion","hyde","step_back","decomposition"])
    p.add_argument("--backends",nargs="+",default=["dense"],choices=["dense","colbert"])
    p.add_argument("--limit",type=int)
    p.add_argument("--ids",nargs="+",help="Select specific evaluation IDs for matched paired generation")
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
    a=p.parse_args()
    if a.adaptive_k < 1 or a.adaptive_fetch_k < a.adaptive_k or not 0 <= a.adaptive_lambda <= 1:
        p.error("require adaptive_k >= 1, adaptive_fetch_k >= adaptive_k, lambda in [0,1]")
    print("Generated:",generate(a.root,a.output,a.strategies,a.backends,a.model,a.limit,a.graph,
                                a.verify_on_warning,a.chroma_path,a.chroma_collection,
                                a.adaptive_k,a.adaptive_fetch_k,a.adaptive_lambda,a.ids,
                                a.crag_max_grades,a.crag_pool_k,
                                a.controller_grader_budget,a.controller_require_colbert,
                                a.eval_set, a.router_model, a.registry, a.frozen_eval))

if __name__=="__main__": main()
