"""No-GPT dense vs ColBERT late-interaction retrieval benchmark.

python -m rag_lab.evaluation.retrieval_matrix \
  --backends dense colbert --limit 10 --output eval/colbert_retrieval_pilot.jsonl

Measures 4-retrieved-chunk ranking, passage provenance, and per-query time.
ColBERT runs locally; the dense manifest selects local BGE or Gemini queries.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
from rag_lab.retrieval.backend_factory import create_backend
from rag_lab.evaluation.metrics import score_retrieval
from rag_lab.knowledge.paper_registry import PaperRegistry
from rag_lab.retrieval.provenance import ProvenanceStore
from rag_lab.evaluation.jsonl_io import read_jsonl
from rag_lab.utils import append_jsonl
from rag_lab.evaluation.experiment import manifest,bind,digest
from rag_lab.core.settings import index_locations,require_aligned_indexes

VERSION="backend-retrieval-v1"


def benchmark(root, output, *, backends=("dense","colbert"), k=4, limit=None,
              ids=None, chroma_path=None, chroma_collection=None, eval_set=None):
    root=Path(root)
    if k<1 or not backends or len(set(backends))!=len(backends):
        raise ValueError('Require positive k and distinct nonempty backends')
    eval_path=Path(eval_set) if eval_set is not None else root/"eval"/"eval_set.json"
    dataset=json.loads(eval_path.read_text(encoding="utf-8"))
    questions=dataset["questions"]
    if ids is not None:
        wanted=set(ids)
        unknown=wanted-{q["id"] for q in questions}
        if unknown: raise ValueError(f"Unknown question IDs: {sorted(unknown)}")
        questions=[q for q in questions if q["id"] in wanted]
    if limit is not None:questions=questions[:limit]
    registry_path=root/'config/papers.json'
    papers=json.loads(registry_path.read_text()) if registry_path.exists() else dataset['metadata']['papers']
    registry=PaperRegistry(papers)
    if not questions:raise ValueError('No retrieval questions selected')
    if set(backends)=={'dense','colbert'}:require_aligned_indexes(root,chroma_path)
    dense_path,_=index_locations(root,chroma_path)
    identity=manifest(root,dataset,{'strategies':[],'backends':list(backends),
                                   'mode':'retrieval-only','version':VERSION,'k':k,
                                   'question_ids':[q['id'] for q in questions],
                                   'registry_sha256':digest(papers),'chroma_path':str(dense_path),
                                   'chroma_collection':chroma_collection})
    experiment_id=bind(output,identity)
    existing=read_jsonl(output)
    if any(r.get('experiment_id')!=experiment_id for r in existing):
        raise ValueError('Retrieval checkpoint belongs to another experiment')
    complete={(r.get("version"),r.get("backend"),r.get("id"),r.get("k"))
              for r in existing}
    n=0
    if len(complete)!=len(existing):raise ValueError('Duplicate retrieval checkpoint rows')
    for backend in backends:
        if backend not in ("dense","colbert"):
            raise ValueError("Supported backends: dense, colbert")
        base=create_backend(backend,root,chroma_path,chroma_collection)
        store=ProvenanceStore(base,registry)
        retriever=store.as_retriever(search_kwargs={"k":k})
        for q in questions:
            key=(VERSION,backend,q["id"],k)
            if key in complete:continue
            start=time.perf_counter()
            docs=retriever.invoke(q["question"])
            duration=round((time.perf_counter()-start)*1000,2)
            sources=[{
                "id":d.metadata.get("id"),
                "paper_id":d.metadata.get("paper_id"),
                "source":d.metadata.get("source"),
                "pdf_page_number":d.metadata.get("pdf_page_number"),
                "score":d.metadata.get("score"),
            } for d in docs]
            metrics=score_retrieval([s.get("paper_id") for s in sources],
                                    q["source_documents"],k=k)
            append_jsonl(output,{
                "version":VERSION,"backend":backend,
                "experiment_id":experiment_id,"question":q['question'],
                "source_documents":q['source_documents'],
                "mode":"similarity" if backend=="dense" else "maxsim",
                "id":q["id"],"question_type":q.get("question_type"),
                "k":k,"latency_ms":duration,"sources":sources,**metrics,
            })
            complete.add(key);n+=1
    return n


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("."))
    p.add_argument("--eval-set",type=Path,
                   help="JSON evaluation split; default eval/eval_set.json")
    p.add_argument("--output",type=Path,default=Path("eval/retrieval_backends_v1.jsonl"))
    p.add_argument("--backends",nargs="+",choices=["dense","colbert"],
                   default=["dense","colbert"])
    p.add_argument("--k",type=int,default=4)
    p.add_argument("--limit",type=int)
    p.add_argument("--ids",nargs="+")
    p.add_argument("--chroma-path",type=Path)
    p.add_argument("--chroma-collection")
    a=p.parse_args()
    if a.k<1:p.error("k must be positive")
    print("New backend retrieval experiments:",
          benchmark(a.root,a.output,backends=a.backends,k=a.k,limit=a.limit,
                    ids=a.ids,chroma_path=a.chroma_path,
                    chroma_collection=a.chroma_collection,eval_set=a.eval_set))


if __name__=="__main__":main()
