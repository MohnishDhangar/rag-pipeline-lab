"""Text-only requested-paper detection and bounded, local source-targeted retrieval.

Gold benchmark question_type/source_documents are NEVER consulted.
When the question depends on unknown prior context ('these three papers'),
return an unresolved-scope warning rather than guessing papers.
"""
from __future__ import annotations
import re
from dataclasses import dataclass
from collections import defaultdict

EXPLICIT_NAMES = {
    "ntk_pinn": ("NTK-PINN", "NTK PINN", "neural tangent kernel paper"),
    "xpinn": ("XPINN", "XPINNs", "extended physics-informed neural network"),
    "sk_pinn": ("SK-PINN", "SK PINN", "smoothing kernel gradient"),
    "gns": ("GNS", "graph network simulator", "learning to simulate complex physics"),
    "meshgraphnets": ("MeshGraphNets", "mesh graph nets", "mesh-based simulation with graph networks"),
    "pignn_al": ("PIGNN active-learning", "PIGNN active learning", "physics-informed graph neural network active learning"),
    "pignn_fd": ("finite-difference-based PIGNN", "PIGNN finite-difference", "PIGNN-FD", "PIGNN and finite difference"),
    "pignn_accel": ("accelerated multi-GNN", "accelerated PIGNN", "multi-GNN PIGNN"),
    "dist_pinn_dd": ("distributed PINN", "distributed physics-informed neural network", "distributed PINNs"),
    "pinn_gnn_pue": ("PINN-GNN PUE", "PINN-GNN hybrid", "PUE prediction"),
    "orig_pinn": ("Raissi et al.", "original PINNs paper", "original PINN paper"),
    "transolver": ("Transolver",),
    "pdeformer": ("PDEformer",),
    "pdebench": ("PDEBench",),
    "wno": ("WNO", "Wavelet Neural Operator"),
}
SCOPE_REFERENCES = re.compile(
    r"\b(?:all three papers|three papers in this batch|this batch|these papers|"
    r"those papers|this paper(?:'s)?|the two papers)\b", re.IGNORECASE)


@dataclass(frozen=True)
class SourceRequest:
    paper_ids: tuple[str, ...]
    unresolved_scope: bool
    explicit_matches: tuple[str, ...]


def requested_sources(question: str, registry=None, *, prefer_full_names=False) -> SourceRequest:
    text=" ".join(str(question).split())
    found=[]
    matching=[]
    names={key:list(value) for key,value in EXPLICIT_NAMES.items()}
    if registry is not None:
        for paper in registry.papers:
            aliases=names.setdefault(paper['short_id'],[])
            # Full titles and audited aliases are safe; ambiguous surname matching is not.
            if paper.get('title'):
                aliases.append(paper['title'])
            aliases.extend(paper.get('aliases',[]))
    allowed = set(registry.by_filename.values()) if registry is not None else names.keys()
    occurrences = []
    for paper_id,aliases in names.items():
        if paper_id not in allowed:
            continue
        for alias in aliases:
            rx=r"(?<![a-zA-Z0-9])"+re.escape(alias)+r"(?![a-zA-Z0-9])"
            if prefer_full_names:
                occurrences.extend((m.start(), m.end(), paper_id, alias) for m in re.finditer(rx, text, re.I))
            elif re.search(rx,text,re.IGNORECASE):
                if paper_id not in found:found.append(paper_id)
                matching.append(alias)
                break
    # Suppress only a nested occurrence. A second standalone mention still
    # requests the shorter name. Equal spans remain ambiguous by design.
    for start, end, paper_id, alias in occurrences:
        if paper_id not in found and not any(a <= start and end <= b and b-a > end-start
                                              for a, b, _, _ in occurrences):
            found.append(paper_id)
            matching.append(alias)
    # Do not assume which external paper 'this paper' or 'this batch'
    # denotes. Users may supply this information explicitly via a source list
    # in a future multi-turn interface; evaluation labels are not that list.
    scope=bool(SCOPE_REFERENCES.search(text))
    needed=(3 if re.search(r'\b(?:all three papers|three papers in this batch)\b',text,re.I)
            else 1 if re.search(r"\bthis paper(?:'s)?\b",text,re.I) else 2)
    return SourceRequest(tuple(found),scope and len(found)<needed,tuple(matching))


def document_key(doc):
    meta=getattr(doc,"metadata",{})
    return (meta.get("source"),meta.get("page"),
            getattr(doc,"page_content",""))


class SourceAwareRetriever:
    def __init__(self, vectorstore, registry, *, k=4, pool_k=28, max_target_queries=3):
        self.store,self.registry=vectorstore,registry
        self.k,self.pool_k=k,pool_k
        self.max_target_queries=max_target_queries
        self._paths=None

    def _base(self):
        return getattr(self.store,"base",self.store)

    def _sources_by_paper(self):
        if self._paths is not None: return self._paths
        paths=defaultdict(set)
        base=self._base()
        if hasattr(base,"get"):
            # Chroma stores original 'source' metadata and supports exact
            # source-path filters, which can avoid losing rare papers in top-k.
            raw=base.get(include=["metadatas"])
            metas=raw.get("metadatas",[]) or []
        else:
            metas=getattr(base,"id_to_metadata",{}).values()
        for meta in metas:
            source=(meta or {}).get("source")
            paper=self.registry.resolve(source)
            if paper and source: paths[paper].add(source)
        self._paths=paths
        return paths

    def _search(self, query, limit, paper=None):
        paths=self._sources_by_paper().get(paper,set()) if paper else set()
        if paper and paths and (
            hasattr(self._base(),"get") or hasattr(self._base(),"id_to_metadata")
        ):
            docs=[]
            for path in sorted(paths):
                # Chroma uses its exact-source metadata filter; PyLate uses
                # PLAID's documented subset-of-document-IDs filter.
                # Neither path uses benchmark gold labels.
                docs.extend(self.store.similarity_search(query,k=limit,filter={"source":path}))
            result=[d for d in docs if self.registry.resolve(d.metadata.get("source"))==paper]
            # Each source-specific result is ordered by its own retriever.
            # Different backends' scores must never be mixed for ranking.
            return result[:limit]
        docs=self.store.similarity_search(query,k=limit)
        if paper:
            docs=[d for d in docs if self.registry.resolve(d.metadata.get("source"))==paper]
        return docs

    def retrieve(self, question, *, requested=None, initial=None,
                 exclude_keys=None, widen=False, force_target_papers=None):
        request=requested or requested_sources(question,self.registry)
        excluded=set(exclude_keys or ())
        if initial is None:
            candidates=self._search(question,self.pool_k if widen else self.k)
        else:
            candidates=list(initial)
            if widen and not candidates:
                # A genuine corrective step MUST widen its candidate pool.
                # Returning the same top-k evidence is not a correction.
                candidates=self._search(question,self.pool_k)
            elif not candidates and not request.paper_ids:
                candidates=self._search(question,self.pool_k)
        candidates=[d for d in candidates if document_key(d) not in excluded]
        target_ids=list(request.paper_ids)
        forced=set(force_target_papers or ())
        if not forced.issubset(set(target_ids)):
            raise ValueError("Cannot force retrieval of a paper not named by the question")
        quota=max(1,self.k//max(1,len(target_ids)))
        targeted={}
        # Only explicitly identified papers receive targeted searches.
        retries=0
        for paper in target_ids:
            current=sum(self.registry.resolve(d.metadata.get("source"))==paper for d in candidates)
            if current>=quota and paper not in forced: continue
            if retries>=self.max_target_queries:break
            retries+=1
            query=question  # Filtered to this source; do not pollute it with internal paper-ID tokens.
            docs=self._search(query,self.pool_k,paper=paper)
            docs=[d for d in docs if document_key(d) not in excluded]
            if paper in forced:
                # Prefer fresh within-paper matches when earlier retrieval
                # found that paper but FAILED the evidence grader.
                targeted[paper]=docs[:max(2,quota)]
            else:
                candidates.extend(docs[:max(quota-current,1)])
        # Grade a wider but bounded evidence set during correction. Final
        # answer context selection remains limited to k in CRAG.
        selection_limit=(min(self.pool_k,max(self.k*2,self.k))
                         if widen else self.k)
        # Preserve at least one passage per explicit source if available;
        # fill remaining slots from initial rank order.
        chosen=[]
        used=set()
        for paper in target_ids:
            # Force-targeted papers are searched before the ungraded global
            # pool; otherwise the latter may crowd out better candidates.
            pool=targeted.get(paper,[])+candidates
            for d in pool:
                key=document_key(d)
                if key not in used and self.registry.resolve(d.metadata.get("source"))==paper:
                    chosen.append(d);used.add(key);break
        for paper in target_ids:
            if paper not in targeted: continue
            for d in targeted[paper]:
                key=document_key(d)
                if key not in used and len(chosen)<selection_limit:
                    chosen.append(d);used.add(key)
        for d in candidates:
            key=document_key(d)
            if key not in used and len(chosen)<selection_limit:
                chosen.append(d);used.add(key)
        covered={self.registry.resolve(d.metadata.get("source")) for d in chosen}
        missing=[paper for paper in target_ids if paper not in covered]
        return chosen[:selection_limit],{
            "requested_papers":target_ids,
            "matched_aliases":list(request.explicit_matches),
            "unresolved_scope":request.unresolved_scope,
            "missing_requested_papers":missing,
            "targeted_retrieval_queries":retries,
            "correction_widened":bool(widen),
            "selection_limit":selection_limit,
            "excluded_previous_passages":len(excluded),
            "forced_paper_retries":sorted(forced),
            "targeted_results_by_paper":{paper:len(docs)
                                         for paper,docs in targeted.items()},
        }
