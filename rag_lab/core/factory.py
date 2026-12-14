"""Shared strategy and evidence pipeline construction for CLI and dashboard."""
from pathlib import Path
from rag_lab.retrieval.backend_factory import create_backend
from rag_lab.retrieval.provenance import ProvenanceStore
from rag_lab.retrieval.adaptive_store import AdaptiveRetrievalStore
from rag_lab.core.pipeline import EvidenceAwarePipeline

ALIASES = {'adaptive': 'dense_mmr', 'adaptive_v2': 'heuristic_controller'}
BASE_STRATEGIES = ('naive', 'multi_query', 'rag_fusion', 'hyde', 'step_back', 'decomposition', 'crag')
STRATEGIES = (*BASE_STRATEGIES, 'crag_v6', 'dense_mmr', 'heuristic_controller', 'learned_router',
              'bounded_repair', 'comparison_evidence')


def make_strategy(name, backend, llm, registry=None, *, crag_max_grades=2, crag_pool_k=28,
                  root=Path('.')):
    if name in ('bounded_repair', 'comparison_evidence'):
        from tokenizers import Tokenizer
        from rag_lab.strategies.bounded_repair import BoundedRepairStrategy, SelectedEvidenceStrategy, TOKENIZER_PATH

        tokenizer_path = Path(root) / TOKENIZER_PATH
        if not tokenizer_path.is_file():
            raise FileNotFoundError(f'{name} requires the local BGE tokenizer at {tokenizer_path}')
        tokenizer = Tokenizer.from_file(str(tokenizer_path))

        def count_tokens(text):
            return len(tokenizer.encode(text, add_special_tokens=False).ids)

        if name == 'comparison_evidence':
            from rag_lab.retrieval.comparison_evidence import ComparisonEvidenceRetriever
            return SelectedEvidenceStrategy(ComparisonEvidenceRetriever(backend, registry, count_tokens), llm, name)
        return BoundedRepairStrategy(backend, llm, registry, count_tokens)

    from rag_lab.strategies.naive import NaiveStrategy
    from rag_lab.strategies.multi_query import MultiQueryStrategy
    from rag_lab.strategies.rag_fusion import RagFusionStrategy
    from rag_lab.strategies.hyde import HydeStrategy
    from rag_lab.strategies.step_back import StepBackStrategy
    from rag_lab.strategies.decomposition import DecompositionStrategy
    from rag_lab.strategies.adaptive import AdaptiveNaiveStrategy
    from rag_lab.strategies.crag import CRAGStrategy
    if name == 'crag':
        return CRAGStrategy(backend, llm, registry=registry, max_grades=crag_max_grades, pool_k=crag_pool_k)
    classes = dict(naive=NaiveStrategy, multi_query=MultiQueryStrategy,
                   rag_fusion=RagFusionStrategy, hyde=HydeStrategy,
                   step_back=StepBackStrategy, decomposition=DecompositionStrategy,
                   dense_mmr=AdaptiveNaiveStrategy, adaptive=AdaptiveNaiveStrategy)

    if name == "crag_v6":
        from rag_lab.strategies.crag_v6 import CRAGV6Strategy

        return CRAGV6Strategy(
            backend,
            llm,
            registry=registry,
            pool_k=crag_pool_k,
        )

    if name not in classes:
        raise ValueError(f'Unknown strategy: {name}')

    return classes[name](backend, llm=llm)


def build_pipeline(name, raw_store, llm, registry, *, root=Path('.'), backend='dense',
                   graph_path=None, verify_on_warning=False, adaptive_k=4,
                   adaptive_fetch_k=20, adaptive_lambda=.5, crag_max_grades=2,
                   crag_pool_k=28, controller_grader_budget=1,
                   controller_require_colbert=False, router_model=None,
                   backend_loader=None, legacy_scope=False):
    name = ALIASES.get(name, name)
    if name not in STRATEGIES:
        raise ValueError(f'Unknown strategy: {name}')
    if name in ('dense_mmr', 'heuristic_controller') and (backend != 'dense' or graph_path):
        raise ValueError(f'{name} requires plain dense backend')
    if name == 'comparison_evidence' and (backend != 'colbert' or graph_path):
        raise ValueError('comparison_evidence requires plain ColBERT')
    if name == 'bounded_repair' and graph_path:
        raise ValueError('bounded_repair requires a plain retrieval backend')
    if graph_path:
        from rag_lab.retrieval.evidence_augmented import EvidenceAugmentedVectorStore
        from rag_lab.knowledge.evidence_graph import EvidenceGraph
        raw_store = EvidenceAugmentedVectorStore(raw_store, EvidenceGraph.load(graph_path))
    if name == 'dense_mmr':
        raw_store = AdaptiveRetrievalStore(raw_store, k=adaptive_k, fetch_k=adaptive_fetch_k,
                                          lambda_mult=adaptive_lambda)
    store = ProvenanceStore(raw_store, registry)
    if name == 'heuristic_controller':
        from rag_lab.strategies.adaptive_v2 import AdaptiveV2Strategy
        pools = {'dense': store}
        from rag_lab.core.settings import index_locations
        _,colbert_root=index_locations(root)
        folder = colbert_root / 'data' / 'colbert_index'
        if folder.is_dir() and any(folder.iterdir()):
            colbert=(backend_loader or create_backend)('colbert', root)
            dense_hash=getattr(raw_store,'corpus_sha256',None)
            colbert_hash=getattr(colbert,'corpus_sha256',None)
            if (dense_hash or colbert_hash) and dense_hash!=colbert_hash:
                raise ValueError('Controller backends were built from different or unverified corpora')
            pools['colbert'] = ProvenanceStore(colbert, registry)
        elif controller_require_colbert:
            raise FileNotFoundError(f'Controller requires ColBERT index at {folder}')
        runner = AdaptiveV2Strategy(pools, llm, registry, max_grader_calls=controller_grader_budget,
                                    crag_pool_k=crag_pool_k)
    elif name == 'learned_router':
        from rag_lab.routing.adaptive_router import AdaptiveRouter
        alternatives = {n: make_strategy(n, store, llm, registry, crag_max_grades=crag_max_grades,
                                         crag_pool_k=crag_pool_k) for n in BASE_STRATEGIES}
        runner = AdaptiveRouter(alternatives, model_path=router_model, backend=backend)
    else:
        runner = make_strategy(name, store, llm, registry, crag_max_grades=crag_max_grades,
                               crag_pool_k=crag_pool_k, root=root)
    # Verification shares the selected model and transport, not an implicit environment default.
    return EvidenceAwarePipeline(runner, verify_on_warning=verify_on_warning, registry=registry,
                                 legacy_scope=legacy_scope,
                                 verifier=getattr(llm, '_transport', None))
