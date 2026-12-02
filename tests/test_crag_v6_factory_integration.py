"""Guard registration and construction of the experimental CRAG v6 arm.

No external index, embedding provider, or GPT inference is used.
"""
from rag_lab.core.factory import (
    ALIASES, BASE_STRATEGIES, STRATEGIES, build_pipeline, make_strategy,
)
from rag_lab.knowledge.paper_registry import PaperRegistry
from rag_lab.strategies.crag_v6 import CRAGV6Strategy


def _registry():
    return PaperRegistry([{"short_id": "xpinn", "file": "xpinn.pdf"}])


def test_crag_v6_is_explicit_and_not_an_alias_or_automatic_router_arm():
    assert "crag_v6" in STRATEGIES
    assert "crag_v6" not in BASE_STRATEGIES
    assert ALIASES.get("crag_v6", "crag_v6") == "crag_v6"


def test_crag_v6_factory_uses_supplied_backend_and_budget():
    backend, llm, registry = object(), object(), _registry()
    runner = make_strategy("crag_v6", backend, llm, registry, crag_pool_k=19)
    assert isinstance(runner, CRAGV6Strategy)
    assert runner.vectorstore is backend
    assert runner.llm is llm
    assert runner.registry is registry
    assert runner.source_retriever.pool_k == 19


def test_crag_v6_pipeline_wraps_source_provenance():
    raw_store, llm, registry = object(), object(), _registry()
    pipeline = build_pipeline("crag_v6", raw_store, llm, registry)
    assert isinstance(pipeline.strategy, CRAGV6Strategy)
    assert pipeline.strategy.vectorstore.base is raw_store
    assert pipeline.strategy.registry is registry


class EmptyStore:
    def as_retriever(self, search_kwargs=None):
        class EmptyRetriever:
            def invoke(self, query, config=None, **kwargs):
                return []
        return EmptyRetriever()

    def similarity_search(self, query, k=4, **kwargs):
        return []


def test_crag_v6_pipeline_abstains_offline_without_evidence():
    pipeline = build_pipeline("crag_v6", EmptyStore(), object(), _registry())
    result = pipeline.run_with_trace("What distinguishes XPINN?")
    assert result.answer == "Insufficient retrieved evidence to answer this question."
    assert result.trace["crag_v6"]["action"] == "abstain"
