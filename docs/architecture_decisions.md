# Architecture decisions

## 2026-12-02 decisions for the first execution

| Decision | State | Revisit trigger |
| --- | --- | --- |
| Make historical evidence immutable with a separate read-only inventory | Implemented offline | A source artifact changes or an additional historical record is recovered |
| Keep v1 generation and judge identities and historical strategies stable | Accepted | Any changed interpretation starts a new contract |
| Use an independently reviewed facet contract and replay exact evidence for prospective runs | Proposed | Offline annotation and validator review, then bounded calibration |
| Adopt one cheap first pass and at most one corrective retrieval pass in the first controller experiment | Research hypothesis | A controlled offline comparison against static fusion and fixed two-pass retrieval |
| Store original passage text by identity alongside bounded per-run facet/evidence associations | Proposed | Judge contract and M3 evidence benchmark stabilize |
| Require a shared transactional budget and reviewed Cloud liability reconciliation ahead of any new paid requests | Gate open | Successful offline enforcement across all paid boundaries plus reconciliation and authorization |
| Defer graph, per-claim multi-call judging, general agent loops and learned router | Deferred | Budget-matched evidence shows incremental advantage over the simpler method |

## Alternative architectures

| Candidate | Mechanism | Fit and decision |
| --- | --- | --- |
| Fixed dense/ColBERT with named-source repair | Existing local paths and CRAG v6 | Essential controls with known behavior and low integration cost |
| Fixed lexical–dense fusion, optional reranking | FTS5 and existing RRF over equal-size candidate pools | First offline challenger. Static improvement may remove the case for a controller |
| Bounded gap-driven retrieval | Per-run facets, one additional retrieval action when an observable gap remains, original passages for synthesis | Preferred experiment after M0 rationale and M3 results |
| Unconditional second pass | Run a fixed additional query at the same total budget | Isolates benefit of targeting from the benefit of processing more evidence |
| SciRAG-style search tree or PaperQA2-style general tool loop | Repeated search, summarize, critique and edit | External scientific reference only while substantial costs and attribution confounds remain |
| Graph-assisted expansion | Verified one-hop references within a versioned bundle | Evaluate only if an offline edge inventory exposes missing evidence that strong rankers cannot retrieve |
| Query-level learned router | Predict a route from question or evidence features | Deferred until reliable matched labels and a measured deterministic baseline exist |

## Operational decision record

The current legacy ledger has a correct lock scope only within one generation path. Rejecting negative, boolean, fractional and malformed monetary inputs closes a local headroom-inflation flaw. It preserves valid legacy files and their format. A new global authorized ledger must have a separate schema and funding and reconciliation status. The [budget plan](credit_budget.md) defines the remaining controls. The local historical inventory has no inference dependency at runtime and writes a new sealed artifact through an exclusive destination. Reconciliation against authoritative provider records is a separate gate. [Legacy ledger](../rag_lab/evaluation/spend.py) · [Inventory implementation](../rag_lab/evaluation/benchmark_inventory.py)

## December 5 decisions

Initialize a single project ledger only from a digest-bound, scoped reconciliation. Predeclare exact requests and conservative per-attempt bounds. A successful reservation authorizes one dispatch, while an ambiguous outcome holds the reservation. A live runner still needs to bind the serialized request and guard the dispatch, staging and result transfer boundaries. Disable legacy live Gemini Cloud execution during development. [Admission journal](../rag_lab/evaluation/project_budget.py) · [Budget controls](credit_budget.md)

Use immutable validated records for known model revisions. Keep alias-only results by request ID for audit and exclude them from reuse. Keep the v1 fingerprint code unchanged. The next v2 implementation must supply an independently reviewed semantic schema and evidence-visibility contract to both transports. [Judgment cache](../rag_lab/evaluation/judge_cache.py) · [Evaluation contract](evaluation_contract_v2.md)
