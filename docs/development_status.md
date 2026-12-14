> Research handoff excerpt · Matched-budget retrieval, repair and selection studies. Full document retained in the original checkout.

### Offline matched-budget retrieval results

All four methods completed the 24 frozen queries with zero Cloud inference calls. Every method packed six passages per question. Fusion averaged 16.6 unique candidates under the 20-candidate ceiling after merging duplicates. The lookup timings cover local query encoding and ranking where applicable.

| Method | Candidate facet recall | Final-context facet recall | All facets in context | Warm lookup p50 / p95 |
| --- | ---: | ---: | ---: | ---: |
| Exact BGE | 64.6% | 50.0% | 11/24 | 31.8 / 49.3 ms |
| ColBERT | 81.3% | 70.8% | 16/24 | 914.6 / 964.2 ms |
| SQLite FTS5 BM25 | 79.2% | 60.4% | 14/24 | 3.6 / 4.7 ms |
| BGE + BM25 RRF | 70.8% | 60.4% | 14/24 | 35.1 / 37.8 ms |

ColBERT gained 20.8 percentage points over BGE on final-context facet recall, with five wins and 19 ties. Its gain over BM25 was 10.4 points, with three wins, 20 ties and one loss. BM25 and fusion tied on mean final-context recall, with one win apiece. Across the four cross-paper questions, final-context recall was 37.5% for BM25 and fusion and 25.0% for both model-based retrievers. The experiment supports ColBERT as the higher-recall fixed control and BM25 as the low-latency control for a follow-up. The small, assistant-reviewed four-family cohort measures retrieved evidence under this protocol. Answer correctness and generalization to additional families require a separate comparison.

The holdout freeze reproduced byte for byte. A separate verification recomputed the scores for all 96 method-question pairs, matched the frozen hashes and verified the candidate, passage and tokenizer limits. The repository suite passed 205 tests. [Full results with per-query evidence](../data/benchmarks/m2-m3-20261210/retrieval-result.json) · [ColBERT index manifest](../data/benchmarks/m2-m3-20261210/data/colbert_manifest.json) · [BGE vector manifest](../data/benchmarks/m2-m3-20261210/data/bge_vectors.manifest.json)

### M4 bounded repair pilot

The opt-in `bounded_repair` strategy is registered for the CLI, dashboard and benchmark runner. It checks the packed context for a missing explicitly named paper or a substantial gap in query terms, then permits one targeted lookup. The paired pilot reserved 14 initial candidates and six for repair. All arms shared the 20-candidate ceiling, six-passage ceiling and 4,000 BGE wordpiece ceiling. The comparison used the 24-question exploratory holdout. The policy and the five-point advancement threshold were frozen before scoring. [Strategy](../rag_lab/strategies/bounded_repair.py) · [Frozen policy](../data/benchmarks/m2-m3-20261210/m4-policy.frozen.json)

| Method | Final-context facet recall | All facets found | Second lookups | p95 lookup and selection |
| --- | ---: | ---: | ---: | ---: |
| Fixed ColBERT | 70.8% | 16/24 | 0 | 1,088 ms |
| Fixed BM25 | 60.4% | 14/24 | 0 | 17 ms |
| Source-only repair | 70.8% | 16/24 | 1 | 1,227 ms |
| Always repair | 72.9% | 16/24 | 24 | 2,254 ms |
| Adaptive repair | 70.8% | 16/24 | 3 | 1,353 ms |

**Decision.** Keep the current fixed controls for further comparison. Adaptive repair tied fixed ColBERT on all 24 queries, falling short of the five-percentage-point gain required to advance it. The gap check missed cases where relevant passages were retrieved but ranked below the context cutoff. In another case the repair recovered a named paper without recovering the required evidence from that paper. Cross-paper recall remained 25.0% for the ColBERT-based arms and 37.5% for BM25 across four questions. [Pilot results with per-query context and traces](../data/benchmarks/m2-m3-20261210/m4-pilot-result.json)

The offline representation check retained 29.9% of required facets when it used only two query-matched lines per selected adaptive passage, compared with 70.8% with full passages. The evaluation measured retained source evidence. A factory integration test exercised one synthesis call with a test model and verified that its prompt used the exact original passages in the trace. The pilot made zero Cloud inference calls. The verifier checked both fixed arms against their M3 selections and recomputed the 120 contexts and their evidence scores under the frozen limits.

### Context selection follow-up

The offline selector balances retrieval rank, weighted query matches, and coverage of query terms that the context has yet to include. It discounts overlap among passages from the same paper and gives a bonus to explicitly requested papers that have yet to appear in the context. It uses one ranked list per backend and keeps the existing 20-candidate, six-passage, 4,000-wordpiece limits. The M5 replay exactly reproduced the two original packed contexts for each question before scoring the alternative. [Selector](../rag_lab/retrieval/context_selection.py) · [Replay runner](../scripts/holdout_20261210/compare_context_selection.py) · [M5 development replay](../data/benchmarks/context-selection-20261211/development.json)

The confirmation used 24 single-paper questions and 34 required facets across six fresh paper families. The assistant reviewed the reference evidence against the pinned PDFs and froze it before retrieval. The isolated corpus preserves all 2,587 M5 passages byte for byte and adds 653 passages. The confirmation ColBERT index used a copy of the M5 index and appended local embeddings under the same checkpoint and existing centroids. Both ColBERT selectors saw the same rankings, and both BM25 selectors saw the same rankings. [Frozen policy](../data/benchmarks/context-selection-20261211/policy.json) · [Source manifest](../data/benchmarks/context-selection-20261211/data/corpus.manifest.json) · [Private references](../data/benchmarks/context-selection-20261211/references.private.json)

The six paper families cover finite-basis PINNs, gradient-enhanced PINNs, graph neural Galerkin methods, an implicit Poisson GNN, a PINN–FEM comparison, and finite-volume scheme discovery. [FBPINNs](https://arxiv.org/abs/2107.07871v1) · [gPINNs](https://arxiv.org/abs/2111.02801v1) · [Graph neural Galerkin networks](https://arxiv.org/abs/2107.12146v1) · [Psi-GNN](https://arxiv.org/abs/2302.10891v1) · [PINN–FEM comparison](https://arxiv.org/abs/2302.04107v1) · [Finite-volume scheme discovery](https://arxiv.org/abs/2508.19052v1)

| Retrieval and selection | M5 development final-context coverage | Fresh-family final-context coverage | Fresh-family p95 lookup and selection |
| --- | ---: | ---: | ---: |
| Fixed ColBERT | 43.3% | 62.5% | 1,439.4 ms |
| ColBERT with query-coverage selection | 53.6% | 60.4% | 1,444.7 ms |
| Fixed BM25 | 46.9% | 56.3% | 25.7 ms |
| BM25 with query-coverage selection | 49.4% | 52.1% | 28.9 ms |

On the fresh questions, the prespecified treatment beat fixed BM25 by 4.17 percentage points, with a paper-family bootstrap interval from −8.33 to +16.67 points. It missed the five-point threshold, the positive lower-bound requirement, and the fixed ColBERT guard by 2.08 points. On identical ColBERT rankings, it improved two questions and hurt three. The selector stays available for offline replay. Both fixed controls remain in use, and learned routing remains deferred. The comparison used zero Cloud inference calls. [Fresh-family results](../data/benchmarks/context-selection-20261211/confirmation.json)

### Source-scoped selector replay

The first selector gave a named paper a one-time score bonus. Once it selected one passage from that paper, an unrelated paper could take the remaining slots even when more evidence from the named paper fit. The revised selector first represents each explicitly named paper, then fills from those papers in relevance order. Other candidates can fill unused space. Questions without a recognized paper use the original scoring rule.

On the 24-question, six-family retrospective replay, the change raised mean final-context facet coverage from 60.4% to 72.9% for ColBERT and from 52.1% to 68.8% for BM25. Three ColBERT questions and four BM25 questions improved. Every other question tied its previous score. Against fixed BM25, revised ColBERT gained 16.7 percentage points with a family-clustered 95% interval of +8.3 to +25.0. On the separate 60-question M5 replay, ColBERT rose from 53.6% to 55.3% and BM25 held at 49.4%. Both replays used the saved rankings, original passage and token limits, and exact fixed-context hash checks. These are retrospective retrieval measurements. Answer correctness and generalization to new paper families still require independent evaluation. [Six-family replay](../data/benchmarks/context-selection-20261211/confirmation-replay-v2.json) · [M5 replay](../data/benchmarks/context-selection-20261211/development-replay-v2.json)

### Source-scoped lexical retrieval

The offline retriever uses explicit paper names from the question to scope BM25. It removes matched paper names and common question words from the search terms. When the question names several papers, it interleaves their rankings. Questions with unresolved scope use a corpus-wide search. The context selector receives up to 20 unique passages with their original citation IDs. [Retriever](../rag_lab/retrieval/scoped_bm25.py)

| Final-context facet coverage | M5 replay, 60 questions | Six-family replay, 24 questions |
| --- | ---: | ---: |
| ColBERT with the previous selector, six passages | 55.3% | 72.9% |
| Global BM25 with the previous selector, six passages | 49.4% | 68.8% |
| Source-scoped BM25, six passages | 63.6% | 72.9% |
| Source-scoped BM25, up to 12 passages | 69.2% | 85.4% |

The 12-passage run used 2,871 and 2,954 wordpieces per question on average, up from 1,472 and 1,495 with six passages. Every context fit within the existing 4,000-wordpiece ceiling. Compared with the six-passage ColBERT selector, the expanded run improved 12 M5 questions and four six-family questions, with one loss in each cohort. The paired gains were 13.9 and 12.5 percentage points. The six-family bootstrap interval for the latter gain ran from +2.1 to +25.0 points. These are retrospective retrieval results. Generated answers were outside this evaluation. [M5 comparison](../data/benchmarks/context-selection-20261211/development-scoped-bm25.json) · [Six-family comparison](../data/benchmarks/context-selection-20261211/confirmation-scoped-bm25.json)

Use `--replay-current --scoped-bm25 --scoped-context-passages 12` with the offline comparison runner to reproduce both scoped BM25 arms. [Replay runner](../scripts/holdout_20261210/compare_context_selection.py)

### Source-scoped ColBERT retrieval

ColBERT now has an offline comparison arm that uses its existing PLAID source filters. When a question names a paper, the filter supplies the source identity and ColBERT embeds the question with that name removed. It interleaves the rankings for multiple named papers and uses global ColBERT for unresolved scope. The retriever uses the same frozen index and checkpoint. Each arm supplies at most 20 unique candidates and 4,000 wordpieces of context. [Retriever](../rag_lab/retrieval/scoped_colbert.py)

| Final-context facet coverage | M5 replay, 60 questions | Six-family replay, 24 questions |
| --- | ---: | ---: |
| Global ColBERT, six passages | 55.3% | 72.9% |
| Source-scoped ColBERT, six passages | 67.8% | 79.2% |
| Global ColBERT, up to 12 passages | 64.4% | 83.3% |
| Source-scoped ColBERT, up to 12 passages | 76.9% | 83.3% |

At six passages, scoping improved 11 M5 questions and lowered coverage on one. It improved two six-family questions, with the others tied. The 12-passage scoped arm improved 17 and three questions, respectively, compared with the six-passage global baseline, with no losses. Its context averaged 2,967 and 3,016 wordpieces. The source-scoped candidate lists covered 84.2% and 95.8% of the required facets. These retrospective runs measured evidence coverage against reviewed references. [M5 comparison](../data/benchmarks/context-selection-20261211/development-scoped-colbert.json) · [Six-family comparison](../data/benchmarks/context-selection-20261211/confirmation-scoped-colbert.json)

Run the offline comparison with `--replay-current --scoped-colbert --colbert-context-passages 12` in the environment with the pinned local ColBERT checkpoint. [Replay runner](../scripts/holdout_20261210/compare_context_selection.py)
