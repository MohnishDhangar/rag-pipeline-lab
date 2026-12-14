# RAG-Lab research handoff

**14 December 2026 · 12:47 UTC checkpoint**

This branch contains the research handoff from the local **feature/evidence-aware-scientific-rag** checkout at **bcfbfd5**, including its uncommitted source changes. It builds on the public feature branch at **3e722a5**. BM25 remains the default. Independent qualification is pending.

## Start with the evidence

Read [Scientific search in six passages](docs/copilot_focus_report.md) alongside the [aggregate results](docs/copilot_focus_results.json). These are the current measurements. Earlier reports document prior designs and experiments.

| Search mode | Earlier complete displays / 98 | Complete on all three wordings / 40 | Comparisons complete on all three / 20 | Mixed load p95, 55 papers |
| --- | ---: | ---: | ---: | ---: |
| evidence | 96 | 28 | 10 | 1,557 ms |
| compact | 81 | 29 | 13 | 532 ms |

The earlier cohort has 98 answerable questions and two separate negatives. The additional 40 topics include 20 comparisons. Each topic has three wordings with the same anchors. Count the topic once. The first two wordings influenced development. The third followed the evidence ranking freeze, with the same author and topics. The independent 50-item draft remains unexecuted.

Search requests up to 20 hits, counting duplicates and empty slots. A clarification requests zero and counts as a miss on answerable questions. A display has at most six passages and 4,000 BGE wordpieces including headers. Check full evidence coverage and exact paper scope separately.

## Questions for the reviewer

1. **Where is the evidence lost?** On the third wording, evidence had complete candidate pools on 38/40 topics and complete displays on 28/40. Ten misses could have been answered with at most two retrieved passages each. Two pools lacked required evidence. Compare selection changes on frozen pools before proposing extra retrieval. See **rankings**, **fixed_pool_replays** and **wording_series** in the results.
2. **Which tradeoffs survive rewording?** Inspect **compact_comparison** and **latency_current**. Compact improved comparison coverage and latency but lost earlier completions. Check paired uncertainty and family overlap before recommending a default.
3. **When does correction help?** BM25 and ColBERT retrieve passages. Routing and correction choose a strategy or request more evidence. The [24-question repair pilot](docs/development_status.md#m4-bounded-repair-pilot) tied fixed ColBERT at 70.8% facet recall and increased p95 from 1,088 to 1,353 ms. The [earlier CRAG and routing studies](docs/project_history_report.md#october-corrective-retrieval-and-routing-experiments) used different metrics, including exploratory answer judgments with a shared generator and judge. Neither study rules out other adaptive policies. Look for evidence that a proposed trigger can distinguish a missing passage from a poor selection under the same budget.
4. **What could change the decision?** Review the [architecture audit](docs/competitive_architecture_audit.md), [research review](docs/independent_research_review.md), [next study](docs/next_stage_study.md) and [release criteria](docs/copilot_deployment_plan.md). Specify a baseline, measurable gain, latency limit and failure checks before independent testing. Keep the reserved cohort separate from development.

## Source map

- [Serving and scope](rag_lab/copilot/search.py), [evidence selection](rag_lab/retrieval/scientific_evidence.py), [compact search](rag_lab/copilot/compact.py)
- [Repair policy](rag_lab/retrieval/bounded_repair.py), [CRAG v6](rag_lab/strategies/crag_v6.py), [router training](rag_lab/routing/train_router.py)
- [Window replay](scripts/copilot/window_replay.py), [rewording evaluation](scripts/copilot/wording_series.py), [compact experiment](scripts/copilot/compact_study.py)
- [Earlier short-passage results](docs/copilot_sections_report.md), [engineering report](docs/copilot_engineering_report.md), [evaluation contract](docs/evaluation_contract_v2.md)

## Verification and limits

From the repository root, run **sha256sum -c SHA256SUMS** to check every listed file. For unit tests use the [Linux dependency setup](.github/workflows/tests.yml) and run **python -m pytest -q -p no:cacheprovider**. A tokenizer-dependent check may skip without local model files.

The checksum list covers this research handoff. The branch retains earlier public repository files, including historical evaluations and an older documentation archive. Use this guide for the current study.

The aggregate data support offline analysis. Replaying the original benchmark requires separately provisioned papers, models, indexes, questions, annotations and traces. Private benchmark materials, review records, credentials, local environments and unpublished commit history are excluded. References to private files and some historical documents in the original sources will therefore be unavailable. The development status and deployment plan are labeled excerpts. The project history retains the full public report. No external service is required to read the reports.
