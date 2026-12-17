# Implementation status — 2026-10-25

This pass implements the engineering prerequisites for credible adaptive-RAG
experiments. It does not establish a scientific performance advantage.

## Completed

- Removed RAPTOR's active strategy, indexing notebook, tree artifact and index.
- Pruned the approved backups, legacy CRAG implementation, redundant migration
  script, empty stores and duplicate Chroma locations. The duplicate populated
  databases matched the canonical passage metadata before removal. The cleanup
  manifest records 28 deleted files totaling approximately 76.7 MiB.
- Preserved caches, notebook checkpoints and `rag_lab.egg-info`, including
  checkpoint remnants inside otherwise pruned directories. Pre-existing user
  modifications to experiment data, the ColBERT generation notebook, and package
  metadata were left intact.
- Added explicit generation outcomes and strategy-independent abstention handling.
  Verification abstentions are excluded from judging even with nonempty contexts.
- Fixed duplicate generation detection and missing-question checks in four-way
  reports. Malformed checkpoints now fail instead of silently losing records.
- Added manifest-bound resumption, including code/dependency versions, evaluation
  data, model, registry, retrieval settings and local index fingerprints.
- Unified the CLI and Streamlit pipelines, including canonical source identities,
  query classification, routing controls and optional verification.
- Distinguished `dense_mmr`, `heuristic_controller` and `learned_router`. Legacy
  CLI aliases remain readable. Learned artifacts trained under the old unlinked
  scoring contract must be retrained.
- Router training requires matching judge versions/fingerprints and a complete
  candidate portfolio. It uses measured calls/latency, saves the split and
  confidence fallback, and reports utility/regret as well as classification accuracy.
- Added actual-router comparisons against fixed baselines, paired bootstrap
  utility intervals, p50/p95 latency, route frequencies and oracle regret.
- Moved the runtime corpus registry to `config/papers.json`; source requests
  recognize full registered titles and audited aliases. Fixed singular named-paper
  scope resolution and explicit three-paper cardinality.
- Added repeatable extraction and new-index CLIs, dependency constraints for the
  tested local environment, human-review/freeze gates, and paper-disjoint validation.
- Extended CI to Python 3.11 and 3.14 with dependency and dashboard checks. Remote
  CI has not been executed in this workspace.

## Validation and artifacts

- **88 tests passed**, including the new evaluation regressions, controller
  abstention/resumption, artifact training/loading, frozen-dataset guards,
  source resolution, Unicode extraction diagnostics and Streamlit smoke test.
- `pip check`: no broken requirements.
- Active Python modules compile. The explicitly preserved notebook checkpoints
  contain an old indentation error; compilation excludes `.ipynb_checkpoints`.
- Real local extraction with Poppler completed all **11 PDFs**, producing
  **1,012 chunks**, no blank pages and no invalid-Unicode repairs. Saved separately
  as `data/corpus_candidate_v1.jsonl` and its `.manifest.json`. No embeddings were
  generated and the active 576-chunk indexes remain in place. Chunk counts differ
  because this is a newly specified extraction/chunking configuration.
- The pypdf extraction attempt exposed font/Unicode and parser-budget problems.
  The CLI reports extraction failures and supports the tested `pdftotext` path;
  this does not certify equations or table extraction as scientifically correct.
- The existing 30-question experiment was re-evaluated offline in
  `docs/robustness_baseline_audit.json`. With utility = judged correctness minus
  0.025 × GPT calls, dense naive scored 0.9007, ColBERT naive 0.8910,
  dense CRAG 0.7385 and ColBERT CRAG 0.7695. All references remain unreviewed.
- An exploratory dense naive/CRAG router was trained from the 30 complete matched
  development examples: 27 naive-winning labels, 3 CRAG-winning labels. The
  fixed random split contains 22 training and 8 test questions. Accuracy is
  0.875, but mean test utility **ties naive at 0.86125**; oracle regret is 0.01125.
  See `docs/exploratory_router_training.json`. The artifact lives at
  `data/routers/exploratory_dense_v1.joblib` and is **not activated by default**.
  These are offline development results, not new routed model executions.

## Remaining objectives

1. Independently author and human-review new scientific questions and evidence.
   The empty `heldout_eval_set.json` is still empty; no human-review declaration
   has been fabricated. The previously run 30-question set is development data.
2. Freeze the reviewed set before model outputs are inspected. Use separate new
   papers for a stronger generalization test; build aligned indexes and registry
   records before running that test. Paper-disjoint checks use canonical source IDs;
   reviewers must also prevent renamed/duplicated source-paper leakage.
3. Run matched fixed-baseline and actual-router generation/judging on that set.
   Choose and preregister utility penalties and acceptance thresholds. The new
   report supplies paired comparisons, but no live router win has been measured.
4. Review incorrect-source answers, mathematical mechanisms, tables/equations,
   claim-level support and refusal decisions. Exact quotes and valid source IDs
   cannot establish semantic entailment by themselves.
5. Review and execute the eight unsupported-premise challenges under a separate
   abstention/refusal-quality protocol; their current references are provisional.
6. Verify real PyLate retrieval and, when intentionally rebuilding, create a
   genuine index manifest. PyLate is absent from the current `rag-venv`; the
   historical ColBERT index remains `unverified_no_manifest`. No index was
   rebuilt or manifest invented during this implementation pass.
7. Evaluate whether the candidate extraction improves evidence recall before
   spending embeddings or replacing the active corpus. Layout preservation is
   only a first step toward equation/table-aware scientific retrieval.
8. Optional graph augmentation remains experimental and has not been validated
   for retrieval or answer-quality improvement. No new strategies are needed
   before establishing useful routing behavior on the current portfolio.

No GPT/Gemini inference or embedding requests were made during this pass.

## Subsequent corpus expansion

See [corpus expansion](corpus_expansion.md) and its
[status record](corpus_expansion_status.json) for the five added papers,
1,584-chunk corpus and reference/answer review packets. Gemini embedded 992
passages before hitting its daily quota; that partial index remains preserved.

The local BGE dense build is complete and active alongside ColBERT. Both index
manifests match the corpus. Exact stored texts/metadata, normalized dense
vectors, five global queries per backend and all source filters passed.
The two-thread local dense build took 233 seconds with no embedding API calls.
The full unit suite passes 98 tests; 10 local/corpus tests also passed in the
real encoder environment. See [local retrieval](local_retrieval.md) for setup
and the reused environment's existing dependency limitation.

On the 63-question development set, BGE paper recall@4 is 0.8466 with median
query latency 35.25 ms; ColBERT recall is 0.9048 with median latency 831.90 ms.
Both have complete source provenance. These measure source-paper retrieval,
not answer quality or a demonstrated adaptive-router advantage. Full results
are in [the retrieval report](local_retrieval_results.json).

On 2026-10-26 the project owner confirmed satisfaction with all 12 question-answer
pairs. That approval is recorded verbatim in
`eval/review/new_papers/qa_approval.json`. Evidence quotes, pages and PDF hashes
were checked automatically; an independent full-PDF audit is not asserted.
The approved copy is `eval/new_papers_reviewed.json`, frozen before inference
in `eval/new_papers_reviewed.freeze.json`. Its source papers are disjoint from
the development questions. The original candidate and detailed review checklist
remain preserved.

The five-arm pilot uses the frozen pairs and actual fixed-baseline/controller
executions. See `docs/heldout_pilot_status.json` for progress and
`docs/heldout_pilot_protocol.json` for the pre-run settings. Training a fresh
learned router still requires matched development executions; this held-out set
must not be used for training or tuning.
