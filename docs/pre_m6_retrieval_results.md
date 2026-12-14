# Pre-M6 retrieval implementation and decision

**Independent feasibility pilot complete. Keep comparison evidence opt-in and retain scoped BM25 as the control.** On the 60 exposed M5 questions it raised mean six-passage evidence coverage from 67.8% to 71.1% over the previous scoped ColBERT selector. Three questions improved and 57 tied. The 24 exposed single-paper questions all tied the previous selector. On 12 complete answerable pairs in the independent pilot, scientific correctness improved by 2.08 percentage points, below the five-point target. The historical M5 answer comparison finished 1.36 percentage points below fixed BM25 across 55 complete pairs. [Implementation prompt](pre_m6_implementation_prompt.md) · [M5 closure](m5_closure_report.md)

## What changed

Select `comparison_evidence` with the plain `colbert` backend in the dashboard or evaluation CLI. The strategy resolves explicit paper names from the question, divides a single budget of 20 requested hits across papers and PDF paths, and issues a paper-specific query when it can separate the clauses. Attributed claims trigger an original-wording global lookup. Missing or partially resolved scopes can also use the global index. For named comparisons and attributed claims with a resolved scope, the packer keeps ColBERT's ordering within each named paper and alternates papers. Ordinary single-paper questions retain the existing selector. Traces contain each lookup, its depth, returned passage IDs, elapsed time, the ordered evidence, and the exact context digest. The primary limit is six passages and 4,000 BGE wordpieces. [Strategy](../rag_lab/retrieval/comparison_evidence.py) · [Factory](../rag_lab/core/factory.py) · [Regression tests](../tests/test_comparison_evidence.py)

## What improved

Coverage is the mean fraction of a question's required facets for which the retrieved passages contain a complete reviewed evidence set. The final column counts questions with all required facets in the synthesis prompt. Cleaned scoping and previously published scoped ColBERT gave identical coverage on each question. The earlier multi-source wrappers could request 20 hits per source. All newly run arms shared 20 requested hits in total. Equal requested depth does not imply equal runtime.

| Exposed cohort | Retrieval and packing | Candidates | Six-passage context | All facets |
| --- | --- | ---: | ---: | ---: |
| M5, 60 | Global ColBERT | 64.4% | 55.3% | 29/60 |
| | Scoped ColBERT, original query | 74.4% | 57.8% | 31/60 |
| | Scoped ColBERT, cleaned query | 84.2% | 67.8% | 36/60 |
| | Budgeted scoped BM25 | 84.2% | 63.6% | 34/60 |
| | **Comparison evidence** | **84.2%** | **71.1%** | **39/60** |
| Six-family, 24 | Global ColBERT | 83.3% | 72.9% | 17/24 |
| | Scoped ColBERT, original query | 93.8% | 79.2% | 18/24 |
| | Scoped ColBERT, cleaned query | 95.8% | 79.2% | 18/24 |
| | Budgeted scoped BM25 | 91.7% | 72.9% | 16/24 |
| | **Comparison evidence** | **95.8%** | **79.2%** | **18/24** |

The gains over scoped ColBERT came from two of ten comparisons, `x04` and `x07`, and one of five premise reversals, `pr05`. Each comparison rose from half to full coverage. The reversal rose from zero to full coverage. Across the corresponding groups, six-passage coverage rose from 40% to 50% and from 40% to 60%. The other 45 M5 questions stayed at 77.0%. Across all M5 questions the paired gain was 3.33 points, with a descriptive family-clustered 95% interval of +2 to +10 points across three components. Both cohorts informed development. The interval excludes policy-selection uncertainty. [M5 replay](../data/benchmarks/context-selection-20261211/development-comparison-evidence-final.json) · [Six-family replay](../data/benchmarks/context-selection-20261211/confirmation-comparison-evidence-final.json)

Against budgeted BM25, the challenger gained 7.50 points on M5 with eight wins, 51 ties and one loss. Its six-family gain was 6.25 points with three wins, 20 ties and one loss. The clustered intervals were +4 to +15 points and −8.33 to +18.75 points, respectively. BM25 alone recovered the complete facet on `df05` and `psi_gnn-4` in these two losses. The first version using the lexical packer tied scoped ColBERT on the M5 cross-paper and reversal groups. Preserving rank changed the final result. Global ColBERT reproduced its archived candidate order and context digest on every question. The normal synthesis pipeline and the replay agreed on prompt contents and ordered source IDs on all 84. [First M5 iteration](../data/benchmarks/context-selection-20261211/development-budgeted-comparison.json) · [Replay runner](../scripts/holdout_20261210/compare_budgeted_evidence.py)

## Where it still fails

- **Finding the right passage across papers is the largest gap.** The challenger brought both reviewed papers into the six-passage context on 9/10 comparisons. Seven comparisons already lacked a complete answer in the 20 candidates. One more lost coverage during packing. Across all 60 M5 questions, 12 had incomplete candidate coverage and nine lost coverage during packing. On the 24-question set, the corresponding counts were one and five.
- **The premise guard trades one candidate hit for another.** Relative to cleaned scoping, the challenger recovered `pr05` and lost the candidate evidence for `pr03`. On `pr03` neither six-passage context covered the facet. Under the diagnostic 12-passage cap the challenger recovered `pr02` and `pr05`, returning the five-case average to 80%, the historical global score, versus 40% for the previous scoped selector. Five probes give little information about other false-premise formulations.
- **The audited misses have usable page text.** A fresh physical-page text extraction located the missing assembly statement on weak-form GNN page 5 for `x02`, and the no-pressure-data statement on distance-function PINN page 16 for `pr03`. Neither anchor was in the challenger candidates. For `x09`, the collocation and observation counts on distance-function PINN page 16 were already in candidate position nine. The six-passage packer omitted that evidence. These examples motivate a bounded second query for missing scientific quantities and a separate packing experiment on identical candidate lists. Each should retain the current challenger as a fixed control. [Reviewed M5 references](../data/benchmarks/m5-live-20261210/freeze/cohort.private.json) · [Per-question traces](../data/benchmarks/context-selection-20261211/development-comparison-evidence-final.json)

## Independent answer pilot

The prepared cohort has 16 draft questions on four new paper families. Fourteen are answerable, one probes ambiguous scope and one asks for an unreported result. It includes two cross-paper questions, two neutral/reversed pairs, and an unnamed source. The four pinned PDFs added 261 passages to the 3,240-passage background index. Each draft span was matched to the original corpus text, PDF digest and physical page. The two cross-paper links leave only two connected family groups. This pilot can test the workflow and expose answer failures. It cannot establish promotion. [Review questions and paper editions](../data/benchmarks/pre-m6-review/review/questions.md) · [Draft references](../data/benchmarks/pre-m6-review/review/reference-drafts.json) · [Reviewer decision template](../data/benchmarks/pre-m6-review/review/reviewer-decisions.template.json)

The frozen plan compares this ColBERT challenger with budgeted scoped BM25. The primary endpoint is paired scientific correctness on answerable questions. It also calls for critical-error review, citation and abstention scoring, per-family results and full-cohort bounds. Both arms use the same generator revision, prompt, passage limit and token allowance. The offline preparer checks both independent reviews against the exact draft digest, separates query-only inputs from references and arm mappings, and prepares 32 generation bodies for quotation. Historical receipts reproduced the four invalid excerpts and one disposition conflict. Five regression cases exercise those failure modes. [Frozen plan](../data/benchmarks/pre-m6-review/plan.json) · [Pilot preparer](../scripts/holdout_20261210/prepare_comparison_pilot.py) · [Judge fixtures](../tests/test_qualification.py)

The project owner reported that they and their supervisor agreed with the corrected references. Both verification records are bound to those drafts. The owner approved generation at a gross ceiling of US$0.833531. All 32 requests across the two arms returned valid receipts, with an estimated gross cost of US$0.118469 based on provider usage. Outcome review recorded 29 answers and three abstentions. [Review records](../data/benchmarks/pre-m6-review/owner-verified/review/) · [Generation verification](../data/benchmarks/pre-m6-review/owner-verified/generation/verification.json)

The owner approved all 32 blinded judgments at a gross ceiling of US$1.415647. Twelve assessments passed validation. The thirteenth request returned HTTP 200 with MAX_TOKENS and an incomplete response. The dispatcher stopped with 19 requests unsent. At that stop the dispatcher required posted billing to pass the incomplete response, and the only complete answerable pair tied. [Interim report](../data/benchmarks/pre-m6-review/owner-verified/interim-results.private.json) · [Judging receipts](../data/benchmarks/pre-m6-review/owner-verified/judge/receipts.json)

The resumed dispatcher distinguishes a verified judge truncation from an uncertain dispatch. For the thirteenth request, the receipt identifies the expected model revision and on-demand tier, with 3,807 input tokens and 4,850 output tokens including reasoning. Those counts sum to the provider total and fit the approved request bounds. The dispatcher records the assessment as missing, estimates gross usage and keeps the full reservation until settlement. On replay it reads the stored receipt and proceeds directly to unsent requests. Transport uncertainty, inconsistent token totals, unexpected revisions and unverified tiers still stop dispatch. The existing quote, judge configuration and request order apply throughout. [Receipt validation](../rag_lab/evaluation/m5.py) · [Dispatch](../rag_lab/evaluation/m5_dispatch.py) · [Regression tests](../tests/test_m5_study.py)

### Completed pilot and development decision

All 19 unsent judgments ran under the original approval. The 32 receipts matched the approved request IDs, body digests and durable journal. Thirty assessments validated. The two truncated assessments were both for BM25 and remain missing. Estimated gross judging cost was US$0.463958. The full US$1.415647 judging reservation remains open pending posted billing. [Final receipts](../data/benchmarks/pre-m6-review/owner-verified/judge/resumed-receipts.json)

Across 12 of 14 answerable pairs, ColBERT won once and tied 11 times. Mean paired correctness was 100% for ColBERT and 97.92% for BM25. The clustered interval for the difference was 0 to +3.57 percentage points across two connected family groups. Allowing the two missing scores to vary gives full-cohort bounds of −1.79 to +12.50 points. Fourteen pairs had both critical-error judgments, with zero flags on either side. The five-point advancement threshold and uncertainty requirements remain open. Median retrieval latency across the pilot was 169 ms for ColBERT and 15 ms for BM25. [Final scored report](../data/benchmarks/pre-m6-review/owner-verified/results.private.json)

The next offline retrieval target is the graph-operation half of the VPINN/graph-kernel comparison. ColBERT's candidate pool covered only one of two facets. The BM25 pool covered both, then lost one during six-passage packing. Test candidate retrieval and packing separately on the exposed development questions, keeping the pilot as a completed evaluation. A later independent comparison will need fresh questions.

## Reproduce the offline work

From the repository root, use the Python environment with the repository's local PyLate installation and the pinned checkpoint. Each replay takes a fresh output path. Set `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` and `PYTHONPATH=.`. Both final replays used two OpenMP, MKL and OpenBLAS threads.

```sh
python scripts/holdout_20261210/compare_budgeted_evidence.py development --output /tmp/m5-evidence-replay.json
python scripts/holdout_20261210/compare_budgeted_evidence.py confirmation --output /tmp/six-family-evidence-replay.json
python scripts/holdout_20261210/prepare_comparison_pilot.py plan --output /tmp/pilot-plan.json
pytest -q
```

After independent decisions on the frozen drafts, the following local command prepares blinded generation bodies and a private mapping. It makes no provider requests.

```sh
python scripts/holdout_20261210/prepare_comparison_pilot.py prepare \
  --plan data/benchmarks/pre-m6-review/plan.json \
  --reviews first-review.json second-review.json --output reviewed-pilot
```

## Follow-up experiments on cross-paper misses

Carry the original comparison-evidence policy into the pilot. Three offline alternatives ran at 20 total requested hits, six passages and 4,000 wordpieces. The first divided the lookup budget evenly between scoped BM25 and ColBERT. The second spent ten ColBERT hits on the first pass and ten on paper-specific follow-ups, adding up to three previously absent terms from each source's top passage, ranked by inverse document frequency. A separate packing comparison gave the first passage from each physical page priority within each paper while holding its candidate list fixed.

| Policy | Candidate facet coverage | Six-passage facet coverage |
| --- | ---: | ---: |
| Existing ColBERT | 55% | 50% |
| Existing ColBERT, distinct pages first | 55% | 45% |
| Half BM25, half ColBERT | 55% | 45% |
| Two-pass ColBERT with query expansion | 55% | 45% |
| Either new retrieval policy with distinct pages first | 55% | 40% |

The denominator is ten exposed M5 cross-paper questions. Eight contained two resolved paper names and exercised the new branch. The other two retained their control results. Both retrieval variants lost half a facet-coverage point on the boundary-information comparison, x04, even though their candidate lists still covered every facet. Page diversification also displaced supporting evidence on the loss-weighting comparison, x07. No variant improved any question's final coverage. All 24 six-family questions followed the existing single-paper path, so that cohort provides no independent evidence about these variants. The runner reconstructs the control packing on the eight active cases and records both lookup budgets, returned IDs, selected contexts and paired results. [Runner](../scripts/holdout_20261210/compare_cross_paper_followup.py) · [M5 results](../data/benchmarks/context-selection-20261211/development-cross-paper-feedback.json) · [Six-family results](../data/benchmarks/context-selection-20261211/confirmation-cross-paper-feedback.json)

### Separate tests of ColBERT retrieval and BM25 packing

Keep both existing controls. On the ten exposed M5 cross-paper questions, eight had multiple resolved paper names and exercised the experimental policies. The two remaining questions retained their control results. Each arm had a budget of 20 requested hits and at most six passages totaling 4,000 wordpieces. The completed independent pilot was excluded.

| Policy | Candidate facet coverage | Six-passage facet coverage |
| --- | ---: | ---: |
| Existing ColBERT | 55% | 50% |
| ColBERT using up to six uncommon question terms per scoped lookup | 50% | 40% |
| Existing budgeted BM25 | 45% | 30% |
| Same BM25 candidates, ranked separately within each named paper | 45% | 30% |

The ColBERT variant kept query terms found in the scoped source, prioritized low passage frequency and preserved their original order. The original ranking reproduced exactly for each active lookup. In the variant, the nodal-quantities question (x01) lost its supporting candidate. The loss-weighting question (x07) retained evidence for both facets in its candidates but lost one in the final six. No question gained coverage.

The BM25 variant ranked each paper's candidates using the corresponding comparison clause and the existing context selector, then alternated papers. The ordered context changed on all eight active questions, but facet coverage tied the control on every question. On x04, the packer omitted the passage on periodic boundary edges at candidate rank 6. On x03 and x09, the omitted passages on finite-element labels and sampling counts ranked 20th and 17th. These three cases distinguish losses during packing from failures to retrieve the evidence at all. [Experiment runner](../scripts/holdout_20261210/compare_cross_paper_facets.py) · [Sealed question-level results](../data/benchmarks/context-selection-20261211/development-cross-paper-facets.json)
