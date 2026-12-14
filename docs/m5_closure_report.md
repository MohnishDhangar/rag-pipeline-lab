# M5 paired retrieval evaluation

**Closed December 11, 2026. ColBERT missed the prespecified advancement criteria.** Its mean scientific facet correctness was 1.36 percentage points lower than BM25's across 55 complete pairs. The clustered 95% interval ran from −5.00 to +1.09 points. The result leaves both methods as fixed controls. BM25 also had substantially lower retrieval latency in this run. [Sealed results](../data/benchmarks/m5-live-20261210/results.private.json)

## Study and coverage

The study ran fixed ColBERT and fixed SQLite FTS5 BM25 on the same 60 frozen questions covering 78 required facets across five paper families. It capped each arm at 20 candidates, six final passages, and 4,000 BGE wordpieces. Both used the same synthesis prompt and Gemini 3.8 Flash Global Standard generation settings. The reference freeze included the owner's direct review and the anonymous supervisor's review as attested by the owner. The judge received shuffled requests with the exact synthesis passages and the reviewed reference, with retrieval method labels withheld. [Analysis plan](../data/benchmarks/m5-preflight-20261210/analysis-plan.json) · [Frozen cohort](../data/benchmarks/m5-live-20261210/freeze/cohort.private.json)

All 120 generation and all 120 judging requests returned HTTP 200 and passed provider receipt validation. The arm-blind review recorded 108 substantive responses and 12 abstentions, six per method. The rubric validated 115 assessments. Four failed the required answer-excerpt check, and one assigned a disposition that conflicted with the recorded answer outcome. The five invalid assessments remained missing under the frozen plan. [Disposition review](../data/benchmarks/m5-live-20261210/generation/outcomes.private.json) · [Judging receipts](../data/benchmarks/m5-live-20261210/judge/receipts.json)

## Paired decision

Effects are ColBERT minus BM25. The bootstrap preserves the three connected paper-family groups of 25, 25, and 10 questions. With three groups, the intervals have limited resolution. The full-cohort bounds allow each missing score to vary across its admissible range.

| Outcome | Complete pairs | ColBERT | BM25 | Paired effect | Clustered 95% interval | Full-cohort bounds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean per-question facet correctness | 55 | 72.27% | 73.64% | −1.36 pp | −5.00 to +1.09 pp | −4.58 to +3.75 pp |
| Critical-error rate | 55 | 1/55 | 0/55 | +1.82 pp | 0.00 to +4.35 pp | −3.33 to +5.00 pp |

The advancement rule required at least a five-point observed correctness gain, a positive lower correctness bound, an upper critical-error bound of at most three points, and full-cohort bounds that preserved positive correctness and the critical-error margin. All four checks failed. The 55 paired correctness scores included eight ColBERT wins, 40 ties, and seven BM25 wins. [Decision checks and rows](../data/benchmarks/m5-live-20261210/results.private.json)

## Descriptive results

| Measure | ColBERT | BM25 |
| --- | ---: | ---: |
| Valid assessments | 58/60 | 57/60 |
| Candidate facet coverage, mean over 60 questions | 64.4% | 60.0% |
| Final-context facet coverage, mean over 60 questions | 43.3% | 46.9% |
| Grounding in the exact context, mean over 57 assessable responses per arm | 99.4% | 99.7% |
| Citation identity, precision, completeness, means over 57 responses per arm | 90.7%, 79.4%, 88.6% | 96.8%, 82.0%, 94.6% |
| Retrieval and context packing, p50 / p95 | 1,124.7 / 1,310.3 ms | 18.6 / 28.9 ms |
| Generation, p50 / p95 | 5.92 / 15.23 s | 5.11 / 21.67 s |

The paired correctness effect was −3.33 points on 45 complete single-paper pairs and +7.50 points on all 10 cross-paper pairs. The five premise-reversal questions are included in the single-paper group and had a paired effect of 0.00 points. These subgroup estimates are descriptive.

## Billing and verification

| Phase | Approved requests completed | Approved gross ceiling | Estimated gross from provider token usage |
| --- | ---: | ---: | ---: |
| Generation | 120/120 | US$3.138421 | US$0.517798 |
| Judging | 120/120 | US$5.362042 | US$2.005933 |
| Total | 240/240 | US$8.500463 | US$2.523731 |

All estimates are before credits. The project ledger keeps the full US$8.500463 reserved pending posted billing. Verification matched both approved workloads and all 240 receipts to the ledger, checked request and report digests, and recomputed the paired effects and full-cohort bounds independently. All 218 repository tests passed. [Generation quote](../data/benchmarks/m5-live-20261210/generation/quote.json) · [Judging quote](../data/benchmarks/m5-live-20261210/judge/quote.json) · [Project ledger](../data/benchmarks/project-budget.sqlite)
