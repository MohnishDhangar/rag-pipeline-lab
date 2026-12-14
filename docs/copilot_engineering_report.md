# Private scientific search · engineering report

13 December 2026 · [Runbook](copilot_runbook.md) · [Machine-readable results](copilot_results.json) · [Acceptance criteria](copilot_deployment_plan.md)

**Use local BM25 to find and inspect passages. Keep shared access and generated answers closed.** ColBERT missed required facts on seven of ten development comparisons before passage selection began. The new selector kept complete evidence on the remaining three, up from two. Neither search experiment improved candidate coverage.

| Decision | Status | Evidence and next action |
| --- | --- | --- |
| Local passage search | **Passed** on this host | The offline demo, fixed controls, passage links, five-reader tests and installed wheel worked. BM25 is the default. Inspect the linked page before relying on a finding. |
| Shared Release A | **Pending** | No independent search holdout has run. Resolve collection rights, operating ownership, dependency review and deployment checks. Freeze and evaluate a fresh cohort once. |
| Gemini feasibility pilot | **Failed** the candidate gate | Both search variants gained 0 percentage points against a required 5. A future challenger needs fresh reviews, verified billing and capacity, data-use permission and separate approvals for generation and judging. |
| General Release B | **Pending**, disabled | Independent claim-support testing, judge qualification, a separate adequately powered confirmation and an interactive operating budget are outstanding. |

**Actual provider calls, new reservations and spend were all zero.** No Cloud account, credentials or project ledger were accessed. Nothing was uploaded, published or deployed to shared infrastructure.

## What a researcher gets

Run `rag-venv/bin/python -m rag_lab.cli demo` and open [the loopback demo](http://127.0.0.1:8877). Choose Ada, then ask “Compare sampling points and boundary conditions in Alder and Birch.” Select a passage link to inspect the highlighted text and one-based PDF page. Change or clear the paper selection before switching topics. Ctrl+C stops the temporary demo.

The CLI, service and evaluator share a permission-filtered request. A read-only FTS5 bundle supports lexical search without neural weights or model credentials. The optional `colbert` control and `comparison` selector require a verified neural bundle. Missing capabilities fail explicitly. The interface shows matches, gaps and possible conflicts. Its lexical field matching can miss synonyms or surface adjacent material. A gap leaves the scientific question open.

## Reproduction and scope

Branch `feature/evidence-aware-scientific-rag` at `bcfbfd57b6ddca0bfc5fb3afaf16186fca3af4a5` included uncommitted work. All 30 audited hashes matched at baseline and all 129 saved paths matched on resume. Thirteen audited paths have since changed. Checkout environment metadata still identified 0.2.0, so the installed 0.3.0rc3 wheel was tested separately.

All **100 questions were exposed**. The frozen inputs cover M5 (60), the six-family study (24) and the earlier pilot (16, including two negatives). The three verified bundles contain 25, 31 and 35 editions with 2,587, 3,240 and 3,501 passages respectively. They overlap. Reverification covered 268 files. No new gold labels were inferred.

- Fresh BM25 and ColBERT each matched the archived candidate order, selected order and exact serialized context on 100/100 questions in compatibility mode.
- The CLI handler and authenticated service agreed on 300/300 runs across three backends. Each had 97 matches to the applicable resolved ranking and three clarifications. All 1,746 displayed passage occurrences matched the authorized edition, physical page and character offsets. These are repeated occurrences.
- The old classifier recognized 0/12 comparisons. The shared resolver identified the intended set on 10/12 and clarified two. It introduced 0 false comparisons on the other 64 M5 and pilot questions. The third clarification was a pilot negative. The new checks exposed all three previously accepted omissions in contexts with one, two and five distinct PDFs.
- On six other descriptive questions the resolver assigned no specific paper. Search visibly used the permitted collection. Five of those searches found complete evidence. The stricter count below excludes them. The independent search gate requires the intended scope.

## Where retrieval loses evidence

A fact counts only when at least one complete reviewed alternative is present. Coverage is the mean fraction of required facts per answerable question. Complete means every fact is covered. The table uses the ten M5 comparisons with historical fallback retained. Eight resolved comparisons received the treatments. Two inherited the corresponding control. Each arm had 20 requested hits across all lookups and limits of six passages and 4,000 BGE wordpieces, including source labels. The largest observed context used 1,876 wordpieces. Empty and duplicate hits consumed depth.

| Policy | Candidate coverage · complete | Final coverage · complete | Both sources, candidate → final | Final wins / ties / losses |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 45% · 2 | 30% · 0 | 10 → 8 | 0 / 6 / 4 |
| Comparison ColBERT | 55% · 3 | 50% · 2 | 9 → 9 | control |
| Split depth by property | 55% · 3 | 35% · 0 | 9 → 9 | 0 / 7 / 3 |
| Reserve original query depth | 55% · 3 | 50% · 2 | 9 → 9 | 0 / 10 / 0 |
| Numeric selector v1 | 55% · 3 | 50% · 2 | 9 → 9 | 0 / 10 / 0 |
| Measurement selector v2 | 55% · 3 | 55% · 3 | 9 → 9 | 1 / 9 / 0 |
| BM25 with v2, exploratory | 45% · 2 | 35% · 2 | 10 → 8 | 2 / 7 / 1 vs BM25 |

Paired changes compare final coverage to ColBERT except in the last row. Splitting divides depth evenly among papers, then properties, then paths, assigning remainders in order. Excess fields are recorded as skipped. The reserve variant keeps enough original depth for six slots, then devotes half the remaining depth, rounded down, to fields. Both preserved complete candidate sets and reversal coverage. Pooling the controls reached 60% coverage but still completed only three questions and could use 40 hits. It was diagnostic only.

The selectors keep each paper's leading passage and seek quantity terms near numbers. Version 2 discounts references and figure markers. On unchanged ColBERT candidates, it recovered one loss and met the selection threshold. The paired gain was 5 points overall, +10 in one connected group and 0 in the other. The descriptive 95% interval was 0 to +10 points from 10,000 group resamples with seed 20261210. Two exposed groups provide little evidence of generalization. The supplementary BM25 run tied both earlier pilot comparisons and has no serving switch.

**Page checks.** All 203 reviewed spans mapped to the pinned text through 237 passage mappings, 192 verbatim and 45 with reversible normalization. Two freshly rendered pages matched the saved images and extracted text.

- For `x02`, the required assembly statement was present on physical page 5. Both control pools and both search changes missed it. Page 8 alone was insufficient. The exploratory BM25 selector also lost partial credit here.
- For `x09`, the sampling evidence on physical page 16 ranked ninth in ColBERT and seventeenth in BM25. Both controls omitted it from the final context. Version 2 put it third in both. The audit found no extraction loss to fix. Recovering the only observed ColBERT packing loss left little basis for a learned reranker.

## What serving changes

Serving clarifies uncertain scope without ranking. Answerable clarifications count as zero. This moves M5 comparison coverage from 55% candidates and 50% final to 50% and 45% for ColBERT, and from 55% and 55% to 50% and 50% for v2. BM25 stays at 45% and 30%. Each backend displayed both sources on 8/10. The table counts complete final evidence. The last column additionally requires exact source resolution.

| Cohort and backend | Single | Reversal | Comparison | All answerable | With exact scope |
| --- | ---: | ---: | ---: | ---: | ---: |
| M5 · BM25 | 32/45 | 2/5 | 0/10 | 34/60 | 30/60 |
| M5 · ColBERT | 34/45 | 3/5 | 2/10 | 39/60 | 35/60 |
| M5 · v2 | 34/45 | 3/5 | 3/10 | 40/60 | 36/60 |
| Six-family · BM25 | 16/24 | — | — | 16/24 | 16/24 |
| Six-family · ColBERT or v2 | 18/24 | — | — | 18/24 | 18/24 |
| Earlier pilot · BM25 | 9/10 | 2/2 | 0/2 | 11/14 | 10/14 |
| Earlier pilot · ColBERT or v2 | 10/10 | 2/2 | 1/2 | 13/14 | 12/14 |

The two pilot negatives have no coverage denominator. Search qualification still needs at least 40 fresh questions across eight disconnected groups, including at least 16 comparisons and eight negatives. Require correct source and page identity throughout, zero silent substitutions, correct handling of every negative and complete final evidence on at least 80% of answerable questions and 75% of comparisons. The same independent review requirement applies to a narrower single-paper release.

## Performance and deployment checks

The Ryzen 5 5600H host has six physical cores, 12 logical CPUs and about 7.1 GiB RAM. Each mixed run used five authenticated sessions, 500 warm searches in fixed per-reader shuffles, 97 distinct resolved prompts and 52 comparison turns against the 35-edition bundle. The first search was timed separately. ASGI includes forms, CSRF, cookies and complete server-rendered HTML. It excludes network, TLS, browser layout and PDF rendering. Direct service runs omit HTTP. Peak memory is process RSS.

| Local run | Startup s | First ms | Warm p50 / p95 ms | Peak MiB | p95 target |
| --- | ---: | ---: | ---: | ---: | --- |
| BM25 direct, final | 1.27 | 30 | 103 / 147 | 161 | pass |
| BM25 ASGI, final | 1.15 | 37 | 115 / 146 | 164 | pass |
| Comparison direct, standard | 8.98 | 328 | 1,701 / 2,945 | 1,936 | miss |
| Comparison direct, worker | 9.69 | 240 | 1,131 / 1,815 | 2,143 | pass |
| Comparison ASGI, worker 1 | 9.22 | 166 | 1,190 / 2,033 | 2,082 | miss |
| Comparison ASGI, worker 2 | 8.20 | 163 | 979 / 1,625 | 2,164 | pass |
| Comparison ASGI, worker 3 | 7.49 | 136 | 1,080 / 2,524 | 2,153 | miss |
| Comparison ASGI, four threads | 9.57 | 442 | 1,225 / 2,009 | 1,943 | miss |

BM25 stayed within 500 ms. The comparison path **missed 2 seconds in three of four web trials**. The three main web runs used six CPU threads, one logical CPU per core, passive OpenMP waits and a verified, process-local tcmalloc preload. The neural interpreter used a temporary verified copy of Starlette. The third six-thread run coincided with host memory pressure. Its effect is uncertain. No system defaults changed.

The direct comparison rows are earlier measurements on the same collection. Two other direct worker runs reached 1,802 ms with tcmalloc and 2,137 ms without it. The comparison-only test reached 1,497 ms and omitted costly collection-wide searches. An interrupted direct trial and an earlier web process that exited on a signal were excluded.

Each of the four comparison web runs and both final lexical runs matched all 500 reference rankings and context hashes. No cross-session or unauthorized reads were observed. Retest with memory headroom, the intended proxy and actual user mix before rollout.

- **Tests and package.** Python 3.14.10 went from 236 to 333 passing tests with one existing ChromaDB deprecation warning. Checkout dependency checks passed. Both clean archives matched 132 package files and passed metadata checks. The wheel's file record matched. Installed search, health, readiness, login and shutdown passed outside the checkout on 3.11.16 and 3.14.10. Full offline smoke passed on 3.14 using provisioned dependencies.
- **Limitations.** The minimal environments used local dependency files checked against installed records. The 3.11 dependency check failed because cryptography 50.0.2 requires an unavailable compatible cffi. The 3.14 checks passed. We inventoried license metadata for 43 and 48 dependencies respectively. RAG Lab has no declared distribution license. Twine, a clean install from a vetted wheelhouse, a current advisory review and release-owner approval remain outstanding.
- **Browser and rollback.** Chromium exercised 13 synthetic scenarios across five sessions, including narrow layouts, long and empty results, a single missing property, unknown titles, exact pages, feedback, outage and revocation. A network-isolated Bubblewrap rehearsal switched read-only synthetic bundles, revoked one paper and rolled back. Five stale links stayed denied and five authorized searches succeeded. A copy of the systemd unit passed validation with the installed test interpreter. No OCI engine was available. The image, production accounts, actual service unit and shared deployment remain untested.

## Answers and spending controls

The service has no default sender or judge route. The optional path requires a separate request, exact Cloud edition grants and an admitted one-shot call. It checks each field against its own cited passage, including exact sentence boundaries, experiment, count noun, sign, unit and selected qualifiers. It suppresses unsupported paraphrases and surfaces possible conflicts. A literal match alone cannot establish entailment.

| Historical replay | Valid judgments | Accepted with imperfect citation precision | Flagged in imperfect group | Flagged among other accepted |
| --- | ---: | ---: | ---: | ---: |
| M5 | 115/120 | 25/75 | 12/25 | 12/50 |
| Earlier pilot | 30/32 | 10/27 | 2/10 | 5/17 |

Of 35 imperfect answers, 34 were fully grounded somewhere in context. Scope and adjacent literal checks flagged 14 of the 35, missed 21 and also flagged 17 of the other 67. Those 17 need human review. All 152 archived rows lack the new structured mapping. Applying that schema directly would withhold every row. Five invalid and two truncated judgments remain missing. Of the scored outputs, 47 M5 and two pilot rows fell below full correctness. None had complete recorded evidence. These observations cannot separate synthesis errors from retrieval failure or establish improved answer quality.

**Simulations only.** Eleven injected failures exercised durable admission, competing workers, cooldowns, quota scope, stale permissions, interrupted sends, malformed usage, truncation and disabled operation. Duplicate sends were zero and local search survived 11/11. The synthetic 40-question search run used eight groups. The separate 32-question rehearsal deliberately tied two lexical arms. It produced 56 mock generations, eight local dispositions and 64 mock judgments, including the opening four pairs. Review sampling selected 16 mandatory and 12 random cases. The proposed floor of 61 valid outcomes per phase still needs approval. No humans reviewed these fixtures.

The [planning scenario](copilot_implementation_prompt.md) assumes Flash Global Standard at USD 1.50 input and 7.50 output per million tokens. Sixty-four LOW generations at 4,096 input and 3,072 output tokens allow 19,456 adjusted tokens each and USD 1.867776 gross. Sixty-four MEDIUM judgments at 8,192 and 4,864 allow 32,512 each and USD 3.121152. **USD 4.988928 and 128 inference POSTs are unapproved.** Rejections count. No replacements, probes, requalification, serving or storage costs are included. Prices, credits, expiry, existing liabilities, contingency, permitted region, exact revisions, limits and competing traffic need current verification. Hydrogen remains disabled.

The pilot needs two independent reviewers and fresh families disjoint from Release A. Keep the paired correctness gain of at least five points, positive lower clustered 95% bound, critical-error upper margin of three points and missing-outcome checks. Review every critical flag, disagreement, abstention and invalid judgment plus a seeded random quarter of the remainder. Confirmation requires ≥90% correctness including abstentions as zero, ≥95% each for citation precision, completeness and negative handling, ≤10% inappropriate abstentions, zero unresolved critical errors and a one-sided 95% upper critical bound below 3%. Even zero events require at least 99 balanced independent groups under the implemented conservative bound. Size the study from real variance, clustering and missingness. Mock scores provide no qualification.

## Files and private evidence

The [results file](copilot_results.json) lists all 84 paths changed from the original local baseline and the 19 updated since the pause, including these two reports. Search, bundles, quotations and admission live in [rag_lab/copilot](../rag_lab/copilot/). The [service](../rag_lab/application/research.py), [access policy](../rag_lab/application/research_access.py) and [templates](../rag_lab/application/research_ui/) are separate from the dashboard. The other changes cover the CLI and core pipeline, retrieval controls, evaluation and reviewer tools, [offline scripts](../scripts/copilot/), tests, packaging, CI, documentation and [deployment v1](../deploy/copilot/v1/). Existing work outside this implementation remains in place. No Git staging or commit was performed.

Keep these paths private. Set `ROOT=data/benchmarks/copilot-20261213-MFmxOhka` and `RUN=$ROOT/resume-02-gEgqWi8R`. For a new run, use the [runbook](copilot_runbook.md) to allocate a fresh output directory.

| Location | Contents |
| --- | --- |
| `$ROOT/baseline/`, `$ROOT/checkpoint-02/` | Original digests and tests, prior resume record and verified source backup |
| `$ROOT/staging-01/run.json`, `$ROOT/staging-02/`, `$ROOT/physical-inspection/` | Input pins, immutable bundles and physical page images |
| `$RUN/final-study/` | Sealed replay in `recorded/` and `answers/`, fresh rankings in `controls/`, per-question data in `experiment/{m5,six,pilot}/experiment.private.json`, CLI and service traces in `parity/`, private metrics in `report/`, sanitized study in `verified-final/aggregate.json` |
| `$ROOT/load-*/`, `$RUN/bm25-final-*/`, `$RUN/asgi-*/` | Direct and rendered workload manifests, private request measurements and summaries |
| `$RUN/physical-check.private.json`, `$RUN/browser-final/`, `$RUN/namespace-02/` | Page checks, screenshots, synthetic outage and rollback evidence |
| `$RUN/failures/`, `$RUN/rehearsal/`, `$RUN/{search,pilot,support}-intake/` | Mock-only receipts and metrics, blank reviewer materials and exclusion history |
| `$RUN/full-final-02.log`, `$RUN/package/`, `$RUN/closeout/` | Complete tests, package inspection and smoke logs, local archives in `package/source/dist/`, final source inventory and checksums |
