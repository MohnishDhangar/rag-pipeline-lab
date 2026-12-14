# Scientific search in six passages

14 December 2026 · Offline development results

**Try `evidence` locally for research. Keep BM25 as the default.** The reader found every required passage on 96 of 98 earlier questions, up from 73 with `adjacent`. Only 90 also had the exact requested paper scope. On the additional papers, 28 of 40 questions and 10 of 20 comparisons succeeded across all three phrasings. This falls short of the 80% overall and 75% comparison thresholds. No independent evaluation has taken place.

On the provisioned machine, launch the single-operator browser reader from the checkout.

```bash
./data/literature/2026-12-14/reader evidence
```

Omit `evidence` for BM25. Append `--terminal` for interactive terminal search. Pick the papers explicitly, ask about one property and inspect the physical PDF page and conditions. The temporary password stays in the terminal. The [runbook](copilot_runbook.md#explore-a-verified-collection-locally) covers local access. The [aggregate data](copilot_focus_results.json) contain the measurements without question text, paper identifiers or passages.

## How often did the evidence survive rewording?

The additional set contains 20 single-paper questions and 20 comparisons across 20 papers. Each has three versions with identical reference locations. The first two forms influenced development. The third used different reader wording after the `evidence` ranking code, inputs and scoring rules were fixed. The author and topics were shared. These are 40 questions measured repeatedly. A success below requires every anchor at its correct edition, page and offsets on **all three** forms.

| Mode | Complete pool / 40 | Complete display / 40 | Single / 20 | Comparison / 20 | Evidence W/T/L |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 18 | 11 | 9 | 2 | 17/23/0 |
| ColBERT | 30 | 16 | 14 | 2 | 13/26/1 |
| Comparison | 30 | 16 | 14 | 2 | 13/26/1 |
| Adjacent | 28 | 15 | 14 | 1 | 14/25/1 |
| Sections | 28 | 15 | 14 | 1 | 14/25/1 |
| BM25 windows | 19 | 12 | 10 | 2 | 16/24/0 |
| Windows | 29 | 16 | 14 | 2 | 12/28/0 |
| Focused | 35 | 20 | 16 | 4 | 8/32/0 |
| **Evidence** | 38 | 28 | 18 | 10 | — |

Evidence added eight stable completions over focused, six on comparisons. Its gain of 20 percentage points has a paired 95% family interval of 10.0 to 32.5 points. Merging families with a shared full author name leaves eight groups and an interval of 9.6 to 31.3 points.

**The main remaining failure is choosing among passages already retrieved.** On the third wording, 38 questions had complete pools, yet only 28 had complete displays. Ten missed displays could each have been solved with at most two of the returned passages. Two more pools lacked a required anchor, involving boundary treatment and an inverse thermal target. One formerly complete adjacent display lost a proof about two time discretizations. The evidence path gained 15 literal anchors over adjacent and lost one. Every loss remains in the private comparison.

## What the measurements count

- A pool uses **20 requested hits**, including duplicates and empty slots. A clarification requests zero and counts as a miss on an answerable question. The display can use at most six authorized passages and 4,000 BGE wordpieces including headers. Each returned key has a fixed window on one physical page. A window combines up to three overlapping chunks and is capped at 656 wordpieces for merged text.
- The earlier set contains 60 M5, 24 six-family and 16 pilot questions. Two negatives are separate. A fact requires every span in a sufficient reference set. A wider passage must contain the original chunk in full on the same page and edition. The additional set uses 68 literal anchors per wording.
- Pool and display counts require all facts. Mean coverage gives each question equal weight and includes partial credit. **Exact** counts complete displays with exactly the reference paper scope. W/T/L counts evidence wins, ties and losses on binary completion against the indicated row. The aggregate also reports fractional changes and uncertainty.
- Original serving traces supply the five earlier short-passage policies. The window policies ran afresh or matched their pinned fresh rankings. The historical ten-comparison candidate score of 65% had a fallback. The comparable serving result was 60%. The earlier tables here include twelve comparison questions. See the [short-passage study](copilot_sections_report.md).

### Earlier questions · 98 answerable

| Mode | Pool | Mean | Pool W/T/L | Display | Mean | Display W/T/L | Exact | Comparisons / 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 82 | 87.2% | 14/84/0 | 61 | 69.0% | 35/63/0 | 56 | 0 |
| ColBERT | 84 | 88.3% | 12/86/0 | 70 | 76.2% | 26/72/0 | 65 | 3 |
| Comparison | 84 | 88.3% | 12/86/0 | 71 | 76.7% | 25/73/0 | 66 | 4 |
| Adjacent | 86 | 89.3% | 10/88/0 | 73 | 77.7% | 23/75/0 | 68 | 6 |
| Sections | 88 | 90.8% | 8/90/0 | 79 | 82.1% | 17/81/0 | 74 | 8 |
| BM25 windows | 86 | 89.6% | 10/88/0 | 73 | 79.6% | 23/75/0 | 67 | 2 |
| Windows | 94 | 95.9% | 2/96/0 | 94 | 95.9% | 2/96/0 | 88 | 10 |
| Focused | 96 | 98.0% | 0/98/0 | 96 | 98.0% | 0/98/0 | 90 | 10 |
| **Evidence** | 96 | 98.0% | — | 96 | 98.0% | — | 90 | 10 |

The 25 adjacent misses comprised two unresolved paper choices, ten incomplete pools and thirteen losses at selection. Evidence recovered the latter 23 questions, retained every solved display and gained 27 facts without losing one. It displayed 126 of 130 facts. Recovered material included equilibrium normalization, loss components, periodic graph connections, training labels and distinctions between predicted and reconstructed fields.

| Earlier subset | Adjacent | Sections | Windows | Focused | Evidence |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary M5 | 34/45 | 37/45 | 44/45 | 45/45 | 45/45 |
| Ordinary six-family | 18/24 | 19/24 | 23/24 | 24/24 | 24/24 |
| Ordinary pilot | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| Reversed premises | 5/7 | 5/7 | 7/7 | 7/7 | 7/7 |
| PIGNN | 18/29 | 22/29 | 29/29 | 29/29 | 29/29 |
| PIGNN comparisons | 2/5 | 4/5 | 5/5 | 5/5 | 5/5 |

Six complete searches had global scope. Five displayed material from extra papers. Two unnamed flow comparisons prompted for titles and returned no passages. In a separate focused follow-up, explicit selection kept all six global successes complete within the intended papers. Neither unresolved comparison was solved. One negative prompted for a title and the other showed the requested field as incomplete.

### First wording · 40 answerable

| Mode | Pool | Mean | Pool W/T/L | Display | Mean | Display W/T/L | Exact | Comparisons / 20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 27 | 77.5% | 13/27/0 | 21 | 62.9% | 19/21/0 | 21 | 6 |
| ColBERT | 34 | 92.5% | 6/34/0 | 26 | 78.8% | 14/26/0 | 26 | 8 |
| Comparison | 34 | 92.5% | 6/34/0 | 26 | 78.8% | 14/26/0 | 26 | 8 |
| Adjacent | 31 | 87.5% | 9/31/0 | 25 | 75.0% | 15/25/0 | 25 | 7 |
| Sections | 31 | 87.5% | 9/31/0 | 25 | 76.2% | 15/25/0 | 25 | 7 |
| BM25 windows | 29 | 81.2% | 11/29/0 | 23 | 69.2% | 17/23/0 | 23 | 7 |
| Windows | 32 | 88.8% | 8/32/0 | 27 | 78.8% | 13/27/0 | 27 | 9 |
| Focused | 40 | 100.0% | 0/40/0 | 39 | 98.8% | 1/39/0 | 39 | 19 |
| **Evidence** | 40 | 100.0% | — | 40 | 100.0% | — | 40 | 20 |

### Second wording · 40 answerable

| Mode | Pool | Mean | Pool W/T/L | Display | Mean | Display W/T/L | Exact | Comparisons / 20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 28 | 79.6% | 12/28/0 | 18 | 53.8% | 22/18/0 | 18 | 2 |
| ColBERT | 34 | 91.2% | 6/34/0 | 22 | 67.9% | 18/22/0 | 22 | 5 |
| Comparison | 34 | 91.2% | 6/34/0 | 23 | 69.2% | 17/23/0 | 23 | 6 |
| Adjacent | 30 | 85.0% | 10/30/0 | 23 | 67.9% | 17/23/0 | 23 | 6 |
| Sections | 30 | 86.2% | 10/30/0 | 23 | 69.2% | 17/23/0 | 23 | 6 |
| BM25 windows | 29 | 82.1% | 11/29/0 | 21 | 60.0% | 19/21/0 | 21 | 4 |
| Windows | 31 | 87.5% | 9/31/0 | 24 | 70.4% | 16/24/0 | 24 | 7 |
| Focused | 37 | 96.2% | 3/37/0 | 27 | 77.9% | 13/27/0 | 27 | 10 |
| **Evidence** | 40 | 100.0% | — | 40 | 100.0% | — | 40 | 20 |

### Stress wording · 40 answerable

| Mode | Pool | Mean | Pool W/T/L | Display | Mean | Display W/T/L | Exact | Comparisons / 20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 25 | 74.2% | 13/27/0 | 17 | 50.0% | 13/25/2 | 17 | 5 |
| ColBERT | 34 | 91.2% | 4/36/0 | 19 | 60.8% | 10/29/1 | 19 | 4 |
| Comparison | 34 | 91.2% | 4/36/0 | 19 | 60.8% | 10/29/1 | 19 | 4 |
| Adjacent | 32 | 86.2% | 6/34/0 | 18 | 59.6% | 11/28/1 | 18 | 3 |
| Sections | 32 | 87.5% | 6/34/0 | 17 | 58.3% | 12/27/1 | 17 | 3 |
| BM25 windows | 26 | 76.7% | 12/28/0 | 21 | 62.5% | 9/29/2 | 21 | 6 |
| Windows | 33 | 88.8% | 5/35/0 | 19 | 63.3% | 9/31/0 | 19 | 3 |
| Focused | 36 | 95.0% | 2/38/0 | 22 | 72.1% | 6/34/0 | 22 | 5 |
| **Evidence** | 38 | 97.5% | — | 28 | 80.8% | — | 28 | 10 |

## What changed and what failed

The primary retrieval uses the existing scoped ColBERT queries. Single-paper searches normally spend 18 hits on ranked keys and reserve two. Two-paper comparisons spend seven primary and three reserved hits per paper. A sentence index can use one reserve within each paper for a relation such as an optimizer with a schedule, a boundary condition with an enforcement method, or a metric with its evaluation period. It also helps choose the display. Repetition of the same word earns no extra detail credit. The runtime sees no reference answers or benchmark identifiers.

**Development choices affect the scores.** Two early focused variants reached 32 and 35 on the first 40 questions. One lost a solved pilot comparison and one lost a complete pool. The eventual focused policy scored 39 on that form and 27 when reworded. Successive sentence-index trials on the first two forms scored 37/37, 40/38 and 40/39 out of 40 each. The fourth preserved both forms at 40/40. The subsequent stress wording exposed the remaining weakness.

Larger passages account for much of the earlier improvement. Scoring only the short evidence keys gives 88 complete pools and 77 complete lead selections on the original 98. Scoring and selecting windows yields 96 complete displays. Mean serialized display size for evidence was 2,998 wordpieces on the earlier questions and 3,074 on the third wording. Maximums were 3,568 and 3,583.

### Fixed-pool replay

Each row freezes the ordered primary and reserve hits and replays four display choices. The minimum feasible set was found with references only during offline analysis. Every served selection was reproduced.

| Questions | Frozen pool | Complete pools | Rank order | Windows | Focused | Evidence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier questions | windows | 94 | 73 | 94 | 94 | 94 |
| Earlier questions | focused | 96 | 73 | 94 | 96 | 96 |
| Earlier questions | evidence | 96 | 73 | 94 | 96 | 96 |
| First wording | windows | 32 | 27 | 27 | 32 | 32 |
| First wording | focused | 40 | 27 | 27 | 39 | 40 |
| First wording | evidence | 40 | 27 | 27 | 39 | 40 |
| Second wording | windows | 31 | 23 | 24 | 25 | 31 |
| Second wording | focused | 37 | 23 | 24 | 27 | 37 |
| Second wording | evidence | 40 | 23 | 24 | 27 | 40 |
| Stress wording | windows | 33 | 20 | 19 | 21 | 24 |
| Stress wording | focused | 36 | 20 | 19 | 22 | 26 |
| Stress wording | evidence | 38 | 20 | 19 | 22 | 28 |

On the stress wording, changing just the selector improved the focused pool from 22 to 26 displays. Changing the reserve then raised that to 28. On the earlier evidence pool, 75 questions needed one passage, 17 needed two and four needed three. On the stress pool, 20 needed one and 18 needed two.

### Paired change in complete displays

Cells give percentage-point changes with 95% paired percentile intervals from 10,000 resamples of connected paper families, seed 20261210. The earlier questions form eleven groups and their twelve comparisons form only four. The additional questions have ten families per form. These intervals describe variation in exposed data. They do not account for design selection or reviewer bias.

| Evidence minus | Earlier questions | First wording | Second wording | Stress wording |
| --- | ---: | ---: | ---: | ---: |
| BM25 | +35.7 [24.5, 46.5] | +47.5 [35.0, 62.5] | +55.0 [42.5, 65.0] | +27.5 [7.5, 45.0] |
| Adjacent | +23.5 [12.4, 34.7] | +37.5 [22.5, 50.0] | +42.5 [32.5, 52.5] | +25.0 [10.0, 42.5] |
| Windows | +2.0 [0.0, 6.2] | +32.5 [17.5, 47.5] | +40.0 [25.0, 55.0] | +22.5 [10.0, 37.5] |
| Focused | +0.0 [0.0, 0.0] | +2.5 [0.0, 7.5] | +32.5 [20.0, 45.0] | +15.0 [5.0, 25.0] |

## Evidence review and citation warnings

The blinded audit comprises 44 cases and 54 scientific facts, including all 22 historical cases in which the answer judge awarded full scientific credit despite incomplete reference coverage and 22 controls. A separate citation diagnostic expanded grouped markers. Six of the 22 discrepancies contained grouped markers. All 22 had valid citation identities after expansion, up from 16. Perfect citation precision rose from 10 to 12 of 22. The diagnostic explains two precision failures fully and identifies four cases with other citation issues. It does not decide scientific support or revise a historical grade.

The packet and blank reviewer form reproduced. The simulated Flash workflow exercised validation and dispatch, including an uncertain send and restart. It issued 44 scripted sends with zero duplicates, zero provider calls and zero scientific grades. The independent review counts remain zero for both the scientific facts and the new search draft. Two genuine independent evidence decisions and adjudication are needed before accepting new reference spans. Hydrogen remains unqualified. See the [review workflow](copilot_runbook.md#reviewer-workflow).

The live reader highlights literal text and shows leads for qualifiers, conflicts, contradictions and gaps. Those states help locate text on the physical page. A nearby quantity or a complete citation identity cannot establish that the requested experiment, setting or claim matches. The four reading audits reproduced their earlier summaries with the current reader and record checksums. The CLI and authenticated service matched 220 turns and verified 1,302 displayed passages against physical pages. The targeted access exercise denied eight categories, including foreign links and in-flight revocation, with zero unauthorized displays or session crossover.

## What this says about corrective and adaptive RAG

The open-corpus systems motivated different components of the design. SciRAG explores gaps in an outline with bounded follow-up retrieval. OpenScholar tests retrieval, reranking, feedback and attribution as separable components. CoBiT measures whether a reversed premise changes ranking and generation even when the underlying evidence is the same. The project implements these ideas against a closed corpus with fixed access, exact PDF spans and a fixed work allowance. [Research review](independent_research_review.md) · [Source audit](competitive_architecture_audit.md)

Two other studies sharpen the decision about when to retrieve again. *Sufficient Context* audits whether the information needed to answer is already present. SIM-RAG trains a critic to decide when to continue after a search round. For RAG-Lab, the corresponding signal would be the support available for each requested property in each paper. Measure that signal against page-bound evidence before training a controller or adopting a model judge. [Sufficient Context](https://proceedings.iclr.cc/paper_files/paper/2025/hash/33dffa2e3d2ab74a783d1a8c292f66d9-Abstract-Conference.html) · [SIM-RAG](https://arxiv.org/abs/2505.02811)

The 24-question bounded-repair pilot tied fixed ColBERT on all 24 questions at 70.8% evidence recall. Its trigger looked for missing paper names and query terms. The current comparison results show why a trigger based on the requested evidence matters. On the third phrasing, ten incomplete displays had sufficient evidence in no more than two returned passages. A second search would spend more of the budget while leaving those passage choices unresolved. Two other misses lacked evidence in the pool. An offline follow-up can hold candidate order fixed for a selector comparison, then test a separate targeted reserve for paper–property pairs that genuinely lack evidence. Keep the same work allowance and include an ungated reserve control. Use exposed development cases for diagnosis and leave the locked stress results as recorded. [Bounded-repair pilot](development_status.md#m4-bounded-repair-pilot) · [Roadmap](next_stage_study.md)

## CPU alternatives and concurrent load

The compact experiment kept the same verified page windows, scoped hit and passage limits, and evidence selector. It changed the ranking input to local BGE vectors, lexical terms, or their weighted combination. It tested the same questions and page-bound references. The BGE index was built once on CPU, and a subset reused rows only after matching passage keys and text hashes.

| Mode | Earlier full pool / 98 | Earlier full display / 98 | Third wording full pool / 40 | All three displays / 40 | All three comparisons / 20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `evidence` | 96 | 96 | 38 | 28 | 10 |
| `terms` | 90 | 76 | 34 | 22 | 8 |
| `vectors` | 88 | 77 | 34 | 29 | 12 |
| `compact` | 93 | 81 | 37 | 29 | 13 |

On the third wording, compact won 3, tied 36 and lost 1 against evidence on complete displays. Across all three phrasings, compact won 3, tied 17 and lost 0 comparison questions. The paired 95% family bootstrap interval was 0.0 to 30.0 percentage points. Compact completed fewer earlier questions and fewer single-paper topics across all phrasings. Vector-only and compact completed the same number of topics across all phrasings. Read the paired and per-cohort results in the [aggregate data](copilot_focus_results.json). These modes remain local experiments, with BM25 as the default.

Before the queue guard, 7 of 8 five-reader evidence trials met the two-second p95 target. The pilot had p95 of 2,022 and 1,858 ms, the 55-paper mixed workload 1,460 and 1,585 ms, and its comparison-only workload 1,708 and 1,693 ms. In an earlier focused run an 18.1-second lookup made all five readers wait more than 19 seconds. The current queue allows up to eight waiting requests and returns a retry form after three seconds. A running lookup can still exceed that duration.

Each row below measures 500 fresh requests from five authenticated in-process ASGI readers. The clock includes form handling and HTML generation. Browser rendering, network and PDF rendering are outside the measurement. Warm timings describe completed searches. A refusal is counted as a failed admission to the worker.

| Collection and workload | Mode | Completed | Refused | Startup (s) | First (ms) | Warm p50 (ms) | Warm p95 (ms) | Queue p95 (ms) | Peak (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pilot mixed | compact | 500 | 0 | 19.4 | 160 | 445 | 490 | 368 | 1125 |
| pilot mixed | evidence | 500 | 0 | 19.1 | 274 | 1148 | 2262 | 1685 | 2107 |
| recent mixed | bm25 | 500 | 0 | 2.6 | 100 | 159 | 189 | 0 | 204 |
| recent comparisons | compact | 500 | 0 | 27.1 | 192 | 507 | 566 | 426 | 1176 |
| recent mixed | compact | 500 | 0 | 26.3 | 188 | 475 | 532 | 403 | 1180 |
| recent comparisons | evidence | 500 | 0 | 26.7 | 384 | 1524 | 1722 | 1354 | 1535 |
| recent mixed | evidence | 500 | 0 | 26.7 | 433 | 1323 | 1557 | 1229 | 1535 |
| recent mixed | terms | 500 | 0 | 18.3 | 56 | 258 | 300 | 0 | 209 |

The evidence pilot missed the two-second target at 2.26 s p95. The two 55-paper evidence runs met the target. The three compact runs also met it. These trials used passive waiting with four CPU threads for neural search.

The 4,000 timed requests recorded zero unauthorized displays, session crossover or context mismatches. 1,500 requests completed both now and in their matched historical run. Those requests reproduced the ordered candidates and the exact contexts. A trial with refused requests fails the latency criterion even if completed requests meet their timing target.

The 1,000 completed recent compact searches also matched their ordered candidates and exact contexts from the single-reader study.

Local compact search and a simulated personal endpoint matched the exact ranking and displayed context on 136 turns. 135 explicitly confirmed simulated POSTs matched the shown request bodies, including public compatibility probes. All recorded excerpts and highlights verified against local sources. No live endpoint was used.

## Delivery checks and reproduction

The suite passed 567 tests. Pytest reported 1 Chroma deprecation warning. Local dependency checks passed.

Both the Python 3.11 and 3.14 installed search wheels passed the dependency and offline smoke checks. The separately provisioned full 3.14 wheel passed its smoke. The release archives were inspected against the source. OAuth remains a separate extra for search-only installs.

Chromium checked bm25, compact, terms using invented papers. It checked slow-search feedback, duplicate submission, local authentication, mobile layout, highlighted pages, export and logout.

The installed 3.14 wheel passed version switch and rollback in the isolated synthetic service. Five revoked links were denied and five authorized searches completed.

The installed focused, evidence, compact transcripts matched the checkout against the 55-paper store.

The focused control reproduced 180 CLI and service turns and 1,062 displayed passages. The BM25 windows and focused access sweeps denied all tested unauthorized requests.

Run these from the checkout using the provisioned private artifacts. The [operator runbook](copilot_runbook.md#reproduce-the-private-measurements) describes dependencies and scope. The verified private handoff gives the exact source and output directories for each study and the commands to validate the blank independent draft.

```bash
rag-venv/bin/python -m pip check
rag-venv/bin/python -m pytest -q -p no:cacheprovider
./data/literature/2026-12-14/reader evidence
```

## Decision and release gates

The 80% overall and 75% comparison evidence thresholds have not been demonstrated independently. The draft has 50 items across ten disconnected paper families, including 20 comparisons, five ambiguity cases and five proposed evidence gaps. It has no independent sign-off or executed reserved searches. Review the source bindings and answerability before locking the policy and rules for a separately authorized blind search. Require every negative case to be handled correctly, every displayed source and page to be verified, and zero silent scope substitutions. Access, rollback, latency, dependency and license checks remain part of shared release. The deployment criteria also require independent support qualification, a separately approved 32-question pilot and a distinct confirmation before general generated answers. M6 routing remains deferred. [Deployment criteria](copilot_deployment_plan.md)

This recovery work made zero live provider requests, remote token counts or ledger writes and spent USD 0. The results here are exposed development or synthetic. Earlier M5 scores describe a separate historical experiment.
