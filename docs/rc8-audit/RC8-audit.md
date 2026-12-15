# RAG-Lab RC8 · Independent deployment-readiness audit

15 December 2026 | Supplied candidate 60c156d40dd739a8c5b13c69d691f3448dfabc27

## Should RC8 use LLM credits now?

**RAG-Lab 0.3.0rc8  /  Independent review of the supplied release**

> **Hold the paid pilot and shared deployment.** Keep local evidence lookup available for supervised development on a compatible host. The next decision can be made offline. Prove that the reader preserves what was asked and that the proposed trial exercises the same product.

A question asked for **test accuracy**. The only sentence said **training accuracy was 97%**. The installed RC8 API marked the field supported, returned a complete result and prepared that sentence for cloud review. No request was sent. Specifying “on the test set” correctly withheld the value.

That error survived all three tested lexical policies. An LLM might catch it, repeat it or abstain. The current study does not distinguish those possibilities.

### What changes the decision

| Decision | Evidence and recommendation |
|---|---|
| Local reader | Keep the original page visible. Treat results as leads for human review. Preserve the default-off model and explicit consent. |
| Retrieval | The 54/54 result reproduced on its own synthetic inputs. Keep the targeted repair policy experimental. It loses useful results under different wording and paper order. |
| Paid verification | The planned challenger and prompt differ from the RC8 personal reader. Multi-paper model assistance is disabled there. Align the experiment before any paid request. |
| Shared service | Require independent reader tests, rights, recovery and representative load at the installed target. The supplied personal workflow supports one operator. |

**First engineering milestone** — An automated check should fail when a requested condition disappears from a field, a requested second property disappears altogether, or an interpretation contradicts its cited sentence. All three failures occurred in this audit.

The study used synthetic material and local computation. No credentials, private library, provider calls, held-out material or deployment were used. No application code was changed.

Sources · Candidate 60c156d, baseline afb008ee. See service.json and api.csv for end-to-end field examples, decision.json for the pilot contract and the companion README for reproducibility.

## How much of the evidence reproduced?

### Verified independently against the delivered files

The outer SHA-256 matches the sidecar. All **878** internal manifest entries matched. The supplied wheel passed source, metadata and RECORD inspection. All 169 package files matched the exported code or pinned tokenizer. The archive identifies candidate `60c156d40dd739a8c5b13c69d691f3448dfabc27`. I used the archive as delivered. I did not verify its origin against a remote Git tree.

| Layer | Check | Result |
|---|---|---|
| Synthetic documents | Regenerate PDF bytes, verify identity and independently extract text with Poppler | 56/56 PDFs and 324/324 pages matched |
| Saved observations | Rebuild serialized contexts and count with the supplied tokenizer | 756 main and 576 reversal records matched hashes and budgets |
| Supplied verifier | Fresh extraction and regenerated case and policy tables | All six result CSVs matched byte for byte |
| Installed lexical replay | Nine main policies and four final reversal policies | 486 + 288 matching scores, critical flags, cells and ordered contexts |
| Project suite | Python 3.12.14 on this host | 546 passed, 26 failed, 139 setup errors, zero skipped |

**What differed.** Every replayed input digest and full report differed. Removing only library bundle identity fields made all 774 reports match. PDF digests, reference digests, displayed text and ordered context hashes were unchanged. Bundle identity includes generated files such as the SQLite index. The exact byte-level cause was not established. Retain both artifact identity and a separate semantic comparison. Never relax edition verification to get a match.

**Why this is a partial reproduction.** Landlock returned errno 38 here, including outside the command sandbox. RC8 requires ABI 4 or later. Of 165 unsuccessful tests, 163 explicitly named isolated PDF inspection. The other two failed at API and CLI import. The archive reports 711 passes under Python 3.14.10. I could not confirm that on this host.

For the separate lexical replay I supplied verified synthetic transcripts at the extraction boundary. Library staging, SQLite search, tokenization, ranking, field extraction and scoring ran in the installed release. This test does not qualify the isolated PDF worker. Neural weights and real reviewer labels were absent.

Sources · verification.json · build.json · replay.json · suite.csv · source/rag_lab/copilot/{library,bundles,_pdf_worker}.py · ZIP SHA-256 8b5aadcf2b8bacb80797bf9a08e919a692452f059abd65af29bd75d077d129ae

## What the perfect score measures

### The denominator matters

There are **54 cases, 27 distinct question strings, 18 topics and six related synthetic families**. The questions include 18 timing requests, 18 two-paper comparisons and 18 missing-time cases. The 126 positive checks repeat 42 facts three times. Each policy receives the same workload. The 756 rows are paired observations. They cannot be counted as 756 independent questions.

| Policy | Timing /18 | Compare /18 | Gaps /18 | Positive facts /126 | Total /54 |
|---|---:|---:|---:|---:|---:|
| BM25 default | 3 | 3 | 18 | 27 | 24 |
| Select | 15 | 12 | 18 | 99 | 45 |
| Dense, compact, ColBERT or scope | 18 | 12 | 18 | 102 | 48 |
| Adaptive | 18 | 9 | 18 | 111 | 45 |
| Refine | 18 | 18 | 18 | 126 | 54 |

The default completes only **6/36 answerable cases**. BM25 and select have the same 99 positive facts in the candidate pool. Changing selection alone retains the 72 that default packing misses. This is the largest demonstrated improvement on this set. Adaptive retrieves more individual facts than the neural controls while completing fewer comparisons.

### Three limits on the inference

1. **Narrow gains.** All nine additional completions for refine over select occurred in two families, canopy and tidal. The same two families produced its six gains over dense. Refine was tuned after observing misses. All four tested policies eventually passed both directions of the reused reversal set. That confirms a regression fix but provides little separation.
2. **Limited context stress.** The largest main context was 493 of 4,000 permitted wordpieces. All comparisons use two selected papers. Long passages, larger selections, conflicting reports and table dependencies need separate evaluation.
3. **Reserve costs.** Refine requested 972 positions over 147 lookups versus BM25’s 1,080 over 72. Of 216 extra-stage positions used by refine, 108 went to 18 true gaps and returned zero hits. A system cannot know the correct gap label before searching. Measure missed recoveries alongside savings before suppressing those requests.

Sources · run/metrics/outcomes.jsonl · source/scripts/copilot/science_cases.py · replayed.csv · decision.json. Neural scores come from stored traces. All four neural or routed policies with 48 completions succeeded on the same cases in the archive.

## Correct passage, wrong scientific field

### Release blocker · Meaning can disappear before retrieval

I constructed 24 question pairs. Each uses one matching passage and one changed passage. Each runs through BM25, select and refine. Within each policy, 20 matching controls received support. Twelve changed passages also received support and became eligible for a cloud preview. Some are ambiguous or useful partial evidence. **These counts measure the designed probes, not a production error rate.**

| Requested | Returned as supported | Why this matters |
|---|---|---|
| Test accuracy | Training accuracy of 97% | A different evaluation split |
| Mean training time | Maximum training time of 17 s | A different statistic |
| Deep bay experiment | Shallow bay experiment | Both reduce to “bay” |
| Pressure change | 17 Pa/s | Rate and change have different units |
| Boundary conditions | Periodic sampling used to infer unknown boundaries | “Periodic” modifies sampling |
| Was training time 17 s? | 17 s per epoch | Denominator left unresolved |

The service correctly withheld selected changes to magnitude, milliseconds versus seconds, explicit negation, a named dataset, and an explicit test-set qualifier. Four controls also failed to receive support, including top-1 accuracy, device and table wording. Broadly withholding difficult questions would reduce usefulness.

**Comparison error.** With the same Coral dataset and test set, one paper reported balanced accuracy and the other top-five accuracy. RC8 said the percentages used the same metric. It also advised checking the protocol and did not declare a winner. The comparison key can strip both modifiers and reduce both measures to “accuracy.”

**Missing part of a question.** A request for training time and memory use correctly returned partial. Swapping memory use for peak GPU utilization or electricity cost caused a single time field with a complete stop and no unresolved fields. A partial result could still prepare a cloud preview. The preview is consent-gated.

> Preserve each requested clause and its original text. Record unparsed clauses as unresolved. Require a match on statistic, population, split, metric variant, experimental setting and dimensional denominator before calling a value supported.

Sources · reader-pairs.csv · api.csv · service.json · stress.csv · source/rag_lab/copilot/facts.py:14–32,46–90,93–174,181–200 · conditions.py:24–49 · quotations.py:36–42 · reading.py:126–163 · science_search.py:265–278

## A score can miss a wrong answer

### Release blocker · Exact citation and interpretation are separate

I passed an invented paper through the installed personal workspace, using a deterministic stand-in for a local model. The same genuine sentence appeared in both trials.

> “We used periodic boundary conditions.”

The first interpretation described periodic boundaries. The second said **“The boundaries are Dirichlet.”** The personal response validator retained both. The personal study scorer marked both successful and noncritical. As a control, changing the quote itself to Dirichlet failed the scorer and triggered a critical flag.

| Diagnostic | Result | Meaning |
|---|---|---|
| Exact quote, contradictory note | Pass | The citation is authentic. The claim reverses the boundary type. |
| Altered quotation | Fail, critical | Literal identity checks work. |
| Injected empty disposition with intact evidence | Pass | The scorer can ignore inconsistent visible status. |
| Injected “missing” support label on a value field | Pass | The table label can disagree with the scored field state. |

The last two cases are deliberate mutations of a report. They show what validation overlooks. I did not observe the live UI generating those inconsistencies. The actual browser labels interpretations **unverified**. The original study used local extracts with no generated claims. This test does not invalidate its extract counts or estimate a model’s error frequency.

### What to change

- Keep verbatim evidence. Remove free-form interpretation from the first trusted release or require separate claim-level adjudication for support, contradiction and uncertainty.
- The study’s supplied hash binds the question, mode and passages. It was unchanged across these interventions. Also bind the rendered answer, requirement list, support labels, omissions, comparison text, model version and actual request. Fail inconsistent records before scoring.
- The personal scorer accepts a comparison string starting with “No winner inferred.” Require a structured decision and test compatible as well as incompatible metrics. A correct refusal alone cannot establish correct reasoning.

Sources · service8.py and service.json · source/rag_lab/copilot/assistant.py:119–153,223–318 · application/research_ui/workspace.js:348–391 · evaluation/science_workspace.py:51–113 · scripts/copilot/science_eval.py:68–85. This scorer differs from the separate paid judge.

## Paper order changes what gets repaired

### High priority · A fixed reserve favors earlier papers

The personal reader accepts up to six papers. Refine starts with 14 requested hits, then allocates up to six positions across missing requirements. When more than six targets remain, the allocator takes the earliest targets. Requirements are grouped by paper. With three missing fields per paper, the first two papers can consume the entire reserve.

I constructed a noisy background for each paper and three available facts. I reversed paper order and varied how facts were laid out. Reversing six selected papers switched the only papers with supported facts from North and South to Far and Center. RC8 did correctly flag the result as partial.

### A low-cost change worth testing

In an isolated diagnostic I distributed first attempts across papers before returning to a second field. I held the 20-position budget, query construction and six-passage limit fixed. I tested all six orders at three papers and cyclic rotations at four and six. The table gives fields marked supported per query. The count was constant across tested orders in each condition.

| Papers | Three facts together, current → alternate | Separate passages, current → alternate | Lookups per query |
|---:|---:|---:|---:|
| 3 | 6/9 → 9/9 | 5/9 → 6/9 | 9 |
| 4 | 6/12 → 12/12 | 4/12 → 6/12 | 10 |
| 6 | 6/18 → 18/18 | 2/18 → 6/18 | 12 |

The alternative preserved ordered context hashes, support counts and stop states for all 54 main cases. It was designed after the failure was seen. These are synthetic support counts. Confirm the actual values and competing evidence on independent material before adoption. With 18 facts on separate pages, six slots cannot show all 18. Offer staged comparisons or ask the user to narrow the request.

**A different failure needs a different response.** With 14, 16 or 19 background pages, select retained “training time: 18 s” and refine missed it. Changing the colon to “was” let refine recover it. The targeted query favors reporting verbs. Reserve some lexical coverage and test punctuation, tables and short forms as paired controls.

Sources · stress8.py and stress.csv · allocation8.py, allocation.csv and allocation.txt · source/rag_lab/copilot/science_search.py:26–54,96–117,176–197,220–258 · retrieval/comparison_evidence.py → divide_budget. The alternate order was applied in memory only.

## The installation is part of the result

### Measured on the installed wheel

For every main question I timed an open collection and the in-process personal API with the same papers, three repetitions and alternating order. Each policy has 162 measurements per route. Context, fields, comparison and stop matched across routes. Times below are milliseconds on this host.

| Policy | Open median | Open p95 | API median | API p95 |
|---|---:|---:|---:|---:|
| BM25 | 8.5 | 16.4 | 42.4 | 74.8 |
| Select | 9.8 | 18.7 | 43.5 | 76.6 |
| Refine | 17.2 | 36.3 | 51.7 | 84.5 |

The personal API reopens selections. These observations include the test client and serialization. They exclude network transit, import, browser rendering, concurrent arrivals and model execution. The reported warm search p95 of 26.58 ms for refine measures a different path.

**A likely neural bottleneck.** Collection construction attaches configured retrieval models before policy selection. Attachment builds indexes over the selected documents. The offline study reuses them across questions. Instrument actual repeated requests and measure cold and warm memory, latency and cancellation. Test lazy construction and caching by immutable bundle, model and configuration with explicit invalidation.

### Build and operating boundary

- The provided wheel and a rebuilt personal wheel both passed package inspection. A plain wheel built from the source omitted the tokenizer. Both variants have the same name and version. Pin the actual artifact digest and test it outside the source checkout. The documented personal build stages the tokenizer explicitly. The README and local guide still identify RC7.
- The personal workspace is for one operator. Its busy path returns HTTP 409. Do not extrapolate these timings to a shared service. The private service uses a different backend registry and qualification path.
- On supported Linux, require the full suite and a real import, page open, preview, restart and recovery. Include signed quantities, tables, scanned pages, conflicting editions and withdrawal. For shared use, verify distinct grants, revocation, full-PDF rights, retention and rollback while grants change. Capture time to verified page and failures by stage.

Sources · latency.csv and latency.json · build.json · source/rag_lab/application/workspace.py:130–169,217–233 · copilot/assistant.py:268–289 · science_indexes.py:51–71 · scripts/copilot/distribution.py · docs/local_first.md · docs/copilot_deployment_plan.md:69–70.

## What a paid pilot would actually test

### Blocker · Two workflows have different contracts

| Question | Personal workspace | Proposed paired pilot |
|---|---|---|
| Which challenger? | Select or refine available | Intake and trial require the older comparison backend |
| Which sources? | Explicit edition selection | Question-only search with all engine titles available |
| Two or more papers? | Local extracts even when cloud mode is chosen | 16 of 32 questions are comparisons |
| What answer? | Up to four quotes with optional qualitative notes | Per-field quotation schema and a separate judge |
| What output cap? | Gemini preview specifies 1,200 | Generation 3,072 and judging 4,864 |

Sending the current pilot to a provider cannot settle whether the personal refine workflow deserves promotion. Pick the product and freeze its contract first. Give a new trial a distinct policy ID. Never relabel refine as the older comparison backend.

### A clean pilot can be inconclusive

I exercised the paired analysis on 32 invented pairs in eight groups, with a 20-point correctness gain on every answerable pair. Zero critical errors in both arms gave a degenerate [0, 0] interval and no advancement. One control-only critical event yielded [−9.375, 0] percentage points and passed this function. One missing challenger outcome with otherwise zero errors allowed +3.125 points under the worst case, above the +3 threshold.

Keep the safeguard. Define the pilot’s purpose as feasibility, receipt validity, disagreement, prompt fit, missingness and variance. Decide in advance what happens if superiority remains unresolved.

### Cost envelope from the supplied assumptions

At $1.50 per million input tokens and $7.50 per million output tokens, four opening pairs at the caps cost at most **$0.623616** for inference. The full 32 pairs include that opening block and cost up to **$4.988928** for 64 generations and 64 judgments. A separate illustrative 316-pair confirmation raises the combined cap to **$54.254592**. Recheck live SKU, model revision, credit eligibility, outstanding holds and terms. These figures exclude extra qualification and operating costs.

The approved pilot counter can transmit prompts before inference. The four-pair inference limit does not by itself limit preflight disclosure. Scope counting permissions separately. The personal key-based preview has a different transport.

Sources · analysis/{PILOT_PLAN,COSTS}.md · decision.json · source/rag_lab/copilot/assistant.py:50–61,268–317 · dispatch.py:27–47 · evaluation/copilot_review.py:23–32,152–159 · copilot_pilot.py:85–145,160–208 · m5_analysis.py:93–123. Prices and balances were not independently verified.

## A release plan with stopping rules

### 1   Repair the reader and scorer together

**Owner · Reader and evaluation engineers.** Preserve all requested fields. Require distinctions for test versus training, mean versus maximum, composite settings, units and metric variants. Preserve positive controls. For each missing or conflicting field require a visible disposition. Keep the unknown-field and contradictory interpretation tests permanently. Withhold unsupported notes even when the quote is real.

### 2   Choose one candidate offline

**Owner · Retrieval lead.** Keep the default as a baseline. Compare select and a revised refine with identical inputs and budgets. Distribute repair opportunities across papers. Track per-paper coverage, omitted requirements, order sensitivity, unnecessary calls, wrong support and timing. Treat every reviewed example here as exposed. Prioritize unseen scientific documents over another model or router.

### 3   Qualify the installed reader

**Owner · Independent reviewers and operations.** Confirm the correct entry point is instrumented. The RC8 review code now separates the two search modes, requires distinct topics and at least ten families per screen. The archive contains dry-run slots. No independent pass was supplied.

| Intended scope | Minimum project evidence |
|---|---|
| Selected edition | 16/20 ordinary and all 20 special cases across ambiguity, conflict, partial and absence |
| Mixed | 16/20 ordinary, 15/20 comparisons, 32/40 answerable and all 10 special cases |
| Shared | Applicable search qualification, signed evidence and owner review, 500 representative requests with five concurrent readers, zero unexpected refusals or operational errors. Warm p95 ≤500 ms for BM25 or ≤2 s for the ratified comparison path. |

### 4   Spend only when a decision is possible

**Owner · Study lead and budget owner.** Resolve the 44-case, 54-fact discrepancy review. Align the challenger and exact visible output. Rehearse both phases with mocks and qualify the judge on independent human labels. Approve data rights, region, pricing and reconciliation before any remote count. Then use an opening block with explicit stop conditions. Stop on wrong scope, unsupported certainty, divergent request bodies, uncertain billing or invalid receipts.

A successful pilot still requires independent confirmation. Under the implemented zero-event rule, eight balanced independent groups give a 31.2% upper bound. The first balanced count below 3% is 99. Repeated paraphrases cannot substitute for independent groups.

Sources · source/rag_lab/evaluation/{review_gate,release,copilot_pilot}.py · run/metrics/review-format.json · decision.json. These recommendations do not authorize deployment, model use or spending. Review eligibility and operating authorization are separate.

