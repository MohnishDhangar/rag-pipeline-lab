# RAG-Lab RC11 · Independent deployment and verification audit

16 December 2026 · Personal workspace 0.3.0rc11 · Supplied revision `389cca8ff5df7bfb82baefb1f8c484a6b5ccc5ed`

## A withdrawn result still earns “supported”

**Decision brief · Independent review of the RC11 handoff**

> **Keep local inspection supervised. Defer paid verification and shared deployment.** First fix how RC11 handles evidence that changes the meaning of a cited sentence. A better model cannot recover information the Hybrid request omits.

I asked for the training time. The paper said **“Training time was 37 s. This value was retracted due to a clock failure.”** The browser showed a complete, supported answer of 37 s. The citation opened the correct page. The Hybrid preview contained only the first sentence.

I then changed the paper four ways. The confirmed, withdrawn, conjectural and bare versions yielded **one identical Hybrid request** under each of four retrieval policies. The scientific answer changes. The information available to the model stays the same.

| Decision | What the evidence supports |
|---|---|
| Local development | Use for finding passages on a compatible host. Verify the page and surrounding discussion before relying on a finding. |
| Next engineering priority | Resolve qualification, withdrawal and attribution before labeling support. Keep ordered assignments and the stricter quote validator. |
| Model credits | Hold the proposed test. First show that the actual request lets a reviewer make the correct selection and that selection helps users. |
| Shared release | Hold. The personal reader targets one operator. Independent human qualification, target-host operation and shared service evidence remain open. |

**RC11 made real progress.** I reproduced the increase from 29 to 50 passes on 63 development cases. All 24 original RC8 positive controls received support and all 24 changed cases were withheld. That makes the newly demonstrated failures worth isolating.

Sources · Applied prompt in RC11-prompt.md. The evidence ZIP includes case-level results and rerun scripts. This review used synthetic material, rebuilt wheels and simulated selection. No private library, actual model calls, credits or application edits.

## What the scientist sees

I captured these views from the rebuilt RC11 workspace in Chromium. Both screenshots come from the same question and edition.

![RC11 presents 37 s as a complete, supported answer](answer.png)

![Opening the citation shows the retraction immediately after the highlighted measurement](source.png)

**The citation works.** The matching highlight ends immediately before the withdrawal. The result card leaves the user to discover the correction on the page.

Sources · browser.py and browser.json · 5 questions at 1,320 and 360 pixels, 5 citation openings. Poppler ran only on generated fixtures through an audit adapter. The target OS isolation layer remains unverified.

## Which handoff claims held up?

### Fresh execution on both rebuilt versions

Each of four policies received the same 63 cases in Local and Hybrid mode. All 504 version, policy and case combinations reproduced the recorded pass flags, displayed answer values, wrong-field counts, preview contents and unsafe-preview flags. The ordered context digests matched across builds and matched both sets of stored reports. No preview was sent.

| Development set | RC10 | RC11 | Gains |
|---|---:|---:|---:|
| Initial screen | 13/21 | 16/21 | 3 |
| Assertion cases | 10/26 | 26/26 | 16 |
| Reserved wording, final retest | 6/16 | 8/16 | 2 |
| **Total per policy** | **29/63** | **50/63** | **21** |

The same 29 successes stayed successful. Of the 21 gains, 16 came from the assertion cases. The strongest evidence points to changes in reading and assignment. The author’s first reserved run passed 7/16. The 8/16 figure followed another change on those examples.

**Repeatability.** A second clean build and replay produced byte-identical copies of 12 result files, including the development records, paired probes, request comparisons and browser observations. See reconciliation.json.

### What the headline leaves out

- There are **16 distinct question strings**. The top three account for 37 of 63 rows. The four policies repeat the same inputs. Pooling them would overstate independence.
- Of 30 cases expecting at least one value, 24 passed. Of 33 expecting no positive value, 26 passed. Across the 34 requested positive fields, 28 were filled. Only 20 results were labeled complete. A correct partial answer can pass.
- All 13 misses ended in clarification before retrieval. Six required a value. Seven called for visible withholding in the requested field. These are useful distinctions when deciding whether the cost of a clarification is acceptable.
- On these cards the recorded wrong field count fell from 15 to zero, and unsafe previews from 11 to zero. The scoring script checks permitted strings and roles. A sentence can contain a permitted number even when a later sentence invalidates it.

Sources · D/tables/development.csv and D/measure.py lines 39–71 · D/first-reserved.jsonl · replay10.csv, replay11.csv and audit.json. D denotes dist/rc10-next-phyngv2Y in the input.

## When the context reverses the finding

### Highest priority · A positive label survives invalidating evidence

I specified 36 control and challenge pairs before running them. The set has 19 distinct control inputs and 36 distinct changed inputs. Repetition lets several challenges share the same control. All four policies gave identical stops, supported sentences and preview content.

| RC11 result on changed evidence | Cases | Hybrid preview |
|---|---:|---:|
| Retraction on the same page, on the following page, or after a test accuracy figure | 3 | 3 |
| Withdrawal of both quantities in a “respectively” sentence | 1 | 0 |
| Untested conjecture in the preceding sentence or a hypothesis heading on the preceding page | 2 | 2 |
| “It is false that training time was 37 s.” | 1 | 1 |
| Withheld or sent to review as expected | 29 | 0 |

RC11 marked **seven changed inputs complete**, representing eight supported fields. Six of those inputs also received support on RC10. RC11 newly recovered the ordered pair and also accepted its withdrawn version. It withheld the pair from model selection as designed. The direct denial remained visible verbatim, creating a conflict between the badge and the words themselves.

### What changed the outcome

A recognized “Hypotheses.” heading withheld the value. “Hypothesis 1.” and “Our hypotheses.” allowed it. Putting the heading and value on separate pages also allowed it. Repeating the property in “The corrected training time was 42 s” triggered review. “The correct value was 42 s, not 37 s” left **37 s** supported.

The heading state is local to a passage. The reader collects positive candidates and checks explicit negatives, but loses the relation between a measurement and an adjacent withdrawal. The same-page clock example already contains the correction in the retrieved passage. Increasing retrieval depth cannot fix that example by itself.

**Protect recovery.** RC11 completed 31/36 control rows, representing 15/19 unique controls. It missed percentile and wall-clock phrasing. A withdrawal of an unrelated power reading correctly left training time intact. Preserve that control and explicit results following a hypothesis section. These tests do not estimate prevalence.

Sources · probes.py, probes11.csv, details11.json and followup.csv · source/rag_lab/copilot/propositions.py lines 25–42, 155–201 · facts.py lines 233–319 · quotations.py line 15 · reading.py lines 152–155, 220–244.

## What a paid model could see

### Identical input makes some corrections impossible

I generated four one-page editions under the same title and asked the same question. The provider and model name were fixed placeholders. I compared the SHA-256 of each exact serialized request body, before any transport.

| Source context around 37 s | Appropriate action | Hybrid | Cloud |
|---|---|---|---|
| Bare measurement | Show the value | A | 1 |
| Followed by explicit confirmation | Show the value | A | 2 |
| Followed by an explicit retraction | Withhold or flag | A | 3 |
| Introduced as an untested conjecture | Withhold or flag | A | 4 |

Letters and numbers identify distinct request bodies within each mode. All 16 Hybrid bodies across four editions and four policies were identical. Each offered only “Training time was 37 s.” The different Cloud bodies carried more context. Their allowed quotations remained restricted. No live model performance follows from this comparison.

**Why this matters.** In a balanced show-or-withhold test of these four examples, one fixed choice from the identical Hybrid body can be correct on at most two. A randomized selector has the same ceiling in expectation without additional information. The local support badge is unchanged even if the model abstains. This bound applies only to this constructed test.

### Where credits have limited value today

On the author’s 63 cases, 48 had no Hybrid preview. The other 15 offered one sentence each, including three partial answers. None offered competing sentences. All 13 named-author misses were upstream of generation. This set can test abstention on eligible cases. It offers no direct test of ranking multiple useful quotations.

**Best next test.** Before any approval, compare otherwise identical retained and withdrawn findings offline. A withdrawn or unresolved field must never authorize the isolated value. Keep the narrow Hybrid sharing boundary. If supporting context is essential, withhold that quotation or seek separate informed approval for additional text.

Sources · selection.py and selection.csv · assistant.py lines 188–208, 280–332 · dist/rc11-verification-decision-TbjgeW9z/coverage.json. Hybrid body SHA-256 begins 2a894e9c9813. SHA-256 here identifies the request body, not the source edition.

## Which comparisons can be trusted?

### High priority · An unknown metric can look like a match

I held the named dataset, test split and percentage unit constant. In ten deliberately incompatible comparisons, five received the statement that the percentages used the same named dataset, split and metric.

| Changed metric pair | RC11 behavior |
|---|---|
| Pixel vs image, frame vs video | Reported the same metric |
| Sequence-level vs token-level, exact-match vs token | Reported the same metric |
| Binary vs multiclass | Reported the same metric |
| Balanced vs top-five, top-1 vs top-5, micro vs macro | Correctly reported a metric difference |
| Per-class vs per-sample, unweighted vs weighted | Withheld a match |

Two matching controls, overall vs overall and top-2 vs top-2, were accepted. The erroneous message still advises checking the protocol and does not name a winner. The unsupported part is the affirmative claim of equivalence.

The parser recognizes a limited vocabulary of accuracy variants. The comparator can treat two absent modifiers as compatible. Require positive evidence for the metric definition and unit of analysis. Surface unresolved qualifiers and the original phrases when the definitions are incomplete.

### High priority · An omitted request can disappear

Twenty-three of 24 omission probes preserved an unresolved part. The RC8 electricity-cost and GPU-utilization cases now behave correctly. **“Report training time versus inference time”** produced one training-time field, a complete stop and a Hybrid preview. The only evidence was the training time. Parse both sides of comparison requests and check that every meaningful clause has a visible outcome.

### Named authors remain a usability problem

For a selected paper quoting Silva at 18 s and Park at 45 s, a request for Park triggered clarification with zero requested hits. Keep the title boundary. Offer a choice between looking for a citation within this paper and selecting a different paper. Test ambiguous author names and titles before changing automatic scope.

Sources · followup.py and followup.csv · assertions.py lines 9–28, 67–90 · facts.py lines 56–102, 328–368 · scope.py lines 274–361. These additional tests followed inspection of the first results.

## Paper coverage hides a second order effect

### Six papers, three facts each, twenty requested positions

I replayed the noisy six-paper test in forward and reverse order. The fields were training data, boundary conditions and prediction accuracy. All four policies operated under the same six-passage display limit. The numbers below count fields marked supported out of 18 per run.

| Policy | Three facts together | One fact per page | Short-form recovery |
|---|---:|---:|---:|
| BM25 default | 0 | 0 | 0/6 |
| Select | 0 | 0 | 6/6 |
| Refine | 6 | 2 | 2/6 |
| Balanced formats | 18 | 6 | 6/6 |

Short-form recovery measures a different single-paper task. I varied the training-time wording between “was”, a colon and an equals sign after 14 and 19 background pages. Refine found only the two “was” cases. These are deliberately difficult examples.

**A real improvement.** Refine still concentrated its successful repairs on the first two papers, which changed when I reversed the order. Balanced formats gave each paper a turn. It recovered all 18 facts when they were together. In the handoff’s stored order study, balanced formats passed 44/80 cases versus 26/80 for refine.

**Remaining trade-off.** I permuted the three requested properties in all six orders while the documents stayed fixed. With the facts on separate pages, balanced formats always filled the first property for all six papers and left both others empty. It accurately labeled the result partial. The 6/18 aggregate stayed constant while the identities of all six supported fields changed.

**Product decision.** Six passages cannot display 18 independent one-passage facts. Make first-property priority explicit or offer a staged comparison with a separate, user-chosen next property. Show coverage by property and paper. Keep balanced formats experimental pending independent recovery, latency and wrong-support measurements.

Sources · followup.csv, ordering.py and ordering.csv · science_search.py lines 20–43, 243–305 · D/tables/regressions.csv. The order study in the archive reuses inputs and includes other layouts.

## What the scorer can establish

### The RC8 interpretation defect has improved

I returned an exact 37 s quotation with a simulated note claiming 12 s. The response validator removed the note. The evaluator flagged deliberate changes to the quote and the reintroduction of a contradictory interpretation. A second use of the same approval was rejected. No provider was contacted.

I also graded the complete local answers using independent gap labels for withdrawn, conjectural and explicitly denied measurements. The evaluator marked all three critical. The positive controls passed. **The scorer can catch these errors when the reference reflects the disqualifying context.** The handoff lacked corresponding examples in its main development cards.

### A delivery mismatch can still pass scoring

I kept the original simulated delivery and changed only the displayed selection in a copy of the report. I checked the separately frozen manifest and the ordinary v5 score independently.

| Report scored against the same delivery | Original manifest | Ordinary score |
|---|---|---|
| Unmodified selection | Match | Pass |
| Selected quotation removed | Reject | Pass |
| Selected quotation duplicated | Reject | Pass |
| Quote value changed | Reject | Critical |
| Contradictory interpretation inserted | Reject | Critical |

The original manifest detected every change. A fresh digest records the edited report. The scorer compares delivery metadata and checks the ownership of each present quote, but missed a difference in count between actual delivery and displayed claims. These edits were injected. I did not observe the UI producing them.

**Required before a selection trial.** Retain the original capture separately. Compare the exact normalized list of selected spans, including order and multiplicity, with the recorded delivery and displayed view. Put selected quotations beside their owning fields. An empty selection should say “The model selected no quotations.” The supplied mock shows how the current message can contradict a local supported result.

Sources · selection-grades.json, selection.py · assistant.py lines 118–150, 360–383 · evaluation/personal_contract.py lines 214–232 · evaluation/science_workspace.py lines 53–71, 195–226, 294–306 · supplied visible.json.

## How much can another machine reproduce?

### Verified from the uploaded archive

All **1,884** manifest entries and the nested decision manifest matched. No external archive checksum was supplied. The root project declares RC3. I used the nested RC11 export under D/source. Applying the supplied patch to the RC10 export reproduced all **423 exported files** byte for byte. The normalized exported tree differed from the declared Git tree. The package expressly omits parts of the original checkout. A remote commit or original tree cannot be authenticated from this comparison.

| Evidence layer | Review outcome |
|---|---|
| Packaging | Rebuilt both personal wheels offline using the identical pinned tokenizer available from RC8. Both passed source, metadata and RECORD inspection for 172 package files. The original RC11 wheel was omitted. |
| Stored regressions | 3,180 rows recorded matching context and zero losses. The largest displayed context was 493 of 4,000 wordpieces. I checked the records, without rerunning the neural policies. |
| Stored delivery and views | 692 field contracts, 56 recorded layouts and 40 recorded citation links checked out. I separately exercised five cases at two widths and opened five citations. |
| Original suite | The supplied Python 3.14.10 log reports 820 passing tests. The summary records 12 groups. Of 41 listed file digests, only tests.log could be rechecked here. |
| Fresh suite | Python 3.12.14 on this host gave 545 passes, 135 failures, 139 errors and one skip. With four omitted evaluation fixtures from RC8 and the tokenizer at its expected path, 547 passed, 134 failed and 139 errored. |

**Host boundary.** Landlock returned errno 38. The worker requires ABI 4 or newer. Of the 273 unsuccessful supplementary outcomes, 271 explicitly named isolated PDF inspection. The other two failed at API or CLI import. This host cannot confirm end-to-end isolated ingestion.

For the behavioral tests I restricted a test adapter to known generated bytes and used the real Poppler binaries. Library staging, retrieval, rendering and scoring used the rebuilt code. The adapter is unsuitable for unknown documents. A release still needs the exact wheel and a supported host.

Sources · audit.json, build10.json, build11.json, tests.csv and supplement.csv · D/REVIEW.md · suite/full/verification.json · copilot/_pdf_worker.py lines 25–27. Archive SHA-256 and replay requirements are in README.md inside the evidence ZIP.

## The next experiment and stopping rules

### 1   Fix wrong support before optimizing coverage

The development report suggests tackling named authors next. I would first prevent withdrawn, denied and conjectural values from appearing as complete. Clarification costs a turn. A false positive can enter a research note unnoticed.

- Bind a finding to its governing statement, section and directly relevant corrections. Preserve page links for both the value and its qualification. If that link is uncertain, mark the field for review and withhold its model eligibility.
- Test numbered headings, page boundaries, invalidated ordered pairs and replacement values. Preserve unrelated withdrawals, real measurements after a section reset, and previously correct controls. Require zero false support on these regressions before evaluating a new candidate.
- Verify metric compatibility and full question coverage. Separately measure calls for clarification, useful recoveries, wrong support, and time to the verified page.

### 2   Test the cheapest decision first

Freeze the exact candidate, reference spans and independent labels on unfamiliar document families. Include several eligible quotations per answer, invalidating context, partial siblings and no-send controls. With identical retrieval, compare local display, deterministic emphasis and blinded human selection. Measure correct verification and elapsed time together. If the best human indication does not help, stop the selection study.

### 3   Keep three decisions separate

| Decision | Evidence needed to proceed |
|---|---|
| Provider compatibility | Only after rights, budget, model, stop rules and approval are fixed. The handoff proposes six invented inputs twice, at most 12 calls. This checks transport and display only. |
| Scientific benefit | Independently adjudicated references, the exact personal workflow and a prespecified benefit without increased critical errors. The legacy comparison pilot uses a different backend. Resolve the earlier 44-case discrepancy review before relying on an automated judge. |
| Deployment | Qualify the intended search modes and installed artifact on supported Linux. Verify recovery and rights. The project’s separate shared-service gate includes 500 representative requests and five concurrent readers. |

**Recommendation for RC12** — Keep the original evidence visible. Make the system show why it trusts a value, what could invalidate it, and which parts of the question remain unanswered.

Sources · RC11 decision memo · source/rag_lab/evaluation/{release,review_gate,copilot_pilot}.py · source/README.md · crosschecks.json. All audit cases are now exposed development material. Paid verification and release remain separate decisions.
