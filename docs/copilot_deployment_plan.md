> Research handoff excerpt · Release design and criteria. Full document retained in the original checkout.

# RAG-Lab deployment plan

**Proposed 12 December 2026 · Private scientific literature search and cited answers**

The first release lets an authenticated researcher ask a question, compare papers side by side, inspect the exact passage on its PDF page and see which parts remain unanswered. It works when Gemini is disabled. A second release adds generated answers backed by those passages. Gemini Cloud credits fund answer generation and separate blinded evaluation. The two releases have independent readiness decisions.

**Starting assumption.** One research group, a curated read-only collection and an initial target of five simultaneous users. No public uploads, open web search, autonomous actions or cross-organization sharing. The proposed thresholds below are release criteria to freeze before testing. They are not measured performance or spending authorization.

| Delivery order | Responsible role | Handoff | Gemini usage |
| --- | --- | --- | --- |
| 1. Baseline and regressions | Retrieval engineer | Reproducible controls and one source-resolution contract | None |
| 2. Search quality and private serving | Retrieval and application engineers, in parallel after step 1 | Frozen candidate, evidence viewer and access tests | None |
| 3. Search qualification | Independent scientific reviewers and operator | Fresh holdout report, load test and rollback record | None |
| 4. Answer evaluation | Evaluation engineer, reviewers and budget owner | Blinded pilot with paired results and receipts | Up to 128 approved calls if funded |
| 5. Answer release | Research lead and operator | Independent confirmation, operating allowance and controlled rollout | Separate quote and operating budget |

## What determines the order

| Finding from the [implementation audit](copilot_implementation_assessment.md) | Design decision |
| --- | --- |
| The live classifier detected 0 of 12 multi-paper questions. The registry recovered the exact papers for 10. An answer missing a requested source passed even with five different papers in its context. | Carry one explicit list of required paper IDs from question interpretation through retrieval, validation and display. Check each identity. |
| Both papers appeared in 9 of 10 comparison contexts. Just 2 had complete evidence. Pooling both methods' candidates completed 3. | Work on missing scientific evidence before ranking. Measure candidate retrieval, final passage selection and answer quality separately. |
| 35 of 102 accepted scored answers had imperfect citation precision. Of those 35, 34 were fully grounded somewhere in context. | Check the claim against its own cited evidence. Report answer correctness, support and citation placement separately. |
| In the pilot, retrieval took a median 15 ms for scoped BM25 and 169 ms for ColBERT. Generation took seconds. | Serve local search immediately. Preserve both controls. Keep answer generation optional and judge calls outside the user request. |

## Release A · Search and inspect evidence

### 1. Freeze the baseline and unify the serving path

Package a reproducible baseline from the current working tree, including the untracked retrieval and evaluation modules. Record the code revision, environment, registry, corpus, tokenizer, prompt, model and index digests. Keep private PDFs, credentials and raw judgments out of artifacts. Preserve the sealed historical studies. Use the 60 M5, 24 six-family and 16 pilot questions as exposed development material only.

- Start with the [strategy factory](../rag_lab/core/factory.py), [backend factory](../rag_lab/retrieval/backend_factory.py) and [budgeted lexical control](../scripts/holdout_20261210/compare_budgeted_evidence.py#L32-L43). Move the exact shared-budget BM25 behavior into the package. Persist a read-only FTS5 index per corpus version. Reuse ColBERT where its pinned weights and manifest are present. Keep unavailable capabilities explicit.
- Provide one retrieval interface for the CLI, authenticated application and benchmark. Return resolved papers, unresolved mentions, per-lookup depths, candidate IDs, selected source spans, page numbers, evidence status, elapsed time and exact context digest. Keep gold references out of runtime inputs. Preserve a separate compatibility path for old benchmark identities.
- Reuse [bundle verification](../rag_lab/retrieval/bundle.py). Stage updates beside the active bundle, check hashes and membership, switch atomically and retain a tested prior version. Revocation always overrides old indexes and caches.

**Exit evidence.** Both fixed controls reproduce ordered evidence IDs and prompt digests on the applicable sealed fixtures across interfaces. Every result opens the correct authorized PDF edition, one-based page and excerpt. Corrupt bundles, partial builds, missing sources and concurrent queries have regression tests. Run existing tests plus installed-wheel smoke checks on the supported interpreters.

### 2. Make scope and missing evidence explicit

Replace the independent wording-based decision in the [live pipeline](../rag_lab/core/pipeline.py#L43-L54) with the same structured source request used by [retrieval](../rag_lab/retrieval/source_aware.py#L40-L68). Explicit user selections take precedence. Resolve aliases against permitted titles only. Carry source choices across follow-ups with a visible reset. Ask which paper the user means when context is insufficient. Never silently substitute a different paper.

Represent each comparison as rows of requested properties and columns of papers. For example, a request for training sample counts and boundary conditions across two papers has four evidence needs. Preserve numeric qualifiers, units, signs and negations. Each cell carries its evidence set, conflict, ambiguity or missing status. Avoid inferring that a paper never reports a quantity just because search failed.

**Exit evidence.** On the 12 known comparisons, resolve the correct set or request clarification. Preserve at least the ten existing exact matches and introduce no false multi-paper classifications on the other 64 study questions. Verify all three previously silent missing-source outputs generate an explicit gap. Add unseen paraphrases, ambiguous aliases, revoked papers and follow-ups to regression testing. Never mark a comparison complete based on paper count alone.

### 3. Test retrieval changes one at a time, offline

Keep a primary limit of **20 requested hits total, six passages and 4,000 BGE wordpieces**. Charge every lookup against that allowance, including duplicate and empty returns. Use the same questions, corpus and tokenizer for every comparison.

| Experiment | What changes | Evidence required to retain the change |
| --- | --- | --- |
| Candidate search | Split the budget by paper, then by requested property. Compare the original query with property-specific searches that retain field names, notation, units and conditions. Audit misses in the source PDF. | At least five percentage points more mean candidate coverage on exposed cross-paper questions versus comparison ColBERT, no loss in complete candidate sets and no new misses on the reversal probes. |
| Extraction | Only where the PDF audit shows a lost table heading, caption, equation or split statement, test section and page-aware chunks on a separate bundle. | Recover verified missing evidence with reversible mappings to the original text and page. Recheck every changed passage ID. Keep unchanged controls on the original bundle. |
| Selection | On identical candidate lists compare current ordering with selecting complementary support per paper and property. Test a small local reranker only on genuine ranking losses. | Improve complete final contexts from 2/10 to at least 3/10 on the development comparisons. Preserve single-paper and reversal coverage separately on each exposed set. Report all regressions, including `x09`. |

Track candidate and final sufficient-set coverage, complete answers supported by context, paired wins and losses, warm and cold latency and peak memory. Diagnose `x02` as a search case and `x09` as a selection case. Gains on exposed questions select a challenger for independent testing. They cannot authorize release. Defer learned routing, graph expansion and repeated model-driven searches until simpler policies leave a measured gap they can address.

### 4. Build the private search release

Use a small authenticated service over the shared retrieval package. Give researchers a search field, permitted paper picker, comparison table, highlighted page viewer and a way to flag a wrong passage. Keep benchmark files, provider controls and ingestion in an administrator-only environment. Enforce permission filters before ranking and again when serving PDFs, follow-ups or cached results. Handle unauthorized and unknown titles without disclosing restricted names.

Keep the answer cache disabled for shared use until it includes user and collection scope, authorization version, source and prompt revisions, expiry and invalidation. Treat PDFs as untrusted data. Restrict ingestion to reviewed documents, isolate parsing with file and resource limits, screen for extraction errors, keep retrieved instructions separate from application instructions and provide no tools to act on document content. Review dependencies and document rights before distribution. [OWASP RAG security guidance](https://cheatsheetseries.owasp.org/cheatsheets/RAG_Security_Cheat_Sheet.html)

**Search release decision.** Use a fresh, independently reviewed, search-only holdout of at least 40 questions spanning at least eight disconnected paper-family groups, including at least 16 comparisons and eight ambiguity or missing-evidence cases. Keep these families separate from the later answer pilot. Run the locked policy once. Report denominators and family-level results.

- Require correct page and passage identity for every displayed source, no incorrect silent scope substitutions, correct clarification or gap handling on all negative cases, and complete final evidence on at least 80% of answerable questions and 75% of comparisons. An abstention on an answerable question counts as a miss.
- Require zero unauthorized reads in the access, cache, revocation, session and PDF-link tests. Demonstrate no content crossover under concurrency. Store only redacted operational data by default. Triage dependency findings and test restoring the prior bundle.
- On the target host, run at least 500 representative searches with five concurrent users. Proposed warm p95 targets are 500 ms for BM25 and 2 s for the selected comparison path. Record cold startup separately. Readiness stays false until authorization and index checks pass.

If only the single-paper path qualifies, expose that narrower capability with comparisons clearly disabled. If access or provenance checks fail, keep the service offline. A later change after reviewing holdout errors requires fresh confirmation data.

## Release B · Gemini Cloud answers

### 5. Bind each claim to its evidence

Extend the [selected-evidence strategy](../rag_lab/strategies/bounded_repair.py#L16-L52) to return structured claims with cited passage IDs, verbatim excerpts and an explicit disposition per requested property. Resolve page links on the server. One ordinary answer uses at most one Gemini generation call. No live Gemini judging, hidden query rewriting, automatic repair calls or paid fallback provider.

1. Before sending text, check that the selected papers and passages are authorized for the user and permitted for Cloud processing. If a required paper is missing, show the gap. Allow supported partial results with visibly empty cells.
2. Validate the schema, membership, exact excerpts, requested paper, units, numeric values and qualifiers against each claim's own citations. Start numerical answers with directly extractable quantities. Mark conflicting sources and prohibit an unsupported calculation or a comparison across incompatible units.
3. Exact text matches establish provenance only. Test a local semantic support check against human-reviewed claim and passage pairs, including reversed premises and wrong citations from the same paper. Until it qualifies, limit output to directly quoted evidence for uncertain claims. Withhold failed claims, preserve the evidence view and log the failure category. Never certify a result solely because all labels resolve.
4. Test valid-label/wrong-number, correct-number/wrong-experiment, unsupported narrative, extra citations, missing links, partial support, conflicting findings, injected instructions and malformed JSON. Include the audit's 50-versus-500 example. No fabricated number, fabricated source or known contradiction may pass the release regression set.

### 6. Compare answers under a frozen credit allowance

Select one challenger from offline tests and compare it with packaged scoped BM25. Both arms use the same generation contract, token limits and corpus. Run a proposed **32-question feasibility pilot** across at least eight independent paper-family groups. Include 16 cross-paper comparisons, four ordinary questions, four neutral/reversed pairs and four ambiguous or unanswerable requests. Keep linked questions together. Use families unseen in development and Release A. Two reviewers freeze source spans, valid alternatives, answerability and critical errors before running either arm.

Use the existing **Gemini Cloud Global Standard** path with `gemini-3.8-flash`, subject to confirming the account SKU, permitted region, model revision and approved settings. Generate at LOW thinking with a 3,072 output-token cap. Evaluate separately at MEDIUM with the qualified 4,864-token judge cap. Preserve question-only retrieval, opaque arm IDs and blinded, shuffled judging of the actual user-visible answer and its exact evidence. Keep internal structured fields out of the judged answer unless displayed.

The [existing judge](../rag_lab/evaluation/judge_v2.py) expects specific dispositions and citation formatting. Establish deterministic rendering and replay historical judgment fixtures first. Requalify a changed model, rubric, schema, reference meaning or judge prompt on held-out human labels before using scores. Budget any live requalification separately. Generation and judging share a model family, so independent reviewers check every critical flag, disagreement, abstention, invalid judgment and a prespecified random 25% of the remaining answers. Report reviewer disagreement and retain missing scores.

**Decision rules.** Keep the [existing comparative gates](../rag_lab/evaluation/m5_analysis.py#L103-L123) for promoting a challenger. Require a gain of at least five percentage points in paired scientific correctness, a positive lower clustered 95% bound, an informative upper bound of at most +3 points on critical errors and robustness to missing outcomes. Report cluster counts and results for comparisons, ordinary questions and reversals. A tied or inconclusive result retains the control for further study.

For any generated-answer release, also require a separate adequately sized blind confirmation. Size it from pilot variance, family dependence, missingness and rare critical errors before quoting. Proposed absolute targets are at least 90% mean scientific correctness on answerable questions including abstentions as zero, 95% citation precision and completeness individually, 95% correct handling of negative cases, and at most 10% inappropriate abstention on answerable cases. Require zero unresolved critical errors and a one-sided 95% upper critical-error bound below 3% accounting for clustering. As a scale check, even 32 independent observations with zero events give an upper bound near 8.9%. The pilot alone cannot establish safety. An underfunded or inconclusive confirmation leaves search available and answers disabled for general use.

## Launch and rollback

Deploy a versioned container and read-only corpus bundle to staging. Test login, permission changes, simultaneous sessions, crash recovery, provider timeouts, exhausted credits, corrupted indexes and rollback under load. Offer the qualified search path to a small internal group first. Keep separate switches for search, generation and judging. Only enable generated answers for approved users after Release B passes and recurring costs are funded.

Monitor p50/p95 retrieval and generation separately, missing-source rate, citation failures, abstention, invalid responses, reserved versus settled cost and feedback linked to a redacted trace ID. Proposed answer timeout is 30 seconds. On timeout, retain the reservation for reconciliation and show the sources. Never log full prompts, PDF excerpts or credentials by default.

A confirmed access failure suspends the affected service and invalidates affected caches. A critical scientific error, uncontrolled charge or model drift disables generation while authorized search continues. Restore the last verified bundle and repeat the failed checks before reopening. Closing evidence consists of the frozen build and corpus, test and evaluation reports, reviewer sign-off, reconciled budget, monitoring owner and a successful rollback rehearsal.

**First work package.** Freeze the baseline, unify source resolution, package the budgeted BM25 control and add the scope and citation regression cases. This work requires zero Gemini calls and can proceed independently of billing reconciliation.
