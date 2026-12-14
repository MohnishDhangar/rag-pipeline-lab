# Scientific search recovery plan

13 December 2026 · Local development · All previous questions are exposed

**14 December update** — See the [current results and remaining gates](copilot_focus_report.md)
and [local reader instructions](copilot_runbook.md#local-browser-reader). The experimental
`evidence` mode recovered 23 of the 25 earlier losses. It completed 10 of 20 additional
comparisons consistently across three phrasings. The [sections study](copilot_sections_report.md)
and the plan below document the earlier baseline.

The [deployment plan](copilot_deployment_plan.md) still governs release, access and spending. This plan changes the order of engineering work. The [original report](copilot_engineering_report.md) remains the baseline.

## What changed in this checkout

The new `adjacent` option is ready for local evaluation with a verified ColBERT bundle. Run [the local operator session](copilot_runbook.md#explore-a-verified-collection-locally). BM25 remains the offline default. No new API calls or independent review contributed to these figures.

| Complete evidence in serving | BM25 | ColBERT | Previous comparison option | Adjacent |
| --- | ---: | ---: | ---: | ---: |
| Candidate pool | 82/98 | 84/98 | 84/98 | 86/98 |
| Final context | 61/98 | 70/98 | 71/98 | 73/98 |
| Final context with exact source scope | 56/98 | 65/98 | 66/98 | 68/98 |
| Ordinary single paper | 57/79 | 62/79 | 62/79 | 62/79 |
| Premise reversal | 4/7 | 5/7 | 5/7 | 5/7 |
| Cross-paper | 0/12 | 3/12 | 4/12 | 6/12 |
| Three PIGNN papers, overlapping subset | 14/29 | 17/29 | 17/29 | 18/29 |
| PIGNN comparisons, same pair of papers | 0/5 | 1/5 | 1/5 | 2/5 |

New rankings used the original 60, 24 and 16 development questions and three verified editions of the collection. Earlier controls came from saved serving traces. Each displayed excerpt was checked against its original physical page. The two negative cases are outside the 98. The ambiguous case triggered clarification. A request for an unsupported runtime showed a gap and no value, alongside related passages. The two answerable clarifications count as misses.

On the ten historical comparisons, mean candidate fact coverage increased from 55% to 65% with legacy global searches for unresolved requests. In serving those requests stop for clarification, giving 50% to 60%. Both analyses gained two complete candidate sets. In the new pool, rank order alone completed 2/10 final comparisons, the measurement selector completed 3/10 and the new selector completed 5/10. The other two comparisons retained one complete case. Across all 98 answerable questions, two improved and 96 tied on reviewed final fact coverage. The gains came from two families. These are small, exposed samples and the new rules were developed after inspecting misses. They cannot establish generalization.

### Changes worth keeping for evaluation

- For resolved comparisons, the new lookup usually spends seven positions per paper on the original source query and three on adjacent fragments from that exact paper, edition and physical page. Metadata orders the neighbors before reading their text. The original reserve query yielded 60 duplicates. The replacement returned 60 distinct additions across ten resolved questions, counting uniqueness within each question.
- Keep the first hit per paper. For conceptual pairs, a new definition with a query term can bring in a qualifying passage on another page when they share uncommon words. Preserve measurement selection for quantities and weighting. The two recovered comparisons required both a formal definition and a condition on its use. The heuristic can still connect unrelated passages.
- Separate coordinated fields and compare quantities bound to the requested noun. Numeric reference markers no longer create conflicts by themselves. Flags fell from 53 to 2 of 96 resolved answerable cases on the respective paths. Both the selection and the warning rule changed. Two flags do not prove high precision or recall. Twelve requests had at least one field with no clear match. Generated quotations keep a stricter check.
- Limit raw attributed queries to a resolved source before ranking. The eight affected development cases retained their prior coverage. Keep global search available when no source is named and the question does not require clarification.
- A separate offline BGE probe encoded 847 unique candidates and 196 question or clause strings. Sorting by clause similarity while keeping two existing choices per paper lost coverage on six ordinary questions and two reversals and improved three ordinary questions. This probe used a rank cutoff. The serving path keeps the original single-paper selector.

### Operating checks

The operator CLI and authenticated service agreed on all 100 questions. All 582 displayed excerpts matched their pinned PDF pages. Five Chromium sessions covered the synthetic interface, mobile layouts, a simulated outage and revocation. The test listener was stopped.

Each load run used five authenticated clients and 500 searches on the 35-paper collection with rendered HTML in process. The mixed workload contained 97 distinct questions, including 52 comparison requests across the 500 searches. No unauthorized reads, cross-session mixing or inconsistent contexts were observed. The neural runs used six CPU threads on six pinned cores with passive waiting and the provisioned tcmalloc allocator. The repeated run matched the first run's candidates and contexts throughout. These are local host measurements without proxy or network latency.

| Path | Startup | Warm median | Warm p95 | Comparison p95 | Peak process memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 1.12 s | 120 ms | 147 ms | 158 ms | 164 MiB |
| Adjacent, first run | 7.60 s | 796 ms | 1,357 ms | 1,356 ms | 2,175 MiB |
| Adjacent, repeated | 8.10 s | 808 ms | 1,356 ms | 1,565 ms | 2,184 MiB |

The current suite passed 343 tests with an existing Chroma deprecation warning. Both archives matched the source allowlist. The installed wheel passed the search and full Python 3.14 checks. Python 3.11 passed the search smoke test but its offline environment lacks the compatible cffi package required by cryptography. Keep that environment unqualified.

## 1. Separate the failures

Track unresolved scope, missing sources, missing candidate evidence, evidence omitted while packing, unsupported synthesis and invalid judgments separately. Score a reviewed fact only when a whole sufficient set is present. Count answerable clarifications as misses. Preserve the two negative cases separately. Always report the result with exact source resolution as well.

On the 98 answerable development cases the previous optional path had 84 complete pools but only 71 complete contexts. Only 66 also had exact scope. Thirteen losses during packing had a feasible sufficient set of at most three excerpts each. The six-excerpt limit alone cannot explain them. Do not increase budget or train a router on these data.

## 2. Repair the interface and retrieve missing context

Keep explicit source selection and clarify uncertain titles without searching. Test coordinated scientific fields and distinguish measurements from references and other quantities. Treat every link as a lead. Audit missed conflicts as well as false alarms before trusting the warnings.

The old second query returned zero new passages in 60 requested positions. Test 14 primary ColBERT hits and six reserved positions for same-page continuations. Charge every assigned slot including a miss, keep the filters and compare with the original 20-hit control. Preserve the single-paper selector and full premise wording. Limit the ranking to a resolved named source, including attributed claims that previously triggered a global search. Compare selectors separately within a fixed pool, including rank order. Enforce at most six passages and 4,000 wordpieces in the exact rendered context.

Require a gain of at least five percentage points over 55% mean fact coverage on the historical ten comparisons, no lost complete pools, no new reversal misses, preserved single-paper coverage by cohort and at least three complete final comparisons. Report serving results separately. Stop short of promotion on a tie or regression. Keep BM25 as the default.

## 3. Challenge the reference coverage metric

Freeze the exact retrieved text, question and required facts. Independently ask whether each fact follows from those passages. Hide the generated answer, citation choices, method, ranks and reference span labels. Require exact quotes from the right paper. Preserve missing judgments, contradictions and reviewer disagreements. Keep strict coverage and semantic assessments in separate columns.

Start with the archived cases where full answer correctness conflicts with incomplete reviewed evidence. Include controls with complete and incomplete evidence. This selected sample cannot estimate overall accuracy. Before any live work, independently check source rights, privacy, schema and judge calibration, capacity, billing and an exact separately authorized workload. Require independent reviewers to resolve proposed new evidence before changing a reference in a new version.

## 4. Qualify search and then answers

Freeze one eligible policy and evaluate once on at least 40 independently reviewed, unseen questions across eight disconnected families including 16 comparisons and eight ambiguous or missing-evidence cases. Require 80% complete final evidence overall and 75% on comparisons, every negative handled, correct page and source identity throughout, and zero unauthorized reads or cross-session mixing. Repeat 500 searches at five users with warm p95 below 500 ms for BM25 and two seconds for comparisons. Resolve distribution dependencies, corpus rights, deployment and rollback checks before sharing.

Keep answers disabled pending independent claim-support qualification, a qualifying retrieval improvement, the separately approved 32-question pilot and a distinct powered confirmation under the deployment plan. Keep learned routing deferred until matched outcomes demonstrate enough room for improvement.

## Next work in priority order

1. **Audit the labels before more tuning.** The original M5 Flash answer judge returned 115 usable scores. Of the 69 with incomplete reviewed evidence, 22 received full answer credit. Only ten of those 22 had perfect citation precision. The new blinded set combines those 22 with 11 complete and 11 incomplete controls, covering 54 facts. Preliminary assistant screening identified four arm-level cases across three questions with plausible alternative excerpts. The exact offsets were checked against the pinned pages. This is a review queue. No gold labels or scores changed.
2. **Resolve the remaining losses.** Of the 25 incomplete final contexts, two were scope clarifications, ten searched but missed necessary evidence in the pool, and thirteen lost sufficient evidence in selection. Examine missing vocabulary, including the link between a training objective and its mathematical definition. Test one new single-paper selector against rank order and the existing selector at fixed cost. Protect reversals and report losses by family. Audit the five complete contexts without an exact source resolution. Keep uncertain titles unresolved until the researcher chooses them.
3. **Freeze and verify independently.** Retain the new option as an experimental challenger, subject to the release gates above. Verify entitlement isolation, physical page alignment, answerability and latency on the target host. A convenient development result cannot qualify a shared release.
4. **Evaluate answers separately.** Qualify the new evidence rubric against independently judged cases. Try Flash first under a distinct activity and approval. The old Flash answer rubric concerns a different task. Hydrogen remains unqualified. Preserve the original exact evidence measure alongside the new assessments. A stronger judge can change a measurement in either direction. It cannot supply a fact missing from the context.

## Offline reproduction for operators

Use the offline flags and interpreters in the [runbook](copilot_runbook.md). Set `STORE` to the protected store with the three staged versions, and `STUDY` to the earlier verified study containing `parity`. Keep outputs restricted. The scripts below have no live sender.

```bash
umask 077
OUT=$(mktemp -d data/benchmarks/copilot-recovery-XXXXXXXX)
for name in m5 six pilot; do
  "$NEURAL" -m scripts.copilot.recovery "$name" --store "$STORE" --study "$STUDY" --output "$OUT/dev/$name"
  "$NEURAL" -m scripts.copilot.parity "$name" adjacent --store "$STORE" --experiments "$OUT/dev" --output "$OUT/parity/$name" --neural-threads 6
done
"$PY" -m scripts.copilot.review_evidence prepare --store "$STORE" --output "$OUT/review"
```

The preparation command recomputes the sealed historical grades and checks every displayed passage against the verified edition. It creates a private operator key, a blinded packet and blank forms. The synthetic counter, identity and quote are for simulation only. This development packet uses a reproducible seed. A future blind qualification needs a fresh secret permutation and access separation.

Two independent reviewers each use only `blind.private.json` and their own copy of `form.private.json`. Keep the key, prior grades and assistant notes separate. Record a reviewer identity and an ISO timestamp with time zone. For each fact assign `supported`, `contradicted`, `insufficient` or `uncertain`. Supply a minimal list of objects with `passage` and verbatim `quote` for support or contradiction. Leave citations empty for the other two states. Verify each part of the fact, including magnitude, sign, units, experiment and conditions. Treat competing evidence as uncertain. Use the following command only with completed forms in protected storage.

```bash
"$PY" -m scripts.copilot.review_evidence reconcile --packets "$OUT/review/blind.private.json" \
  --forms "$FIRST_FORM" "$SECOND_FORM" --output "$OUT/reconciled"
```

Resolve every disagreement and uncertain case independently. Check proposed alternatives against the physical page and version them separately. The validator checks source, text identity and form consistency. The operator must establish reviewer independence.

The `evidence-review` API phase requires an explicit allocation, a phase cap, exact body preflight and quote, the existing durable authority and separate qualification evidence for approved use. It shares Flash model capacity. The provider sees opaque keys, question, hypotheses and the displayed excerpts. Answers, ranks, reference spans and policy labels stay out. A validated receipt produces a provisional assessment only. Transport failures and invalid responses stay missing. The researcher interface has no judge endpoint.
