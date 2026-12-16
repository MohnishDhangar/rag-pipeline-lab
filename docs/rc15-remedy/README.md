# RAG Lab | RC14 reader repairs after the RC15 study

**Decision · keep the reader in supervised passage-finding mode.** The repaired build handles more questions and several previously unsafe assignments in controlled tests. Its real-paper answer accuracy remains unmeasured. Defer paid model verification and deployment pending a source-verified replay and an independent evaluation.

[Download the repair kit](RC15-remedy.zip) · [Applied repair prompt](PROMPT.md) · [Reader and tests](reader.patch) · [Study transport fix](transport.patch) · [Reproduce the work](VERIFICATION.md) · [200-question comparison](evidence/question-diff.csv)

This package applies to the handoff’s RC14 source at `65f467e3416e29671bcb67ddd51bf2d6a17d0dc4`. RC15 identifies the study. The older application on GitHub lacks that reader. All repository changes are contained in this documentation directory. Apply the patches to a separate copy of the supplied handoff. No model was called, no credits were spent, and the frozen results remain intact.

## What failed

The failure persisted across all four search policies. The [recount](evidence/baseline.json) joins the original result structures to the supplied adjudication by question and policy. The same 200 questions appear in each row. The figures below count questions except in the fact column.

| Policy | Every reference page | Every text locator | Every later line check | Facts delivered / 225 | Complete / 200 | Strict critical errors |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 182 | 168 | 151 | 0 | 0 | 3 |
| Select | 138 | 109 | 94 | 0 | 0 | 4 |
| Refine | 169 | 142 | 127 | 1 | 0 | 4 |
| balanced-formats | 169 | 142 | 127 | 1 | 0 | 4 |

**The principal loss occurs after retrieval.** BM25 returned all later selected lines on 136 of 180 answerable questions. Across the 151 packets with all selected lines, 88 had no recognized field and another 49 recognized all fields yet accepted no value. In the primary run, 301 rows broke down into 269 missing, 21 partial, 7 ambiguous, 4 conflicting and zero supported. Precision for endorsed values is undefined when none were attempted. The line checks were chosen retrospectively and cannot establish whether a packet was semantically sufficient.

**Retrieval also limits what is possible.** BM25 reached all selected lines on only 10 of 25 two-paper cases. Of the other 20 multipart questions, it reached all selected lines on 17 and completed none. All 10 misleading-premise cases passed the line check with zero successful answers. These distinctions matter when deciding whether to spend the next engineering cycle on retrieval or on assignment. See the handoff’s `evaluation/by-category.csv`.

**Abstention can still mislead.** Every policy withheld a supported value on all 20 negatives. None gave a credited explanation. The reviewers identified two false source attributions per policy. Including debatable plan labels raises that to three or four serious errors. Avoiding an incorrect numeric answer alone cannot make a research reader trustworthy. All five requested cross-paper conclusions also went unanswered.

## What I changed and how I tested it

The [prompt](PROMPT.md) guided an implementation in the personal reader. Search limits, the source text, offsets, isolation, withheld-evidence checks, model approval and historical grades remain in place. The runtime patch contains no study IDs, answer keys or paper-specific answer rules.

| Failure and trace | Implemented behavior | Remaining test against the pages |
|---|---|---|
| Q008 split a consistency request at “and” into two unknowns. The review reports a table/prose disagreement of 41.8 versus 41.0. | Preserve one request. Flag different explicit BLEU values from the two named locations only when direction and model match within the same edition. Keep both spans. Withhold agreement on partial or ambiguous evidence. | Check the actual table header, row and section. A bare table cell cannot satisfy the new prose matcher. |
| Q083 used the same uncertain span on p. 11, offsets 290–496, for both fields. Q184 rejected p. 7, offsets 2799–2887. Q123 and Q187 showed related failures. | Accept an inline numeric citation only in constrained first-person optimizer assignments. Preserve complete parameter lists. Read a decay law and interval separately from a scalar rate. Require explicit evidence of group or order when requested. | Inspect the exact sentence boundaries and attribution cues. An incidental bracket is a demonstrated mechanism on fixtures. The hashed leads alone cannot identify the precise regex trigger in each original. |
| Q158 described p. 14 as prior work while the request named Appendix A.2. Q172 split “Eq. 3” and labeled the schedule as prior work. | Retain dotted locators and pre-training. Keep post-warmup schedules separate. Neutralize speculative attribution in the reason and visible lead role. Preserve explicit author reporting when it directly governs the requested property. | The reviewer describes blended columns in Q158 and an ownership error in Q172. Verify each separately. The patch does not reconstruct columns. |
| Q169 interpreted example 3 as a numeric premise and described a protocol as a plan. Q199 received a plan label outside BM25. | Match a numbered example as a condition. Unverified plan matches receive neutral wording. | Verify the intended example and the missing test cell. A blank cell beside a development score requires a structural table check. |
| Q071 duplicated the mean training-time heading and mixed papers. Q162 assigned competing optimizers and batch sizes without a fine-tuning constraint. | Bind explicit paper clauses before reading. Separate update time from training time and explain the ranking limitation. Carry the training phase to both fields. Keep hyphenated model IDs and prevent a second paper’s table locator from leaking to the first. | Confirm model, task, device, stage and denominators. The timing explanation addresses the basis of comparison. It cannot establish either value. |
| Q166 is the only credited fact. All policies selected the same p. 15 lead at 400–460. BM25 and Select reported additional evidence requiring review. | Preserve the broader evidence veto. A generic optimizer mention cannot prove which came first. The second paper must supply its own evidence. | Reconstruct the candidate pools. The narrower order requirement may lose the earlier caption credit. No conclusion about a new retrieval win follows from the displayed citation alone. |

I also added bounded assignments for momentum, weight decay, activation functions, epochs, iterations, warmup steps and update time. I kept unsupported explanations and indirect questions unresolved. The remedy concentrates on explicit evidence. It does not implement general equation reading, table reconstruction or open-ended scientific reasoning.

### A separate defect in the study client

The local judge passed a Unicode string to Python’s HTTP client, which encodes string bodies using Latin-1. Of 212 distinct projected inputs, 20 failed before transmission and four more had suspect encoding. [The separate patch](transport.patch) sends the original serialized payload as UTF-8 bytes and declares its character set. Four mocked wire tests check ASCII, Latin-1, mathematical symbols and another writing system. No historical opinions were regenerated. This incident cannot explain the reader’s zero completion rate. The reader used no judge.

## Measured effects

### Frozen questions, original edition metadata, no document bodies

I rebuilt the original request builder with the archived paper IDs, titles and edition hashes. Before patching, all 200 complete requirement lists matched the archived lists exactly. This isolates changes in question interpretation. The [side-by-side file](evidence/question-diff.csv) marks unrecognized fields with a question mark. Its last column compares the complete requirements, so a changed condition can leave the printed heading unchanged.

| Parser diagnostic | [Original](evidence/parser-before.json) | [Patched](evidence/parser-after.json) |
|---|---:|---:|
| Questions with fields and no unknowns | 64 | 88 |
| Questions with any unknown part | 133 | 109 |
| Questions with only unknown fields | 108 | 94 |
| Clarification requests | 3 | 3 |
| Unknown fields / total fields | 190 / 301 | 145 / 277 |
| Fields failing the independent question location check | 26 | 0 |

The location check exposed an additional defect. Removing a source name could erase a model suffix or a technical word, including “integration” in “Gaussian integration points.” The repair recovers the original fragment when it can locate it uniquely. Location checks validate the link to the question. They cannot establish whether every requested concept survived. For example, removing the stray equation-number field in Q181 improves the count while the mathematical constraint still needs interpretation.

### Generated PDFs and local API

I wrote 24 synthetic cases and ran each under BM25, Select, Refine and balanced-formats. Each run compared local results with a Hybrid preview and canceled any preview token. The [original](evidence/fixtures-before.csv) and [patched](evidence/fixtures-after.csv) outcomes were identical across policies within each build.

| Controlled behavior | Original per policy | Patched per policy |
|---|---:|---:|
| Supply every requested literal in a supported field | 2 / 13 | 13 / 13 |
| Withhold the value and avoid unverified labels or an approval token | 5 / 9 | 9 / 9 |
| Flag the two-location contradiction with both citations | 0 / 1 | 1 / 1 |
| Keep the timing owners separate and explain incompatible bases | 0 / 1 | 1 / 1 |
| All checks combined | 7 / 24 | 24 / 24 |

The original endorsed a pre-training configuration for fine-tuning, a single-model optimizer for all models and a generic optimizer as the first in a sequence. Those three newly demonstrated failures are distinct from the archived reviewers’ judgments. The fourth failed withholding control requires neutral labels on an unverified plan. The original accurately identified a plan in that fixture, so the stricter check is a presentation choice. These development examples test specified behavior and exact offsets. They provide no independent estimate of success on natural papers.

### Build and regression evidence

- Both patches applied cleanly to a new copy. A separately installed wheel reproduced the patched parser and API CSVs byte for byte. The local build keeps the original version string and is not a release artifact.
- **55 new reader tests and 4 transport tests passed.** The optional adapter ran 305 existing tests successfully before and after. It passes only byte-identical, locally generated fixture PDFs to Poppler. It is excluded from the reader patch.
- The [ordinary suite comparison](evidence/test-comparison.json) shows no changed outcomes among 972 existing tests. The patched run had 601 passes, 286 failures, 139 setup errors and one skip. The unchanged failures remain a release blocker. This host lacks the Linux Landlock ABI required by the isolated PDF worker. The source snapshot also lacks an evaluation file. See [verification notes](VERIFICATION.md).

## What remains open

The original ZIP stores SHA-256 digests in place of the paper passages. The initial work used no recovered source pages. The review’s statements about column order, exact prose and missing table cells are attributed to the handoff reviewer. They cannot be verified from a digest alone. [The page replay tool](replay_pages.py) checks the digests before computing any new field state. A replay of selected packets cannot reconstruct the hidden retrieval pool or reproduce its veto.

1. **Reconstruct the source evidence first.** Verify all 20 editions and 452 pages where available. Rebuild the 800 original response digests, then compare the unmodified and patched readers on identical visible packets. Inspect every new positive, every removed warning and every changed owner or location. Record missing or mismatched pages separately. Run a second end-to-end comparison on the full indexes with the same budgets and separate output paths.
2. **Prioritize structural evidence.** Retain column boundaries, table headers, row keys, units, captions, footnotes and missing cells from the source. Q008, Q158 and Q199 are development probes. Reject alignment if either axis is ambiguous. Require the whole assignment and its counterevidence to fit within the returned evidence. Preserve exact page ranges and the veto over the full candidate pool.
3. **Address residual coverage.** The 109 questions with unknown parts include mathematical definitions, procedural explanations and compound requests. Represent each requested part and conclusion explicitly. Require a specific reason supported by the exhibit for justified withholding. Record omission, uncertainty, contradiction, unsupported attribution and retrieval miss separately. Do not compensate for missing evidence by increasing answer confidence.
4. **Use independent evaluation before model spending.** Freeze disjoint papers and questions, including misleading premises, blank cells, conflicting tables, multi-column prose, repeated numbers, unseen model names and staged training. Have two reviewers independently assign claims, support spans, owners and qualifiers from the original pages, then resolve disagreements blind to build and policy. Score complete questions, facts, refusal reasons and every displayed assertion separately. Report paired changes and uncertainty by paper. The previous AI reviewer authored the references, the small judge matched only 4 of 12 controls, and all 50 paired source slots reuse single-paper facts. These exposed examples cannot be the release gate.

The handoff’s provisional thresholds are 95% relevant evidence, 98% grounded claims, 90% useful facts, 90% complete questions, 95% justified withholding, exact citation integrity and zero critical errors, silent omissions or budget violations. The patch has not demonstrated those thresholds. Treat any later paid comparison as a separately authorized experiment with a fixed budget, identical candidate sets and review of every newly asserted fact.
