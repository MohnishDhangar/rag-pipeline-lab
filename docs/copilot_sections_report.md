# Scientific search after the December 14 recovery experiment

**Decision** — Keep BM25 as the default and `adjacent` available as the control. Take the new **`sections`** option forward for independent search evaluation. It recovered six complete contexts with no paired loss against `adjacent` on exposed questions. Both comparison gains came from one paper pair. The data do not establish generalization.

The [local operator instructions](copilot_runbook.md#explore-a-verified-collection-locally) cover all three modes. The [original plan](copilot_recovery_plan.md) records the starting point. The [deployment criteria](copilot_deployment_plan.md) still apply. No live provider requests, remote token counts, real ledger writes or spending occurred. No independent judgments were added.

## What improved

We reproduced the 60 M5, 24 six-family and 16 pilot development cases. Two negatives are separate. Both answerable clarifications count as misses. One complete question requires every reference fact, with all spans of at least one sufficient set per fact. The mean gives each question equal weight. A win means a higher fraction of covered facts on that question. All pairs compare `sections` against the named row.

| Backend | Complete pools | Mean pool coverage | Pool wins / ties / losses | Complete displays | Mean displayed coverage | Display wins / ties / losses | Complete with exact scope |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 82 | 87.24% | 11 / 83 / 4 | 61 | 69.05% | 20 / 77 / 1 | 56 |
| ColBERT | 84 | 88.27% | 4 / 94 / 0 | 70 | 76.19% | 9 / 89 / 0 | 65 |
| Previous comparison | 84 | 88.27% | 4 / 94 / 0 | 71 | 76.70% | 8 / 90 / 0 | 66 |
| Adjacent | 86 | 89.29% | 2 / 96 / 0 | 73 | 77.72% | 6 / 92 / 0 | 68 |
| Sections | **88** | **90.82%** | — | **79** | **82.14%** | — | **74** |

All counts above are out of 98. The new option reached 80.6% complete displays and 75.5% with exact scope. It missed one ordinary question BM25 solved. Strict facts present rose from 113 to 116 of 130 in the pool and from 99 to 106 of 130 on screen. These figures assess retrieval against the original reference version. They say nothing directly about the correctness of generated answers.

| Complete displayed evidence | Adjacent | Sections |
| --- | ---: | ---: |
| Ordinary questions | 62/79 | 66/79 |
| Ordinary within M5 | 34/45 | 37/45 |
| Ordinary within six-family | 18/24 | 19/24 |
| Ordinary within pilot | 10/10 | 10/10 |
| Premise reversals | 5/7 | 5/7 |
| Comparisons | 6/12 | 8/12 |
| Three overlapping PIGNN papers | 18/29 | 22/29 |
| Comparisons in that PIGNN subset | 2/5 | 4/5 |

The three PIGNN papers cover the weak-form GNN, P-DivGNN and Galerkin GNN. The two gains concern the weak-form and P-DivGNN pair. The recovered evidence distinguishes an assembled nodal force residual from a stress divergence penalty. It also distinguishes a physics-informed objective that can train without labeled finite-element solutions from supervised stress error combined with a divergence term.

**Uncertainty.** We linked questions sharing a paper, including cross-paper links, and resampled the 11 connected groups 10,000 times with seed 20261210. Gains came from three groups. The descriptive 95% paired interval for the mean displayed fact gain of 4.42 percentage points was 0 to 7.76 points. For complete displays the gain was 6.12 points with an interval of 0 to 11.21. For comparisons alone the gain was 16.67 points in complete displays, with an interval of 0 to 37.5 across four groups. These intervals include zero and omit the effect of tuning on exposed cases. The [aggregate file](copilot_sections_results.json) includes both stages and all arm comparisons.

## What went wrong

We verified the previous handoff before editing. Fresh `adjacent` rankings reproduced the saved candidate order and serialized contexts. BM25, ColBERT and the previous comparison arm were rescored from their pinned serving traces. We reranked with `sections` locally and verified the primary rankings against the control. All lookups, including duplicates and empty returns, shared a 20-hit budget. The final context used at most six authorized passages and 4,000 BGE wordpieces including headers. The largest observed challenger context used 1,834 wordpieces.

| First reason a question was incomplete | Adjacent | Sections |
| --- | ---: | ---: |
| Unresolved source, zero lookups | 2 | 2 |
| Resolved or global search missed evidence in the pool | 10 | 8 |
| Enough evidence retrieved but omitted from display | 13 | 9 |
| Total | 25 | 19 |

**Selection.** An offline search through combinations of reference passages found a sufficient serialized context for all 13 original packing losses. Seven needed one passage, four needed two and two needed three. All nine remaining losses still fit. The runtime never sees these combinations. With the same 79 single-paper pools, rank order completed 56 questions, the existing selector 62 and the revised selector 66. For an eligible scoped question the new selector can restore the overlapping passage before one of the top two results. It keeps existing same-page pairs and protects explicit figure, table, equation, section and page requests. An early version recovered three questions but lost a figure-specific one. The guarded version changed 19 single-paper contexts and preserved every previously solved question.

**Retrieval.** Inspection of the original physical pages confirmed that the mathematical definitions and supervision descriptions were present in the extracted text. Equation layout was imperfect. The relevant passages were separated from the vocabulary of the question. The collection and its identity stayed unchanged. The new option uses numbered method headings and local continuations to prioritize the six reserved positions after 14 primary hits. The two affected comparison pools became complete. Replaying the old selector on those pools left comparisons at 6/12. Pairing the objective with its calculation or explanation reached 7/12. Prioritizing the requested residual before generic shared terms reached 8/12. Rank order on the original comparison pools completed 3/12. Headings can be absent or misleading, so keep the previous selector available.

For the ten M5 comparisons, the earlier **65%** mean candidate coverage includes historical global lookups for unresolved sources. The comparable serving baseline is **60%**. The challenger reached **75%** under serving rules. Those percentages refer to mean fact coverage at retrieval, separate from the complete-display gate.

**Scope and warnings.** Scope matched exactly on 90/98 answerable questions. Five complete displays came from global searches with no matched explicit name or selection. One contained only the intended paper. Four mixed three to five papers. These remain outside the exact-scope total. Six global and two unresolved cases account for the eight scope mismatches. No uncertain title triggered a substitute lookup. The ambiguous negative prompted clarification with zero lookups. The missing-runtime negative showed a gap.

Counts and time steps now require a value attached to the requested field. Named experiments and training or validation regimes are checked in the same sentence. Explicit count lists can provide a lead. Citation numbers and unrelated digits do not establish a count. A stricter first version also hid an assigned list of epoch counts. The final rule restored that lead. In 13 of the 82 cases where every field was located, the context still missed a reviewed fact. Eight complete contexts showed at least one gap. The lexical warnings cannot decide scientific support.

## Evidence audit and release limits

The earlier Flash **answer** judge returned 115 usable grades. Of 69 answers with incomplete reference coverage, 22 got full answer credit. Ten of those 22 had perfect citation precision and 21 passed the exact grounding measure. The two measures address different questions. For the other 12 the recorded precision is already imperfect. For every case, support from an alternative passage still needs a separate decision.

The blinded sample contains those 22 discrepancies plus 11 complete and 11 incomplete controls. Exact reference IDs covered 17 of 54 facts. The operator audit preserves the original question, packet, source edition, page offsets, strict result, prior grades, provisional finding and reviewer decisions. Assistant screening identified four possible alternatives across three questions, three cases involving clipped evidence and 15 requiring a detailed check. These are leads. The selected sample cannot estimate overall accuracy.

**All 44 new evidence judgments are missing.** Zero independent forms were received. All 54 fact decisions remain open. Agreement is undefined. No reference was changed. The offline rehearsal used simulated counts, admission, dispatch, receipts and validation for 44 scripted uncertain replies. Restart blocked a repeated send. There were zero duplicate sends. Tests also covered wrong sources, experiments, negation, units, signs, partial evidence, invalid quotes, malformed replies, quota rejections and uncertain sends. The [audit workflow](copilot_runbook.md#blinded-evidence-audit) supports independent reconciliation and separately adjudicated alternatives with paired original and revised scores. Flash remains unqualified for this rubric. Hydrogen requires its own evaluation.

## Verification

The suite grew from 343 to 367 passing tests, with one existing Chroma deprecation warning. CLI and authenticated service agreed on all 100 questions and all 582 displayed excerpts matched their pinned PDF pages. Both terminal modes ran against the verified 35-paper store. Five synthetic Chromium sessions exercised mobile layouts, page inspection, outages and revocation. The test listener stopped. The installed wheel passed read-only, network-isolated rollback to the prior synthetic bundle and denied all five revoked links.

The wheel and source archive matched the package allowlist. Python 3.14.10 passed the isolated search and provisioned full-environment checks. Python 3.11.16 passed the installed search smoke test. Its offline dependency check still fails because cryptography 50.0.2 requires a compatible cffi build. Keep Python 3.11 unqualified.

Each performance run served 500 searches from five authenticated in-process ASGI clients, with 97 distinct questions and 52 comparison requests. Measurements include rendered HTML and exclude external network and proxy time. The host used a Ryzen 5 5600H and about 7.1 GiB RAM. Neural runs used six pinned CPU cores, passive waiting and tcmalloc.

| Backend | Startup | First search | Warm median | Warm p95 | Comparison p95 | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 1.22 s | 44 ms | 112 ms | 141 ms | 154 ms | 164 MiB |
| BM25, repeat | 1.14 s | 37 ms | 115 ms | 152 ms | 161 ms | 163 MiB |
| Sections | 8.58 s | 162 ms | 753 ms | 1,343 ms | 1,406 ms | 2,104 MiB |
| Sections, repeat | 8.30 s | 326 ms | 763 ms | 1,313 ms | 1,344 ms | 2,157 MiB |
| Sections, final check | 9.86 s | 267 ms | 888 ms | 1,645 ms | 1,831 ms | 2,032 MiB |

The first two Sections runs used the same ranking code before the last warning refinements. The final check includes those refinements. Its slowest request took 2.06 seconds. No unauthorized reads, session mix-ups or context mismatches were observed. Repeated searches reproduced candidates and contexts. BM25 met the 500 ms target and the comparison path met the two-second target.

## Next decision

1. Obtain two independent fact reviews and adjudicate proposed alternatives against the original pages. Retain both scoring versions.
2. For the nine remaining selection losses, test whether a passage that defines the requested quantity can be paired with the result under the same experimental conditions. Hold candidate order fixed and protect all solved comparisons and reversals. Investigate the eight pool failures separately. For ambiguous titles, use explicit user selection.
3. The private intake contains 40 new question designs for eight proposed disconnected groups, including 16 comparisons, 16 ordinary questions, four ambiguities and four potential gaps. All 35 verified editions are already exposed. **Zero questions are independently qualified.** Replace placeholders with fresh sources, verify every claim and absence, check related editions and paraphrases, and obtain independent sign-off. Freeze one eligible policy, software, references and rules before one blind run. Require at least 80% complete answerable contexts and 75% on comparisons, every negative handled correctly, all identities correct and no silent substitutions. The current 8/12 comparison result falls short even on development data.
4. Shared deployment and generated answers remain closed. Require claim-support qualification, an eligible search improvement and separate approval for the 32-question answer pilot. General release also needs a distinct powered confirmation. Defer M6 routing until matched outcomes show material room for improvement.

## Offline reproduction

Use the repository root and the provisioned Linux interpreters. The source digests and original model revision are in the restricted run manifests. Set `STORE` to the verified three-version store, `STUDY` to the original study with serving traces, and `ARCHIVE` to the verified December 13 handoff. Keep all raw outputs private. Use a fresh directory for every run.

```bash
set -e
umask 077
export PY=rag-venv/bin/python NEURAL="$HOME/my-jupyter-env/bin/python"
export PYTHONPATH=. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false ANONYMIZED_TELEMETRY=False OTEL_SDK_DISABLED=true
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 OMP_WAIT_POLICY=PASSIVE
OUT=$(mktemp -d data/benchmarks/copilot-next-XXXXXXXX)
"$PY" -m pip check
"$PY" -m pytest -q -p no:cacheprovider
"$PY" -m scripts.copilot.review_evidence prepare --store "$STORE" --output "$OUT/review"
"$PY" -m scripts.copilot.review_evidence audit --store "$STORE" --packet-dir "$OUT/review" \
  --screening "$ARCHIVE/review/assistant-screening.private.json" --simulate --output "$OUT/audit"
for name in m5 six pilot; do
  "$NEURAL" -m scripts.copilot.recovery "$name" --store "$STORE" --study "$STUDY" --output "$OUT/baseline/$name"
  "$NEURAL" -m scripts.copilot.parity "$name" adjacent --store "$STORE" --experiments "$OUT/baseline" \
    --output "$OUT/parity/$name" --neural-threads 6
  "$NEURAL" -m scripts.copilot.sections "$name" --store "$STORE" --baseline "$OUT/baseline" --output "$OUT/final/$name"
  "$NEURAL" -m scripts.copilot.parity "$name" sections --store "$STORE" --experiments "$OUT/final" \
    --output "$OUT/parity-final/$name" --neural-threads 6
done
"$PY" -m scripts.copilot.sections_report --store "$STORE" --archive "$ARCHIVE" --run "$OUT" --output "$OUT/complete"
"$PY" -m scripts.copilot.review packet --purpose search --output "$OUT/search-intake"
```

For the local workload use the verified ASGI dependency directory in `ASGI` and the [runbook](copilot_runbook.md) for browser, wheel and isolation checks.

```bash
"$PY" -m scripts.copilot.load --asgi --store "$STORE" --backend bm25 --output "$OUT/lexical"
for pass in first repeat; do
  args=()
  if test "$pass" = repeat; then args=(--compare "$OUT/first"); fi
  env PYTHONPATH=".:${ASGI}" LD_PRELOAD=/usr/lib/libtcmalloc_minimal.so.4 \
    taskset --cpu-list 0,2,4,6,8,10 "$NEURAL" -m scripts.copilot.load --asgi --store "$STORE" \
    --backend sections --neural-threads 6 "${args[@]}" --output "$OUT/$pass"
done
```
