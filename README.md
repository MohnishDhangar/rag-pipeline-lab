# Adaptive Scientific RAG Lab

The corpus now contains 16 papers. See [corpus expansion and human review](docs/corpus_expansion.md) for the new papers, index status, and review packets.
The [local retrieval guide](docs/local_retrieval.md) covers offline BGE dense
embeddings, ColBERT, CPU limits, build validation and the supported local interpreter.

Scientific question answering over research papers, with provenance-preserving
retrieval and measured quality/cost routing. The current corpus covers PINNs,
GNNs, PDE solvers, and simulation research.

For the wheel, the `rag-lab` CLI, and the release benchmark, see the
[Python package runbook](docs/package_runbook.md).

The implemented methods are naive retrieval, multi-query, RAG Fusion, HyDE,
step-back, decomposition, and closed-corpus corrective RAG. Dense Chroma and
optional PyLate/ColBERT provide retrieval backends. RAPTOR has been retired.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[rag,dev,dashboard]"
python -m pytest -q
python -m rag_lab.llms.cli login
python -m rag_lab.llms.cli models
```

The OAuth commands apply when using ChatGPT OAuth. Select an account-listed
model with `RAG_GPT_MODEL`. Generation also supports Groq, the Gemini Developer
API, and Cloud Gemini. The package runbook covers the Cloud benchmark workflow.
See the [inference provider guide](docs/inference_providers.md) for model selection,
credentials and independent judging. The [CRAG v6 foundation](docs/crag_v6_foundation.md)
and [deployment milestone](docs/deployment_milestone_1.md) describe historical stages;
the shared package factory and package runbook supersede their older invocation details.
Local BGE indexes use the `local_dense` extra and downloaded model weights.
Remote-embedding indexes have their own credential requirements. CI uses
mocks. ColBERT additionally needs
`python -m pip install -e '.[colbert]'` in the same interpreter.

The tested local Python 3.14 Linux dependency snapshot is
[constraints/python314-linux.txt](constraints/python314-linux.txt). It is a
platform-specific constraints file, not a portable lock for every Python version.
To reproduce this environment, add `-c constraints/python314-linux.txt` to the
installation command. PyLate is not part of that tested environment.

## Corpus and indexes

Runtime paper metadata lives in [config/papers.json](config/papers.json),
independently of question labels. Add audited titles, filenames and optional
`aliases` when adding papers. Keep private PDFs in `data/papers/`.

The new extraction CLI records PDF hashes, parser version, page numbers,
character offsets, chunking settings, and extraction problems. It preserves
page boundaries. Layout extraction with the installed Poppler `pdftotext`
command works on the current corpus; `--extractor pypdf` is also available.
Equations, tables and multi-column layouts still need source review.

```bash
# Local extraction only; does not replace any active corpus/index.
python -m rag_lab.retrieval.ingest extract --extractor pdftotext \
  --output data/corpus_v1.jsonl

# Explicitly spends Gemini embedding requests; creates a NEW index.
python -m rag_lab.retrieval.ingest index --chunks data/corpus_v1.jsonl \
  --output data/chroma_v1

# Inspect the historical indexes without inference.
python -m rag_lab.retrieval.chroma_health --path data/chroma_naive_gemini
python -m rag_lab.retrieval.colbert_health --root . --expected-chunks 576
```

Extraction refuses to overwrite existing outputs. Dense indexing supports
`--resume` for the identical corpus/model/collection and embeds only missing passages. Select a new
dense index with `--chroma-path data/chroma_v1`. The factory reads its embedding
model from `index_manifest.json`.

The historical 576-passage ColBERT index has no provenance manifest. Its mappings validate,
but this does not prove which embeddings its historical builder stored. A new
manifest is written only by a successful real index build. See
[the ColBERT execution guide](docs/colbert_crag_milestone.md) for export/build commands.
Historical notebooks retain experimental providers and paths; use the package
CLIs for current runs.

The expanded ColBERT index at `data/indexes/corpus16` has a genuine build
manifest. Local dense builds use `data/indexes/corpus16/dense_bge`; the partial
Gemini build remains at `data/indexes/corpus16/dense`. Both local backends are
selected through `config/runtime.json` only after validation. See the status
record linked above for the active configuration and measured results.

## Routing and generation

CLI and dashboard use the same provenance wrapper, strategy factory, evidence
policy, source detector, and optional verifier.

| Strategy name | Behavior |
| --- | --- |
| `naive`, `multi_query`, `rag_fusion`, `hyde`, `step_back`, `decomposition`, `crag` | Fixed strategy on the selected backend |
| `dense_mmr` | Text rules choose dense similarity versus MMR |
| `heuristic_controller` | Text rules choose dense/ColBERT and naive/CRAG within a grading-call budget |
| `learned_router` | Local trained classifier chooses among its scored strategy portfolio on one backend; explicit naive fallback when no artifact is supplied |

The legacy names `adaptive` and `adaptive_v2` remain aliases for `dense_mmr`
and `heuristic_controller`, respectively. The latter two require plain dense
as their entry backend. The learned router requires `--router-model` to use a
trained artifact; its trace identifies the fallback when no artifact is supplied.
Only load trusted locally generated joblib artifacts.

```bash
python -m rag_lab.evaluation.generate --strategies naive crag \
  --backends dense colbert --limit 3 --output eval/new_baselines.jsonl

python -m rag_lab.evaluation.generate --strategies heuristic_controller \
  --backends dense --limit 3 --controller-grader-budget 1 \
  --output eval/new_controller.jsonl

python -m rag_lab.evaluation.benchmark judge \
  --input eval/new_baselines.jsonl --output eval/new_baseline_scores.jsonl
```

Every new output has an adjacent `.manifest.json` binding the dataset,
selected IDs, model, registry, source code, dependency versions, retrieval
settings, and index fingerprints. Resume with the identical command and
configuration. Legacy files without manifests remain available for offline
analysis but cannot be silently resumed; select a new output filename.
Malformed JSONL and duplicate checkpoint rows stop the run. Preserve and
repair an interrupted trailing record before resuming.

Answers, abstentions and failures have distinct meanings. Legitimate abstentions
are saved and resumed, including those delegated through a router. Provider
failures propagate with a nonzero CLI exit; completed rows remain reusable.
Verification failures are abstentions, even when retrieved contexts exist.
Trace latency/calls/token usage include optional verification. An exact citation
or quotation is an identity check, not independent scientific validation.

## Training and evaluating the actual router

Training requires at least 25 questions with the same complete scored strategy
portfolio, current judge versions, exact generation fingerprints, and measured
call costs. It excludes stale/unmatched scores. The objective is:

`correctness - lambda_calls * GPT_calls - lambda_seconds * latency_seconds`

Abstention contributes zero correctness utility. This is a configurable research
objective; it does not label abstention as a factual error. Training records its
question split, confidence fallback, held-out utility, and regret against the
best measured per-question strategy. Random question splits do not establish
paper-disjoint generalization.

```bash
python -m rag_lab.routing.train_router --generations eval/train_generated.jsonl \
  --scores eval/train_judged.jsonl --output data/adaptive_router.joblib

python -m rag_lab.evaluation.generate --eval-set eval/final_eval.json \
  --strategies learned_router --backends dense \
  --router-model data/adaptive_router.joblib --output eval/router_generated.jsonl
```

Generate fixed baselines on the **same evaluation questions and corpus**, then
judge every answered row. The actual-router report requires all requested arms
and matching score fingerprints; it reports quality including abstention,
measured utility, route frequencies, p50/p95 latency, paired bootstrap intervals,
and regret. It does not fabricate router executions from baseline rows.

```bash
python -m rag_lab.evaluation.router_report \
  --generated eval/fixed_generated.jsonl eval/router_generated.jsonl \
  --judged eval/fixed_judged.jsonl eval/router_judged.jsonl \
  --eval-set eval/final_eval.json \
  --baseline-arms dense:naive dense:crag \
  --router-arm dense:learned_router --output eval/router_comparison.json
```

For a four-arm dense/ColBERT × naive/CRAG report, `--require-complete` requires
ALL dataset questions unless `--expected-ids` explicitly selects a subset.
`--require-judged` requires a matching judgment for every answered row.

## Independent evaluation

The original 63 questions informed development. The later 30-question sample
has already been executed and its references remain unreviewed. Both are
exploratory development evidence. The current saved 30-question run favors
naive baselines over CRAG on mean judged correctness and latency.

Author and independently review new questions and references, with `evidence`
entries containing `paper_id`, `pdf_page_number` and a supporting `quote` for
every source. Mark `metadata.human_reference_reviewed` true only after actual
review. Freeze before inspecting model outputs:

```bash
python -m rag_lab.evaluation.heldout_validate check \
  --candidate eval/final_eval.json --minimum 12
python -m rag_lab.evaluation.heldout_validate freeze \
  --candidate eval/final_eval.json --minimum 12 --output eval/final_eval.freeze.json
python -m rag_lab.evaluation.generate --eval-set eval/final_eval.json \
  --frozen-eval eval/final_eval.freeze.json --strategies naive crag \
  --backends dense colbert --output eval/final_generated.jsonl
```

Use `--paper-disjoint` with the validator/freezer for new source papers excluded
from development questions, and build matching corpus/index artifacts first.
Structural checks, evidence fields and a self-declared review flag do not prove
reference correctness. Semantic source support and unsupported-premise challenges
still require review. Keep the eight provisional negative tests separate from
ordinary answer-correctness scoring.

## Dashboard and remaining work

```bash
streamlit run dashboard/app.py
```

The dashboard uses local credentials and is not intended for public hosting
with personal tokens. Its controls expose fixed strategies and all three routing
policies. Historical saved metrics need their experiment provenance considered
before comparison.

See [implementation status and remaining objectives](docs/implementation_status.md).
Approved cleanup is recorded with hashes in [docs/cleanup_manifest.json](docs/cleanup_manifest.json).
Caches, notebook checkpoints, and `rag_lab.egg-info` were explicitly preserved.
