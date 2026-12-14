# RAG Pipeline Lab Python Package Runbook

For credential-free BM25 search, see the [private search runbook](copilot_runbook.md).
Install the `search` extra for its fixture, staging, offline query and researcher interface.
Search uses the host CPU for BM25 and optional local ColBERT. A provider key cannot
replace the local index. ChatGPT OAuth requires `rag_lab[oauth]` or the `rag` extra,
including PyJWT with RS256 support. Offline search has no OAuth dependency.
The `search` subcommand uses scoped BM25 by default. The benchmark commands below
retain their existing pipeline defaults.

The package provides the `rag-lab` CLI, shared `rag_lab` pipeline, and benchmark commands. Use a separately provisioned local artifact bundle. This release candidate uses Dense Naive by default and preserves physical PDF page references in the result JSON. ColBERT and the other strategies remain selectable.

## Install and query

From a release candidate directory containing the wheel and its checksum, verify the checksum and install into a virtual environment.

```bash
sha256sum -c SHA256SUMS
python3 -m venv .venv
. .venv/bin/activate
python -m pip install './rag_lab-0.3.0rc3-py3-none-any.whl[rag,local_dense]'
python -m pip check
rag-lab --help
```

Use the `colbert` extra for PyLate and `cloud` for ADC, BigQuery, or Cloud Storage. Install the `dashboard` extra and run `rag-lab dashboard` for the local Streamlit demo. The wheel's normal install and mock workflow use Linux Python. The CI matrix covers Python 3.11 and 3.14. Real local encoder validation uses the installed Linux Python 3.14 encoder environment. Verify the platform-specific Torch and PyLate wheels before extending that support claim. The artifact manifest records encoder dependency versions.

```bash
export RAG_ARTIFACT_ROOT=/absolute/path/to/corpus-v3
rag-lab doctor
rag-lab doctor --backend both
export RAG_LLM_PROVIDER=gemini
export RAG_GEMINI_MODEL=gemini-3.5-flash-lite
# Supply GEMINI_API_KEY in the environment for your Developer API project.
rag-lab ask 'What role does the Fourier transform play in a Fourier Neural Operator?'
```

The CLI checks an explicit `--artifact-root`, then `RAG_ARTIFACT_ROOT`, then the current directory. A bundle has `config/papers.json` and `config/runtime.json`, plus the declared indexes and model files. `doctor` checks local registry, manifests, and index integrity and does not call inference. Use `rag-lab ask --backend colbert` when its local weights and index are available. Use `--provider` and `--model` to override the inference environment. `ask` returns JSON and exits successfully for an answer or an explicit abstention. Invalid setup and request failures exit nonzero. The existing `python -m rag_lab.*` commands remain available.

## Rebuild or switch the corpus bundle

Keep private PDFs outside the distribution. Review redistribution terms for code, papers, passages and derived indexes, and model weights before external release. There is currently no tracked repository license. Confirm an owner-approved license before publishing the package. The local research bundle and the private benchmark artifacts stay separate from the wheel and source distribution.

Provision the audited PDF registry and pinned BGE weights at `BUNDLE/config/papers.json` and `BUNDLE/data/models/bge-small-en-v1.5`. Provision ColBERT weights at the pinned revision in the Hugging Face cache. Work on a new bundle path. Set `config/runtime.json` under that path to `{"chroma_path":"data/dense_bge","colbert_root":"."}`. For the previously verified physical-page corpus, the following rebuild replaces each NUL with one space. Page numbers and character offsets stay the same. The normalization manifest lists altered passage IDs. Fresh PDF extraction applies the same policy before chunking.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TORCH_EXTENSIONS_DIR=/tmp/rag-torch-extensions

python -m rag_lab.retrieval.ingest normalize --source "$SOURCE_CORPUS" \
  --registry "$BUNDLE/config/papers.json" --output "$BUNDLE/data/corpus.jsonl"
python -m rag_lab.retrieval.ingest index --root "$BUNDLE" --chunks "$BUNDLE/data/corpus.jsonl" \
  --output "$BUNDLE/data/dense_bge" --local-model "$BUNDLE/data/models/bge-small-en-v1.5" --batch-size 16
python -m rag_lab.retrieval.colbert_index_build --root "$BUNDLE" --chunks "$BUNDLE/data/corpus.jsonl" \
  --batch-size 8 --revision 0b9b1e380096a3b72b6b4877f68d59effb62e0f2
python -m rag_lab.retrieval.validate_local --root "$BUNDLE" --corpus "$BUNDLE/data/corpus.jsonl" \
  --dense-path "$BUNDLE/data/dense_bge" --colbert-root "$BUNDLE" \
  --papers "$PDF_DIRECTORY" --output "$BUNDLE/validation.json"
python -m rag_lab.retrieval.bundle --root "$BUNDLE" --seal "$BUNDLE/validation.json"
rag-lab doctor --artifact-root "$BUNDLE" --backend both
```

For a fresh corpus, substitute `python -m rag_lab.retrieval.ingest extract --papers "$PDF_DIRECTORY" --registry "$BUNDLE/config/papers.json" --extractor pdftotext --output "$BUNDLE/data/corpus.jsonl"` for the normalization command. `normalize` requires the input corpus's existing adjacent manifest. To switch or roll back, point `RAG_ARTIFACT_ROOT` at the validated version and rerun `doctor`. Preserve older experiment outputs with the package and bundle versions used to create them. The earlier pages-v2 corpus remains a historical reference with a known FTS defect.

## Verify without using trial credits

```bash
python -m pytest -q
python -m build
python -m twine check dist/*.whl dist/*.tar.gz
```

Install the new wheel into a clean environment and run the repository's `scripts/package_smoke.py` from outside the checkout. Pass the installed `rag-lab` executable as its only argument. The fixture uses a synthetic passage, a local Chroma index, and mocked inference. `tests/test_package_cloud_benchmark.py` rehearses the full 756-row matrix, immutable judge cohorts, failed-row retries, and ambiguous job recovery. Development and CI use no Cloud trial credentials. A separate Gemini Developer API Free Tier project can test prompt and schema behavior on publishable samples, within that project's limits.

## Run the final benchmark after authorization

The live Cloud commands below describe the historical release benchmark. On the evidence-aware development branch, legacy online Cloud execution and live Batch submission and import exit with `cloud_budget_unavailable` until the project-wide budgeted runner is ready. Offline preflight, Batch preparation, local result fixtures, reporting and read-only Batch job status remain available. [Current budget controls](credit_budget.md)

Get explicit approval for the benchmark and its estimated spend ceiling. Confirm the Cloud billing project, remaining credit, eligibility, and actual expiry. Use the artifact bundle that passed both retrieval checks. Install the `cloud` extra. Set up ADC for the authorized project and use an existing private Cloud Storage bucket with appropriate IAM. The Cloud Storage path matches results using the ID in the echoed judge request, even if Google omits its request label. If using BigQuery, verify that the dataset and the Hydrogen Batch job locations are compatible. Batch commands check the project frozen for generation before loading Cloud credentials or staging data. Validate the chosen staging path and Flex routing during the opening cohort. The earlier inference estimate is **$9.60**, with a planning range of **$7.08–$12.12** before staging and actual usage. The shared local ledger estimates reservations and reconciles observed token usage. Cloud Billing is authoritative, and staging charges are outside the estimate guard. [Flex request headers](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/flex-paygo) · [BigQuery Batch staging](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/capabilities/batch-inference/new-job-from-bigquery) · [Cloud Storage Batch format](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/capabilities/batch-inference/new-job-from-cloud-storage)

Run from Bash with `BENCHMARK_DATASET` pointing to the 63-question development dataset, `RUN` pointing to a new local output directory, and `MAX_ESTIMATED_USD` set to the authorized ceiling. Use the same Python environment for all commands. `--preflight` binds the experiment without making Cloud calls. The manifest freezes the full question set, the sealed bundle, the generation project, the opening IDs, and the judge protocol. The five selected questions cover three single-paper cases and two cross-paper cases. Keep those IDs in the base arguments for subsequent generation calls. `--opening-only` controls which rows execute. Use `BUCKET` for an existing Cloud Storage bucket, or set `staging=(--bigquery-dataset "$BQ_DATASET")` for a compatible BigQuery dataset.

```bash
export RAG_CLOUD_PROJECT=approved-benchmark-project
export RAG_CLOUD_LOCATION=global RAG_CLOUD_TIER=flex
export RAG_CLOUD_MODEL=gemini-3.5-flash-lite
unset RAG_CHROMA_PATH RAG_COLBERT_ROOT RAG_LLM_CACHE
mkdir -p "$RUN"
generation="$RUN/generation.jsonl"
judgments="$RUN/judgments.jsonl"
opening=(b1_ntk_pinn_01 b1_xpinn_01 b3_meshgraphnets_001 b1_cross_02 b2_cross_004)
staging=(--gcs-bucket "$BUCKET")
base=(--root "$RAG_ARTIFACT_ROOT" --eval-set "$BENCHMARK_DATASET" --provider gemini_cloud
      --backends dense colbert --output "$generation" --opening-ids "${opening[@]}"
      --max-estimated-usd "$MAX_ESTIMATED_USD")

rag-lab benchmark generate "${base[@]}" --preflight --opening-only
rag-lab benchmark generate "${base[@]}" --opening-only
rag-lab benchmark batch prepare --generation "$generation" --output "$judgments" --directory "$RUN/first" \
  --max-rows 60 --max-estimated-usd "$MAX_ESTIMATED_USD"
rag-lab benchmark batch submit --directory "$RUN/first" "${staging[@]}" \
  --max-estimated-usd "$MAX_ESTIMATED_USD"
rag-lab benchmark batch status --directory "$RUN/first" "${staging[@]}"
# Wait for a terminal job state before importing.
rag-lab benchmark batch import --directory "$RUN/first" "${staging[@]}"
rag-lab benchmark report --opening-only --generation "$generation" --judgments "$judgments" \
  --batch "$RUN/first" --output "$RUN/opening-report.json"
```

Verify that the opening report accounts for all 60 generation rows and the expected eligible scores. Verify `ON_DEMAND_FLEX` counts, operational events, and the ledger before continuing. Review answers and citations from the single-paper and cross-paper cases. A corrected run under materially different model, tier, rubric, or corpus settings uses a new experiment. If preparation reports `remaining_rows` for the opening cohort because of the estimate ceiling, import the prepared rows and repeat with a new Batch directory. A Batch with zero eligible answers needs no job.

```bash
rag-lab benchmark generate "${base[@]}"
# Repeat these Batch commands with rest-002 and subsequent directories as needed.
batch="$RUN/rest-001"
rag-lab benchmark batch prepare --generation "$generation" --output "$judgments" --directory "$batch" \
  --max-rows 60 --max-estimated-usd "$MAX_ESTIMATED_USD"
rag-lab benchmark batch submit --directory "$batch" "${staging[@]}" \
  --max-estimated-usd "$MAX_ESTIMATED_USD"
rag-lab benchmark batch status --directory "$batch" "${staging[@]}"
rag-lab benchmark batch import --directory "$batch" "${staging[@]}"
rag-lab benchmark report --generation "$generation" --judgments "$judgments" \
  --output "$RUN/report.json"
```

`prepare` reports how many rows were selected, how many are still available, and the new cohort's estimated reservation. The limit applies to each job, and the ledger checks the shared headroom again at submission. Include `--batch` once per submitted directory if you want queue and processing times in the final report. The report retains its output even when incomplete, so use a new output filename for a refreshed report.

An interrupted `generate` keeps completed JSONL rows and writes usage and a failure code to `.events.jsonl`. Review an ambiguous timeout before resuming because a request may have incurred spend. A definite Batch rejection records `REJECTED` and releases its model estimate, so fix the cause and rerun `submit` from the same directory. If the job reached `SUBMITTING` without a job ID, locate the exact saved display name and staging specification in the frozen project. Adopt it with `batch status --adopt-job projects/PROJECT/locations/global/batchPredictionJobs/ID`. Reconcile that ambiguous create before attempting any replacement submission. A terminal partial import retains good results. Malformed judge responses become failed rows. Prepare a new Batch directory for failed or missing rows. A report with missing generations or eligible scores exits nonzero and records the affected keys.

Treat results as development evidence. Keep the separately paused held-out protocol and any independent scientific claims separate. For a package release, provide the wheel, source distribution, `SHA256SUMS`, tested environment details, and this runbook. Use PyPI Trusted Publishing only after the owner confirms package naming and distribution rights and authorizes publication. [PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/)
