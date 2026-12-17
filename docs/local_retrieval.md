# Local retrieval build and evaluation

The local dense backend uses `BAAI/bge-small-en-v1.5`, pinned to revision
`5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`. The downloaded model lives in
`data/models/bge-small-en-v1.5`. Document and query encoders verify the same
model-file hashes and encoding specification. Queries use BGE's retrieval
instruction; documents do not. Vectors are normalized.

Passages that exceed the 512-token context are recursively split by original
character position, embedded in full, and combined using a token-weighted mean
followed by normalization. This avoids discarding passage suffixes; it is a
specific aggregation policy, not a demonstrated scientific-retrieval improvement.
The policy is part of index identity. Changing it requires a new index.

The dense build, Chroma HNSW operations, and ColBERT query path are configured
for two CPU threads. Encoding is still CPU work; limiting threads trades build
speed for responsiveness. Small batches bound memory. Completed batches can be
resumed, and incompatible model/corpus/settings combinations are rejected.

## Environment

For a fresh checkout, download the pinned weights once before setting offline
mode (requires network access, but uploads no corpus text):

```python
from huggingface_hub import snapshot_download
snapshot_download(
    "BAAI/bge-small-en-v1.5",
    revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    local_dir="data/models/bge-small-en-v1.5",
    allow_patterns=["*.json", "*.txt", "model.safetensors", "README.md"],
    max_workers=2,
)
```

The weights downloaded in this build were checked against the upstream SHA-256:
`3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad`.

The existing `/home/mohnish/my-jupyter-env/bin/python` contains PyTorch,
Sentence Transformers and PyLate and is used for these builds and dual-backend
checks. The lighter `rag-venv` does not contain those encoders. In a new
installation, install the project's `rag,local_dense,colbert` extras; add
`dashboard` for Streamlit. Choose the appropriate CPU PyTorch wheel for your
platform when installing dependencies.

The reused environment has a pre-existing `pip check` conflict:
`langchainhub==0.1.21` requires `packaging<25`, while `packaging==26.3` is
installed. This build does not use langchainhub, and the local encoder tests
pass there. The shared environment was not modified to resolve unrelated
dependencies. The project's lighter `rag-venv` remains the full unit-test
environment; use an environment with the local extras for real retrieval.

For offline commands, set:

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TORCH_EXTENSIONS_DIR=/tmp/rag-torch-extensions
```

Build a separate local index without touching the partial Gemini index:

```bash
nice -n 10 /home/mohnish/my-jupyter-env/bin/python -m rag_lab.retrieval.ingest index \
  --chunks data/corpus_16papers_v1.jsonl \
  --output data/indexes/corpus16/dense_bge \
  --local-model data/models/bge-small-en-v1.5 --batch-size 16 --resume
```

Validate exact passage metadata, normalized vectors, matching corpus hashes,
query retrieval and source filters before activating:

```bash
nice -n 10 /home/mohnish/my-jupyter-env/bin/python -m rag_lab.retrieval.validate_local \
  --corpus data/corpus_16papers_v1.jsonl \
  --dense-path data/indexes/corpus16/dense_bge \
  --colbert-root data/indexes/corpus16 --output docs/local_index_validation.json
```

The validator refuses to overwrite its report. Select a new report filename
for a deliberate repeat. It uses five generic questions, not the pending
held-out questions. Check `docs/corpus_expansion_status.json` for actual build
and activation status.

## Evaluation boundaries

Use the existing 63-question development set for the first paired retrieval
comparison. Paper recall, MRR and nDCG measure source-paper ranking, not whether
the retrieved passage supports the answer. Report p50/p95 latency and retain
individual results. Model loading is outside the per-query timing.

The user subsequently approved all 12 question-answer pairs on 2026-10-26.
The reviewed copy and freeze are `eval/new_papers_reviewed.json` and
`eval/new_papers_reviewed.freeze.json`. Exact evidence anchors were checked
automatically; the approval record does not assert an independent full-PDF audit.
Do not train or tune the router on this frozen set's results.

A later answer-quality comparison should execute dense-naive, dense-CRAG,
ColBERT-naive, ColBERT-CRAG and the heuristic controller with the same corpus,
questions and generator. Use `correctness - 0.025 * GPT_calls` as the primary
utility, report latency separately, and include abstentions in the denominator.
Report paired uncertainty, not just mean scores. The 12-question pilot is too
small to establish a reliable general advantage. The learned router needs new,
matched development executions on this corpus before its final evaluation;
the old exploratory artifact is not activated.
