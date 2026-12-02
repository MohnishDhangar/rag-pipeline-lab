# Corpus expansion and human review

Five version-pinned papers were downloaded from their official arXiv PDFs into
`data/papers/`. Their hashes, page counts and retrieval timestamps are stored in
`config/papers.json`; acquisition specifications are in
`config/corpus_additions_20261025.json`.

| ID | Paper | Version | PDF pages |
| --- | --- | --- | ---: |
| fno | [Fourier Neural Operator for Parametric Partial Differential Equations](https://arxiv.org/abs/2010.08895v3) | v3 | 16 |
| deeponet | [DeepONet](https://arxiv.org/abs/1910.03193v3) | v3 preprint | 22 |
| pino | [Physics-Informed Neural Operator for Learning Partial Differential Equations](https://arxiv.org/abs/2111.03794v4) | v4 | 27 |
| mp_pde | [Message Passing Neural PDE Solvers](https://arxiv.org/abs/2202.03376v3) | v3 | 27 |
| pinn_grad | [Understanding and mitigating gradient pathologies in physics-informed neural networks](https://arxiv.org/abs/2001.04536v1) | v1 | 28 |

These complement the original corpus with operator learning, graph-based PDE
solvers and PINN training analysis. The DeepONet PDF is the named arXiv preprint;
its reference answers must be checked against that version, not silently replaced
with statements from a later journal version.

The complete 16-paper extraction is `data/corpus_16papers_v1.jsonl`, with **1,584
chunks** and a matching `.manifest.json`. All new first-page titles/version IDs
were inspected. Extraction reported no blank pages or invalid Unicode repairs.
That does not establish mathematical or table fidelity.

## Index builds

The local BGE alternative and validation commands are documented in
[local retrieval](local_retrieval.md). The Gemini build stopped at 992/1,584
passages after its daily quota was exhausted; completed batches are retained.
Selecting the local backend does not reuse or mix those vectors.

Both retrieval backends must consume the exact same corpus file for matched
experiments. New builds live under `data/indexes/corpus16/`; historical indexes
remain available. `config/runtime.json`, when present, selects active paths:

```json
{
  "chroma_path": "data/indexes/corpus16/dense_bge",
  "colbert_root": "data/indexes/corpus16"
}
```

This local configuration is now active: both builds completed and passed
exact-corpus, vector, query and source-filter checks. The controller and generation preflight reject mismatched
corpus hashes. An individual ColBERT run can select the isolated index using
`RAG_COLBERT_ROOT=data/indexes/corpus16` without changing default paths.

Gemini requires `GOOGLE_API_KEY` in the process environment or project `.env`.
The latter is ignored by Git; credentials must not be pasted into chat or saved
in review reports. The embedding loader reads only the two supported Google key
variables from that file.

```bash
rag-venv/bin/python -m rag_lab.retrieval.ingest index \
  --chunks data/corpus_16papers_v1.jsonl \
  --output data/indexes/corpus16/dense --batch-size 32 --resume
```

The dense builder saves completed batches in Chroma. `--resume` checks corpus,
model and collection identity and embeds only missing passages. Partial builds
cannot be opened as completed indexes. The command also works for a fresh build.

PyLate is installed in `/home/mohnish/my-jupyter-env/bin/python`. The cached
ColBERT weights allow local encoding with `HF_HUB_OFFLINE=1`. A new ColBERT build
uses the same extraction and writes its manifest only after successful indexing:

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  /home/mohnish/my-jupyter-env/bin/python -m rag_lab.retrieval.colbert_index_build \
  --root data/indexes/corpus16 --chunks data/corpus_16papers_v1.jsonl --batch-size 8

HF_HUB_OFFLINE=1 /home/mohnish/my-jupyter-env/bin/python \
  -m rag_lab.retrieval.colbert_health --root data/indexes/corpus16 \
  --registry config/papers.json --expected-chunks 1584 --strict-manifest \
  --query 'What does the FNO paper contribute to PDE operator learning?' --paper-id fno
```

See `docs/corpus_expansion_status.json` for actual build/smoke outcomes. The build
command refuses to replace an existing index; use the health command for a build
that is already complete.

## What to review manually

Update, 2026-10-26: the owner approved all 12 question-answer pairs in chat.
The verbatim, hash-bound approval is in `eval/review/new_papers/qa_approval.json`.
`eval/new_papers_reviewed.json` and its `.freeze.json` were created before
inference. Exact evidence anchors passed automated validation; an independent
full-PDF audit is not asserted. The original detailed checklist is retained
without inventing additional attestations. The instructions below remain
available for later, more detailed source review; use new output filenames
instead of overwriting the frozen version.

Start with [the new-paper reference packet](../eval/review/new_papers/reference_review.md).
It contains 12 assistant-drafted questions, references, short evidence anchors,
and original PDF page locations. Ten questions are single-paper and two are
cross-paper. Their gold sources are disjoint from the historical development
questions, but assistant authorship is not independent human validation.

For each question:

1. Read the full cited PDF pages; the short anchors only locate the evidence.
2. Check every factual statement, equation, numerical value and scope limitation
   in the reference. Ensure it cites the correct version and paper.
3. Check that the question is standalone and admits the proposed answer.
4. Edit `eval/review/new_papers/decisions.json`: fill `reviewer`, `reviewed_at`,
   and the three boolean checks for each question. Use true only after review.
   Keep corrections and uncertainties in `notes`.

If a reference needs correction, edit `eval/new_papers_review_candidate.json`,
regenerate the packet into a new directory, and review the changed version.
Decisions are bound to dataset and corpus hashes, so old approvals cannot be
applied to changed references.

After all references pass human review:

```bash
rag-venv/bin/python -m rag_lab.evaluation.human_review apply \
  --dataset eval/new_papers_review_candidate.json \
  --corpus data/corpus_16papers_v1.jsonl \
  --decisions eval/review/new_papers/decisions.json \
  --output eval/new_papers_reviewed.json

rag-venv/bin/python -m rag_lab.evaluation.heldout_validate freeze \
  --candidate eval/new_papers_reviewed.json --paper-disjoint --minimum 12 \
  --output eval/new_papers_reviewed.freeze.json
```

No reviewed/frozen dataset is created automatically. Run matched fixed-baseline
and actual-router experiments only after freezing. Keep the model, corpus,
question set and utility penalties fixed across arms. The current training
artifact is exploratory, and paper-disjoint results must include abstentions
and all attempted questions, not only successful answers.

Separately, [the existing-answer review packet](../eval/review/existing_answers/answer_review.md)
contains 12 blinded cases: a risk-enriched subset plus random controls from the
existing 30-question experiment. Review it before opening `case_map.json`, which
reveals strategy identities. Rate scientific correctness, claim support,
completeness, correct-source use and whether abstention was appropriate in its
`decisions.json`. This diagnostic sample cannot estimate population accuracy.

You do not need to inspect embedding vectors manually. Human effort is most
useful for reference truth, source/claim alignment, math fidelity, and refusal
quality. Automated checks cover hashes, source IDs, exact substrings, counts,
resumption and reproducible experiment bookkeeping.
