# RAG Pipeline Lab Deployment Audit and API Costs

November 24, 2026

**The local checkout is a working research prototype.** Both retrieval backends passed offline smoke checks, and all 130 worktree tests passed. The release blockers are a split between the local and published code, a full-text integrity failure in the active dense index, an incomplete API-key serving path, and a pending held-out evaluation.

**The 63-question comparison across six strategies and both backends is estimated at $34.06 in Google Cloud credits**, with a planning range of $24.61–$43.51. This covers 756 evaluation rows, including generation and judging. The existing Gemini Developer API adapter can run Hydrogen within its free-tier quotas and draws zero dollars from the Cloud credit. Spending the Cloud credit requires a transport for the separate Google Cloud Gemini API. [Cloud pricing](https://cloud.google.com/model-garden/pricing) · [Developer API pricing](https://aistudio.google.com/docs/pricing#gemini-4-hydrogen)

## Repository Reconciliation

The local checkout at `/home/mohnish/Codes/rag-lab` points to `MohnishDhangar/rag-pipeline-lab`. The live GitHub branch tips matched the locally cached refs at the time of the audit. GitHub listed two branches, with `main` as the default, and zero tags, releases, or deployment records. [GitHub repository](https://github.com/MohnishDhangar/rag-pipeline-lab) · [Releases](https://github.com/MohnishDhangar/rag-pipeline-lab/releases)

| Snapshot | Tip | Relationship to local `HEAD` | Match to the worktree | Tests |
|---|---|---|---|---|
| GitHub `main` | `272b04e` | Local is 75 commits ahead and zero behind | 22 of 50 tracked paths identical, 20 differ, 8 absent locally | Test directory and CI workflow absent |
| GitHub `feature/adaptive-rag-gpt-oauth` | `a80182c` | Local is 2 commits ahead and 6 behind | 104 of 153 tracked paths identical, 37 differ, 12 absent locally | 100 tests passed from the isolated snapshot. GitHub Actions passed on Python 3.11 |
| Local `checkpoint/local-refactor-20261030` | `e783594` | Common ancestor with the feature branch is `bfe9fda` | 6 modified tracked files and 25 untracked files before this report | 104 tests passed at local `HEAD`. 130 passed in the worktree on Python 3.14.10 |

Path counts compare file contents and exclude ignored assets. The 130-test run used the installed local dependencies. `pip check` and `git diff --check` passed, and 83 active Python modules compiled. [GitHub main](https://github.com/MohnishDhangar/rag-pipeline-lab/tree/272b04ed2fa3e15fa5e591e927a2e8938761e6fe) · [Published feature snapshot](https://github.com/MohnishDhangar/rag-pipeline-lab/tree/a80182cf4424c5d5d7b4f2f34d90643ce3642861) · [Successful Actions run](https://github.com/MohnishDhangar/rag-pipeline-lab/actions/runs/43333725839)

The local commits contain the newer shared pipeline factory, independent paper registry, 16-paper corpus, local BGE retrieval, aligned index manifests, and manifest-bound evaluation. The six published feature commits contain the paired robustness audit, serving provenance work, experimental CRAG v6, Groq and Gemini adapters, independent judge configuration, and bounded retries. Many provider files and tests already exist as byte-identical untracked copies. The feature branch’s paired audit and its test are absent locally. Merge conflicts affect the README, dashboard, core pipeline, benchmark, and generator. Reconcile on a review branch around the newer local architecture and review the generated outputs, orphaned manifests, package metadata, and stray untracked file before staging. [Local implementation status](implementation_status.md) · [Provider integration](inference_providers.md)

## Deployment Readiness

| Area | Finding and release requirement |
|---|---|
| Retrieval and source provenance | Real local BGE and PyLate/ColBERT checks passed on temporary copies of the active indexes. The two manifests matched the actual corpus hash for 1,584 passages across 16 papers. Exact text and metadata, physical PDF page references, and normalized dense vectors passed validation. All five smoke queries per backend found the expected paper in the top five and passed source filtering. The lightweight `rag-venv` lacks the encoder dependencies used by these tests. |
| Chroma integrity | SQLite flagged the active full-text index as malformed. Eight PINO passages contain embedded NUL bytes. Adding an embedded NUL to a fresh Chroma control reproduced the integrity failure and caused a lexical filter to miss a term after the NUL. The active index passed the vector smoke tests. Sanitize the extraction path with a defined policy for offsets, then publish and validate a new corpus and index version. |
| API-key serving | The CLI supports Groq and Gemini API keys. The dashboard still requires `RAG_GPT_MODEL` even when `RAG_LLM_PROVIDER` selects Gemini or Groq, and it forwards the OAuth model value as an explicit override. A Streamlit submission test reproduced the error. The dashboard also displays raw exception text and constructs retrieval and inference resources per submission. Fix provider/model resolution, sanitize errors, reuse initialized resources, and test the actual submit path. |
| Build and provisioning | A wheel built from a temporary copy contains the Python package and provider code. The dashboard, runtime configuration, registry, corpus, indexes, and weights need explicit provisioning. The local ignored `data/` directory is roughly 500 MB including historical artifacts. The existing Chroma health CLI reports a missing index and exits zero. A deployment needs a fail-fast readiness check that proves the correct artifacts loaded. |
| Hosted operations | The existing workflow runs tests. A hosted release needs a deployable artifact, managed credentials, authenticated access, request and concurrency limits, usage monitoring, and rollback. Provider cooldowns are per transport, so a hosted service needs limits across requests and workers. The dashboard benchmark browser reads local JSONL files, which should be restricted to the intended audience. |

[Runtime configuration](../config/runtime.json) · [Retrieval validator](../rag_lab/retrieval/validate_local.py) · [PDF extraction](../rag_lab/retrieval/ingest.py#L69) · [SQLite FTS5 integrity checks](https://sqlite.org/fts5.html#the_integrity_check_command) · [Dashboard submission](../dashboard/app.py#L32) · [Chroma health](../rag_lab/retrieval/chroma_health.py#L38) · [CI workflow](../.github/workflows/tests.yml)

### What the Evaluation Supports

- On the 63-question retrieval development set, BGE reached **84.7% paper recall@4 at 35 ms median**. ColBERT reached **90.5% at 832 ms**. These are paper-ranking results. The earlier 30-question exploratory comparison favored naive on measured utility, and the exploratory learned router tied dense-naive on its test split. Dense-naive is the starting configuration for an authenticated pilot. [Retrieval results](local_retrieval_results.json) · [Robustness audit](robustness_baseline_audit.json) · [Router training results](exploratory_router_training.json)
- The owner-approved 12-question pilot completed 60 executions and produced 57 answered rows before a page-number issue superseded the run. The saved judgments cover 24 dense rows. The corrected protocol shows zero saved fixed executions and a paused status. The three-question Groq comparison has nine rows across three strategies, with eight answers eligible for judging and a judge manifest awaiting the corresponding output. These are small pilots. The next quality gate is the corrected held-out run with independently configured judging and human checks of citations, claims, and unsupported-premise responses. [Original pilot status](heldout_pilot_status.json) · [Corrected pilot status](heldout_pages_v2_status.json) · [Groq comparison](../eval/generated_groq120b_paired3.jsonl)

## Google API Access and Quotas

Early development used Gemini and Groq free tiers, then moved generation and judging to ChatGPT OAuth. The provider interfaces already support returning to API keys. The local BGE and ColBERT indexes let the project switch the answer model independently of the retrieval models. [Provider configuration](inference_providers.md) · [Retrieval backend selection](../rag_lab/retrieval/backend_factory.py)

| Option | Quota and billing | Fit for this repository |
|---|---|---|
| Google AI Plus student trial | The 12-month offer raises Gemini app usage limits. API quota and billing belong to a developer project. The student offer includes zero Developer API credits. | The same account can separately use the Developer API free tier. |
| Gemini Developer API via AI Studio | `gemini-4-hydrogen` has free standard input and output within project quota. The $300 Cloud Welcome credit excludes this API. Rate limits vary by model and project and can produce `429` errors. | The existing `gemini` adapter calls this endpoint with `GEMINI_API_KEY`. Check actual requests per minute, input tokens per minute, and requests per day in AI Studio. |
| Google Cloud Gemini API, formerly Vertex AI | The reported **November 14, 2026** trial signup precedes the **November 16** cutoff. Remaining credit can cover Cloud Gemini while that account stays on the Free Trial. A paid upgrade on or after November 16 removes Gemini credit eligibility. Eligible upgrades completed before November 16 retain coverage for the original credit window. | Hydrogen is available on this endpoint. Add a Cloud transport and use its API key or application credentials. Standard PayGo can still return `429` during shared-capacity contention. |

The 90-day credit window from November 14 ends around **February 12, 2027**. Check the exact expiry, current billing status, and balance in Cloud Billing before changing the account. The Developer API free tier has separate data terms that allow Google to use unpaid inputs and outputs to improve its products. [Student offer](https://gemini.google/in/students/) · [Developer billing](https://aistudio.google.com/docs/billing#cloud-credits) · [Project rate limits](https://aistudio.google.com/rate-limit) · [Free Cloud program](https://docs.cloud.google.com/free/docs/free-cloud-features#free-trial) · [Cutoff examples](https://firebase.google.com/docs/ai-logic/faq-and-troubleshooting?api=dev) · [Cloud Billing](https://console.cloud.google.com/billing/) · [Cloud Hydrogen](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/4-hydrogen) · [Standard PayGo](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/standard-paygo) · [Developer API data terms](https://aistudio.google.com/docs/terms)

## Workload and Cost Estimates

Use **$1.50 per million input tokens** and **$7.50 per million output tokens** for global Hydrogen Standard PayGo. Output includes visible answers and thinking tokens. The midpoint allows 1,500 output tokens per call. The ranges vary that assumption from 1,000 to 2,000 with input held constant. They exclude hosting, extra reruns, and optional verification. Retrieval uses the existing local indexes and costs zero in API fees. With sufficient eligible credit, covered Cloud inference costs zero out of pocket. Actual Hydrogen token use and the account’s current balance remain unmeasured here. [Cloud pricing](https://cloud.google.com/model-garden/pricing)

### All 63 Questions on Dense and ColBERT

The **12 configurations** are the six default strategies on both backends. They are Naive, Multi-Query, RAG Fusion, HyDE, Step-Back, and Decomposition. The benchmark has **63 × 6 × 2 = 756 rows**. Naive uses one model call, four strategies use roughly two each, and Decomposition uses about five when it produces three subquestions. That gives approximately **1,764 generation calls**, including model-assisted query preparation, and up to **756 judge calls**. The budget assumes an average of 1,300 input tokens per generation call and 2,000 per judgment. [Default strategy list](../rag_lab/evaluation/generate.py#L150) · [Decomposition call path](../rag_lab/strategies/decomposition.py#L94) · [Judge prompt](../rag_lab/evaluation/judge.py#L30)

| Stage | Model calls | Input tokens | Input cost | Output tokens | Output cost | Total |
|---|---:|---:|---:|---:|---:|---:|
| Local retrieval | 0 | — | $0.00 | — | $0.00 | $0.00 |
| Generation and query preparation | ~1,764 | 2,293,200 | $3.4398 | 2,646,000 | $19.8450 | $23.2848 |
| Judging | Up to 756 | 1,512,000 | $2.2680 | 1,134,000 | $8.5050 | $10.7730 |
| **Combined midpoint** | **~2,520** | **3,805,200** | **$5.7078** | **3,780,000** | **$28.3500** | **$34.0578** |

The rounded midpoint is **$34.06**, about **11.4%** of the original credit. Expanding to every currently exposed strategy produces **11 Dense and 9 ColBERT configurations**, or **1,260 rows**. Dense MMR and the heuristic controller require Dense as their entry backend. Using the saved CRAG and controller call rates plus the learned router’s naive fallback gives a rough **$50** midpoint for that larger matrix. A trained router’s actual route mix would change the estimate. [Strategy and backend compatibility](../rag_lab/core/factory.py#L8) · [Learned router](../rag_lab/routing/adaptive_router.py)

### Other Evaluation Scopes

| Scope | Evaluation rows | Estimated model calls | Cloud cost midpoint | Output sensitivity |
|---|---:|---:|---:|---:|
| Judge the existing Groq pilot answers | 8 | 8 | $0.11 | $0.08–$0.14 |
| Corrected 12-question, five-configuration pilot | 60 | 149 | $1.95 | $1.39–$2.51 |
| Existing 63 questions with Dense Naive | 63 | 126 | $1.67 | $1.20–$2.15 |
| Existing 63 questions with the five pilot configurations | 315 | ~782 | $10.23 | $7.30–$13.16 |
| One question per chunk with Dense Naive | 1,584 | 3,168 | $42.09 | $30.21–$53.97 |
| One question per chunk with the five pilot configurations | 7,920 | ~19,668 | $257.17 | $183.42–$330.93 |

The five pilot configurations are Dense Naive, Dense CRAG, ColBERT Naive, ColBERT CRAG, and the heuristic controller. The 12-question midpoint uses 92 historical generation and grading calls and 57 judgments. It comprises about 181,350 input tokens for **$0.27** and 223,500 output tokens for **$1.68**. On the Developer API free tier, 149 calls would require at least three quota windows at an illustrative limit of 50 requests per day. [Pilot protocol](heldout_pages_v2_protocol.json) · [Saved pilot status](heldout_pilot_status.json) · [Saved generations](../eval/heldout_local_fixed_v1.jsonl) · [Saved judgments](../eval/heldout_local_fixed_judged_v1.jsonl)

The one-question-per-chunk Dense Naive estimate includes **4.30 million input tokens for $6.45** and **4.75 million output tokens for $35.64**. It assumes the questions are already available. Creating one question with an additional Hydrogen call per chunk adds about **$18.77** at the midpoint, bringing that run to **about $61**. Running 63 benchmark questions searches the full index and produces 63 rows per strategy/backend configuration. Per-chunk coverage requires questions with expected passage IDs and a check that retrieval returns those passages. [63-question set](../eval/eval_set.json) · [Dense Naive retrieval](../rag_lab/strategies/naive.py#L13)

The active 1,584-chunk corpus totals about **317,000 text tokens** using the local BGE tokenizer as a proxy. Re-embedding the text once with Gemini Embedding 2 would cost about **$0.06** at the Cloud online rate of $0.20 per million text input tokens, with query embeddings billed separately. Sending the full corpus to Hydrogen in one request would cost roughly **$0.48 in input alone** before prompt overhead and output. The normal Dense Naive path sends the top four retrieved passages. [Cloud embedding and generation prices](https://cloud.google.com/model-garden/pricing) · [Active corpus configuration](../config/runtime.json)

## Release Priorities

1. **Reconcile one release candidate.** Integrate the provider and evaluation work with the local registry and pipeline. Resolve the dashboard API model selection and error display. Run CI on a clean checkout with an actual dashboard submission test and a mock provider.
2. **Publish a reproducible artifact bundle.** Repair the malformed full-text index, pin the runtime and encoder dependencies, and provision checksummed model weights, config, and matched indexes. Verify artifact integrity, physical pages, and both real retrieval backends on a clean machine. Review corpus distribution rights and rehearse restoring the prior bundle.
3. **Verify the API path and measure tokens.** Use the existing Developer API with a small run or add the Cloud transport to use the eligible credit. Check the actual provider/model, text and structured results, response token accounting, timeouts, and quota handling. Measure a small sample across strategy types before committing to the complete run.
4. **Complete a controlled pilot before broader access.** Keep dense-naive as the first serving configuration. Require authentication, managed credentials, request limits, usage monitoring, and a tested rollback. Complete the corrected held-out evaluation with thresholds set in advance for correctness, citation support, abstention, p95 latency, and cost. Use an independently configured judge for quality decisions and human review for a sample of scientific claims and citations.

The technical checks used the local worktree and temporary copies. Live Hydrogen inference, hosted load, and deployment rollback were outside the completed validation. The audit and estimates used zero paid inference calls.
