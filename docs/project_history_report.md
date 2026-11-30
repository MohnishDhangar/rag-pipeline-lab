# Adaptive Scientific RAG Lab Development History

**September 22 to November 30, 2026**

Adaptive Scientific RAG Lab began as a collection of notebooks for testing how well different retrieval methods answer questions about scientific papers. It grew into a Python package with a command-line interface, a local Streamlit dashboard, two validated retrieval backends, and a benchmark that can resume after inference or judging failures. The corpus grew from 11 to 16 papers covering physics-informed neural networks, graph neural networks, neural operators, and numerical methods for partial differential equations. [Project README](../README.md) · [Corpus history](corpus_expansion.md)

By November 30, the project had built and tested release candidate `0.3.0rc2`, sealed a 1,584-passage corpus bundle, and generated all **756 answers** for the live 63-question development benchmark. **412 answers have validated judgments.** Google Cloud throttling and timeouts interrupted judging, leaving 344 answers to score. The separately frozen 12-question pilot also remains unfinished on corrected page metadata. The strongest completed comparison is the local retrieval evaluation, which measured a coverage advantage for ColBERT and a latency advantage for Dense BGE. [Release notes](../dist/rc2/RELEASE_NOTES.md) · [Live benchmark checkpoint](../data/benchmarks/rc2-final-63/online-final-progress.json) · [Corrected pilot status](heldout_pages_v2_status.json)

## September and early October notebook experiments

The first recorded commit, `90c5b6f` on September 22, added the foundation, strategy, generation, and scoring notebooks alongside Python implementations of the strategies. The early notebooks used LangChain, Gemini, and Chroma to embed and retrieve passages and generate answers. They explored six approaches that later became the core benchmark matrix, plus RAPTOR, an experimental approach based on a hierarchy of summaries. [Foundation notebook](../notebooks/01_foundation.ipynb) · [Generation notebook](../notebooks/generation.ipynb) · [Strategy implementations](../rag_lab/strategies)

| Strategy | How it changes retrieval |
| --- | --- |
| Naive | Retrieves passages directly using the original question. |
| Multi-Query | Generates alternative phrasings and combines their retrieval results. |
| RAG Fusion | Searches several query variants and fuses the ranked results. |
| HyDE | Generates a hypothetical answer and uses it as a retrieval query. |
| Step-Back | Generates a broader question to retrieve background alongside the original query. |
| Decomposition | Splits a question into subquestions and combines the retrieved evidence. |

The project consolidated three question-writing batches into **63 development questions over 11 papers**, with single-paper and cross-paper cases. A reduced file contains 24 questions. The generation and RAGAS scoring notebooks saved row-level answers, contexts, references, and scores. The early generation archive contains 441 rows across the six strategies and a separate ColBERT strategy. A later backend archive has 794 lines with 676 unique strategy, backend, and question keys. These historical files preserve early experimentation, including failed and repeated rows. [Full question set](../eval/eval_set.json) · [Reduced question set](../eval/eval_set_reduced.json) · [Historical backend archive](../eval/eval_results_backend.jsonl) · [Scoring notebook](../notebooks/scoring.ipynb)

On October 2, commit `abd9407` added a PyLate/ColBERT backend and index-building code. Chroma’s dense retrieval represents each passage with one vector. ColBERT compares query and passage token representations, which gives it a different way of ranking passages and introduces a latency trade-off. By October 23, the project had dedicated ColBERT generation and scoring notebooks and notebook experiments on corrective retrieval and strategy routing. [ColBERT notebook](../notebooks/08_colbert.ipynb) · [ColBERT generation](../notebooks/09_colbert_generation.ipynb) · [Early corrective retrieval notebook](../notebooks/10_crag.ipynb) · [Router notebook](../notebooks/11_router.ipynb)

## October 23 and 24 provenance and reproducible evaluation

The October engineering pass moved the experiment logic into reusable modules and added a streamed ChatGPT OAuth adapter, optional local response caching, a Streamlit experiment dashboard, unit tests, and CI. The project also built an optional evidence graph to link scientific concepts to source passages and augment retrieval. Graph augmentation stayed experimental. [Implementation status](implementation_status.md) · [OAuth adapter](../rag_lab/llms/chatgpt_oauth.py) · [Evidence graph](../rag_lab/knowledge/evidence_graph.py)

A major change was recording the passages the model actually received. The pipeline began tracing the retrieved context, resolving sources to canonical paper IDs, and attaching source labels and one-based PDF page references. Filename aliases and passage identities were repaired so the same paper could be recognized across metadata sources. The project also added Chroma preflight checks, ColBERT passage alignment and health checks, and logic to abstain when evidence is absent. Optional model-based evidence verification runs under an explicit setting. [Citation handling](../rag_lab/knowledge/citations.py) · [Provenance repair](../rag_lab/evaluation/provenance_repair.py) · [ColBERT validation](colbert_crag_milestone.md)

The evaluation pipeline added separate retrieval-only and answer-scoring workflows. It records paper recall, passage precision, mean reciprocal rank, and normalized discounted cumulative gain. Answer judging evaluates correctness, faithfulness, relevance, and citation support. Later manifests bound question IDs, code, dependency versions, retrieval settings, model configuration, and index fingerprints. The runner preserves answered and abstained rows, records interruptions, and rejects malformed or duplicate checkpoints. Judge fingerprints tie scores to the generation they evaluate, allowing a run to resume without reusing a stale score. [Evaluation metrics](../rag_lab/evaluation/metrics.py) · [Experiment manifests](../rag_lab/evaluation/experiment.py) · [Generation runner](../rag_lab/evaluation/generate.py) · [Judge contract](../rag_lab/evaluation/judge.py)

## October corrective retrieval and routing experiments

Corrective RAG, or CRAG, explored whether the system could repair an incomplete evidence set before answering. The experiments used the local paper corpus and a bounded number of model grading calls. One three-question diagnostic set covered a question about graph-network simulation and two comparisons requiring multiple named papers. The same cases were reused to diagnose successive versions. [CRAG experiment notes](colbert_crag_milestone.md)

| Version | Change and observed result |
| --- | --- |
| v3 | Added evidence grading and corrective retrieval. The two CRAG configurations answered two of six cases combined. Both abstained on the two cross-paper questions. |
| v4 | Used PyLate’s native document subset search to target named papers and logged passage-level grading. Coverage rose to four of six. Several proposed quotes still failed exact-match validation, and one ColBERT case regressed to abstention. |
| v5 | Allowed a bounded second check of promising passages whose quotes had failed validation and widened the corrective candidate pool. Coverage rose to five of six. Mean answered-row latency in the pilot was about 30 seconds for CRAG and 6 to 9 seconds for Naive. |
| v6 | Preserved original ranked evidence and supplemented it when a named paper was missing. It added an isolated experimental arm, tests, and smoke manifests. A saved Groq smoke and a small paired generation run exercised the arm. |

One v5 Dense answer about the GNS paper used a MeshGraphNets passage and still received **1.00 for citation support** from the judge, alongside **0.30 for correctness**. That case showed why paper identity, whether the passage supports the claim, and whether the answer is scientifically correct each deserve a check. [v3 results](../eval/four_way_crag_v3_summary.json) · [v4 results](../eval/four_way_crag_v4_summary.json) · [v5 results](../eval/four_way_crag_v5_summary.json) · [v6 implementation](../rag_lab/strategies/crag_v6.py)

Routing work followed three paths. The rules-based Dense router chose between similarity search and maximal marginal relevance, which selects a more diverse set of passages. The heuristic controller chose among Dense, ColBERT, and corrective paths with a grading budget. A learned router trained on matched strategy outcomes and optimized judged correctness with penalties for model calls and, optionally, latency. An offline replay on the 63 development questions measured 91.01% paper recall@4 for adaptive Dense retrieval, matching the replay’s fixed maximal marginal relevance result at lower mean latency. A five-question paired answer pilot showed a 0.052 increase in mean judged correctness alongside small declines in faithfulness and citation support. [Router replay](../eval/router_replay_63.json) · [Five-question comparison](../eval/adaptive_answer_comparison.json) · [Router training and evaluation](../README.md#training-and-evaluating-the-actual-router)

A later robustness experiment compared Dense and ColBERT with Naive and CRAG v5 on 30 development questions. It saved **120 generations, 117 judgments, and three abstentions**. GPT-6 Sol served as both generator and judge, and the references were exploratory. With an abstention contributing zero correctness and a penalty of 0.025 per model call, the two Naive configurations led on measured utility. The exploratory Dense router trained on 22 of these questions and tested on eight. It achieved 87.5% routing accuracy and tied fixed Dense Naive on test utility at 0.86125. [Four-way robustness results](../eval/robustness_four_way_v5.json) · [Utility audit](robustness_baseline_audit.json) · [Learned-router results](exploratory_router_training.json)

| Configuration | Answers | Mean judged correctness including abstentions | Mean utility |
| --- | ---: | ---: | ---: |
| Dense Naive | 30/30 | 0.926 | 0.901 |
| ColBERT Naive | 30/30 | 0.916 | 0.891 |
| Dense CRAG v5 | 28/30 | 0.791 | 0.739 |
| ColBERT CRAG v5 | 29/30 | 0.824 | 0.770 |

## October 25 to November 1 corpus expansion and held-out pilot

The October refactor unified strategy construction, provenance, and abstention handling across the CLI and dashboard. It retired RAPTOR from the active strategy set and removed obsolete code and duplicate index artifacts, with deletions recorded in a cleanup manifest. The runtime paper registry became independent of benchmark answer labels, so production retrieval could recognize named papers without reading expected sources. A reproducible Poppler extraction first produced **1,012 candidate passages from the original 11 PDFs**. [Implementation checkpoint](implementation_status.md) · [Cleanup manifest](cleanup_manifest.json) · [Paper registry](../config/papers.json)

The project then added five pinned papers on Fourier Neural Operators, DeepONet, Physics-Informed Neural Operators, message-passing neural PDE solvers, and gradient pathologies in PINNs. The expanded extraction produced **1,584 passages from 16 papers**. A Gemini embedding run reached 992 passages before reaching its daily quota. The project completed a fresh local Dense index using BGE Small English v1.5 and a matched PyLate/ColBERT index from the same corpus. The local Dense build ran on two CPU threads and used zero embedding API calls. Both indexes passed text and metadata checks, source filtering, and retrieval probes. [Corpus expansion records](corpus_expansion_status.json) · [Local retrieval build](local_retrieval.md)

The project owner approved 12 question-answer pairs on the new papers, with ten single-paper and two cross-paper questions. Their expected papers were disjoint from the development questions. The set was frozen before generation, and automated checks verified quotes, page anchors, and source hashes. The execution compared four fixed baselines and the actual heuristic controller. It produced **60 executions, 57 answers, three abstentions, and 24 saved judgments** covering the two Dense fixed configurations. [Original pilot protocol](heldout_pilot.md) · [Saved pilot status](heldout_pilot_status.json) · [Saved pilot judgments](../eval/heldout_local_fixed_judged_v1.jsonl)

Embedded form-feed characters in the PINO PDF had distorted the physical page numbers attached to 71 passages. The original results were preserved as provisional, and the page metadata was repaired and validated without re-embedding. The corrected protocol was frozen and later paused, with **zero corrected fixed executions saved**. The project also prepared a blinded review packet for 12 historical answer cases and a separate set of eight provisional unsupported-premise challenges. [Physical-page validation](local_index_validation_pages_v2_physical.json) · [Corrected pilot protocol](heldout_pages_v2_protocol.json) · [Corrected pilot status](heldout_pages_v2_status.json) · [Blinded review packet](../eval/review/existing_answers/answer_review.md) · [Unsupported-premise cases](../eval/robustness_unsupported_challenges_8.json)

## November inference providers and deployment audit

The November provider work separated answer generation and judging from the local embedding and retrieval models. The project added Groq and Gemini Developer API adapters alongside ChatGPT OAuth, an independently configurable judge, structured-output validation, per-question usage accounting, and bounded request-level retries. The retries honor provider cooldowns and preserve finished rows when requests are exhausted. The provider notebook became a thin entry point into the shared package. [Provider guide](inference_providers.md) · [Provider notebook](../notebooks/12_provider_pipeline.ipynb) · [Rate-limit policy](../rag_lab/llms/rate_limits.py)

The saved Groq experiment used `openai/gpt-oss-120b` for three questions across Dense Naive, CRAG, and CRAG v6. It produced nine rows, eight answers, and one abstention. A Gemini Developer API judging manifest was saved. The associated score file is absent from this checkout, so the paired artifact supports generation and abstention counts. [Groq paired generations](../eval/generated_groq120b_paired3.jsonl) · [Judge manifest](../eval/judged_groq120b_paired3_gemini_v2.jsonl.manifest.json)

The November deployment audit examined whether the system could be distributed and operated reliably. It found that the tested local worktree and the published development branch had diverged. It also found an OAuth model-setting dependency in the API-key dashboard path and a malformed Chroma full-text index. Dense vector searches still passed the sampled probes, so a query smoke test alone could miss the full-text defect. The audit compared local packaging, private hosting, and a standalone executable. A later implementation plan selected the package and CLI as the first distribution milestone. [Deployment audit](deployment_audit_and_api_costs.md) · [Implementation roadmap](implementation_roadmap.md)

The deployment audit also documented separate billing paths for the Gemini Developer API and Google Cloud. An initial model using Hydrogen Standard PayGo for both generation and judging estimated $34.06 in inference for the full benchmark. The plan to generate with Flash-Lite on Flex and judge with Hydrogen on Batch lowered the planning midpoint to $9.60. Those estimates assumed different model prices and token budgets. The live run later used Standard and Priority online judging alongside Batch. [Original cost model](deployment_audit_and_api_costs.md#workload-and-cost-estimates) · [Revised inference plan](implementation_roadmap.md#cloud-gemini-and-the-credit-boundary)

## November 27 corpus release and package verification

The project reproduced the Chroma defect with embedded NUL characters. The repair replaced each NUL with one space, which preserved physical pages and character offsets while changing the IDs of eight affected passages. Dense and ColBERT were rebuilt from the normalized corpus, verified against stored texts, metadata, PDF anchors, and source filters, and sealed in the new **`corpus-v3`** bundle. Chroma’s SQLite integrity check passed on the rebuilt index. [Release readiness audit](package_release_readiness.md) · [Corpus bundle manifest](../data/releases/corpus-v3/bundle.manifest.json) · [Physical validation](../data/releases/corpus-v3/validation.json)

The retrieval comparison before and after the rebuild used the same 63 questions. Paper recall@4 is the mean fraction of expected papers returned in the top four passages. The table reports retrieval latency only. Dense preserved its per-question recall, and ColBERT’s increase came from recovering one additional expected paper on a cross-paper question. ColBERT’s mean reciprocal rank and discounted cumulative gain moved slightly downward in the same comparison. [Original measurements](local_retrieval_results.json) · [Repaired measurements](package_release_readiness.md#retrieval-quality-on-the-repaired-bundle)

| Metric | Dense before | Dense repaired | ColBERT before | ColBERT repaired |
| --- | ---: | ---: | ---: | ---: |
| Mean paper recall@4 | 84.66% | 84.66% | 90.48% | 91.01% |
| Mean passage precision@4 | 72.22% | 72.22% | 79.37% | 80.16% |
| Mean reciprocal rank@4 | 0.860 | 0.860 | 0.905 | 0.897 |
| Normalized discounted cumulative gain@4 | 0.824 | 0.824 | 0.884 | 0.879 |
| All expected papers retrieved | 49/63 | 49/63 | 54/63 | 54/63 |
| Median retrieval latency | 35.25 ms | 36.15 ms | 831.90 ms | 790.39 ms |
| p95 retrieval latency | 44.63 ms | 44.85 ms | 918.81 ms | 852.01 ms |

The package gained a `rag-lab` CLI with commands to check artifact readiness, ask a question with citations, launch the optional dashboard, and run benchmarks. The dashboard resolves provider and model through the shared factory. Dense Naive is the package default, and the CLI can select ColBERT and other strategies. The runtime takes an explicit corpus bundle, and `doctor` checks it without making inference calls. The package was built as a wheel and source distribution. Clean Linux installs exercised Python 3.11 and 3.14, with real encoder validation on Linux Python 3.14. [Package runbook](package_runbook.md) · [Package configuration](../pyproject.toml) · [CLI implementation](../rag_lab/cli.py)

`0.3.0rc1` recorded 140 passing tests and an offline rehearsal of the 756-row matrix. `0.3.0rc2` recorded 149 passing tests, successful package checksum checks, and a 60-row opening rehearsal using the real dataset and both local retrieval backends with mocked inference. The second release candidate bound Batch submission to the frozen Cloud project, limited each cohort to available estimate headroom, tightened validation of judge scores, and distinguished definite submission rejection from an interruption that required reconciliation. The local package and the separately provisioned corpus bundle had distinct release artifacts. [rc1 release notes](../dist/RELEASE_NOTES.md) · [rc2 release notes](../dist/rc2/RELEASE_NOTES.md) · [Batch benchmark tests](../tests/test_package_cloud_benchmark.py)

On November 30, all 149 tests passed again in the project’s Python 3.14 environment, with one Chroma dependency deprecation warning. Both `0.3.0rc2` distribution files matched their recorded checksums. [Release checksums](../dist/rc2/SHA256SUMS)

## November 27 to 30 live Cloud benchmark

The live benchmark froze **63 development questions × six strategies × two retrieval backends** on `corpus-v3`. It used Gemini 3.5 Flash-Lite on Flex PayGo to generate answers and Gemini 4 Hydrogen to judge them. Retrieval ran locally. The matrix covered Naive, Multi-Query, RAG Fusion, HyDE, Step-Back, and Decomposition. The opening five questions included three single-paper and two cross-paper cases and counted toward the full matrix. Each judging request had a row identity linked to a generation fingerprint so results could be validated and imported after a retry or out-of-order return. [Frozen benchmark manifest](../data/benchmarks/rc2-final-63/generation.jsonl.manifest.json) · [Benchmark workflow](package_runbook.md#run-the-final-benchmark-after-authorization)

| Date | Milestone | Validated judgments at checkpoint |
| --- | --- | ---: |
| Nov 27 | Generated the 60 opening answers. The first Batch import accepted 58 scores, and a targeted retry supplied the final two. The complete opening cohort recorded a local estimate of about $0.65. [Opening report](../data/benchmarks/rc2-final-63/opening-report.json) | 60 |
| Nov 27 | Generated the remaining 696 answers. All 756 were eligible for judging. The first resume checkpoint recorded 240 submitted rows awaiting import. [Pause checkpoint](../data/benchmarks/rc2-final-63/pause-checkpoint.json) | 120 |
| Nov 28 | Reconciled partial Batch output and tried Standard online judging. The first online cutover saved 16 scores and recorded 116 rate-limited attempts. A later pilot added nine Standard scores before hitting rate limits again. [Standard checkpoint](../data/benchmarks/rc2-final-63/online-progress.json) · [Hybrid pilot](../data/benchmarks/rc2-final-63/hybrid-pilot.json) | 256 after the first cutover |
| Nov 29 | Returned to Batch and reached 322 scores. Four outstanding jobs covering 417 rows hit Google’s 24-hour processing limit. Reconciliation recovered one score and released about $10.59 in unused reservations. Smaller batches and a Priority PayGo pilot supplied additional scores before repeated batches stopped making progress. [Batch checkpoint](../data/benchmarks/rc2-final-63/batch-resumption-progress.json) · [Recovery log](../data/benchmarks/rc2-final-63/recovery.log) | 391 after recovery |
| Nov 30 | Raised the local estimate ceiling from $15 to $25 and resumed individual Hydrogen requests on US, EU, and global endpoints. The worker journaled each attempt, saved valid scores immediately, and backed off independently by endpoint. It added 21 scores and stopped at 1:06 p.m. IST after 45 minutes without another valid score. [Online worker](../data/benchmarks/rc2-final-63/finish_online.py) · [Online worker log](../data/benchmarks/rc2-final-63/online-final.log) | 412 |

The generation telemetry records **1,764 successful Flex responses** across answer generation and supporting calls such as query rewriting. There were three permission-related interrupted attempts before the full matrix completed. All 756 final rows contained answers. The 412 validated judgments consist of **354 Batch, 25 Standard online, and 33 Priority online** scores. The online routes retained the same judge model and rubric and recorded their serving tiers. After the last success, the November 30 worker received 47 consecutive HTTP 429 responses. At the final checkpoint the local ledger stood at **$5.94 estimated or reserved**, with **$19.06 of headroom** under the $25 ceiling. These are local workload estimates and reservations. Actual charges belong to Cloud Billing. [Final checkpoint](../data/benchmarks/rc2-final-63/online-final-progress.json) · [Local estimate ledger implementation](../rag_lab/evaluation/spend.py)

### Coverage by configuration

Generation completed all 63 questions in each configuration. The median latency below covers the generation pipeline, including retrieval and any model-assisted query preparation. Judging coverage is uneven, so an answer-quality ranking based on the available scores would compare different subsets of questions. The current paired comparisons against Dense Naive cover only six to eight questions each. [Per-configuration checkpoint](../data/benchmarks/rc2-final-63/online-final-progress.json)

| Strategy | Dense judgments | ColBERT judgments | Dense generation p50 | ColBERT generation p50 |
| --- | ---: | ---: | ---: | ---: |
| Naive | 8/63 | 6/63 | 7.49 s | 8.31 s |
| Multi-Query | 19/63 | 63/63 | 15.01 s | 19.14 s |
| RAG Fusion | 26/63 | 11/63 | 15.27 s | 19.44 s |
| HyDE | 55/63 | 63/63 | 15.58 s | 16.16 s |
| Step-Back | 17/63 | 20/63 | 14.69 s | 16.31 s |
| Decomposition | 61/63 | 63/63 | 38.08 s | 40.31 s |
| **Total** | **186/378** | **226/378** | | |

## Remaining evaluation and release work

| Workstream | State |
| --- | --- |
| Live development benchmark | The worker is stopped. The remaining 344 scores must be accounted for before publishing a complete answer-quality comparison. [Benchmark checkpoint](../data/benchmarks/rc2-final-63/online-final-progress.json) |
| Independent evaluation | Independent review of scientific claims, equation and table fidelity, cross-paper synthesis, and unsupported-premise behavior remains open. The prior 12-question outputs have already been seen. Newly reviewed questions would support stronger generalization claims. [Pilot protocol and limits](heldout_pilot.md) · [Corrected status](heldout_pages_v2_status.json) |
| Adaptive routing | A demonstrated routing gain on independently reviewed, unseen questions remains open. A fresh learned router needs matched development runs on the current bundle before testing on independent questions. [Router training protocol](../README.md#training-and-evaluating-the-actual-router) |
| Source and public distribution | The local branch tip is `e783594`, 75 commits ahead of the locally recorded `origin/main` reference and two ahead and six behind the recorded provider feature branch. Recent package work is present in the working tree. A public release still requires a reproducible source revision, an approved code license, and redistribution decisions for PDFs, derived indexes, and model weights. Hosting and a standalone executable remain options in the roadmap. [Repository audit](deployment_audit_and_api_costs.md#repository-reconciliation) · [Distribution conditions](package_release_readiness.md#gates-recorded-in-the-030rc1-audit) · [Deployment options](implementation_roadmap.md#deployment-decision) |
