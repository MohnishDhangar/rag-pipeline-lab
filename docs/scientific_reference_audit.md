# Scientific reference review protocol

Scope is all 63 historical development questions, across 11 of the 16 indexed papers. There are 51 single-paper and 12 cross-paper questions. The 12-question separate pilot was already inspected by project participants and remains development material for future tuning decisions rather than a fresh blind evaluation.

## Review process

1. Bind the frozen dataset digest and the relevant bundle, PDF revision and file hashes. Assign paper families and cross-document dependencies before any sample selection.
2. Reviewers read the question and original PDF before inspecting the historical reference or generated answers. Flag implied baselines, unsupported premises, incorrect named methods, conflated experiment conditions and multiple valid interpretations. Mark answerable, partially answerable, ambiguous, or unanswerable within the closed bundle.
3. Record each required facet and its criticality, reference claims, allowed equivalent answers, acceptable versus required papers, exact source excerpts, physical pages and sufficient evidence sets. Use conjunctive span IDs within each set and disjunction across equivalent sets. Record numerical quantities, units, regimes, tolerances and whether rounding or exact equality is appropriate. Identify critical reversals and comparisons.
4. For equations, tables and captions, inspect rendered pages and verify labels, symbols and context. Add short exact string anchors and a human-readable equation or table locator. Exact normalized substring matching validates traceability. Reviewers adjudicate semantic entailment and why multiple excerpts are necessary.
5. Two people independently review the calibration confirmation and blind sets, with adjudication for disagreements. Freeze the annotation digest and log reviewer identity, role, date and decisions. Mark assistant-prepared records as drafts even when quotations and pages were checked. Keep evaluation fixtures under an evaluation-only path and private excerpts under ignored data. Add factory/serving and router leakage tests before activation.

## First pass

Eight question annotations were drafted from four physical PDFs. The drafts are versioned in `data/benchmarks/references/rc2-dev63-seed-v0.1.json`. The frozen historical questions were left intact. Fifty-five questions still lack a draft source audit. Every draft awaits independent scientific review.

| Question | Physical pages | Source finding |
| --- | --- | --- |
| `b1_ntk_pinn_01` | NTK 8 | Residual-block eigenvalues dominate in the example and residual training is faster. The authors explicitly allow the opposite dominance in other cases |
| `b1_ntk_pinn_02` | NTK 9–10 | The ratios use full NTK trace over the corresponding block trace. Update frequency can be chosen. The surrounding prose and equations resolve a repeated loss symbol in the algorithm caption |
| `b1_ntk_pinn_03` | NTK 12–13 | Figure 4 confirms baseline 0.240 and weighted 0.00163 relative L2 errors. This example fixes the approximately 100:1 weights inferred at initialization for 40,000 full-batch steps |
| `b1_ntk_pinn_04` | NTK 6–7 | Theorem 4.3 establishes a deterministic initialization limit in probability. Theorem 4.4 adds conditions for uniform constancy during training, including infinitesimal learning rate and bounded activation itself plus derivatives through order four |
| `b1_xpinn_01` | XPINN 1 | The paper contrasts conservation-law cPINN with XPINN's general-PDE formulation and arbitrary space/time decomposition. Treat this as method applicability and avoid universal convergence claims |
| `b1_xpinn_02` | XPINN 1, 7 | Subdomain-specific model capacity and parallelization are mechanisms. A universal reduction in cost relative to a monolithic PINN goes beyond the evidence |
| `b1_gns_03` | GNS 5 | Input velocity random-walk noise, with positions adjusted, addresses rollout distribution shift. The reported velocity-noise scale is 0.0003 |
| `b1_cross_03` | GNS 1, 5 and original PINN 3 | The comparison is interpretive. GNS provides empirical transfer results. A finite-weight, finite-collocation PINN residual penalty provides a physics inductive bias without guaranteeing exact PDE compliance or out-of-distribution accuracy |

Source editions and numbering are bound locally by hash. The NTK copy is the v1 preprint and XPINN physical page 1 starts at the journal's printed page 2002. [NTK PINN preprint](https://arxiv.org/abs/2007.14527v1) · [XPINN article](https://doi.org/10.4208/cicp.oa-2020-0164) · [Learning to Simulate](https://arxiv.org/abs/2002.09405) · [Original PINN article](https://doi.org/10.1016/j.jcp.2018.10.045)

The local seed contains 25 exact, whitespace-normalized quote/page anchors and its file SHA-256 is `ff6bfb94b9b9edd098f4ae518533bad5059469743b42c46ab5e10c2722342ec7`.

## December 5 continuation

The cumulative private draft `data/benchmarks/references/rc2-dev63-annotations-v0.2.json` covers **28 of 63 questions** across eight source PDFs. It preserves the seed and adds 20 records. It contains 53 provisional facets and 77 source excerpts. All 77 normalized excerpts were found both on their declared physical PDF pages and within at least one sealed passage from that page. Every draft facet has a passage mapping for at least one of its declared evidence groups. The file includes source hashes, dataset identity and reviewer role. Its SHA-256 is `99686b063134e43d771145ee77d091ee33ce53ed88c7cd646c92deb34e3016d7`. Independent reviews completed are **zero**. The remaining 35 questions still require drafts, with priority on cross-paper cases and the three sources without a draft.

| Question | Physical page | Calibration finding |
| --- | --- | --- |
| `b1_pinn_orig_02` | Raissi et al. 7 | Rendered Figure 2 and prose distinguish the 100-stage implicit Runge–Kutta temporal scale of order 10⁻²⁰ from the measured solution error of 6.99 × 10⁻³. [Article](https://doi.org/10.1016/j.jcp.2018.10.045) |
| `b1_gns_04` | GNS 8 | The encoder and noise explanation for rigid-body handling is a stated conjecture. It qualifies a causal claim in a judge rubric. [Paper](https://arxiv.org/abs/2002.09405) |
| `b2_xpinn_005` | XPINN 37 | Rendered Table 12 binds diffusion and dispersion estimates to their respective subdomains. The exact dispersion coefficient is zero, so use absolute error for that coefficient. [Article](https://doi.org/10.4208/cicp.oa-2020-0164) |
| `b2_pignn_al_004` | Active-learning PIGNN 6 | Residual-based acquisition beats random in both reported scenarios. The study did not establish seed robustness. [Proceedings](https://ceur-ws.org/Vol-3770/) |
| `b3_pignn_accel_004` | Accelerated PIGNN 2 | Rendered Table 1 reports 57 h and 8 GB for multi-processor mixed precision versus 203 h and 9 GB for the baseline. The prose varies in how it describes the VRAM reductions. Preserve the table values and the experimental configuration. [Poster](https://doi.org/10.1145/3681756.3697879) |
| `b3_meshgraphnets_003` | MeshGraphNets 8 | Adding mesh-position features to fixed-radius GNS does not stabilize the irregular FLAGSIMPLE rollouts. Mesh-edge connectivity is the distinguishing experimental condition. [Paper](https://arxiv.org/abs/2010.03409) |
| `b3_dist_pinn_dd_004` | Distributed PINN 18 | Rendered Table 2 shows approximately 5.625× overall speedup, derived from wall times. The tabulated 1.76× for eight ranks compares with four ranks. Mean velocity and pressure errors vary nonmonotonically. [Preprint](https://arxiv.org/abs/2602.15883v1) |

The private replay `data/benchmarks/references/rc2-dev63-draft-evidence-replay-v0.1.json` binds the 28-question draft, sealed corpus and saved generations. An anchor can map to multiple overlapping passages. It counts a facet as observable if the archived source IDs include a passage for every anchor in at least one of its evidence groups. Naive ColBERT and dense each saved 112 distinct-within-row passages across these questions. The trace contained 40/53 versus 30/53 facet groups, and all facets for 18 versus 13 of the 28 questions. Multi-Query ColBERT contained 44/53 with 224 saved passages. This is an exploratory exact-anchor replay, with assistant-drafted facets and natural historical budgets. It establishes source traceability and scoring feasibility. Semantic sufficiency, missing alternative evidence and which passages reached final synthesis still require separate adjudication. Replay SHA-256 is `1b5fcf683e50d73b7771a95d4dc6a6439e8aea9aa612a054b3e41de5e94f0d09`.

## Completed source-check pass

`data/benchmarks/references/rc2-dev63-annotations-v0.3.json` adds 35 records and covers all **63 historical questions**, with 120 draft facets and 192 normalized excerpts across 11 hash-bound PDFs. Every excerpt matches its listed physical PDF page and at least one passage in the sealed corpus. These are assistant drafts. Independent scientific reviews completed remain **zero**. SHA-256 is `d91f82cfcf8e04915cb1e1c889dddddb712c04701698756da8c8c3a3a079cbc8`.

- The PUE comparison’s Table 4 reports MSE in units of (10^{-3}) across five seeded runs. The comparison estimates the joint contribution of the physics penalties in that setup. [PUE paper](https://doi.org/10.3390/math14162884)
- For the finite-difference PIGNN, more neighbors than dimensions imply an overdetermined system. The ordinary inverse of the normal matrix additionally requires full column rank. [Finite-difference PIGNN preprint](https://arxiv.org/abs/2405.20000v3)
- The SK-PINN cavity table reports 0.46% relative (L^2) for the coupled method versus 1.88% for SK alone and 0.21% for mAD. The brain-slice result reports 3.7% and 1.2% relative errors for the elastic modulus and Poisson ratio respectively. [SK-PINN article](https://doi.org/10.1016/j.cma.2025.117956)
- The cross-paper GNS regularization prompt requires GNS as an additional reference even though the original source labels omit it. Several prompts ask for the “most similar” method without specifying the comparison criterion. Record defensible alternatives and the reason for accepting them.

The private `data/benchmarks/references/rc2-dev63-independent-review-packet-v0.1.json` contains the questions and source editions with empty assessment fields. It withholds the historical reference answers, assistant decisions and generated outputs for first-pass reviewers. SHA-256 is `b320b8689e57f2d64d5afd21677b7eeaf9a0e9e1079605f0ad1a7c2cc791964b`. Two independent scientific reviewers can use copies and compare decisions only after submitting their first passes. Keep adjudicated reference versions, reviewer identities, corrections and cohort IDs private. The historical questions have already informed design. Hold confirmation families apart from judge-development families and keep the later blind policy evaluation separate.

## December 9 assistant review

Codex reviewed the wording, required facets and cited evidence for all 63 questions with the v0.3 draft visible. All 11 source PDF hashes matched. All 192 existing excerpts matched both their physical PDF page and a passage from that page in the local corpus. The private secondary review records one scoring note per question and the passage IDs for each excerpt. This pass covers reference keys. Independent human assessments and answer-level confirmation labels are still pending.

The v0.4 draft changes five keys. For NTK Algorithm 1, both trace ratios suffice without the update schedule. In the Poisson example, Figure 4 explicitly reports fixed weights of 100 and 1, so the key now requires correcting the question’s adaptive-run premise. For Allen–Cahn, 100 stages and theoretical order 200 answer the question, with measured error retained as optional context. The SK-PINN inverse problem now explicitly requires the brain-slice application. The cross-paper inverse problem flags the distinction between coefficient identification and field reconstruction. The earlier draft and blank review packet retain their original identities.

Private review files are [the 63 scoring notes](../data/benchmarks/references/rc2-dev63-assistant-review-20261209.json) and [the revised draft](../data/benchmarks/references/rc2-dev63-annotations-v0.4.json).

### Project owner review

On December 9, 2026, the project owner confirmed having checked the evaluation and agreed with every review decision for the 63 questions. This records owner acceptance of the v0.4 reference keys, including the five revisions. The owner reviewed the decisions after the assistant assessment was available. Independent labeling of individual confirmation answers remains pending under the qualification protocol.

| Accepted artifact | SHA-256 |
| --- | --- |
| v0.4 reference keys | `a515646edfe2e62555cea76aee53ab10c46276ff1942cb2c8b293f896564c3ff` |
| December 9 per-question review notes | `141cee563fe15917b94b0d74eea5aa48fc057d7cee29c8d7597ea675eed2bddd` |
