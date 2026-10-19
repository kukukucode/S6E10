# Sandbox review of different model mechanisms — 2026-10-19 JST

Completed four actual rounds and eight terminal responses in the Kaggle home-page AI Benchmark Sandbox, using the displayed Gemini 3.8 Flash and Claude Sonnet 5.5 models. Prompts relayed their disagreements, challenged implementation details and corrected errors against repository facts and primary sources. This was a bounded mediated discussion, not empirical convergence. No demonstrated breakthrough or consensus about performance emerged.

Discussion only: no competition fitting, model installation, weight download, CSV generation, submission, Benchmark creation, sealed scoring or final-slot change. The user still owns future training execution. Only aggregate experiment facts were entered; no row data, private source files, credentials or predictions were uploaded.

## Recommendation after review

The primary agent recommends **TabR as the next distinct research lead**. A small-context raw TabPFN resource pilot is an alternative if checkpoint access and dependencies are feasible. This priority is judgment about a falsifiable mechanism, not a claim that either improves S6E10 or runs cheaply on T4.

| Candidate | What differs from current work | Status and first useful check | Main failure |
|---|---|---|---|
| TabR learned retrieval | A trained representation/attention mechanism uses fit-memory features and labels. The failed source-only kNN label mean was one fixed feature in LGB; it did not test this classifier or its competition-training memory. | New to this workflow; an existing published method. Measure bounded fit, index/search, query throughput, VRAM and self-exclusion; then compare to a matched retrained feed-forward control. | Memory/search cost, weak neighborhood label signal, or no contribution after five-member averaging. |
| Raw TabPFN in-context member | A pretrained task prior conditions on a fixed-size labeled fit context; context construction is not gradient training. | Previously discussed, still untested here. Measure a pinned checkpoint and fixed context/query block on one T4, without pilot AUC selection. | Checkpoint access/terms, memory or inference cost, and signal lost by context sampling. |
| Masked rating representation | Learn inter-item dependencies from raw predictors before satisfaction fine-tuning, rather than add more hand-written aggregates. | Previously discussed, untested. A raw shared encoder with categorical mask tokens and reconstruction heads needs an explicit interface; it is not a drop-in change to current TabM. | Extra optimization may add no useful bias with many labels; masking shortcuts or an incompatible backbone can invalidate the comparison. |
| Class-conditional Chow–Liu rating density | A regularized generative dependency tree supplies a different low-order approximation. | Optional CPU lead, untested; fit tables/tree only on the applicable fitting rows. A downstream feature would require training-row cross-fitting. | Existing trees already capture enough of these dependencies, so the score may add little. |

Neither candidate architecture nor low prediction correlation establishes complementary correctness. Small historical gains and the models' preferences are not evidence of Private improvement.

## What changed during the debate

| Round | Actual result and limitations |
|---|---|
| 1 | Gemini preferred hard monotone LGB constraints and proposed masked learning, factors and optimal transport. Claude preferred source-domain discrepancy gating and proposed masked learning, distance embeddings, pairwise density and retrieval-conditioned TFM. Several runtime, attribution and semantic claims were unsupported. |
| 2 | Both withdrew or downgraded major initial claims; priorities split between masked representation and retrieval. Gemini introduced unacceptable NNLS/correlation/H-based gates, and named the wrong target. Claude's generic OOF proposal did not evaluate the actual common-H five-member mean. These were challenged rather than accepted. |
| 3 | The primary agent introduced the independently sourced TabR lead. Gemini ranked it highest-upside while favoring a masked pilot; Claude favored a retrieval pilot but did not identify a demonstrated upside winner. Cost, significance, permutation and final-fit exclusion errors still required correction. |
| 4 | Both accepted important split and permutation corrections. No performance winner was established. Gemini added a late graph-smoothing suggestion, and the fallback rankings drifted; these were not developed into validated alternatives. Its abbreviated complexity formula and Claude's suggestion to report pilot AUC are not accepted pilot requirements. Further discussion was not treated as empirical validation. |

There is no unanimity about initial resource priority. The new useful workflow lead is TabR; a published retrieval method has not become a novel algorithm through this discussion. Graph regularization, noise-robust training, monotonic constraints, source-domain gating, factor compression and optimal transport remain lower-priority hypotheses, not disproven methods. Domain membership is not teacher reliability, but a deterministic learned transform is not mathematically redundant to a finite-capacity GBDT.

## Corrections retained for any later implementation

- Stage 69 changed source probability and Cat crosses together. Its Public 0.96046 versus 0.96043 and historical-H delta +0.00014696 cannot attribute the gain to either addition alone. TabM already receives distance TE/profiles/frequency as well as numerical PLE; it is not a raw-distance-only model.
- Satisfaction is the target. Conditional monotonicity, universal zero-rating semantics and a particular synthetic label-noise generator are not established. Final-score strictly monotone transforms preserve ranking, subject to ties; transforming one component can change a fixed-weight blend's ordering.
- Calibration memory, preprocessing, model fitting and tuning exclude the common historical H and sealed rows. Inner-validation labels also stay out of tuning memory. Training queries exclude their own IDs from retrieval. Final full-training-fold fits may include H/sealed for fitting only; sealed is never scored. A held-label corruption canary applies to calibration predictions, not final fits whose training labels are intentionally used.
- Fixed-weight comparisons must use five candidate calibration members on exactly the baseline's common H. Full-final baseline models have fitted H and cannot provide held predictions there. An ordinary one-prediction-per-row OOF score does not evaluate this deployment mean. New folds, member signs, bootstrap or nesting do not erase historical adaptation.
- Memory-label permutation at inference is an out-of-distribution dependency diagnostic, not proof of retrieval usefulness, metric-learning quality or a statistically significant AUC gain. A matched retrained non-retrieval control addresses a different question. Zero-context inference support must be checked rather than assumed.
- The first SSL option should fit preprocessing and pretraining on raw fitting predictors only. Omit derived aliases during masking. A declared masked-pretraining then unmasked-supervised-fine-tuning sequence need not add random masking at test time. Separate auxiliary models used as downstream training features require deeper cross-fitting; one shared multihead encoder avoids that particular multiplication, not all evaluation costs.
- Resource-only pilots measure support, memory, training/index/query cost and boundary checks, without AUC-based elimination. Two T4 devices do not provide pooled 32GB memory. Runtime, relative cost, complexity and compatibility are unmeasured here. No gate based on optimized weights, correlation cutoffs, significance across five dependent members, or positive historical-H delta was accepted.

A later finite comparison must separately account for five calibration builds/fits, five final builds/fits, their inference blocks and any inner tuning or matched controls. Symbolically, cost is the sum of preprocessing/encoding, model training where applicable, index/context building, search and query inference over each of those ten boundaries, plus tuning/control cost. Raw pretrained-context models have no gradient-fitting term. A neural pretraining candidate adds pretrain and supervised stages per boundary. Context size, selection, estimator count and preprocessing cannot silently change between calibration and final phases. No numerical schedule or executable plan is frozen by this report.

Exploratory future submissions remain possible under the user's existing preference, after a separate concrete implementation and artifact audit. Historical-H results would still not establish independent or Private improvement. Current final selections remain 59 and old Version 18.

## Primary-source checks

[TabR's official implementation](https://github.com/yandex-research/tabular-dl-tabr) and [ICLR paper](https://proceedings.iclr.cc/paper_files/paper/2024/hash/4ef594af0d9a519db8fb292452c461fa-Abstract-Conference.html) establish a learned retrieval model using neighboring training features and labels. The repository includes scaling/context-freeze code and an MIT license. Its CUDA/Faiss environment needs a compatibility check; none of this measures S6E10 or T4 performance.

[Official TabPFN documentation in the repository](https://github.com/PriorLabs/TabPFN) offers 3.5 and 3.5-Fast, recommends GPU, separates code and weight licenses, and documents checkpoint access/login and offline provisioning. Advertised row limits do not establish T4 feasibility. No license agreement was accepted or token requested during this discussion.

[SCARF](https://arxiv.org/abs/2106.15147) is a primary example of feature-corruption representation learning; it does not validate this proposed masked encoder. A [recent SSL study](https://arxiv.org/abs/2608.24381) reports heterogeneous results under its own label-scarcity/missingness setup. Neither transfers a gain estimate to this large labeled competition.

The [new 84D/15-fold author report](https://www.kaggle.com/competitions/playground-series-s6e10/discussion/750479) was also read. Its 0.96114 is reported Public, whereas 0.96238 is ensemble OOF, not Public. Its feature-ablation and public-TFM-stack claims were not independently audited. Independent fitting does not imply orthogonal errors; no public OOF, predictions or pipeline code was imported.

## Evidence

Full four prompts and four complete response snapshots, the read discussion snapshot, final screenshot and hash manifest remain local outside Git. Every round was checked for both terminal response containers, without generation placeholders. Final screenshot SHA256: `73ffa44fccfdb77829f752b77aec14350dbe2d941ea50e192355046a497845c7`.

The record supports that the debate and source checks occurred. It does not establish experimental convergence, new model performance, a frozen training plan, an adopted method or a proven breakthrough.
