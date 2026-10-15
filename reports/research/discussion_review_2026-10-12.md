# S6E10 Discussion review — 2026-10-12 JST

Reviewed the [Most Votes list](https://www.kaggle.com/competitions/playground-series-s6e10/discussion?sort=votes) and six linked discussions through their visible Kaggle pages. Published numbers below are authors' observations; they have not been reproduced in this repository. No public predictions were imported and stage49's frozen rules were unchanged.

| Priority | Useful lead | Repository implication |
|---|---|---|
| High, next feature batch | Broader distance profiles: rating/delay means, dispersion and differences from route means | Current `distance_profiles.py` adds only age mean and two business shares. Test a small, declared expansion using statistics from the current fit only. Frequency and distance TE already exist. |
| High, second final candidate research | A different model family, initially a budgeted TFM pilot | Two final submissions are under consideration. Evaluate independent fit-safe predictions and ensemble contribution; do not select by test correlation alone. Verify current model support, license and T4 memory before implementation. |
| High, evaluation design | Score the fold-average deployment procedure inside development | Ordinary OOF contains one held-fold prediction per row; deployment averages folds. A nested development holdout can test the actual averaging benefit without inspecting the sealed set. |
| Medium | Auxiliary expected-rating features | Separate ablation after profiles. Auxiliary models and their training-row predictions must be fitted/cross-fitted inside each current base fit, excluding inner/outer validation. |
| Low until measured | Neural embeddings suggested by t-SNE | Plots alone do not establish AUC or deployment improvement. |

## Evidence and limits

[Feature ladder on the shared 5-fold split: which known features actually move one LightGBM?](https://www.kaggle.com/competitions/playground-series-s6e10/discussion/747358) reports a route-profile increase of about0.00124 and an auxiliary-block increase of about0.00014 under its sequential feature ladder. It explicitly warns that round counts came from the same validation folds, and small deltas are unstable. These are conditional changes on that author's model, not expected gains over our stronger control. Its [Notebook](https://www.kaggle.com/code/koumeimaki/s6e10-feature-ladder-what-helps-lightgbm) shows a completed auxiliary run and also notes that the recorded run predates a corrected inner TE prior. The recorded CPU and proposed GPU/full-aux paths have different evidence levels. We reviewed rendered code/results, not every source or training cache.

[Flight Distance behaves like a route ID](https://www.kaggle.com/competitions/playground-series-s6e10/discussion/747742) reports benefits from distance frequency and in-fold target encoding. Those mechanisms are already implemented here; repeating them as a new feature would double-count an existing improvement. Broader label-free profiles remain a separate hypothesis.

[Why seed-blend OOF gains don’t reach the LB: fold-averaging already took them](https://www.kaggle.com/competitions/playground-series-s6e10/discussion/747182) reports three held-out split comparisons where a seed blend's improvement was much smaller after five-fold test averaging; family diversity retained more benefit. This motivates testing deployment averaging, but does not diagnose why our stage47 Public result decreased. Its sample-dependent Public noise estimates must not be treated as constants.

[Tabular Foundation Models (TFMs) - Intro, Dataset, and Starter!](https://www.kaggle.com/competitions/playground-series-s6e10/discussion/746363) reports TabPFN3.5 AUC0.961145 with eight estimators/full context on an A100, about4.31 GPU hours and19.9GB peak memory. The author suggests fewer estimators and25k–100k context for Kaggle GPUs. These A100 figures do not predict T4 cost or fit-safe nested performance. Existing public OOFs cannot supply our inner predictions or prove that held rows were excluded from every base-model dependency.

[Stacking every public OOF library: nested CV 0.96200, and what actually adds to the stack](https://www.kaggle.com/competitions/playground-series-s6e10/discussion/746148) reports stronger additions from10-fold and TFM members than from additional similar GBDT/MLP members. It is a meta-level evaluation over public libraries: the base fitting, tuning and provenance are not established as equivalent to our fully nested procedure. Use the family-diversity hypothesis, not its score or public OOF as validated local training inputs. Comments also report duplicate prediction columns, motivating exact-hash and correlation checks.

[Embeddings from Keras-FM and TabPFN](https://www.kaggle.com/competitions/playground-series-s6e10/discussion/747555) presents t-SNE visualizations of network representations without an ablation score or runtime comparison in the post. Keep it as a lower-priority representation idea.

## Decision

Stage49 completed its already-frozen learning-rate/Cat comparison and retained0.05 in every inner fold. Next implementation is a finite fit-local distance-profile expansion. Auxiliary features and a budgeted different-family GPU pilot remain separate later comparisons. Before final two-submission selection, compare validated performance, provenance, resource cost and prediction differences. No final choices or Public-based tuning were made by this review.
