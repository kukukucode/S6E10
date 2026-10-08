# Reusable ML experiment memory

updated: 2026-10-08; domain=primarily tabular binary classification/synthetic Kaggle Playground. Transfer hypotheses, not hyperparameters or guaranteed gains. Current competition state/backlog belongs in [HANDOFF.md](HANDOFF.md).
evidence: LOCAL=our stored result/user log; EXTERNAL=author-reported primary source, unreproduced; PRINCIPLE=protocol/default rationale, not measured improvement. No ranking/significance/Private-gain claim from Public or historical OOF alone.
LOCAL report paths resolve in https://github.com/kukukucode/S6E10 ; keep that evidence origin when copying this file to a new competition.

## Default workflow [PRINCIPLE]

1. Check metric/rules/data provenance, label polarity, IDs/order, missingness, duplicates/near matches, train/test/source shifts. Choose split reflecting intended generalization (groups/time when relevant); do not default blindly to random stratification.
2. Build reproducible cheap baseline; save config/environment/data/code/split hashes. One-fold pilot checks convergence, resource use and round cap; candidate eligibility is not decided from pilot score.
3. Freeze finite hypotheses/candidates and adoption rule before executing comparison. Fit all learned preprocessing/target statistics/base/meta models within appropriate training boundaries.
4. Inner selects representation/parameters/iterations/weights; outer measures fixed selected procedure. If claiming nested performance, nest feature and model selection, not merely the last blend.
5. Save aligned OOF + all candidate inner predictions + test predictions + IDs/fold membership + provenance. Check identity before reuse; missing arrays never reconstructed from logs or submission CSV.
6. Compare reference/challenger on identical partitions. Report pooled AND per-fold metrics, runtime/memory and blend contribution. Fold wins are descriptive; shared training data means folds are not independent repetitions.
7. Accumulate cheap component tests; test frozen full-ensemble procedures at milestones. Reuse verified controls; separate CPU data/diagnostics/blending from GPU training.
8. Select final procedure inside training data, lock, fit and create one checked submission. Public tracks outcome; do not use it to search thresholds/features/weights.

## Effective directions: evidence + transfer boundary

| Method | Evidence in our work | Transfer rule |
|---|---|---|
| Exact-value numeric TE | LOCAL S6E10 LGB nested raw->selected delta+0.001081885; reports/cpu_distance_target_encoding_v1.json | Repeated numeric values may carry group signal. Test cardinality/support; retain numeric original; do not equate value with passenger/route identity. |
| Fit-only group profiles | LOCAL S6E10 frozen-blend delta+0.000236581; reports/cpu_profile_blend_v1.json | Composition statistics can complement target mean; unseen-group fallback and fit scope explicit. Useful grouping must be audited per dataset. |
| Fit-only count/frequency | LOCAL S6E10 frozen-blend delta+0.000043044; reports/cpu_frequency_blend_v1.json | Group support may complement TE; use log1p count, unknown0 as frozen recipe, not a universal optimum. |
| Capacity increase | LOCAL S6E10 31->inner-selected31/63 frozen-blend delta+0.000051214; reports/cpu_capacity_blend_v1.json | Capacity can help after useful features; fix features/control and test capacity/regularization separately. Final Public gain also changed rounds/mixture. |
| Model-family blending | LOCAL S6E10 early nested LGB/XGB gain+0.000290872; reports/cpu_diversity_v1.json | Evaluate blend utility, not just single-model rank or residual correlation. Later strong LGB features can make a formerly useful family zero-weight. |
| Equal seed averaging | LOCAL S6E10 historical Cat blend+0.000054853; reports/cpu_seed_average_blend_v1.json; final40 unmeasured | Small OOF gain may vanish after test fold averaging. Never optimize seed list from outer/Public; measure actual deployment averaging procedure. |
| Original-only teacher probability | LOCAL S6E10 frozen blend+0.000154095; reports/cpu_original_model_blend_v1.json; global39 rejected challenger | Original source helps conditionally, not automatically. Check rights/rules/overlap/shift; freeze source recipe; compare against current baseline. |

All LOCAL numbers above describe different historical comparisons; do not add deltas or equate them with final submission gains. Development was repeatedly inspected; historical experiment selection remains exploratory.

## Leakage / selection bias [PRINCIPLE]

- Cross-fitting excludes held-row labels AND their influence on priors/preprocessing. Globally precomputing TE before outer CV remains unsafe even if each row excludes its own label.
- Validation transformations use only current-fit data/labels. Group profiles/frequencies must also respect the evaluated deployment protocol; label-free does not automatically mean protocol-equivalent.
- Source overlap can leak through teacher/TE/augmentation; dataset being external does not prove independence. Conservative predictor-only purging limits specified overlap, not every dependency.
- Stacking needs fit-safe base predictions for meta-training/meta-validation. Aligned public OOF and meta nested CV alone do not establish full-pipeline independence.
- Outer results cannot choose global features, per-group weights, seed sets or thresholds while retaining an unbiased claim for those same results. Many inner-safe experiments still create batch-level historical selection bias.
- Reserve holdout/sealed BEFORE exploration; once inspected it is historical, not fresh. Do not repeatedly reuse it to choose experiments. Final fitting may include held rows after selection is locked.
- Leakage prevention/reproducibility do not eliminate selection bias. Hashes establish artifact identity, not model validity, causality, source independence or independence from prior experimentation.
- AUC compares ranking: identical rounded LB does not imply identical CSV; monotone score transforms preserve rankings. Always associate SHA + exact saved producer Version + actual submitted artifact before concluding identity.

## New candidates [EXTERNAL, not reproduced]

- CatBoost rating-as-category and39 rating x context crosses: paired5fold gains+0.00028..0.00034 on GPU. Original numerical/categorical view differs from ours; freeze representation control before attributing gain to crosses. https://www.kaggle.com/competitions/playground-series-s6e10/discussion/745892
- TFMs (TabPFN/Kumo etc.): potential family diversity/public predictions; full-context A100 compute/memory is not T4 feasibility. Start provenance audit or reduced-context budgeted pilot. https://www.kaggle.com/competitions/playground-series-s6e10/discussion/746363
- Regularized logit logistic-regression stack: test against coarse blend, tune only inside fit, audit any public-base training dependencies. https://www.kaggle.com/competitions/playground-series-s6e10/discussion/746148
- 10fold / expected-rating auxiliaries: promising author reports;90% versus80% fit fraction and increased cost require explicit paired protocol. https://www.kaggle.com/competitions/playground-series-s6e10/discussion/745908
- Seed/family blend OOF/test mismatch: author held-out experiments show test fold averaging reduces marginal seed gain. This is a hypothesis to account for, not proof our40 fails. https://www.kaggle.com/competitions/playground-series-s6e10/discussion/747182

## Open hypotheses [UNTESTED locally unless noted]

- Residual TE: model correction from y-p; generating p, residual aggregation and train encodings must each be cross-fitted inside current fit. No outer-label residual maps.
- Expected-rating model outputs / larger label-free profiles: useful learned structure possible; fit auxiliary models/statistics inside fit; ablate separately from teacher/capacity changes.
- Stronger LGB regularization/low LR; fixed RealMLP/TabM; original-row augmentation+is_original; full refit vs fold mean. No default assumption they improve.
- New compound TE/smoothing recipes: limited predeclared candidates only. LOCAL distance x {Class, Type of Travel} recipe failed (36 delta-0.000100108,0wins/3losses/2ties); not proof all compound encodings fail.
- Transductive train+test unlabeled statistics: separate rule-checked deployment/evaluation protocol; never silently replace fit-only control.
- Numerical digit/rounding features, simple-model logit/base-margin residual boosting: older discussion/review leads only, not verified S6E10/local gains. Require primary-source review, frozen rationale and fit-safe pilot before promotion.

## Failed/mixed experiments: preserve, do not recycle blindly [LOCAL]

- S6E10 passenger interactions: selected raw all folds; selected-procedure delta0. Distance representation delta-0.000033245; delay selected-procedure delta+0.000012148, weak/mixed. Reports=cpu_passenger_interactions_v1 / cpu_distance_representation_v1 / cpu_delay_structure_v1.
- Source distance prior35: delta+0.000031166,2wins/2losses/1tie; not promoted. Source probability37/38 improved historical OOF but39 inner lock rejected it. Historical improvement != global final selection.
- Ratings transform experiment Public0.95806 vs baseline0.95813; reports/submission_results.json. Public observation is not causal evidence or permission to retune.
- S6E9: retain engineering lessons (GPU preflight, source/data/cache identity, saved OOF, coarse/cross-fitted blend, package+Notebook portability). This file does not reconstruct unverified numerical gains or winner-method claims from old conversation memory.

## Compute / reproducibility [PRINCIPLE]

- CPU by default for audits/groupby/arithmetic; use GPU only where implemented backend and measured throughput justify quota. Queuing more work alone does not guarantee higher utilization; tune batch/parallelism within memory/device constraints.
- Pin compatible dependencies; fail early on missing inputs/GPU/round cap; synthetic smoke tests + one resource pilot before large runs. CI/mocks cannot prove T4 runtime or numerical performance.
- Kaggle saved Notebook Output is a producer artifact; Draft logs alone are not. Keep immutable complete producer Versions/datasets separate from consumer notebooks. CSV only at submission milestones; no unnecessary row-level exports.
- Cache validation includes code/data/runtime/config/partition/lock/prediction identity. Arithmetic-only cross-runtime blends may be recorded separately; never silently reuse model fitting caches across incompatible environments.

## Memory update schema

For each future experiment append/store: competition+task+metric; hypothesis; frozen candidates/control; fit/selection/eval/deployment boundaries; dataset/code/runtime/split/artifact hashes; pooled/fold delta; cost; evidence level (user log / saved bytes / reproduced); decision; limitations; source/report path. Preserve negative results and uncertainty; do not overwrite them with only final best Public.
Reusable conclusion must state mechanism + conditions + counterexample. Start each new competition from audit/baseline, not this competition's parameters or final stack.
