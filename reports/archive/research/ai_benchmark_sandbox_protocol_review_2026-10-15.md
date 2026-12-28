# Sandbox review of the next validation protocol — 2026-10-15 JST

Completed **six actual rounds** in the [Kaggle AI Benchmark Sandbox](https://www.kaggle.com/), using the displayed **Gemini 3.8 Flash** and **Claude Sonnet 5.5** models. Both responded in every round. The prompts relayed their concrete disagreements, corrected them against repository/artifact facts, and then challenged the revised design with counterexamples. The stopping criterion was two consecutive rounds without a material protocol change; rounds **5 and 6** met that criterion. This is a mediated design review, not performance evidence or a guarantee against overfitting.

**Discussion phase complete; implementation and empirical validation remain pending.** No model fitting, competition CSV generation, submission, sealed scoring, Benchmark publication or final-slot change occurred in this phase. The existing pair remains Stage61 member-rank75 (Public **0.96049**) and S6E10-2 Version18 (**0.96013**). The user's permission to use today's quota if needed does not turn Public into the selector for this new diagnostic phase.

## What changed during the debate

| Round | Material finding and resolution |
|---|---|
| 1 | Rejected adoption from any positive historical-H delta and the alternative dependent-member-spread/sign-agreement gate. Corrected the Cat-removal mixture: with NN75%, Cat occupies 6.25 percentage points of the total, not 25. |
| 2 | Both accepted no operational adoption from these cached historical diagnostics. Rejected a sealed one-shot assessment, invented grouping variables, old Stage55 epoch38 transplanted into Stage59, an all-fold-positive adoption rule, and unnecessary refitting of every model family. |
| 3 | Fixed the receiving family to LGB only. Three LGB seeds per member imply 15 LGB fits per feature cell; unchanged audited Cat/NN predictions can measure conditional contribution to the fixed ensemble on CPU. Rejected outcome-dependent cell coalescing and unsupported runtime/determinism claims. |
| 4 | Fixed float64 ranking before any cast, canonical arithmetic order, raw zero counts, and a same-runtime D3 baseline. A bad common Cat/NN cache must stop the batch; rebuilding LGB cannot repair it. |
| 5 | Both found no blocking counterexample after these corrections. Verified all-zero versus all-missing semantics, 90/105 LGB fit accounting, and the limited fixed-ensemble claim. |
| 6 | Rechallenged all-zero, singleton, constant predictions, corrupt shared caches, Linux/Windows mismatch, positive historical-only results, and historical upstream selection. Both found no material design change. Remaining caveats concern interpretation, not a newly discovered execution change. |

Some answers continued to contain inaccurate wording even after the underlying design stabilized. Those statements are not accepted: historic adaptation is not erased by nesting; no absolute determinism or absence of leakage is proved; a sealed development reserve is not the competition test set; and ranks are defined explicitly on query **Q=H**. Model agreement does not validate any of these claims.

## Audited boundary and unavoidable limitation

The 699,635 labeled competition rows were previously divided into development **559,708** and sealed **139,927**. Sealed labels remain forbidden for scoring in this phase, including a one-shot assessment. They may only enter an eventual authorized final fit after the procedure is locked.

Artifact A is the complete Stage58/59 calibration producer: five members, with three-seed LGB averages, Cat and TabM predictions on **H=111,942**. All calibration model fitting, learned preprocessing, TE priors and round/epoch tuning exclude H. The member pool is **447,766**; each original five-fold member fits 80% of that pool. However, H already selected the control42 model schedule over the diversified schedule. It is historical development data, not a fresh holdout. Use A's **29 epochs**, not B's historical 38 epochs.

Artifact B is Stage55's historical development outer0 cohort, also 111,942 rows. A read-only comparison of the actual saved partition arrays found **22,490 shared rows**, union **201,394**, and identical development membership. No predictions or labels were scored for this overlap audit. Even the nonshared rows do not provide independent replication because development history and fitting dependencies overlap.

| Saved partition | SHA256 |
|---|---|
| Stage58 `split.npz` | `0caf6b3be2eb874f8419f7b92b071bd7a2510a10f29b16fbe275304646a3559f` |
| Stage55 `split.npz` | `5b9c94176a1c2dab86f9a1e22d332b9cacc387ce98b8b679f1b7b472f7fb193c` |

Full-final Stage59 models included H labels and cannot supply held predictors on H. Matched Stage53/45/44 OOF is not automatic permission for meta-CV: a base model predicting a meta-training row may have fitted a meta-validation row's label. Do not splice these different producers into a supposedly independent ensemble assessment.

No new split seed, bootstrap, dependent-member spread, fold-win count, overlapping-cohort sign agreement or Sandbox consensus repairs historical adaptive selection. These diagnostics can isolate a conditional intervention under a fixed recipe; they cannot give fresh generalization or Private-score evidence.

## Settled finite diagnostic design

This review fixes scope and semantics for the next implementation. An executable manifest must still pin exact source/data/runtime/partition/cache identities before metric access. Existing immutable producers and plans must remain unchanged. Do not call this report a completed experiment or a measured feature improvement.

### D1: four cached predictors, no fitting

For each of five members, `L_m` is the equal mean of LGB seeds **42/2026/3407**, `C_m` is the audited numeric Cat prediction, and `N_m` is the audited control42 TabM prediction. Set `core_m = .75*L_m + .25*C_m`.

Canonical float64 arithmetic, in this order:

```text
P       = mean_m(.25*core_m + .75*N_m)
noCat   = mean_m(.25*L_m + .75*N_m)
Rmember = mean_m(.25*rank_H(core_m) + .75*rank_H(N_m))
Ravg    = .25*rank_H(mean_m(core_m)) + .75*rank_H(mean_m(N_m))
```

The two primary contrasts are **Ravg minus Rmember** and **noCat minus P**. P is the probability75 descriptive anchor. Do not add rank-by-Cat-removal crossed variants, new logit variants or a weight grid. The original P totals are LGB18.75%, Cat6.25%, NN75%; noCat totals LGB25%, NN75%.

`rank_H` uses average ties and `(rank-.5)/N` on the entire declared query **H**, separately wherever shown. Constant scores map to .5. No float32 cast before ranking, per-group rank, train/test concatenation or dropped rows. Abort nonfinite predictions and use tie-aware ROC-AUC. Fixed linear averaging commutes in real arithmetic, but rearrangement is not a promise of bit-identical floating-point bytes; use the canonical order without metric-based version selection. Query rank is label-free transductive processing, not probability calibration. Ranking H does not reproduce the different-sized final test query.

### D3: seven feature cells, receiving family LGB only

Keep all 13 original ratings. One baseline plus `{A, B, A+B} × {include0, exclude0}` gives exactly **seven cells**:

- A: row mean, minimum, maximum (three columns).
- B: population standard deviation and raw counts of values1–2,4–5,0 (four columns).
- A+B: all seven columns.

All summary features use only that row's 13 ratings. Compute statistics in float64 and store feature outputs as float32. Ignore NaN. Include0 statistics use valid values0–5; exclude0 uses positive values1–5. Empty statistic sets give NaN; singleton standard deviation is0. All-zero rows give included statistics0 and excluded statisticsNaN. **Counts always use unfiltered raw ratings**, so 13 zeros give count0=13 in both modes; all-missing gives all counts0 and statisticsNaN. Rating3 is deliberately outside the three count bins. No new indicators, zero imputation, column deletion or cell coalescing. Invalid infinite, noninteger or out-of-range ratings abort preflight before fitting.

For each cell, preserve A's exact five member fit scopes, feature seeds, LGB recipe and fit-local TE/profile/frequency processing. Append the row-local columns without altering common features. Fix rounds by seed: **42→354, 2026→349, 3407→322**. No early stopping on H and no retuning these rounds for each feature recipe. This is a fixed-lock ablation, not a retuned whole procedure; a null result does not disprove all retuned uses of the features.

Hold Cat/NN calibration prediction bytes and all their dependencies fixed. For every cell report both LGB-alone AUC and canonical P with the new LGB component substituted. This measures LGB feature contribution **inside the fixed full mixture** without claiming effects of giving those features to Cat or NN. It requires **zero new Cat/NN fits and no GPU**.

Resource accounting is **6 candidates × 5 members × 3 seeds = 90 new CPU LGB fits**. Baseline reuse adds0 only after complete exact compatibility checks for data, source/recipe, runtime, threads, IDs/order, partitions, preprocessing, parameters, rounds, models and H predictions. An incompatible old fitting cache, including Linux-to-Windows migration, requires **15 fresh baseline LGB fits under the same runtime as the candidates**, total **105**. Do not relax fitting-cache tolerance. Compare D3 candidates to this D3 baseline, never to old-runtime D1 metrics. D1 continues to use its immutable original predictions. Old Cat/NN bytes remain fixed even with a new LGB baseline; this is an explicit diagnostic composite, not a replay of the original whole producer.

If common Cat/NN, array identity/alignment or H-exclusion checks fail, stop the batch. Do not repair the problem by fitting only LGB or silently dropping the failing cell. Use new output/cache keys and a new consumer/source identity; never overwrite historical source, manifests or fitting caches. Actual runtime is unmeasured, and matching seeds/threads does not guarantee determinism.

### D5: descriptive marginal subgroup diagnostics

Use only the three predefined marginal columns **Class**, **Customer Type**, **Type of Travel**, with missing groups shown explicitly. Report n, positives, negatives, AUC and the predefined within-family contrasts for D1/D3. A one-class subgroup has undefined AUC and contrast, not zero. Do not add intersection mining, small-group winner selection, group-dependent weights or rules from these results. No uncertainty/significance claim is attached to these tables.

### Decisions and deferred work

All cells and contrasts are reported, with **no operational adoption or winner selection from H/B/Public**, no invented gain/noise threshold and no submission from a resource pilot. Current scored files and both final slots stay unchanged during this diagnostic phase. This limits new adaptive choices; it does not make H independent.

Defer the already-negative 45-feature distance-block decomposition until its exact blocks and objective have a separate finite plan. Defer **full-ensemble five-versus-ten-fold deployment averaging**: it requires new fits/tuning for all participating families and changes each member's training fraction from80% to90%. An LGB-only10-fold probe is not that test. Recheck actual GPU support/quota only when designing that resource-dependent phase; no new GPU work is scheduled here.

A stronger future procedure needs a separate prospective nested plan. Inside every outer training set O, separate selection U from base-fit pool B; every candidate model, preprocessing/TE prior and local round/epoch choice producing U predictions must exclude both U and outer assessment E. Select only on U, lock the procedure, then fit using O with tuning confined to O and predict E. Exact unchanged common components may be reused only if every dependency is compatible and E-excluded. Current full-final or ordinary OOF caches do not automatically qualify. Even a mechanically correct new nested development run remains historically adapted; it is not newly untouched evidence.

## Evidence and scope of verification

All six prompts and complete visible response snapshots, overlap-audit JSON, final screenshot and an evidence manifest are preserved locally outside Git. All twelve responses were checked as terminal responses, not generation placeholders. Only concise procedure facts and aggregate counts were entered in Sandbox; no private source, credentials, data files or row-level predictions were uploaded. No Benchmark Task was created.

Response-snapshot SHA256 by round:

```text
1 79e2816317edee8c1103e289704bde2f36e85e50915a86c8ceb85eb67a5e3b3a
2 08af7946d9c4712996b00f405730811852c5e3cf5ae171c5ecae38e39b694026
3 7cfc9ffd9f5f583ac3f897edf24fe14b772b8a9d6e1aba803c6eb3d7bcab9049
4 a00f6b16af540b4496b249b1f3cc9e581776a1d3ed7eacedd5e99b519090825e
5 76abf541f8176fa32eb2a82b5703ed085791c0e7d6f2855c8b72782410003083
6 669f6550f990e20ca980432068a616dee8c6d39c70dc55acc715f18d06795d5c
```

Final screenshot SHA256: `d8d4b71436905dd1cfa404084d7308cf0e18ded586b44e7ac9f5876dc437ab4b`. Overlap-audit JSON SHA256: `e4606418662d3530ae9474bcec1530a637780b4bb8ad232df6dc235822351504`.

The record supports that the debate and partition-overlap audit occurred. It does not establish new model performance, statistical significance, Private gain, completed CPU fits, or empirical convergence of the hypotheses. Earlier [idea review](ai_benchmark_sandbox_review_2026-10-14.md), [research leads](further_hypotheses_2026-10-15.md), [Stage59 producer audit](../../results/tabm_seed_selection_finalize_result_v1.json), [Stage55 audit](../../results/tabm_fold_average_development_result_v1.json), and [current scored final pair](../../results/tabm_more_submission_poc_result_v1.json) remain separate evidence.
