# Sandbox debate: Public gains that might reverse on Private — 2026-10-15 JST

At the user's request, completed **four actual rounds / eight terminal responses** in the [Kaggle AI Benchmark Sandbox](https://www.kaggle.com/), with the displayed models **Gemini 3.8 Flash** and **Claude Sonnet 5.5**. The prompts supplied verified aggregate results, relayed disagreements, corrected factual and inferential errors, and required arguments for both retaining the current candidate and reverting to an earlier procedure. This is a mediated discussion; its conclusions are not new measurements, independent model validation or a forecast of Private results.

**Outcome: late Public-guided choices are the clearest selection-bias concern.** The NN50→75 change and subsequent rank blending have weaker corroboration than introducing TabM. That orders weaknesses in evidence and exposure to adaptive selection, not measured probabilities of Private harm. The known data do not establish that either recipe is intrinsically more overfit, nor force immediate rollback. A conservative preference for fewer late Public-selected changes is coherent, but does not prove higher Private AUC.

No fitting, new H metrics, test diagnostics, CSV generation, submission, sealed scoring, Benchmark publication or final-choice change occurred. The current pair remains **Stage61 member-rank75 (Public0.96049)** and **S6E10-2 Version18 (0.96013)**. Old scored CSVs remain preserved. This report does not alter immutable producer plans or implement the previously discussed validation batch.

## Facts used in the debate

| Existing step | Observed result | What it does and does not support |
|---|---|---|
| Stage54 TabM contribution | Historical paired development pooled delta +0.0003518118; all five outer-fold deltas positive | Exploratory support for TabM contribution under that procedure. Folds are dependent, and this does not validate the later75% or rank recipe. |
| Stage55 five-member held comparison | Core0.9599266715 → selected0.9601563252, delta +0.0002296537 | All five members predicted the same excluded historical cohort. The old epoch38/NN50 lock and cohort are not a fresh replication of Stage59. |
| Stage56 → Stage59 | Actual Public0.96035 → 0.96043 | A whole-procedure change, not a single-factor epoch or seed effect. NN epochs21→29; Cat numeric rounds1549→1538; LGB seeds42/2026/3407 rounds449/273/249→354/349/322. Cat decreased and LGB changed in mixed directions. More NN epochs alone do not prove overtraining. |
| Stage59 P50 → Stage60 P75 | Same saved fits, Public0.96043 → 0.96047 | The75% recipe was retained on Public. On historical H, P50 AUC0.960104567066727 versus P75 0.9600997556442756: about−0.0000048114 for75. This is a descriptive discrepancy, not an independent test, noise estimate, equivalence finding or proof of harm. |
| Stage60 P75 → Stage61 R75 | Same saved fits, Public0.96047 → 0.96049 | Five Stage61 candidates were fixed before their own scores, but designed after observing Stage60. Rank75 was retained from Public. No new historical-H rank result has been computed. |

The other Stage61 Public results were probability62.5%0.96046, probability87.5%0.96044, pureNN0.96035, and logit75%0.96048. These observations do not establish a statistically flat optimum or quantify a noise floor.

The development set559,708 has been repeatedly inspected; reserved sealed139,927 remains scoring-forbidden. Stage59's H111,942 was excluded from calibration model fits, learned preprocessing, TE priors and round/epoch tuning, but already selected control42 over diversified9001..9005. The latter was rejected under the predeclared rule. H is therefore historical development evidence, not independent assessment. Stage59's stored AUC replay can differ by one floating-point ULP; this does not change the original decision or the descriptive comparison above.

Both Stage56 and the selected Stage59 use NN model seed42. Five different member fit subsets, feature seeds and32 TabM heads still permit ensemble variation. A shared model seed does not mean identical models or prove an absence of averaging benefit; nor do five members or32 heads guarantee variance reduction or Private gain.

## Mechanism versus selection history

For each member, `core_m=.75*LGB_m+.25*Cat_m`. The current recipe is `mean_m(.25*rank_Q(core_m)+.75*rank_Q(NN_m))`. Average ties are mapped to `(rank-.5)/N` **once over the full299,844-row test query**, separately per member/family. Public and Private are not separately reranked. The probability75 recipe instead averages `.25*core_m+.75*NN_m`.

Component rank transforms change relative spacing and can reorder blended pairs. A strictly monotone transformation of the final score alone would preserve AUC. AUC does not depend on a classification threshold, so “threshold distortion” was an incorrect explanation. Rank makes component marginal ranks uniform; this does not establish improved calibration, removal of harmful scale effects, or generalization. The direction of the effect is unmeasured.

Choosing among fixed, parameter-free transforms using Public can overfit the selection process. The absence of a new fitted coefficient is not immunity. Conversely, no known number shows75% or rank is intrinsically more harmful than50%. Model misspecification, representation effects and development adaptation remain possible, but their contributions are not measured here. Unlabeled score correlation, saturation, disagreement or member spread cannot identify correctness or error covariance.

The batches were finite and frozen within each round of submissions. This limits within-batch changes; it does not remove the subsequent use of Public to choose a winner or to design the next batch. Public is empirical feedback, not automatically worthless or negatively related to Private. Its optimism and transferable signal are not quantified from this history. Small Public differences do not bound prediction reordering, the magnitude of a Private reversal, or reversal probability.

## What the reviewers disagreed about and corrected

| Round | Actual debate and corrections |
|---|---|
| 1 | One model emphasized the NN75 shift and the unablated56→59 procedure; the other emphasized Public-adaptive weights/rank. Both found no proven Private decline. Their replies also incorrectly described Cat expansion, suggested AUC threshold effects, overread the H difference, proposed ordinary Stage54 OOF as a five-member surrogate, and invented a “2021-era” characterization for V18. These were Sandbox errors, not facts from the user's records or the original assistant answer. |
| 2 | Corrected exact rounds/seeds, dependent historical H, rank-query scope, OOF fit dependencies and error-correlation claims. Both accepted a distinction between weak corroboration and quantified reversal risk. They presented defensible arguments for rollback and retention, with no data-forced choice. |
| 3 | Required the opposite policy's defense. This exposed further overclaims: “statistically indistinguishable from zero” without an uncertainty estimate; small Public gain implying a small recipe change or bounded downside; parameter-free rank implying safety; and assigning bias exclusively to Public. |
| 4 | Both explicitly withdrew these inference errors and described both possible Private orderings as compatible with all known observations. They retained the conditional diagnostic proposal and the distinction between a policy preference and demonstrated Private superiority. |

Some wording still remained unsuitable as evidence: Gemini's illustrative final world used “threshold selection” despite the threshold-free AUC correction. Its two possible worlds are hypotheses, not verified mechanisms or forecasts. Reviewer agreement on limits is useful for checking language and design, not a measurement of model risk.

## Retain or revert: unresolved policy choice

**Argument for an earlier Stage59 probability50 candidate:** it omits the two late Public-selected changes, providing a coherent conservative policy against further selection adaptation. The slightly higher historical-H P50 score is a descriptive fact, not proof that this policy improves Private. Reverting does not erase the earlier development history or establish Stage59 as independent or safe.

**Argument for retaining Stage61 rank75:** the observed Public ordering favors it and there is no measured Private inferiority; the transforms could provide a real improvement. This is uncertain positive feedback used for selection, not proof of safety. Absence of demonstrated harm alone is insufficient to establish superiority, and score gaps do not bound downside.

Both of these worlds fit the observations: rank75's ordering improvements transfer to Private, or Public-selected ordering improvements fail on Private and P50 wins. No numeric Private score or probability is inferred. Actual future Private results could resolve the realized comparison; the current evidence cannot.

V18's lower Public score and different GBDT structure do not establish Private insurance. Merely having two selected slots does not quantify protection or optimality. No best-of-two payoff claim is made here; the competition's exact final scoring mechanics were not newly verified in this discussion. The user requested debate, so the pair was left untouched.

Seed diversification, the rejected LR stack, the negative45-feature profile addition and the unimplemented compact row-rating block were not added to the current Stage59/60/61 producer. They cannot directly change its prediction bytes. Their exploration can still be part of historical researcher adaptation. Do not attribute a future drop to an unadopted feature or seed recipe.

## Finite next diagnostic proposal — not executed

Using the same fully audited Stage59 calibration five-member arrays on H, compare **only the three existing recipes P50/P75/R75**, with primary contrasts **P75−P50** and **R75−P75**. Use float64 canonical member arithmetic and full-H average-tie ranks. Report overall AUC and the three predefined marginal groups Class, Customer Type and Type of Travel, with n/positives/negatives and contrasts. Show missing groups explicitly; one-class AUC/contrasts are undefined, not a reason to stop. Provenance/alignment failure or nonfinite predictions must stop the batch.

This arithmetic proposal needs no new model fits or GPU. It can describe where historical predictions differ; it cannot identify Private error, prove safety, repair development adaptation or provide an adoption gate. No weight grid, subgroup tuning, bootstrap/spread/sign gate, Public selector, sealed scoring or automatic submission is proposed. Stage54 has one base NN prediction per held row and cannot substitute for the actual five-member rank procedure; naive meta-CV can also violate base-fit exclusion boundaries.

Before any future implementation computes new metrics, reconcile this scoped three-recipe audit with the earlier [four-predictor protocol discussion](ai_benchmark_sandbox_protocol_review_2026-10-15.md), and freeze one finite execution manifest and compatible dependencies. This discussion does not amend the immutable Stage60/61 plans, silently enlarge a running batch, or claim the proposed audit has already run.

## Evidence

Sources: [Stage54 result](tabm_shared_core_result_v1.json), [Stage55 result](tabm_fold_average_development_result_v1.json), [Stage56 audit](tabm_fold_average_final_test_result_v1.json), [Stage59 audit](tabm_seed_selection_finalize_result_v1.json), [Stage59 submission](tabm_seed_submission_result_v1.json), [Stage60 actual results](tabm_saved_blend_poc_result_v1.json), [Stage61 actual results](tabm_more_submission_poc_result_v1.json), and `s6e10/tabm_more_poc.py` for exact rank semantics. Current saved manifests and both procedures' actual locks were read to check seed/round claims. No source/models/cache were changed.

All prompts, complete terminal response snapshots, a compact verified ledger, final screenshot and evidence manifest remain local outside Git. Only concise procedure facts and aggregate results were entered into Sandbox; no credentials, private source files, row data or predictions were uploaded. No Benchmark Task was created.

Response snapshot SHA256:

```text
1 ca18baa2fc6d208e83a44f475a1c7b31ad1933b63fe105f99013c39b2b8fa0bd
2 fa892bc5262141b9cb1d54e2159689a5946f0b1dd15d4559b82ac28155b3b127
3 a256dc6b1d84ea22ae5d314416c15a4a619dea1f231ffe29693c421a0484ab72
4 22b43656577bf4f4bb7f5517cce77bfa930265bb10162825cc6fb296d2423ab1
```

Screenshot SHA256: `390e46438b1ded83763078e09ed1cb0ec78b3e3168b9ea033db9119f1a094dc5`. Verified aggregate ledger SHA256: `fec22326bb31a43188eec45d2206898a5244c0302e94eb6b9f0f92be11771c18`.
