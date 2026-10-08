# S6E10 agent handoff

updated: 2026-10-08 JST. Read first; then task-relevant sources only. Reusable ML knowledge: [ML_PLAYBOOK.md](ML_PLAYBOOK.md). Do not replay S6E9/history.
repo: https://github.com/kukukucode/S6E10 (public); Kaggle=kukukucode.
local: C:/Users/kosuk/Documents/Codex/2026-09-09/https-www-kaggle-com-competitions-playground/work/S6E10
baseline_commit=d79a7b7; PR43 merged; stage40 implemented; subsequent backlog NOT implemented.

## State

- competition=playground-series-s6e10 / Predicting Airline Satisfaction; metric=AUC; target=satisfaction; train699635/test299844; development559708.
- best_Public=user-reported0.96013 (31/39); Private unknown; scored CSV association not independently verified.
- 31/39 saved lock=LGB63 distance_profiles_frequency + Cat distance_target_encoding; weights0.75/0.25; rounds449/1810; seed42; final5fold average; XGB weight0.
- 39 source-probability challenger rejected globally. Saved SHA=b555860ce68cf599a93769687142b092ff3b49292b4257bd17cc5786cd46a37c (same31); user reported different hash. Unresolved: do not assert submitted files identical/different. Detail=reports/cpu_original_model_finalize_v1.json.
- 32/34 equal LGB seeds42/2026/3407: historical component delta+0.000096318; Cat blend fixed-weight+0.000054853 / inner-weight+0.000064737. Not evaluation of globally locked40.
- 40 prepared; execution/completion NOT reported. Three LGB seeds always equal; shared development inner split locks per-seed rounds, Cat raw/TE and coarse weight. Final5fold fixed fits; zero-weight families skipped; per-model checked checkpoints. Check status before any rerun.
- completed directions: distance TE -> fit-local profiles -> frequency -> LGB63; CatTE. Completed/not promoted: passenger interactions, delay recipe, distance representation, compound TE36; source prior35 mixed; source probability37/38 historical gain failed39 global lock.
- 30 complete (reports/cpu_capacity_blend_v1.json); stale queue flag corrected. Earlier reports can describe obsolete states; check stage/date/provenance.

## Constraints

- User runs Kaggle training; CPU first; no automatic training/GPU/submission. GPU requires dependency/device smoke test + budgeted pilot; no silent fallback. Pilot=convergence/runtime, not candidate elimination.
- Freeze finite candidate batch, feature definitions/splits/selection before fitting. Representations/rounds/weights selected inside current fit; outer fits fixed. Joint feature/model/stack selection nests entire batch.
- TE AND priors=label-independent5fold cross-fitting inside current fit; valid/test use fit labels only. Profiles/counts=fit predictors only; smoothing100 unless a new frozen experiment.
- Sealed excluded from development selection; no repeated sealed scoring. All competition rows may enter fixed final fitting. Reused development/outer results exploratory; no independent/zero-bias/Private-gain claim; no outer/Public tuning or averaged outer weights.
- Verify data/source/runtime/config/split/lock/prediction hashes. Missing/ambiguous/corrupt cache stops; no implicit refit. Save all candidate inner predictions and complete producer Outputs; logs/CSV cannot reconstruct OOF.
- Public OOF: audit base training partitions, sealed exposure, row alignment and meta-evaluation dependencies BEFORE blending. Meta-only nested CV != guaranteed fully nested pipeline.
- UI: verify exact target/edit URL; new notebook avoids stale imports/caches and concurrent Draft writes. Save & Run All for a reproducible saved producer.

## Ordered backlog

1. Complete40 if not already running/complete; inspect actual log/summary first. No extra seeds; fold averaging may absorb seed-diversity gain.
2. CPU audit public TFM OOF/test provenance/IDs/folds/training dependencies; decide valid use before blending; no downloaded-code execution.
3. CatBoost categorical rating view, then39 rating x {Class, Type of Travel, Customer Type} crosses; separate paired controls. Publication used GPU; CPU effect/runtime unknown.
4. Regularized logit LR stacking vs coarse weights; inner-only fitting/selection with fit-safe base predictions.
5. LGB63->127, then regularization, then lower learning rate as separate frozen comparisons;255 conditional.
6. Fit-local distance profile expansion: small fixed rating/delay mean/dispersion blocks.
7. Residual TE / expected-rating auxiliary predictions, individually nested/cross-fitted inside fit.
8. Budgeted GPU diversity: reduced-context TFM, then fixed RealMLP/TabM as resources allow; full-context A100 costs do not transfer to T4.
9. Frozen strong recipe5fold->10fold comparison, including cost and ensemble behavior.
10. Purged original-row augmentation + is_original, competition-only validation, source-rule/license/hash checks; independence unproven.
11. New compound-key/smoothing hypotheses only with rationale;36 already negative; no outer-driven key/threshold search.
12. Full-data refit vs fold average; rounds/procedure chosen inside inner; no arbitrary round multiplier.
13. Transductive unlabeled statistics only as a separate rule-checked evaluation protocol.

Items2-13=plans, not generated notebooks. Serial implementation; submit only at validated procedure milestones.

## Inputs / saved artifacts

- 40: notebooks/40_CPU_Seed_Average_Finalize.ipynb; ONLY competition Input; CPU/InternetOff; Save Version -> Save & Run All. RUN=/kaggle/working/s6e10_cpu_seed_average_finalize_v1; final=/kaggle/working/submission.csv. No original/OOF required.
- Competition: https://www.kaggle.com/competitions/playground-series-s6e10/data
- 13: https://www.kaggle.com/code/kukukucode/s6e10/output -> s6e10_cpu_catboost_complete_v1; verify complete saved Version, not just title.
- 16/19: https://www.kaggle.com/datasets/kukukucode/s6e10-te-oof-v2 ;32: https://www.kaggle.com/datasets/kukukucode/s6e10-seed-oof-32 -> s6e10_cpu_lgb_seed_average_v1.
- 29: S6E10-2 saved Version9=355745222;30 report Version10=355771067. Its partial working29 cache is not producer29.
- Original: https://www.kaggle.com/datasets/arseniyshutko/binary-aviation-satisfaction-129k ; data.csv129880rows; SHA2ad76465f6115f93d16121891a6b1235acb8007a4ab065cae0dc46b60ad116e3. Purge originals matching train/test predictors21/21 or20/21; retained121689. Predictor-dependent purge != independence proof. Review=reports/original_source_review.json (2026-10-07).
- Source37 Outputs: S6E10-2, s6e10_cpu_original_model_probability_v1; inspect requested saved Version/manifest before claiming availability. Never replace required OOF with submission CSV.

## Repo / authorization

- notebooks/=entrypoints; s6e10/=implementation; reports/=history; tests/=synthetic checks. build_notebooks.py embeds modules; regenerate on module edits; preserve matching Kaggle exports.
- Validation: .venv/Scripts/python.exe -m unittest discover -s tests -v; .venv/Scripts/python.exe build_notebooks.py --check. CI=CPU Ubuntu/Python3.12 + compileall. Last model change243 tests+CI passed; no real GPU verification.
- If temp ACL fails: TEMP/TMP -> ignored artifacts/test-tmp. Data/CSV/cache ignored; never commit.
- Git author=ku <243939890+kukukucode@users.noreply.github.com>; GitHub=kukukucode; no Codex/Co-authored-by. Ongoing code/test/push/PR/merge authorized; Issue only explicitly requested; avoid excessive PRs. No subagents unless requested.
- Japanese concise updates; owner-voice minimal README. User runs training unless newly authorized; no promised score/rank/runtime. Read ML_PLAYBOOK.md for cross-competition defaults; do not paste full history.

## New-chat prompt

Read HANDOFF.md and ML_PLAYBOOK.md in this repo. Check actual Notebook40 run status; do not rerun unchecked. Once40 is handled, continue with the public TFM prediction audit. Preserve evaluation/hash safeguards. Prepare/test/push implementation as needed; I execute Kaggle training.
