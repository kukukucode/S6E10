# AI Benchmark Sandbox debate — 2026-10-14 JST

At the user's request, completed three rounds in the [Kaggle home-page AI Benchmark Sandbox](https://www.kaggle.com/). The visible model labels were **Gemini 3.8 Flash** and **Claude Sonnet 5.5**. Both answered each round; the second and third prompts relayed their proposals and methodological objections for revision. This was a mediated debate, not autonomous communication between models. Full prompts, visible response snapshots and a screenshot are preserved locally outside Git. No data files, private source, credentials or row-level predictions were uploaded; the prompts contained a concise procedure/result summary. No Benchmark Task was created or published.

**Outcome: discussion only. No new training, frozen experiment plan, submission or final-slot change.** Model suggestions are unverified hypotheses. Current audited Public best remains **0.96035**; the two selected submissions remain stage56 Version2 and the earlier Version18.

## Ranked hypotheses after criticism

| Priority | Candidate | Why it may help | Conditions and limitations |
|---|---|---|---|
| 1 | Change only TabM model RNG across the five deployment members | Initialization, dropout and minibatch trajectories may retain shared variation beyond the existing different fit subsets and 32 heads. Both models retained this as their first hypothesis after three rounds. | Preserve feature/TE seeds, partitions, architecture and the applicable producer-local lock. One predeclared schedule, no seed shopping. At least five new NN fits for a bounded diagnostic when all common artifacts are valid; the complete nested selection procedure costs more. Marginal benefit may be negligible because bagging and 32 heads already reduce variance. |
| 2 | One compact row-wise rating-summary block in one model family | A fixed mean/dispersion/extreme-count block supplies cross-column structure and differs from the failed 45-feature distance-group block. | Specify all 13 columns, zero/NaN/all-missing semantics, exact formulas and one receiving family before fitting. Keep any learned transforms fit-local. The models disagreed about the receiving family; this is unresolved, not an implemented recipe. |
| 3 | A materially new XGB recipe, only with a specific hypothesis | A changed capacity or regularization procedure might contribute conditionally to the present NN/core blend. | Historical XGB and distance TE already existed, and stage31 selected zero final XGB weight. A family name alone is not new evidence. Legacy artifacts cannot be spliced into the current producer without complete dependency checks. Defer. |

Fine weight searches, another unrestricted stacker, and query-population rank blending are lower priority. The existing logit-LR comparison was negative. A held weight-surface plot can diagnose sensitivity, but cannot select new production weights. Low test correlation or large disagreement does not establish complementary correctness.

## What was challenged and corrected

The source confirms `torch.manual_seed(config.seed)` and the minibatch generator use model seed42 for each current member. Feature/TE seeds already vary by member (`42+i`), and fitted bins and training subsets differ. A reseeding experiment must decouple **model RNG** from this existing preprocessing variation. The current production configuration accepts seed42 only; this report does not implement an alternate schedule or change that contract.

Initial suggestions confused unchanged deployment model count with zero experiment cost, invented runtime estimates, and used held gains or a single control comparison as significance/non-inferiority evidence. These were challenged. The models withdrew their zero-cost, undefined fit-count and control-spread claims. Their proposed member-variation stopping threshold is still unsuitable as a noise estimate: the members share held rows and overlapping training data. No such threshold is accepted here.

The later answers corrected their conflation of calibration and outer evaluation, but their explanations still require an explicit implementation-level plan. GPU nondeterminism remains; neither changing a seed nor checking hardware alone proves cache compatibility. Gemini mentioned attention kernels without evidence; the current recipe's nondeterminism must not be attributed to that unverified mechanism.

## Fixed-lock diagnostic versus an adoptable procedure

An illustrative **diagnostic**, not a frozen plan, would compare the audited stage55 development producer against one different model-RNG schedule, for example `9001..9005`. Use stage55's own epoch38 and blend lock, its original five fit subsets and feature seeds, and the same 111,942 held rows excluded from every fit and tuning dependency. Model initialization, dropout and batch RNG would change together; everything else would stay fixed. Its purpose is to inspect whether a mechanism remains after five-member averaging. Minimum incremental fitting is five NN models only if exact common control/tree artifacts can be checked; this is not a runtime estimate or a guaranteed reuse path. Runtime/source differences must be explicit, and incompatible fitting caches must never be silently imported.

**Do not transplant stage56's epoch21 or its final models into this diagnostic.** Stage56's calibration used development-inner labels, and its final fits used the full training pool through five 80% member partitions. Predictions on those training rows cannot be treated as a held selection set.

Stage55's held comparison is exploratory because development has been inspected adaptively. A positive diagnostic cannot justify adopting a schedule from that held score. One schedule and one comparison limit search; an uninformative result can end that resource investigation without declaring the hypothesis statistically disproved. Do not continue reseeding until the held score improves. Positive diagnostics only motivate a separately specified selection procedure.

An **adoptable procedure** needs a finite candidate/control plan whose calibration-selection rows are excluded from every contributing member's preprocessing, TE prior, model fit and round/epoch tuning. Compare the actual five-member averages on those calibration rows, make any selection there under a predeclared policy threshold, and lock it before outer work. Re-running epoch/weight rules within these scopes tests a retuned procedure, rather than the fixed-lock mechanism diagnostic. Account for tuning, both arms and subsequent member fits when budgeting; five diagnostic fits are not the cost of this complete experiment. Exact cache reuse needs data/source/config/runtime/partition/preprocessing/tuning/lock/prediction checks, with intentional differences recorded.

No threshold, seed schedule, receiving family or experiment is frozen by this review. A prospective policy threshold is an engineering choice, not an estimated statistical noise floor. New splits, overlapping-fold signs and bootstrap intervals on saved OOF do not erase historical adaptive selection bias. Former sealed rows remain fitting-only, not a newly authorized evaluation source.

## Evidence supporting the discussion, not new measurements

- [Stage54](../../results/tabm_shared_core_result_v1.json): TabM contribution improved all five development outer folds; pooled selected delta approximately **+0.000352**.
- [Stage55](../../results/tabm_fold_average_development_result_v1.json): paired five-member mean delta **+0.00022965367815097615** on the same 111,942 held rows. Individual member gains are not five independent confirmations.
- [Stage56 submission](../../results/tabm_fold_average_submission_result_v1.json): actual audited Public **0.96035**, versus older different procedure **0.96013**. This whole-procedure difference does not isolate the effect of TabM, and Private is unknown.

Strictly monotone transformations preserve one model's ranking; they can change the ordering of a blend. AUC alone does not measure probability calibration, and calibration of one model does not by itself improve its AUC. Query-population rank transforms and fit-only reference transforms have different dependencies; transformation before versus after member averaging also changes the procedure. These observations motivate care, not automatic adoption of rank blending.

Recommendation: if further experiments are requested, first specify a bounded model-RNG diagnostic and measured budget; retain compact row-wise summaries as the next distinct hypothesis. Preserve the current scored submission and two final choices throughout. Do not tune from Public or describe Sandbox consensus as empirical improvement.
