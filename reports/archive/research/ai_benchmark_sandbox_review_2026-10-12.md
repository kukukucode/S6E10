# AI Benchmark Sandbox review — 2026-10-12 JST

At the user's request, used the [Kaggle home-page AI Benchmark Sandbox](https://www.kaggle.com/) once. The visible model labels were Gemini 3.8 Flash and Claude Sonnet 5.5. Both completed answers to the same hypothetical experiment-design prompt: roughly700k synthetic airline-satisfaction rows, AUC, strong LGB/Cat control, ongoing TabM comparison, a few T4 hours, fit-local nested validation and two final submissions. No data files, private source, credentials, unpublished score tables or saved artifacts were sent. Full prompt/answers and screenshot are stored locally, outside Git. No Benchmark Task was created or published.

These are unverified model-generated suggestions, not measured competition evidence. No suggested recipe is frozen or adopted by this review.

| Suggestion | Assessment and next condition |
|---|---|
| Rating summaries: row mean/min/std/counts | A finite row-wise block is distinct from the rejected exact-distance group expansion in50/51. Potential low-cost later paired ablation; specify missing/zero semantics and full recipe before fitting. Neither model's invented AUC threshold or runtime estimate is accepted as measured. |
| Context target encoding / hashed rating profiles | Partly overlaps existing category crosses and distance TE. Any new supervised representation needs training-row cross-fitting with a cross-fit-local prior, including within local round tuning; merely excluding outer rows is insufficient. |
| ResNet | Another neural model; defer until complete53/54 results. TabM already tests a neural family, so a family label alone does not establish incremental diversity. |
| Spline GAM / restricted pairwise logistic model | A distinct low-order hypothesis, potentially worth a separately frozen resource pilot and nested contribution comparison if needed after54. Choosing pair terms or stacking requires every prediction dependency to exclude its meta-held rows. |
| TabM-logit residual GBDT | Conditional, expensive and substantially more nested fitting. OOF logits alone do not ensure the GBDT's inner validation labels were excluded from logits on its training rows; nested base dependencies must also be excluded. No immediate implementation. |

The Gemini answer proposed an outer-selected post-hoc equal blend, comparing a deeper baseline after observing results, and Brier/calibration analysis on unlabeled test predictions. These do not meet the requested protocol. Brier/calibration requires labels; test diversity remains label-free diagnostics. Probability thresholds0.1/0.9 are not necessarily deciles.

Both answers gave heuristic noise or significance thresholds. Five overlapping training folds and adaptive reuse of development do not become independent evidence through a paired t-test, Bonferroni rule, a new random fold seed, or a seed-noise multiplier. Keep the complete trial history and the exploratory caveat. No sealed scoring was performed or newly authorized by a model's suggestion.

Next action remains audited53/54 and the already-frozen inner weight procedure. Assess final deployment separately if warranted. Preserve the verified best Public0.96013; compare two validated candidates using provenance, performance and actual final-test prediction differences. Correlation or maximal disagreement alone is not a selection objective.
