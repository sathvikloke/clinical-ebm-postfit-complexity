# Codex descriptive selection diagnostic — December 1, 2026

This is a post-result diagnostic of already inspected v6 aggregate results, not a preregistered confirmation or a new model experiment. It uses only `docs/results/smart_recipe_shrinkage_v6/selected_alpha.csv`. The v6 point estimates and narrative reversal were known before specification. No patient rows, prediction arrays, model checkpoints, inference or new fits are inputs.

Question: does the adverse half-training RAW_ADAPT result coincide with selecting an alpha that differs from the lowest observed outer-fold BCE among the five already evaluated profiles? Describe full and half contexts without selecting a new method or threshold.

Validate 45 unique contexts (15 full, 30 half), all five finite training and outer calibrated BCE columns, grid membership, recorded RAW_ADAPT training-minimum choice (smallest alpha within 1e-12), and recorded descriptive outer minimum. Preserve source SHA256.

For each context retain selected alpha, observed outer-best alpha, GLOBAL loss at alpha 1, selected loss, minimum observed outer loss, selected-minus-GLOBAL difference, selected-minus-outer-minimum regret, GLOBAL-minus-outer-minimum headroom, and apparent training-control gain GLOBAL minus selected. A hindsight outer minimum is an optimistically selected diagnostic bound, not an achievable validated method. Never promote its setting into a deployed or proposed selector from this analysis.

Report means by family and by original repeat: half contexts are averaged within repeat/fold before folds are equally weighted. Report selector distributions; exact/tolerance agreement with the observed outer minimum; baseline outer-minimum frequency; selected versus baseline harm/tie/benefit counts; selected alpha below/above observed best; and descriptive Spearman rank association between selected and observed-best alpha when both vary. No p-values, new resampling, population intervals, multiplicity claims or treating contexts as independent patients.

Compare full and half summaries descriptively. Differences may reflect validation selection noise, different fitted functions, calibration, subset composition, limited outer-event counts, or reused development data. They do not prove the mechanism of the reversal or establish a universal data-size effect. Verify the identity: selected-minus-GLOBAL = regret - headroom. Reconcile the mean selected-minus-GLOBAL with the completed v6 report. Retain all contexts regardless of direction.

Codex owns this statistical diagnostic and its interpretation. Claude's synthetic prototype and unexecuted real-data comparator remain separate.
