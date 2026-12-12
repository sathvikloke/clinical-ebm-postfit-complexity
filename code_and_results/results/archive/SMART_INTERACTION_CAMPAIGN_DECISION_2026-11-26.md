# Codex decision: execute the sparse-interaction campaign

The completed contribution audit supports a focused new experiment on sparse, reproducible ECG interaction selection. It does **not** establish a positive contribution. The original ACS pairing and SMART reciprocal recipes remain closed with their unfavorable results preserved.

The new question is whether frequency aggregation improves a ten-pair EBM over ordinary FAST and a resampling-matched mean-rank selector, with additive EBM, three random-pair controls, and native-missing compact/full histogram boosting as comparators. The rationale is the observed development gap between the previous compact spline model and stronger tree models, together with the need to distinguish better additive fitting, interaction capacity, resampling, and pair-selection effects.

This is an adaptation and application-specific methods study. GA2M, FAST interaction detection, and stability selection are established. A sparse representation may support later expert inspection; this experiment does not measure clinician understanding, patient benefit, reduced electrodes, home monitoring, or fewer visits. All twelve leads remain represented. Full-feature meanings that were not verified will not receive invented physiological explanations.

## Frozen scope

The [master prompt](../superpowers/plans/2026-11-26-claude-sparse-interaction-campaign.md) and `configs/smart_interactions_v1.json` prescribe:

- 135 primary outer evaluations: nine arms across fifteen existing outer partitions.
- 60 complexity evaluations: FAST and frequency selection at five and twenty pairs.
- 150 complementary-half evaluations: five fixed-recipe arms across both halves of every outer-training partition.
- Nine longer-training diagnostic evaluations; these cannot replace the primary recipe.
- Raw/calibrated metrics, synthetic missing-measurement stress, pair/prediction reproducibility, and measured resource costs.
- 27 full-derivation models and 27 external prediction exports after all development requirements and freezes, irrespective of score direction.

The 354 development cells involve nested work. The conservative request ceiling is 4,188 learner fits plus 3,198 screening fits, or 7,386 before permitted retries; exact-context reuse can reduce physical executions. One coordinator, at most four single-threaded workers, and a 96-hour cumulative active-execution cap bound the work. Reaching the cap produces a partial package, never a false completion receipt. These are assigned computations, not completed results.

## Important design corrections

Two focused read-only specification reviews checked implementation feasibility and scientific coherence. They did not audit new results because no new result exists yet. Their actionable findings were resolved before dispatch:

1. The historical config's full-feature field is descriptive text, not a list. The new contract binds the exact 74/25 lists in the existing feature manifest and its byte hash.
2. The private sigmoid calibrator is pinned to scikit-learn 1.6.1, its installed source must be hashed, and its effective slope is explicitly `-a_`.
3. Empty subsampling strata contribute zero groups.
4. Calibration clipping saturation is retained in exact prediction reconstruction; affine score interpretation applies away from clipping bounds.

The historical HGB grid had four candidates, not twelve. Fresh native-missing HGB models use common explicit logit calibration. Historical HGB/GAM predictions remain contextual references because their preprocessing/calibration paths differ. Every supervised selector is refitted within each inner and calibration training partition. Complementary halves use fixed recipes rather than hyperparameters selected using both halves' outcomes.

## Evaluation ownership and exposure

Claude implements, trains, computes only prescribed development point summaries, verifies, and exports. Codex owns external outcomes, uncertainty estimates, interpretation, and the contribution decision. The [analysis contract](../../configs/smart_interactions_analysis_v1.json) fixes the primary family before campaign outcomes. It uses paired cluster bootstrap intervals conditional on the fitted models; these are not exact finite-sample guarantees and do not include full training uncertainty.

BI-1 remains disclosed: a prior source-header range request had unlogged actual response size, and a public notebook preview exposed approximately five external rows, with outcome visibility unknown. No project-specific external performance is documented, but the dataset cannot be described as wholly untouched. True patient/site identifiers are unavailable; exact-vector grouping does not prove patient independence. The final population retains all released external rows, with a separate prespecified exact-overlap sensitivity analysis.

The review covered the actual completed audit: 207 counted primary full-text extractions, 68 second-reader-checked counted papers, and corrected absence claims. Those counts do not imply 207 studies directly support this candidate. No further broad review is assigned before training. A methods contribution, narrower finding, or closure of this recipe will depend on the returned evidence. IEEE BIBM remains primary; manuscript drafting and a journal extension remain deferred.
