# Frozen saved-prediction analysis of the v10 ridge head

Date: December 6, 2026. Owner: Codex. This specification is fixed before the first new ridge outcome join. These tasks, historical predictions and their results have already been inspected. This is an exploratory extension, not a new prospective test. Claude's execution is complete. No model fitting, inference, selection, recalibration, threshold choice or training-data change is authorized by this analysis.

## Question and finite comparisons

Does training-selected ridge regularization improve the unrestricted two-component head, and is the resulting procedure competitive with the inherited selected scalar profile? These are the two primary procedure comparisons. Improvement against an unrestricted head is distinct from improvement against the selected scalar, GLOBAL, additive EBM or boosted trees.

The immutable input manifest is `docs/results/regularized_head_v10/ANALYSIS_INPUTS.json`. There are 183 ridge contexts, including 69 new predictions and 114 exact aliases of the unrestricted head when the training-only rule selected lambda zero. An alias remains a required ridge context. It is not a new model fit, independent sample or new dataset.

The executable registry is `configs/regularized_head_analysis_v10.json`. It contains 1,824 logical arm/context cells over SMART transport, CTG, Arrhythmia, Diabetes and SMART development. Transport has three full-training contexts; every other block has 15 full and 30 complementary-half contexts. The two primary references are FREE_MI and EXACT_NEST_CAL_MIN for SMART or EXACT_NEST_CAL_PAIRED for the public tasks. Contextual references are exact alpha one, historical GLOBAL, separately trained additive EBM, ranking-selected boosted trees, BCE-selected boosted trees where available and the historical nested scalar selector. Diabetes A2 companions remain separately named sensitivity controls. They do not replace the original Diabetes controls.

No best result will be selected across datasets or training amounts. There are nine block/training-amount settings, 18 primary comparisons and 36 primary rows when absolute BCE and relative BCE are counted separately. The other fixed contrasts remain descriptive. Four different prediction tasks must not be described as four validations of the OMI endpoint. SMART development and transport are related blocks of one OMI study.

## Estimators and uncertainty

The metric order is standardized partial AUROC at FPR <= 0.10, average precision, AUROC, probability BCE and Brier score. BCE uses the historical probability convention with clipping to [1e-15, 1-1e-15]. Stable-logit BCE is a separately labeled sensitivity wherever selected arms have saved logits. It neither replaces the primary metric nor triggers a new analysis choice.

For each repeat, public and SMART-development full-training metrics are equally averaged over five folds. Complementary-half metrics are first averaged within each fold, then equally across five folds. The final point estimate is the equal mean over repeats 2027, 2028 and 2029. SMART transport uses its single evaluation cohort for each of three repeats. Rates use the same metric-first aggregation, not pooled confusion counts. The saved training-derived threshold is retained for sensitivity, specificity, PPV, NPV and flagged fraction. No threshold is chosen from evaluation outcomes.

Differences are candidate minus reference. Relative BCE is 100 times the difference of the final means divided by the reference mean, not the average of per-cell percentages. Half-minus-full differences of the same contrast are reported within blocks having both training amounts. No effect is pooled across tasks, no p-values are generated and no equivalence or noninferiority margin is invented.

Use 10,000 unstratified group reweightings, RNG seed 20261205 and chunks of 128. The globally sorted complete group universe, including its row order, is retained from v9. All models, folds, halves and repeats within a block share each draw's multiplicities. Group definitions remain the inherited ones: repeated-patient grouping where identified in Diabetes, and exact-predictor-vector grouping elsewhere, which is not proof of patient independence. Separate blocks reuse the specified seed but are not pooled into joint inference.

Each range uses the linear 2.5th and 97.5th percentiles of defined differences. At least 9,900 of the 10,000 draws must be defined. Report all invalid counts and indices; do not redraw, impute or use nanmean to create a partial aggregate. These are descriptive pointwise 95% group-reweighting ranges conditional on saved models, splits and choices. They do not measure variation from retraining, account for the entire adaptive research history, establish clinical benefit, or constitute simultaneous confirmatory intervals across the matrix.

Only ridge bootstrap arrays are newly computed. Authenticated historical v9 arrays are reused, with an exact match of the entire multiplicity-stream SHA256 required before combining them. Retain the original metric and policy ordering. Independent point and first-three-draw replay against sklearn/direct confusion counts checks the merged results for all retained arms. This efficient reuse must yield the same paired estimator as recomputing every fixed arm.

## Freeze, alignment and checks

Before outcome evaluation, save the complete configuration, all input and historical-array hashes, analysis-source hashes, environment and a passing synthetic-test receipt in `artifacts/regularized_head_analysis/v10/ANALYSIS_FREEZE.json`. Record each block's first outcome opening. Preserve failed attempts and amendments rather than overwriting chronology. Completed blocks must not be rerun without a documented reason.

Align predictions by exact row-key identity and expected evaluation membership. Do not infer row order from probabilities. Reject duplicates, missing/extra rows, inconsistent group universes, nonbinary labels, invalid logits/probabilities, mismatched policies, altered inputs or incomplete family/repeat/arm coverage. Check zero-lambda aliases against FREE_MI at the probability, logit and decision level. All source artifacts remain unchanged and patient-level material stays private under ignored artifacts paths.

The second pass must independently review implementation, recompute representative and aggregate quantities from frozen sources, verify the complete primary matrix, check direction/relative-denominator conventions, and reconcile every manuscript-facing number. Aggregate results can be tracked. A passing implementation audit is not evidence of scientific superiority.

## Producer deviation and interpretation rules

The original post-export verification exceeded the zero-real-refit contract. The correction documents 4,600 reviewer optimizer starts and 13,800 Newton-polish linear solves, separate from 4,461 producer starts. Do not retrospectively authorize those verification fits or erase their receipt. The corrected no-fit check supports preservation of frozen F0/F1, coefficients, selections and exports. No pre-review byte digest existed for the 69 new exports; recomputation from frozen coefficients and recovered execution evidence supports their integrity but cannot manufacture that missing historical measurement.

All adverse, favorable and null outcomes remain. Historical loss/score-transfer diagnostics are descriptive and cannot prove that a scale shift caused a failure. Ridge comparisons change a complete, training-selected regularization procedure. The final decision will distinguish improvement over FREE_MI, competitiveness with selected scalar and alternatives, and the practical reason readers would use the evidence. Any termwise follow-up requires its own finite Claude contract and execution; it is not silently added to this analysis.
