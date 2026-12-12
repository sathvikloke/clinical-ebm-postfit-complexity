# Diabetes A2: numerical issue closed, contribution conclusions unchanged

December 5, 2026, America/Chicago. Claude return: `8512135`. Codex numerical-impact plan/script: `45230aa`. This is the final interpretation of a saved-prediction sensitivity, not new model training or a manuscript.

## Finding

**Solving the original calibration objective more accurately does not change the previous scientific conclusions.** Across all 450 selected arm cells, AP, AUROC and standardized partial AUROC are exactly unchanged. Every raw score and every classification decision is unchanged. The largest absolute change in an overall arm's BCE is `8.5937923444e-12`; the largest change in a candidate-minus-comparator BCE contrast is `1.2739420630e-11`.

The original stationarity failure was real, but it did not explain the weak incremental performance of nested selection. No additional optimizer search or full model retraining is justified by this return.

All 1,685 formal A2 calibrators reach the stricter summed-gradient target of `1e-8`. The original 154 failures at `1e-5` remain part of the historical record. A2 is usable as a numerically converged, post-analysis sensitivity with a disclosed execution-order deviation; it does not retroactively make the original run protocol-compliant.

## What was actually checked

The analysis authenticated all 4,149 A2 payload files and the manifest/verification/completion chain, every consumed original prediction and source binding, and all original frozen analysis sources. It verified all 335 profile pairs for unchanged raw probabilities and row order, then joined labels only for the 450 prescribed selected arm cells. All 20,000 Diabetes patients and 1,832 events remain under the same membership rules and label-blind cohort cap.

The pre-join freeze is `c0fb069909c93025c5430343480f80934b74e9c640648f187ade128e753f6beb`, at `artifacts/public_selection_analysis/v8_diabetes_a2/FREEZE.json`. Its companion outcome-opening receipt records the subsequent A2 join. This ordering does not erase prior outcome exposure from the original analysis.

All 4,500 cell-metric pairs were computed for raw and calibrated scores, with the same five metrics as v8. Every original and A2 cell metric was checked against sklearn; the maximum discrepancy was `1.9984e-15`. All 200 original arm means reproduce the prior v8 tables within `1.1102e-16`. The analysis retains 200 original/A2 arm summaries, all 360 original/A2 prescribed contrasts and 72 relative-BCE comparison pairs. Complementary half-model metrics are averaged within fold, then folds and repeats equally. No probabilities were averaged into a new ensemble.

| Quantity | Largest absolute original-to-A2 change |
| --- | ---: |
| Saved calibrated probability, all 335 profiles | 4.2764219943e-8 |
| Selected cell BCE | 1.9473167523e-10 |
| Overall arm BCE | 8.5937923444e-12 |
| Candidate-minus-comparator BCE contrast | 1.2739420630e-11 |
| Overall arm Brier score | 1.5880630144e-12 |
| AP, AUROC, partial AUROC, every selected cell | 0 |
| Classification decisions, all 335 profiles | 0 changed |
| Selected alpha/profile, all 450 arm cells | 0 changed |

This asks about deterministic numerical sensitivity, not sampling uncertainty, so no new bootstrap or p-values were generated. The maximum per-observation BCE change is `6.4646917042e-8`; for Brier it is `3.2235284442e-8`. Each bounds the corresponding cell mean under any defined normalized nonnegative reweighting. Taking the maximum over cells also bounds the prescribed positive-weight aggregation; twice the bound covers an absolute candidate-minus-comparator loss contrast. These bounds are conservative numerical bounds, not confidence intervals or clinical utility estimates. Exact ranking metric equality here refers to the evaluated original rows; the loss bounds do not claim ranking invariance under every possible weighting.

## Consequence for the study

The full-training Diabetes primary remains exactly GLOBAL because both arms select the same profiles. The paired nested rule's calibrated BCE differences remain:

| Comparator | Full relative BCE difference | Half relative BCE difference |
| --- | ---: | ---: |
| GLOBAL | 0.000000% | +0.014661% |
| Matched legacy paired selector | 0.000000% | +0.010932% |
| Fixed additive EBM | −0.541499% | −0.524637% |
| pAUC-selected HGB | −1.752499% | −1.737464% |
| BCE-selected HGB | −1.700193% | −1.681741% |

Negative values mean lower candidate BCE. The full-training advantages over additive/HGB also belong to GLOBAL, so they are not evidence that attenuation or nesting caused an improvement. Half-training loss remains slightly adverse versus GLOBAL. These are results on a retrospective readmission task, not external OMI validation.

The earlier SMART and Arrhythmia comparisons are unaffected because no models or predictions from those datasets changed. The complete v8 assessment therefore stands: positive attenuation-versus-GLOBAL results on SMART and Arrhythmia, no established incremental benefit from nesting, exact conservative fallback on CTG and full Diabetes, and important simpler/stronger-baseline qualifications. There is no numerical reason to upgrade this into a generally superior new algorithm claim.

The useful conference direction remains a controlled empirical methods study of interaction attenuation, calibration and selection overhead, conditional on a clear distinction from existing work. The completed evidence answers the practical development question; it does not require an endless search for a winning architecture. It also does not by itself certify literature novelty or acceptance. The next scientific task is to settle that bounded contribution and its nearest-prior-work distinction, not another calibration or training campaign. Manuscript drafting remains deferred.

## Corrections to Claude's return

The original sealed package and return are preserved. This addendum supplies qualifications identified through a separate read-only Codex-agent review.

1. **Prefreeze real computation occurred.** Claude disclosed 38 real calibrators solved in memory before the producer freeze, followed by the complete formal run. Therefore report 1,685 formal solver invocations plus 38 disclosed preliminary invocations, with 1,685 unique identities. “None was solved twice” is accurate only within the formal ledger, not overall. Preliminary iteration counts were not retained; the reported 1,586 Newton steps cover the formal run. This violates the requested execution order and no-repeat requirement. Claude reports unchanged settings; the preliminary execution cannot be fully reconstructed from retained receipts. It does not justify discarding the authenticated final same-objective outputs, but strict prospective adherence cannot be claimed.
2. **The small loss rises are representable.** The 284 increases are 1–3 float64 ULPs: 236 one-ULP, 46 two-ULP and two three-ULP changes. They are not literally below representable precision. All fall within the specified rounding allowance while the gradient decreases; the largest uses about 12.05% of that allowance. The maximum increase is `1.3642420527e-12`. No solver-rule violation follows from these permitted small increases.
3. **Independence has a limited scope.** The checker independently reconstructs inputs and the Platt objective/gradient and avoids the new producer's solver/input/runner modules. It nevertheless shares legacy sigmoid-application, selector, BCE and threshold helpers with the producer. “Shares no producer code” overstates independence for those operations. The Codex outcome analysis additionally uses separate sklearn metric references.
4. **Label access must be described by use.** Both the producer input reader and checker load the full cohort label vector, then index the recorded training/calibration roles. The inspected execution code does not join evaluation predictions to outcomes or open the separate evaluation-label file. Say that no evaluation metrics or evaluation-label joins were performed and labels were used in recorded training roles, rather than literally saying no evaluation labels entered memory.
5. **The freeze covers producer sources.** The checker and packager were written after the producer freeze and their final hashes were bound in verification. All 11 frozen producer-source hashes still match. Formal solver receipts follow the freeze, and all 335 exported profiles bind the training-only freeze. This is not a freeze of every final checker/package component before execution.

These qualifications affect provenance claims; they do not create a new predictive gain or change the measured numerical-impact result. The formal optimizer run required no failures/retries, and its final coefficients satisfy the stated target. No further solves are assigned.

## Reproducible outputs

- [Summary and numerical bounds](summary.json)
- [Independent saved-table review and protocol qualifications](INDEPENDENT_REVIEW.md)
- [All arm metric pairs](arm_metrics.csv), [all contrast pairs](contrasts.csv), [relative BCE pairs](relative_bce.csv)
- [All cell metric pairs](cell_metrics.csv), [profile changes](profile_changes.csv), [per-cell loss bounds](loss_change_bounds.csv)
- [Analysis plan](../../superpowers/plans/2026-12-05-codex-diabetes-a2-numerical-impact.md)
- [Original v8 interpretation](../public_selection_analysis_v8/CODEX_ANALYSIS.md)

Patient-level artifacts remain local. No new model/calibrator fit, model inference, resampling, push or manuscript was performed by this analysis.
