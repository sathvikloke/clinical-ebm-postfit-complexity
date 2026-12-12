# Independent numerical review of the frozen v8 analysis

**Verdict: PASS within the numerical-review scope below.** All four lanes are complete. The independent calculation found no aggregation, contrast, reported-range, primary-registry, source-point, or narrative-table discrepancy above the predeclared `1e-10` numerical tolerance. This verdict does **not** upgrade Diabetes's failed calibration gate.

The reviewer was a separate Codex agent using independently written Python arithmetic with NumPy, pandas, and scikit-learn references. It did not import the v8 producer or final-analysis implementation. This is an AI review, not human or institutionally independent review, and it was not blinded to the project context. No model or calibrator was fitted, no model inference was performed, and no original predictions, thresholds, selections, splits, or training files were modified.

## Freeze and source binding

The four completion receipts bind the analysis to SHA256 `d973c12963bef5e693796c76384410f8ae0db1d80b4bb8445011b99af773402a`. The protocol/code commit was `e926db5`; the review took place after the recorded outcome opening. The aggregate JSON records the completion and saved-draw SHA256 identities for each lane. Sampled source prediction hashes matched their frozen arm-reference records before metrics were recomputed.

## Checked evidence

There were **42,786 numerical/registry checks**, plus **512 narrative-table, reported-value and source-alias checks**. These are counts of finite assertions, not counts of independent statistical evidence. The largest observed numerical discrepancy was **9.9920072216264089e-16**, attributable to floating-point representation; there were **zero failed assertions**.

| Lane | Logical cells | Rows | Events | Groups | Arm summaries | Contrasts | Relative BCE summaries | Qualification |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| smart_transport | 27 | 3287 | 209 | 3287 | 90 | 150 | 30 | verified |
| ctg | 450 | 2126 | 471 | 2112 | 200 | 360 | 72 | verified |
| arrhythmia | 450 | 430 | 185 | 430 | 200 | 360 | 72 | verified |
| diabetes | 450 | 20000 | 1832 | 20000 | 200 | 360 | 72 | as_executed_numerical_gate_failed |

The full matrix contains **1,377 logical cells, 13,770 cell-metric values, 690 arm summaries, 1,230 contrast summaries, and 246 relative-BCE summaries**. All required arms, views, repeats, families, and fixed contrasts were retained. The checks independently reconstructed:

- Every cell-to-fold/complementary-half-to-repeat-to-overall metric mean, without averaging model probabilities or treating repeated evaluations as additional patients.
- All 2,070 repeat metrics, all 690 arm summaries, all 1,230 contrast point values and repeat differences, and the corresponding favorable-repeat counts.
- Every relative-BCE value using the ratio of the candidate and comparator mean metrics, with the frozen candidate-minus-comparator sign.
- Policy rates from each cell's confusion counts and support, all 345 policy summaries, and all 615 policy contrasts.
- All 540 half-minus-full contrasts using the paired contrast differences.
- All 3,666 reported range/count/status combinations, deriving the linear 2.5% and 97.5% quantiles from the correctly keyed saved draws and the prescribed equal-repeat aggregation. Every reported range had 10,000 valid draws; no undefined draws were silently redrawn.
- The exact frozen primary registry: SMART full NEST_CAL_MIN versus GLOBAL; public full NEST_CAL_PAIRED versus GLOBAL; calibrated BCE throughout.

For a direct source check, the reviewer selected the first sorted full context in each lane and recomputed candidate, GLOBAL, additive-baseline, and HGB-baseline metrics: **16 source cells, both raw and calibrated views, all five metrics**. These checks used the saved original prediction files, exact row-key label alignment, and independent scikit-learn AP, standardized pAUC at FPR 0.10, AUROC, clipped natural-log loss and Brier calculations. The review also recomputed fixed-cutoff policy membership and confusion counts for these cells. Source row/event/group counts were independently checked for all four datasets. No patient-level rows are included in these tracked review files.

## Narrative and labeling review

Every numeric value in all eight Markdown tables in `CODEX_ANALYSIS.md` was checked against the independently verified aggregate tables or original aggregate cost receipts. Additional checks covered raw-BCE and additive-comparator values in the prose and the claimed identical-source aliases. SMART's NEST_CAL_MIN and LEGACY_CAL_MIN share their prediction path/hash, raw/calibrated digests and cutoff in all three contexts. CTG and Diabetes's full NEST_CAL_PAIRED aliases likewise equal GLOBAL across their 15 full contexts. These exact identities support the report's structural-zero interpretation.

No unsupported quantitative or clinical-benefit assertion was found in the reviewed interpretation. The report retains null/adverse findings, distinguishes the improvement over GLOBAL from the absence of demonstrated incremental nested-selection benefit, distinguishes probability loss from calibration/clinical utility, and does not treat retrospective fixed-prediction ranges as prospective replication or population confidence intervals. Publication suitability remains the root analyst's explicitly conditional judgment; this numerical verdict does not certify novelty or acceptance.

A labeling caveat was identified and resolved by documentation: `selector_frequency.csv` and `half_agreement.csv` have dataset identifiers but lack an `evidence_status` column. `tables/README.md` now explicitly assigns **every Diabetes row**, including these descriptive tables, the lane-wide `as_executed_numerical_gate_failed` qualification. Every performance-comparison table carries the explicit status. The reviewer did not change frozen CSVs.

## Limits and remaining scientific qualification

The review independently recomputed all aggregation and reported quantiles from saved draw arrays; it did **not** independently regenerate all 10,000 group reweightings. Actual source-array metric checks covered 16 cells, not all 1,377. The main analysis's separate all-cell and first-three-weighted-draw verification is outside this independent check's claim. This review does not re-audit source clinical adjudication, original model fitting, cross-validation construction, literature novelty, or the separate training-only Diabetes gradient reconstruction.

SMART, CTG and Arrhythmia sample counts refer to released records, with exact-original-vector grouping rather than verified unique people. Diabetes uses the recorded one-eligible-encounter-per-patient rule and label-blind cap; numeric-ID selection is not asserted to be chronological. SMART's repeated use of the same geographic cohort does not create additional independent patients or erase prior outcome exposure.

**Diabetes remains numerical-gate-failed and as executed.** Arithmetic agreement for its original predictions does not establish their numerical robustness under the intended calibration objective. The planned bounded calibration-only sensitivity can assess that separate question while retaining the original run. Nothing in this verdict licenses replacing it silently or claiming clean independent OMI replication from these different endpoints.

Machine-readable evidence and source hashes: [independent_numerical_review.json](independent_numerical_review.json).
