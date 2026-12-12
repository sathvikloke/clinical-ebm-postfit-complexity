# Independent SMART v6 numerical review — November 30, 2026

**PASS within the specified saved-array numerical scope.** The independent verification command completed with exit code 0 and no failed checks. The largest absolute discrepancy was **6.420645265459157e−16**, below the prespecified **1e−10** tolerance. This reviewer did not write the analysis implementation and received no narrative verdict before performing the checks. This is an independent implementation check on the same inspected development records, not independent cohort validation.

The review binds Claude source package commit `36bb27d`, Codex analysis commit `4bf4fb4`, and analysis freeze SHA256 `8da540f8bd99fee54e143d16cbd6d9259eea8a0b820635e1e2af33dd11225ba1`. The completed output was present before numerical verification. The 11 frozen analysis-source hashes, nine frozen package hashes, configuration and original group/split hashes matched. Per-context prediction/label/scoring receipts and all 90 control-prediction hashes matched. These checks authenticate saved bytes; they do not independently replay fitting or prove historical data-access behavior.

The review used a separately written read-only parser, with no imports or calls to the project analysis loader, arithmetic engine, producer checker, model-fitting code or model-loading functions. It read only saved prediction/label arrays, group/split manifests and receipts locally. It did not run training, inference or external evaluation. Only aggregate review evidence was written.

Each evaluation retained its original global row indices. The reference reconstructed all 270 arm cells and 225 fixed-alpha profiles across 45 contexts and verified 4,026 original records, 210 events and 4,023 exact-vector groups. It recomputed each fold separately, averaged the two half-training metric values within each fold, then equally averaged five folds and three repeats. Undefined values were never dropped from those means. The 45 native arm mappings were independently reconstructed from the frozen three-fold training losses and the prescribed tie/one-SE arithmetic.

Weighted reference metrics were scikit-learn standardized ROC AUC at `max_fpr=0.10`, average precision, ROC AUC, log loss with the specified probability clipping, and Brier score. Policies used direct weighted TP/FP/TN/FN arithmetic at the exact saved cutoff. NumPy `default_rng(2026113006)` replayed all 10,000 global group draws, sampling 4,023 sorted group identities with replacement per draw and assigning each group multiplicity to all its original rows. The full little-endian int32 row-weight checksum matched `4002a1aae082631b4ea560a3f5375bf6cd3b219fdf216f394e8f59d212aea31e`.

All five designated draws—**0, 127, 128, 4999 and 9999**—were recomputed from saved predictions across all 270 cells. These include both sides of the first 128-draw chunk boundary and the final draw. Their 13,500 underlying metric values and 6,750 underlying policy values yielded 1,800 repeated-fold metric comparisons and 900 policy comparisons against the saved private draw arrays. Maximum metric discrepancy was 2.220446049250313e−16; every policy comparison was exact. The other 9,995 metric/policy draws were not independently recomputed from prediction rows: all their saved aggregate values were used to reconstruct the reported bands, and their shared weight stream was replayed completely.

| Check | Coverage | Maximum absolute discrepancy |
|---|---:|---:|
| Original metrics versus analysis table | 2,700 arm + 2,250 profile values | 0 |
| Original metrics versus producer tables | 4,950 values | 5.551115123125783e−17 |
| Original policy counts/rates/cutoffs | 495 cells; 1,980 counts, 2,475 rates, 495 cutoffs | 0 |
| Designated-draw repeated-fold metrics | 1,800 values | 2.220446049250313e−16 |
| Designated-draw repeated-fold policy rates | 900 values | 0 |
| Complete summary point estimates | 448 band points + 360 repeat points | 6.420645265459157e−16 |
| Complete band endpoints from private draws | 896 endpoints | 0 |

The complete identity matrices were checked for duplicates, missing and unexpected rows: **200 metric-contrast bands, 120 absolute-arm bands, 100 policy-contrast bands, 20 paired training-amount interaction bands, eight relative-BCE outputs and 360 repeat points**. Every band has 10,000 defined draws and zero undefined draws. Linear 2.5th/97.5th percentiles, the minimum-9,900-valid-draw rule, validity counts, status strings and all 448 interval labels matched. Relative BCE is the ratio of the declared overall means, `(GLOBAL − candidate)/GLOBAL`, recalculated within every shared draw; it is not a mean of per-fold ratios. Interactions retain the same draw index for `(half candidate − half GLOBAL) − (full candidate − full GLOBAL)`.

**The primary full-training result is exactly zero.** RAW_1SE_BASELINE equals GLOBAL in every one of the 15 full contexts on row order, labels, raw and calibrated arrays, decisions and exact cutoff. All 10,000 saved full-training metric/policy draw arrays also agree exactly. The ten full-arm metric contrasts across both views have point and band endpoints exactly zero. The primary relative-BCE JSON agrees with its table row. This is an alias identity, not an assertion of population equivalence.

Calibrated BCE differences below are candidate minus GLOBAL, so negative values are favorable. These values independently reproduce the central numerical result.

| Training lane | Candidate | BCE difference | Descriptive reweighting band |
|---|---|---:|---:|
| full | RAW_1SE_BASELINE | +0.0000000000 | [+0.0000000000, +0.0000000000] |
| full | RAW_ADAPT | -0.0009178608 | [-0.0020336563, +0.0001906589] |
| half | RAW_1SE_BASELINE | -0.0000251245 | [-0.0001181330, +0.0000684094] |
| half | RAW_ADAPT | +0.0014988364 | [+0.0006729056, +0.0023224894] |

All eight relative-BCE outputs are retained below as percentages. Positive values mean lower candidate BCE. The JSON receipt retains full precision.

| Lane | Candidate | View | Relative reduction | Descriptive band |
|---|---|---|---:|---:|
| full | RAW_1SE_BASELINE | raw | +0.000000% | [+0.000000%, +0.000000%] |
| full | RAW_ADAPT | raw | -0.032219% | [-1.490989%, +1.372787%] |
| full | RAW_1SE_BASELINE | calibrated | +0.000000% | [+0.000000%, +0.000000%] |
| full | RAW_ADAPT | calibrated | +0.723054% | [-0.152691%, +1.603904%] |
| half | RAW_1SE_BASELINE | raw | -0.032359% | [-0.133053%, +0.063555%] |
| half | RAW_ADAPT | raw | -0.698584% | [-1.398707%, -0.007422%] |
| half | RAW_1SE_BASELINE | calibrated | +0.018923% | [-0.051860%, +0.089099%] |
| half | RAW_ADAPT | calibrated | -1.128855% | [-1.813127%, -0.487625%] |

RAW_ADAPT’s calibrated paired half-minus-full BCE interaction is +0.0024166971, with descriptive band [+0.0011808655, +0.0036610856]. Its full calibrated BCE point reduction is 0.723054%; its half calibrated BCE point change is a 1.128855% increase. The full BCE contrast band crosses zero. These are fixed-prediction exploratory results; the numerical check supplies no p-value, population superiority, causal training-size effect or clinical utility conclusion.

The uncertainty wording is appropriate: “Pointwise 2.5th–97.5th percentile group-reweighting band; not a population confidence interval.” The specification was written after v6 point results and prior v4/v5 findings were inspected. The bands do not propagate fitting, hyperparameter/alpha selection, overlapping training dependencies, historical adaptive choices, or unknown patient/site clustering. They provide no nominal population coverage or multiplicity adjustment. Exact predictor-vector groups are not verified patient or site identities.

The parent interpretation’s central means, contrasts, percentages, bands, repeated-fold BCE directions and 15/15-full/29/30-half alpha1 frequencies were crosschecked against the verified numerical outputs. No material numerical discrepancy or central uncertainty overstatement was found. A wording suggestion was sent to distinguish “probability loss” from “calibration” when describing BCE/Brier. Stability directions were checked only against the existing aggregate table; this review did not independently replay stability, efficiency measurements, public-cohort eligibility or novelty/contribution claims.

The earlier source-provenance reporting defect remains visible: Claude’s return calls launch HEAD `b7e6506`, whereas its sealed intake records `2ef3d13722107cf28c2b50185d0a887172ba8377`. Matching effective source hashes does not repair that prose discrepancy. This numerical PASS does not replace the separate source-integrity review or erase its finding.

Full machine-readable checks, per-draw errors, all relative-BCE outputs, all 20 interactions, input hashes and observed command exit are recorded in `artifacts/smart_recipe_analysis/v6/verification/independent_numerical_review.json`. The numerical command began with tool chunk `530106` and completed with chunk `9e0026`, exit 0. Runtime: Python 3.13.9, NumPy 2.1.3, pandas 2.2.3 and scikit-learn 1.6.1. No numerical defects remain within this review’s stated scope.
