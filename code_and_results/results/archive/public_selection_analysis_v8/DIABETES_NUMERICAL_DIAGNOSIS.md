# Diabetes v8 numerical diagnosis before outcome interpretation

## Decision

Keep all 45 Diabetes contexts and all 450 logical arm cells. Analyze the immutable original predictions, if included, as **an as-executed sensitivity analysis with a failed numerical protocol check**. Do not call Diabetes fully verified, drop failing calibrators or contexts, replace the original recipe, or relax the frozen `1e-5` gate after seeing results. The three other lanes can undergo their planned analysis independently. Diabetes cannot supply a clean replication claim while this numerical finding remains unresolved.

This disposition is based on training-side numerical evidence and was made without joining final predictions to evaluation outcomes. It does not assume that the Diabetes method succeeds or fails against a baseline. A separate calibration-only numerical sensitivity, performed by Claude if Codex commissions it, can determine whether the finding changes selections or predictions. The original run and its protocol failure must remain visible even if a later sensitivity is reassuring.

## Independently reproduced finding

Codex reconstructed the saved training inputs of **all 1,685** Diabetes sigmoid calibrators from the frozen membership table and saved clone held-score arrays. Every raw-input and training-label digest matched the saved calibrator identity. No model or calibrator was fitted, no trained model was loaded or scored, and no final held-out outcome metric was calculated.

Independent objective and gradient arithmetic reproduced **the same 154 failing identities across 36 of 45 contexts**. The largest unaveraged gradient infinity norm was `0.0003947315475086463`. The largest absolute difference from the original check receipt was `1.4842680443006781e-12`; this changes no pass/fail classification. Recorded objectives matched exactly under the independently reconstructed expression.

A second arithmetic cross-check used the installed scikit-learn `HalfBinomialLoss.loss_gradient` primitive at the **saved coefficients**, without calling any optimizer. Maximum gradient disagreement with the independent expression was `3.9523939676655573e-13`; maximum summed-loss disagreement was `1.8189894035458565e-12`. These checks substantiate the numerical gate failure rather than explaining it away as a sign, scale or target-smoothing mismatch.

| Calibrator role | Number exceeding the frozen gate | Immediate dependency |
| --- | ---: | --- |
| Legacy internal grid | 63 | Calibrated training-selection loss grid |
| Nested internal grid | 39 | Calibrated training-selection loss grid |
| Final EBM fixed-alpha profile | 37 | Exported calibrated profile |
| Final additive EBM | 14 | Exported calibrated baseline |
| Final HGB | 1 | Exported calibrated baseline |
| **Total** | **154** | **102 internal and 52 final calibrators** |

There are 99 failures in full-training contexts and 55 in half-training contexts. Failed calibrators have 5,333–16,000 training rows. The maximum gradient divided by its row count is `2.4670721719290393e-8`. This is a descriptive scale conversion, **not** a bound on probability error, parameter error, selector changes or clinical impact.

## Objective, scaling and gate convention

For saved raw training probability `p_i`, the existing procedure uses

```
F_i = logit(clip(p_i, 1e-15, 1 - 1e-15))
s = max(abs(F)) if max(abs(F)) >= 30 else 1
x_i = [F_i / s, 1]
theta = [a * s, b]
r_i = -x_i @ theta
q_i = expit(r_i)
```

The positive-class smoothed target is `(n1 + 1)/(n1 + 2)` and the negative-class target is `1/(n0 + 2)`. The summed objective is

```
L(theta) = sum(logaddexp(0, r_i) - T_i * r_i)
g(theta) = -X.T @ (q - T)
```

The frozen acceptance gate is `max(abs(g)) <= 1e-5` in these **solver-scaled coordinates on the unaveraged objective**. All 1,685 reconstructed Diabetes calibrators actually had `s = 1`; none crossed the rescaling threshold. Therefore the observed Diabetes finding cannot be attributed to confusing the scaled and unscaled slope coordinates. Dividing the gradient by `n` describes the averaged-objective convention, which has the same optimum but a different absolute stopping threshold. It does not make a failed unaveraged gate pass.

The manual gradient convention agrees with the implementation at `scripts/check_public_selection_v8.py:140` and the frozen scikit-learn objective. Historical mean-gradient diagnostics and their thresholds are not interchangeable with this gate.

## What the solver evidence establishes

The installed scikit-learn 1.6.1 `_sigmoid_calibration` calls L-BFGS-B with `gtol=1e-6` and `ftol=64 * machine_epsilon`, using the summed objective and corresponding summed gradient. It then returns only the fitted slope/intercept. The project helper stores `solver_status: unavailable_from_frozen_helper`; **all 1,685 records contain that value**, and none contains a warning.

The code therefore supplies a plausible mechanism: a relative-objective stopping condition can end optimization without satisfying the stricter independently checked stationarity requirement. But the actual optimizer termination code, message, iteration history and final optimizer-reported gradient were not retained. The available artifacts do **not** establish that each failing optimization actually terminated on `ftol`. Other termination routes cannot be retrospectively excluded from the stored coefficients alone. The prior return's definite statement that the optimizer stopped on its loss tolerance should be qualified accordingly.

The absence of warnings does not certify convergence: the installed helper returns `opt_result.x` without publishing the status to the project wrapper. A small per-row gradient also does not, by itself, certify closeness in probabilities or selection decisions. As a local diagnostic only, the failing fits' observed Hessian smallest eigenvalues range from `7.360119543403971` to `126.76992301663546`, and condition numbers from `76.51855634080408` to `382.84598041436294`. These are evaluated at the saved point, not a global strong-convexity guarantee or a proven bound on prediction changes. No Newton step or optimization was performed for this diagnosis.

## Which displayed arms depend on failing quantities

The 52 final calibrators are not 52 unique arm cells: several arms alias the same selected profile. Internal-grid failures can also affect a selection rule even when its chosen profile's final calibrator passes. By resolving frozen selector and arm-reference metadata, the following counts identify **potential computational dependencies**, not demonstrated output changes. Each arm has 45 contexts.

| Arm | A failing grid may affect selection | Selected final calibrator fails | Either dependency |
| --- | ---: | ---: | ---: |
| ADD_FIXED | 0 | 14 | 14 |
| GLOBAL | 0 | 8 | 8 |
| HGB4 | 0 | 1 | 1 |
| HGB4_BCE | 0 | 0 | 0 |
| LEGACY_CAL_ABS1SE | 31 | 8 | 31 |
| LEGACY_CAL_MIN | 31 | 10 | 31 |
| LEGACY_CAL_PAIRED | 31 | 8 | 31 |
| NEST_CAL_MIN | 22 | 10 | 24 |
| NEST_CAL_PAIRED | 22 | 10 | 24 |
| RAW_BCE_MIN | 0 | 9 | 9 |
| **Total logical arm cells** | **137** | **78** | **173** |

The union is 173 of 450 cells; 42 cells have both dependencies. A final-calibrator failure alone does not alter the saved raw score. A grid failure can potentially change the selected raw profile, so simply analyzing raw predictions does not remove every dependency. Conversely, these flags do not show that any selector or threshold would change under a more accurate solution. That requires the separate numerical sensitivity.

Do not select only the other 277 arm cells as a clean dataset. That would use a post-execution filter with unequal coverage across methods. Retain the entire planned Diabetes matrix, preserve its defined aggregation, and attach the lane-wide protocol qualification. The unchanged HGB4_BCE calibration passing its own gate does not make comparisons against potentially affected candidate arms fully verified.

## Bounded numerical follow-up available to Claude

If Codex requires a clean numerical-sensitivity decision, specify a separate amendment before computation. It should preserve every EBM/HGB model, data split, raw held-score array, target smoothing rule, alpha grid and comparator recipe. It must not be charged as a restart of the already completed original calibrator identities or silently use extra original attempt slots.

A finite useful scope is **all 1,685 Diabetes calibrators**, including passing cases and every comparator, under one predeclared same-objective deterministic numerical reference. Do not repair only whichever failing calibrators look helpful after outcome analysis. Bind the objective, scaling, stable derivatives, convergence/line-search rules, strict stationarity target, hard iteration/evaluation budget and failure handling before fitting. Preserve both original and sensitivity coefficients, exact statuses and full optimizer termination evidence. Claude owns this new numerical computation; no new EBM/HGB fits are needed.

Using only frozen training data, compare coefficient/objective/gradient changes; recompute all three prescribed internal grids, six selectors, five final profiles, baseline calibrators and training-derived cutoffs under the numerical sensitivity. Report all selector and cutoff changes. Apply the resulting calibrators to the same saved raw prediction profiles in a separate artifact tree, with no model inference or evaluation-label access by Claude. Existing frozen original prediction files must never be overwritten.

Codex can then compare the original and sensitivity predictions and, under a separately frozen analysis, determine whether the contribution conclusions are numerically robust. A reference solve is a sensitivity analysis, not proof of the unavailable historical termination reason. If it reveals no material change, the original protocol failure is still disclosed; if it changes selections or results, both outcomes remain in the record. This document specifies the justified scope, but does not itself launch or authorize an unlimited numerical search.

## Evidence and reproducibility boundary

The independent arithmetic used only:

- `artifacts/public_selection/v8/intake/diabetes/private/cohort.parquet`, column `y`, indexed solely by each recorded training role;
- the frozen `memberships.parquet` to reconstruct permitted parent, legacy and nested training rows;
- saved `held.parquet` score arrays from the required calibration/nested clones;
- saved sigmoid JSON coefficients, input digests and solver-status fields;
- context freezes and arm references for the dependency counts;
- the existing aggregate recovery checker receipt.

No evaluation-prediction table was joined to labels. The full public label vector is present in the source cohort because records have different training roles across cross-validation contexts; this diagnosis does not claim that labels were globally unseen. Arithmetic was restricted to the specified training calibration inputs. No model or calibration optimization was run.

Executed diagnostic script: `/tmp/v8_diabetes_grad_diagnose.py`, SHA256 `8c7f1b4f9e38cbc48276bf6587d466fb8cec495934d7cf36d8106b146110086d`; exit code 0. Aggregate calculation output remains at `/tmp/v8_diabetes_grad_diagnosis_aggregate.json`. Exact copies are preserved locally at `artifacts/public_selection_analysis/v8/verification/diabetes_diagnosis/reproduce.py` and `aggregate.json`; the original script hash is unchanged. The formulas, source path relations, counts and numerical comparisons needed to reproduce the diagnosis are recorded above. The owned tracked deliverable is this document only.

Source identities at diagnosis:

| Source | SHA256 |
| --- | --- |
| Recovery Diabetes `check.json` | `fc4fb36731414c8d66ec321c0f349951d9f83c054c5f690e5c203d996c5297bb` |
| Installed `/opt/anaconda3/lib/python3.13/site-packages/sklearn/calibration.py` | `7a5be70f1ba2c4a3b5ae6a7fc2693a1afc0c41e0fbac1a9e5f1b8610ab27d0ab` |

Relevant implementations: `scripts/check_public_selection_v8.py:140` (gradient); `scripts/check_public_selection_v8_recovery.py:129` (objective diagnostic); `src/ecg_smart_interactions/estimators.py:91` (historical fit helper); `src/ecg_smart_attenuation_v5/fitting.py:297` (saved record and unavailable solver status); installed `sklearn/calibration.py:854` (optimizer settings) and `:864` (coefficient-only return).
