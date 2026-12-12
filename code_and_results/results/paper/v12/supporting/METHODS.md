# Supporting methods: executed definitions

This record restates the definitions that were actually executed for the scalar, free two-component, ridge two-component and termwise procedures. It copies existing definitions and checks them against the as-executed source and configuration files. It adds no new analysis and no new interpretation. Manuscript wording is selected and edited by Codex and the human authors.

Line numbers refer to the as-executed source snapshot in this release (commit `13da308` for the v9, v10 and v11 families; commit `52597bb` for the older v7/v8 helpers). If a later cleanup changes line numbers in the active tree, the snapshot commit remains the reference. Formulas below were compared with that source by reading it as text. No code was imported or run for this record.

Starting points: [v10 method details](../../../evidence/manuscript_strengthening_v10/diagnostics/METHOD_DETAILS.md), [v10 ridge method and reproduction](../../../evidence/regularized_head_v10/METHOD_AND_REPRODUCTION.md), [v11 analysis specification](../../../evidence/termwise_analysis_v11/ANALYSIS_SPECIFICATION.md) and [termwise decision record](../../../evidence/regularized_head_analysis_v10/TERMWISE_DECISION_AND_PRIOR_WORK.md).

## 1. Parent score components

For a fitted Explainable Boosting Machine (EBM) parent, `z` (stored as `z_base`) is the full native logit, including the native intercept. `I` (stored as `I_raw`) is the sum of the parent's pair-interaction contributions. The main component is

```
M = z - I
```

so the native intercept is included in `M`, together with all stored main effects.

| Definition | Executed source |
|---|---|
| `M = z_base - I_raw` | [configs/two_component_calibration_v9.json](../../../../configs/two_component_calibration_v9.json) line 140; [src/ecg_two_component_v9/solver.py](../../../../src/ecg_two_component_v9/solver.py) lines 62-63 (`np.column_stack([z - I, I])`); [src/ecg_regularized_head_v10/solver.py](../../../../src/ecg_regularized_head_v10/solver.py) lines 23-30 |

Deleting a parent's interactions (alpha 0 below) is not the same as training a separate additive EBM. The separately trained additive controls are distinct models ([research scope](../../../research_scope.md)).

## 2. Scalar attenuation and its calibration

The scalar profile at attenuation `alpha` in {0, .25, .5, .75, 1} is

```
s_alpha = M + alpha * I = z + (alpha - 1) * I
```

with alpha 1 an exact copy of `z` (GLOBAL is the calibrated alpha-1 parent).

Three calibrated versions of the same profile exist and are kept as separate named arms:

1. **Historical calibration (`HIST_*`)**, used by the original v7/v8 selectors and predictions. The profile is mapped to a probability, clipped and converted back to a logit, then recalibrated by the scikit-learn sigmoid calibrator:
   `calibrated = expit(-(a * logit(clip(expit(s_alpha), 1e-15, 1 - 1e-15)) + b))`.
   Source: [src/ecg_smart_recipe_v6/pipeline.py](../../../../src/ecg_smart_recipe_v6/pipeline.py) lines 62-67 (`profile_raw`), [src/ecg_smart_interactions/estimators.py](../../../../src/ecg_smart_interactions/estimators.py) lines 85-88 (`clipped_logit`), 91-101 (`fit_sigmoid`, scikit-learn `_SigmoidCalibration`) and 104-106 (`apply_sigmoid`).
2. **Exact v9 re-solve (`EXACT_Axxx`)**: head `p = expit(c + t * s_alpha)` fitted directly on the unclipped profile. Source: [src/ecg_two_component_v9/solver.py](../../../../src/ecg_two_component_v9/solver.py) lines 43-45 and 64-65; config line 141.
3. **Clipped v9 re-solve (`CLIPPED_Axxx`)**: input `u_alpha = logit(clip(expit(s_alpha), 1e-15, 1 - 1e-15))`, head `p = expit(d + q * u_alpha)`. Source: solver lines 48-54 and 66-68; config line 143.

Exact versus clipped versus historical controls distinguish numerical representation and solver from component flexibility. The v9 analysis states that across overall block/training-amount BCE means the exact and clipped controls differ by at most 1.11e-16 ([v9 analysis](../../../evidence/two_component_analysis_v9/CODEX_ANALYSIS.md)).

Codex's verified lineage statement for the sigmoid and its targets is recorded in [the termwise decision record](../../../evidence/regularized_head_analysis_v10/TERMWISE_DECISION_AND_PRIOR_WORK.md) and the [references record](REFERENCES.md). Its recommended wording, quoted from that record: "Scalar profiles were recalibrated by a sigmoid using Platt-style class-count-smoothed targets; the aggregate heads extended the same target convention."

## 3. Free two-component head (FREE_MI, v9)

Raw-coordinate equation:

```
p = expit(b + beta_M * M + beta_I * I)
```

All coefficients are unrestricted in sign. The head is fitted on the ordinary parent out-of-fold (OOF) training components.

**Targets.** Class-count-smoothed targets within the fitting subset: `(n1 + 1)/(n1 + 2)` for events and `1/(n0 + 2)` for non-events. A single-class subset is a structural failure. Source: solver lines 31-40.

**Fitting coordinates.** Each feature column `j` is centered by its fitting-subset arithmetic mean `mu_j` and divided by its fitting-subset population RMS deviation (denominator n), `s_j = sqrt(mean((x_j - mu_j)^2))`. The design is `[1, (F - mu)/s]` with standardized coefficients `theta`. Source: solver lines 72-87; config lines 155-156.

**Back-transformation to raw coordinates.**

```
beta_j = theta_j / s_j
b      = theta_0 - sum_j (theta_j * mu_j / s_j)
```

Source: solver lines 184-187 (`raw_coefficients`). The solver then checks that raw and standardized logits agree within `1e-10 + 1e-12 * |eta|` (lines 207-213). Predictions use standardized-coordinate arithmetic; raw coefficients are for verification and interpretation only (config line 175).

**Objective and solver.** Summed unpenalized smoothed logistic cross-entropy (solver lines 94-96), damped Newton with Cholesky and no jitter, start at `logit(mean T)` with zero slopes, Armijo constant 1e-4, step factor 0.5, at most 32 trials and 100 iterations, with a recorded round-off resolution rule (lines 115-174). Accepted when the summed-gradient infinity norm is at most 1e-8 and the mean Newton decrement squared is at most 1e-12 (lines 11-12, 136-137).

**Constant-column handling (v9).** A zero-scale column is not repaired. `standardize` raises `RANK_UNIDENTIFIED` (lines 80-81), and a design whose smallest singular value is at most `1e-12` times the largest is also rejected as `RANK_UNIDENTIFIED` (lines 199-200). The configuration's policy is "retain failure; no ridge, feature deletion, pseudoinverse or fallback" (config line 159). All 2,013 v9 heads were accepted ([v9 analysis](../../../evidence/two_component_analysis_v9/CODEX_ANALYSIS.md)).

**Training-objective relation.** Within v9, the free head's smoothed training objective is no greater than each of the 915 matched exact scalar objectives (largest free-minus-exact difference `-5.49e-9`). This is a consistency check of saved training summaries, not a held-out result ([v9 methods review](../../../evidence/two_component_analysis_v9/INDEPENDENT_METHODS_REVIEW.md)). It does not establish a strict scalar/free/ridge/termwise nesting hierarchy across all procedures, because ridge selection and termwise fitting use different inputs, targets and constraints (sections 5 and 6).

## 4. Selection rules for alpha

Source: [src/ecg_smart_nested_v7/selectors.py](../../../../src/ecg_smart_nested_v7/selectors.py) lines 19-23 (rule text), 63-71 (`minimum`), 74-89 (`paired`); the v8 public pipeline imports these selectors ([src/ecg_public_selection_v8/work.py](../../../../src/ecg_public_selection_v8/work.py) line 24). Let `L_j(a)` be the held-fold loss at alpha `a` in calibration fold `j` = 1, 2, 3, and `m(a)` their mean.

**Minimum rule.** Choose the smallest alpha with `m(a) <= min_b m(b) + 1e-12`. Call this `a_best`.

**Paired-allowance rule.** For each alpha `a`:

```
d_j(a)       = L_j(a) - L_j(a_best),          j = 1, 2, 3
allowance(a) = sample_sd(d_1(a), d_2(a), d_3(a); ddof = 1) / sqrt(3)
eligible(a)  = mean(d(a)) <= allowance(a) + 1e-12
```

Select the largest eligible alpha. `a_best` is always eligible (the source raises an error otherwise).

This is a **deterministic selection heuristic**. Three overlapping calibration folds do not yield an inferential standard error, an equivalence test or a population confidence interval ([v10 method details](../../../evidence/manuscript_strengthening_v10/diagnostics/METHOD_DETAILS.md)).

**Which rule is primary where.** SMART geographic and SMART development use the nested minimum rule (`NEST_CAL_MIN`); CTG, Arrhythmia and Diabetes use the nested paired rule (`NEST_CAL_PAIRED`) ([chronology and provenance](../../../evidence/manuscript_strengthening_v10/diagnostics/CHRONOLOGY_AND_PROVENANCE.md)). The public paired primary was explicitly informed by the earlier v7 specified secondary result. The v8 master states that freezing this choice made the new evaluation reproducible "but does not turn that choice into a historical preregistration" (research record `docs/superpowers/plans/2026-12-02-claude-public-selection-transport-replication-v8.md`, not bundled; summarized in the [v8 decision](../../../archive/PUBLIC_SELECTION_V8_DECISION_2026-12-02.md)). See [CHRONOLOGY.md](CHRONOLOGY.md).

**Nested versus legacy selection.** Legacy internal calibration excludes held-fold labels directly but its upstream score producers can include them. Nested selection removes that internal label-ancestry path while also reducing the inner learner's training fraction from about two-thirds to about four-ninths. Outer evaluation stayed excluded in both. Final profiles and calibrators are shared across selectors, so changing the selected alpha does not refit them; this permits a selector comparison without refitting final profiles. Equal saved performance does not justify eliminating separation, and a performance difference does not isolate either mechanism ([research scope](../../../research_scope.md); contribution assessment CF02, research record `docs/paper/CONTRIBUTION_ASSESSMENT_2026-12-05.md`, not bundled).

## 5. Ridge two-component head (RIDGE_MI_NESTED, v10)

Features `F = [M, I]` (solver lines 23-30). Both slopes are unconstrained and penalized; the intercept is unpenalized.

**Objective (executed form).**

```
J(theta) = sum_i [ T_i log(1 + e^{-eta_i}) + (1 - T_i) log(1 + e^{eta_i}) ] + n * lambda/2 * (theta_M^2 + theta_I^2)
```

Dividing by `n`, this is the mean smoothed logistic loss plus `(lambda/2)` times the squared standardized slopes. Source: [src/ecg_regularized_head_v10/solver.py](../../../../src/ecg_regularized_head_v10/solver.py) lines 59-70 (penalty matrix `diag(0, 1, 1)` and objective), 73-81 (gradient and Hessian); [configs/regularized_head_v10.json](../../../../configs/regularized_head_v10.json) line 85. `T_i` are the same smoothed targets as v9, computed within each fitting subset (solver line 7 imports `smoothed_targets`).

**Standardization.** Fitting-subset mean and population RMS deviation (solver lines 33-51; config lines 90-91). Back-transformation uses the same `beta_j = theta_j / s_j` and `b = theta_0 - sum_j theta_j mu_j / s_j` (lines 139-141).

**Constant-column handling (ridge).** At `lambda = 0`, a zero-RMS column raises `RANK_UNIDENTIFIED` as in v9 (lines 43-45, 162-163). At `lambda > 0`, a zero-RMS column gets scale 1, so its centered values are exactly zero; its slope is retained and penalized (lines 46-47; config line 93 records the same convention with an inactive flag).

**Acceptance.** Same Newton solver and convergence limits as v9. The penalized mean objective must not exceed the intercept-only mean objective by more than 1e-10 (lines 177-178).

**Penalty selection (nested OOF panels).** Grid `lambda` in {0, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1, 10} (config lines 74-83). For calibration fold `j`, the head is fitted on nested OOF component panels from parents trained inside `D_j = T minus V_j`, then scored on the original clone's held components for `V_j` (config lines 112-113; [method and reproduction](../../../evidence/regularized_head_v10/METHOD_AND_REPRODUCTION.md)). The validation loss is hard-label probability BCE clipped at 1e-15. Selection uses the equal arithmetic mean of the three fold mean BCEs; the minimum wins, and ties within 1e-12 go to the largest lambda ([src/ecg_regularized_head_v10/selection.py](../../../../src/ecg_regularized_head_v10/selection.py) lines 17-28; config lines 117-119).

**Final head.** The selected lambda is refitted once on the ordinary full-`T` OOF components (config line 121). When `lambda = 0` is selected, the accepted v9 FREE_MI head is reused after equality checks, and its evaluation output is an exact alias (114 of 183 contexts; 69 new heads). No additional sigmoid is applied (config line 123). Smoothed targets and nested panels are used for selection; the final head uses ordinary OOF components.

## 6. Termwise nonnegative L1 head (TERMWISE_NNL1_LOCAL, v11)

**Inputs.** Each parent or clone uses its own in-sample native term contributions: the full set of native main and pair columns `Z` evaluated on that model's own fitting rows. A clone `c_j` fits on `D_j` and is scored on held `V_j`; the final parent fits on its full training set `T` ([src/ecg_termwise_v11/extract.py](../../../../src/ecg_termwise_v11/extract.py) lines 93-123). Labels are hard binary 0/1, with both classes required ([src/ecg_termwise_v11/objective.py](../../../../src/ecg_termwise_v11/objective.py) lines 14-21).

**Objective.**

```
J(b, beta) = mean_i [ logaddexp(0, -eta_i) if y_i = 1 else logaddexp(0, eta_i) ] + lambda * sum_k beta_k
eta = b + Z @ beta,   beta >= 0,   b fresh and unpenalized
```

Weights are nonnegative and unstandardized. There is no target smoothing, original-intercept offset, standardization, hierarchy constraint or extra calibration layer. Source: objective.py lines 31-33 and 50-52; [configs/termwise_v11.json](../../../../configs/termwise_v11.json) line 45.

**Constant-column handling (termwise).** Exactly constant fitting columns (`constant_mask`, objective.py lines 24-28) are fixed at zero: they are excluded from the optimized vector and restored as zeros ([src/ecg_termwise_v11/fit.py](../../../../src/ecg_termwise_v11/fit.py) lines 20-23, 49-54). They remain in the term denominator reported in sparsity counts ([DIAGNOSTICS.md](DIAGNOSTICS.md)).

**Local penalty path.** For each fitting matrix, `lambda_max = max(0, max_k Z_k^T (y - mean(y)) / n)` over nonconstant columns (objective.py lines 41-47). The path is `lambda_k = tau_k * lambda_max` with `tau_k = 10^(-k/8)`, `k = 0, ..., 32` (objective.py lines 6-7; config line 42; [src/ecg_termwise_v11/driver.py](../../../../src/ecg_termwise_v11/driver.py) lines 196-199). `k = 0` is an analytic intercept-only alias.

**Ratio selection.** Pooled record-weighted held loss over the three clone folds, `sum of held losses / total held records`; the smallest `k` (largest `tau`, strongest penalty) within 1e-12 of the minimum is selected ([src/ecg_termwise_v11/select.py](../../../../src/ecg_termwise_v11/select.py) lines 8-18).

**Final head.** Only the selected ratio index transfers across models. The final parent recomputes its own constants and `lambda_max` on `T` and refits with `lambda = tau_k * lambda_max` from an intercept-only start (driver.py lines 304-307). Coefficients, intercepts and term dictionaries never transfer.

**Solver and acceptance.** SciPy 1.15.3 L-BFGS-B with `ftol 1e-15`, `gtol 1e-11`, `maxcor 20`, `maxls 50`, `maxiter 20000` (retry 40000); acceptance requires finite feasible coefficients, projected KKT violation including the intercept gradient at most 1e-7, and no objective increase above the start by more than 1e-10 (fit.py lines 10-13, 26-43; objective.py lines 60-70; config lines 46-60).

**Lineage.** Greenwell, Dahlmann and Dhoble already propose reweighting fitted EBM terms with LASSO, using native contributions, nonnegative coefficients, no standardization and hard labels. The fixed path and clone-local nested ratio selection are declared adaptations, not an invention of fitted-term editing and not an exact rerun of their example ([termwise decision record](../../../evidence/regularized_head_analysis_v10/TERMWISE_DECISION_AND_PRIOR_WORK.md); [REFERENCES.md](REFERENCES.md)).

## 7. What differs between the procedures

The termwise head differs from the aggregate free and ridge heads in several ways at once: individual versus aggregate terms, nonnegative versus unrestricted coefficients, L1 versus L2 or no penalty, hard versus smoothed targets, in-sample versus parent-OOF inputs, and pooled record-weighted versus mean-of-fold selection loss. Comparisons therefore estimate the behavior of complete procedures. They do not isolate the effect of the number of coefficients, and they do not define a strict nesting hierarchy across scalar, free, ridge and termwise heads ([termwise decision record](../../../evidence/regularized_head_analysis_v10/TERMWISE_DECISION_AND_PRIOR_WORK.md); [v11 analysis](../../../evidence/termwise_analysis_v11/CODEX_ANALYSIS.md)).

## 8. Evaluation estimand (copied)

BCE clips probabilities to `[1e-15, 1 - 1e-15]`. Half training averages the two complementary half-model metrics within each outer fold, then folds, then the three repeats equally; probabilities are not pooled or ensembled. SMART geographic averages one complete-cohort metric per repeat. Relative BCE is `100 * (mean_candidate - mean_reference) / mean_reference` after aggregation. Ranges are pointwise 95% group-reweighting ranges conditional on saved models, splits and choices ([v11 analysis specification](../../../evidence/termwise_analysis_v11/ANALYSIS_SPECIFICATION.md); [v10 analysis specification](../../../evidence/regularized_head_analysis_v10/ANALYSIS_SPECIFICATION.md)). See [GLOSSARY.md](GLOSSARY.md).

## Discrepancies for Codex

No executed formula above contradicts the contract's stated definitions. Two presentation notes:

1. The [v10 method details](../../../evidence/manuscript_strengthening_v10/diagnostics/METHOD_DETAILS.md) "Bibliographic note" says no primary calibration source was retrieved. That statement was accurate for its lane and is preserved unchanged; it is superseded by Codex's later verification recorded in the termwise decision record and the reassessment response. See [REFERENCES.md](REFERENCES.md).
2. The ridge configuration (line 93) describes the positive-lambda zero-scale case as "scale=1, centered column=0, record inactive flag"; the solver text (line 47) says "slope retained and penalized". These describe the same executed convention from two angles and are recorded here without choosing between the wordings.
