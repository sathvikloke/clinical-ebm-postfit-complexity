# Method details for the existing v9 evidence and the v10 diagnostics

Mathematical definitions copied from the governing local contracts, for Codex and the authors to integrate. Not manuscript prose; no interpretation.

## Components and heads (v9)

Source: `docs/superpowers/plans/2026-12-05-claude-two-component-head-v9.md`.

- Parent score `z` (native EBM logit) and its pair-interaction component `I`. Main component `M = z - I`; the parent intercept is included in `M`.
- Free head `FREE_MI`: `p = expit(b + beta_M*M + beta_I*I)`, all coefficients unrestricted; fitted on parent out-of-fold training components with class-count-smoothed targets `(n1+1)/(n1+2)` and `1/(n0+2)`.
- Exact scalar head `EXACT_Axxx`: score `s_alpha = z + (alpha-1)*I` (raw `M + alpha*I`; alpha one copies `z`), head `p = expit(c + t*s_alpha)`.
- Clipped scalar head `CLIPPED_Axxx`: input `u_alpha = logit(clip(expit(s_alpha), 1e-15, 1-1e-15))`, head `p = expit(d + q*u_alpha)`.
- Standardization: centered by the training mean and divided by the training root-mean-square deviation (denominator n). Standardized-to-raw conversion: slope `beta_j = theta_j / s_j`; intercept `b = theta_0 - sum_j(theta_j * mu_j / s_j)`.
- Solver acceptance: summed standardized-gradient infinity norm at most `1e-8` and mean-objective Newton decrement squared at most `1e-12`.
- Policy cutoff: `ecg_smart_reciprocal.metrics.design_threshold(y_train, p_train, target=0.9)` on the same OOF training rows (training specificity target; in-sample relative to the head).

## Historical selectors (v7/v8)

Source: `docs/superpowers/plans/2026-12-02-claude-smart-nested-selection-v7.md`.

- Minimum rule: with `m(a)` the mean of three held-fold losses, choose the smallest alpha with `m(a) <= min_b m(b) + 1e-12`.
- Paired rule: find `a_best` by the minimum rule; `d_j(a) = L_j(a) - L_j(a_best)`; `allowance(a) = sample_sd(d_j(a), ddof=1) / sqrt(3)`; eligible when `mean(d_j(a)) <= allowance(a) + 1e-12`; choose the largest eligible alpha. This is a selection heuristic. Three overlapping folds do not yield a validated standard error, confidence interval or equivalence test.
- Absolute one-SE rule (`LEGACY_CAL_ABS1SE`): SD of the three best-alpha losses divided by sqrt(3) added to the best mean; largest alpha within that allowance plus tolerance.
- Nested (`NEST_CAL_*`) versus legacy (`LEGACY_CAL_*`): nested losses come from inner clones fitted without the calibration-fold rows, removing indirect internal label ancestry.

## Evaluation estimand (v9 analysis)

Source: `configs/two_component_analysis_v9.json`, `docs/results/two_component_analysis_v9/INDEPENDENT_METHODS_REVIEW.md`.

- BCE uses probabilities clipped to `[1e-15, 1-1e-15]`. Half training averages the two complementary half-model metrics within each outer fold, then folds, then three repeats equally. SMART geographic averages one complete-cohort metric per repeat.
- Relative BCE is `100*(mean_candidate - mean_reference)/mean_reference` after aggregation.
- Ranges are descriptive pointwise 95% group-reweighting ranges conditional on saved models, splits and choices; not full-training or confirmatory population uncertainty.

## v10 D1 diagnostic definitions

Source: `docs/superpowers/plans/2026-12-06-v10-diagnostics-and-packaging.md`, frozen in `configs/v10_diagnostics.json` (definition version `v10_d1_2026_12_06_a`).

- Record loss `ell(y,p) = -y*log(p*) - (1-y)*log1p(-p*)`, `p* = clip(p, 1e-15, 1-1e-15)`; paired difference `d = ell(FREE_MI) - ell(selected exact scalar)` with hard binary outcomes. Positive d is excess free-head loss.
- Context weight `w_c = 1/(R*F*H)`; overall contrast `D = sum_c w_c * sum_i(d_ci)/n_c`. Per-repeat tables use R = 1. Family relative percentage `100*D/L_reference` after aggregation.
- Class decomposition `W_y = sum_c w_c*n_cy/n_c`, `E_y = sum_c w_c*sum_i 1(y_i=y)*d_ci/n_c`; `E_0+E_1 = D`, `W_0+W_1 = 1`; conditional `E_y/W_y` only where `W_y > 0`.
- Concentration: `P_i`, `N_i` are weighted positive and negative loss-difference masses collapsed to each canonical record; top-k share is `sum_top(P_i)/P` with `k = ceil(q*N_records)`, ties broken by private canonical key ascending. Zero `P` gives a missing share with status `zero_positive_mass`. Units are evaluation records, not verified people.
- Component descriptions use training OOF location and scale only; evaluation standardized bins `[-inf,-4,-2,-1,0,1,2,4,inf]`, left-inclusive except the final bin. Confident errors at tau 0.90 and 0.99: `y=0, p>=tau` or `y=1, p<=1-tau`.
- These are descriptions of existing outputs. They compare different fitted scoring systems and samples and do not identify a causal mechanism.

## Bibliographic note

The calibration method lineage (logistic recalibration of a score, Platt-style smoothed targets) requires Codex/human bibliographic verification. No primary calibration source was retrieved in this lane, and no citation here should be treated as verified.
