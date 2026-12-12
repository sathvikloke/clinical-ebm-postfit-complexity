# D5 — Reconciling the reciprocal terms and their controls

**Scope.** Saved SMART v1 outer models for R_GAM, S_A_GAM and S_B_GAM: 3 arms × 3 repeats × 5 folds = 45 models. All work here is predictor-only:
- transforms run on each model's own outer-evaluation rows;
- no outcome, no fitting and no geometry or scaling change is involved.

The new numbers are in `D5_term_inspection.json`. Reused evidence is `artifacts/smart_reciprocal/v1/diagnostics/term_diagnostics.json`; its source identity is the SMART v1 package, bound in `intake/model_oof_binding.json`. Also reused is Codex's prior read-only implementation review, summarized in `docs/results/SMART_RECIPROCAL_CODEX_DECISION_2026-11-26.md`.

## 1. Formula reproduced (separate states)

| State | Evidence | Who / when |
|---|---|---|
| Anatomical term formula matches the frozen configuration in all 15 R_GAM models (maximum transformed-column error 0) | Prior read-only reviewer | Attributed. This audit did not perform it originally. |
| Transformed term columns inside every saved R_GAM, S_A_GAM and S_B_GAM model equal `term_scaler_.transform(reciprocal_terms(X_eval, compact, geometry))` exactly, with `atol = rtol = 0` | `d5_inspect` reconstruction check; it raises on any mismatch | **New in this audit**: 45 models × 1 calibrated classifier each |
| The geometries used are the frozen anatomical `{III,aVF}/{I,aVL}`, sham_a `{I,III}/{aVL,aVF}` and sham_b `{I,aVF}/{III,aVL}` | Read from `configs/smart_reciprocal_v1.json`; not altered | New check (read-only) |

## 2. Activation support (raw terms, outer-evaluation rows; mean over 15 models)

| Term | Anatomical | sham_a | sham_b |
|---|---|---|---|
| st80_forward | 0.301 | 0.057 | 0.049 |
| st80_reverse | 0.263 | 0.061 | 0.040 |
| tamp_forward | 0.232 | 0.042 | 0.052 |
| tamp_reverse | 0.205 | 0.047 | 0.031 |

This matches the earlier label-blind whole-derivation activation (`term_diagnostics.json`: 20–30% anatomical, 3–6% sham). The controls are therefore **not activation-matched**. That design limitation stands independently of anything below.

## 3. Standardization: the raw-amplitude interpretation is corrected

Each term is standardized by its own training-fitted scaler. As a result, an inactive row sits at a negative standardized value, and active sham rows sit **further** from zero than active anatomical rows. Means over 15 models:

| Arm | Inactive-row z | Active-row median z | Max z |
|---|---|---|---|
| R_GAM | −0.32 to −0.35 | 0.26–0.88 | 9.4–12.1 |
| S_A_GAM | −0.13 to −0.15 | 1.16–1.70 | 14.9–19.3 |
| S_B_GAM | −0.10 to −0.13 | 1.24–2.18 | 17.0–24.1 |

The earlier receipt's sentence implying that small raw sham amplitudes made the controls near zero inside the model is therefore **incorrect as an interpretation**, as Codex's correction notes. Smaller raw amplitudes are rescaled to unit variance. Sparse terms become large standardized values on the few active rows.

## 4. Fitted use

The fitted logistic coefficients come from the uncalibrated logistic inside the sigmoid-calibrated estimator. They are summarized as mean over 15 models [min, max] and the number of positive coefficients out of 15:

| Term | R_GAM | S_A_GAM | S_B_GAM |
|---|---|---|---|
| st80_forward | +0.001 [−0.124, +0.094], 9/15 | +0.016, 11/15 | −0.039, 2/15 |
| st80_reverse | +0.167 [+0.073, +0.265], 15/15 | +0.039, 14/15 | −0.011, 7/15 |
| tamp_forward | −0.059 [−0.174, +0.023], 2/15 | +0.060, 15/15 | +0.018, 11/15 |
| tamp_reverse | −0.063 [−0.172, +0.028], 4/15 | −0.041, 0/15 | +0.068, 15/15 |

The logit contribution of each term (|coef × z|) on outer-evaluation rows, averaged over rows and then over models:

| Arm | Range across the 4 terms | p95 range | Mean over all other columns (spline basis + flags) |
|---|---|---|---|
| R_GAM | 0.026–0.081 | 0.08–0.23 | 0.064 |
| S_A_GAM | 0.007–0.015 | 0.003–0.013 | 0.058 |
| S_B_GAM | 0.007–0.015 | 0.003–0.013 | 0.067 |

So the sham terms do contribute inside their models, but mostly on few rows: their p95 contributions are smaller than their means. The anatomical `st80_reverse` term has a consistent positive sign in all 15 models. Neither fact is evidence of a physiological mechanism. Neither changes the observed null incremental comparison: R_GAM − C_GAM pAUC = −0.000447.

## 5. Correlations (raw terms, outer-evaluation rows; mean matrix over 15 models)

| Pair | Anatomical | sham_a | sham_b |
|---|---|---|---|
| st80_forward vs tamp_forward | 0.753 | 0.118 | 0.153 |
| st80_reverse vs tamp_reverse | 0.689 | 0.213 | 0.113 |
| Forward vs reverse within a prefix | ≈ −0.11 | ≈ −0.02 | ≈ −0.02 |

The anatomical terms are strongly correlated across the ST and T prefixes, and the sham terms are not. The two control families therefore differ in **redundancy structure** as well as in sparsity.

## 6. Untested mechanisms (hypotheses only; each would need a discriminating experiment)

| Hypothesis | Why it is not established | Discriminating test (future; not run) |
|---|---|---|
| H5a: the anatomical terms are redundant with the per-lead spline bases (st80_III/aVF/I/aVL already carry the information) | A null increment is consistent with redundancy but also with weak signal or estimation noise | Nested comparison of C_GAM vs R_GAM with lead-level bases ablated, versus terms ablated, on fixed folds; or conditional (within-bin) permutation of the terms |
| H5b: the sham-control wins (+0.0048, +0.0035 pAUC) reflect sparsity/activation mismatch rather than anatomical grouping | Controls differ in activation (≈5× lower) and correlation structure | An activation-matched control family (e.g., random lead pairings selected by matching activation rate on training rows only), prespecified before outcomes |
| H5c: the linear term encoding is too weak (no spline on the terms) | Not varied in v1 | Prespecified spline-on-term variant; it must still beat C_GAM, and this is a new exploratory branch, not a repair |

Nothing in this package changes the frozen geometries, scaling, gate or result. The tested reciprocal recipe remains closed.
