# Diagnostic and sparsity facts

This record restates two sets of existing, Codex-checked facts in plain language: the Arrhythmia half-training alpha-one diagnostic, and retained-term sparsity of the termwise heads. It adds no new statistic, subgroup or test. Tables are indexed in [the V12 tables README](../README.md) and figures in [the V12 figure captions](../figures/captions.md).

## 1. Arrhythmia half training: one context dominates the signed net excess

**Comparison.** FREE_MI minus the inherited selected exact scalar (`EXACT_NEST_CAL_PAIRED`) on Arrhythmia, complementary-half training. Positive differences favor the scalar.

**Aggregate.** Free BCE 0.6100798351282057 versus selected scalar 0.5285955724318910; net excess +0.08148426269631484 (+15.415% relative). This is the prespecified mean result and remains the result.

**Context mix.** There are 30 half-training contexts. Fifteen favor each method, with no ties. The median context difference is -0.0000132143138121, near zero. The near-zero median does not replace the prespecified mean result. Context identifiers are computational fit identities, not patients, and the 30 contexts are overlapping fitted evaluations, not 30 independent cohorts.

**The highlighted context.** `arrhythmia/half/r2028/f3/h1` was selected for description **after** its large loss was observed. It is described post hoc, not as an independently selected mechanism test.

- Free BCE 2.419481815 versus scalar BCE 0.511354859 across 86 evaluation records (difference +1.908126957).
- Its contribution at its original weight (1/30) is `pooled_context_weight * d_mean` = +0.06360423189693312.
- Divided by the original weighted net difference +0.08148426269631484, that is **78.05707481698752% of the signed net excess**.
- This share is signed net accounting: favorable and adverse context differences offset each other first. It is not a percentage of patients, not a percentage of all positive loss, and not a measure of clinical harm. The remaining contexts' original-weight contribution (+0.017880031) is an accounting identity, not a performance estimate for a reduced dataset. No context was removed and no exclusion result was computed.
- Its inherited selected scalar alpha is **1**, mapped to the exact alias `EXACT_A100`. The scalar that performed much better here retained all interactions; it tied main and pair weights together while calibrating overall slope and intercept. The local advantage therefore cannot be attributed to deleting or attenuating interactions. This is not a claim that weight tying universally prevents failure.

**Positive mass is a different denominator.** For half training, positive excess mass is about 0.171632900 and improvement mass about 0.090148637, giving the net +0.081484263. The loss-concentration table reports top-record shares of the positive mass (for example, the top 22 of 430 records hold 47.933% of positive mass). Those shares use their own denominator and must not be combined with the 78.057% signed-net context share.

**Score scale.** In the highlighted context, the pair-component SD is 0.0556178874907879 on the head's OOF fitting inputs and 1.123020111554157 on final-parent evaluation inputs, a ratio of 20.191707420389978. This ratio compares different upstream fitted models on different record sets, and its large value partly reflects a small denominator. It is not a validated causal mechanism, a covariate-shift test or a prospective acceptance threshold. Counterexample retained: `arrhythmia/half/r2027/f0/h1` has a ratio of 4.333956369722248 and a **favorable** free-minus-scalar BCE of -0.07206435376782531. Across Arrhythmia half contexts the median ratio is 1.088, so a 20-fold expansion is not typical.

**Coefficients.** The saved free head's raw pair slope in the highlighted context is 10.673173368, while its standardized OOF pair slope is 0.593619356. Both are true: the raw coefficient is expressed per unit of a component that was narrow on its fitting panel ([METHODS.md](METHODS.md) section 3).

**Confident errors.** At confidence level .99, the free head has 16 confidently wrong predictions among 86 evaluation records in the highlighted context (5 non-events, 11 events); the scalar has none. At .90 the totals are 20 versus 3. "Confidently wrong" uses the frozen diagnostic definition `p >= tau` for `y = 0` or `p <= 1 - tau` for `y = 1`. The confidence levels .90 and .99 are diagnostic definitions, not clinical cutoffs or the study's operating threshold. No patient-harm claim follows from these loss summaries.

**Ridge on the same context.** Training-selected ridge chose lambda 0.1 there; its BCE is 1.800990, below the free head's 2.419482 but well above the scalar's 0.511355. Across all half contexts ridge improves on the free head by 3.876% but remains 10.941% worse than the selected scalar. The 15.415% free-minus-scalar and 10.941% ridge-minus-scalar figures are different comparisons.

**Sources.** [diagnostic interpretation](../../../evidence/regularized_head_analysis_v10/DIAGNOSTIC_INTERPRETATION.md) and its source ledger; [ridge analysis](../../../evidence/regularized_head_analysis_v10/CODEX_ANALYSIS.md); [loss_context.csv](../../../evidence/manuscript_strengthening_v10/diagnostics/loss_context.csv), [loss_family.csv](../../../evidence/manuscript_strengthening_v10/diagnostics/loss_family.csv), [loss_concentration.csv](../../../evidence/manuscript_strengthening_v10/diagnostics/loss_concentration.csv), [component_transfer.csv](../../../evidence/manuscript_strengthening_v10/diagnostics/component_transfer.csv), [confident_errors.csv](../../../evidence/manuscript_strengthening_v10/diagnostics/confident_errors.csv); [alias_references.csv](../../../evidence/two_component_calibration_v9/alias_references.csv); [coefficients_by_context.csv](../../../evidence/two_component_analysis_v9/tables/coefficients_by_context.csv). The independently recomputed values with full precision are in the reassessment response (research `docs/paper/REASSESSMENT_RESPONSE_2026-12-06.md`, not bundled).

## 2. Termwise retained-term sparsity alongside predictive loss

**Definition.** A term is active when its fitted weight is strictly positive, excluding the fresh intercept. Codex's evidence check authenticated all 183 saved coefficient arrays, matched their positive-weight counts to [fit_summary.csv](../../../evidence/termwise_comparison_v11/fit_summary.csv), and found no positive weight at or below 1e-12.

**Denominator.** The number of available native terms: all native main and pair columns of the parent, **including exactly constant columns fixed at zero** ([METHODS.md](METHODS.md) section 6). It is not the number of distinct original features and not the total number of learned parameters. The sparse head still estimates a fresh intercept and considers many candidate slopes during fitting.

| Full-training setting | Contexts | Median active weights / available native terms | Range of active weights |
|---|---:|---:|---:|
| SMART geographic | 3 | 47 / 124 | 45-53 |
| SMART development | 15 | 40 / 124 | 21-49 |
| CTG | 15 | 20 / 71 | 18-25 |
| Arrhythmia | 15 | 10 / 329 | 4-20 |
| Diabetes | 15 | 5 / 97 | 4-6 |

Medians and ranges are over the full-training contexts of each setting. Half-training counts, where packaged, are in [the V12 tables](../README.md).

**Paired with the existing loss contrasts (termwise minus selected scalar, full training).**

- Arrhythmia: median 10 of 329 terms active; BCE 0.511210 versus 0.411724, **+24.163%** (existing conditional range favors the scalar).
- Diabetes: median 5 of 97 terms active; BCE 0.297280 versus 0.294433, **+0.967%** (existing conditional range favors the scalar).

These are the prespecified primary references, not a newly selected baseline.

**Permitted framing (Codex).** These results describe retained-term sparsity alongside predictive loss. They do not establish runtime, memory reduction, model-file compression, clinician usability or biologically meaningful feature selection. The prespecified adverse BCE result remains adverse, and sparsity is not substituted retrospectively for the primary success criterion. Active-term counts do not prove that sparsity caused the loss increase.

**Sources.** [v11 analysis](../../../evidence/termwise_analysis_v11/CODEX_ANALYSIS.md); [v11 claim matrix](../../../evidence/termwise_analysis_v11/CLAIM_MATRIX.md); [termwise primary table](../../../evidence/termwise_analysis_v11/tables/primary.csv); [fit_summary.csv](../../../evidence/termwise_comparison_v11/fit_summary.csv); reassessment response (research `docs/paper/REASSESSMENT_RESPONSE_2026-12-06.md`, not bundled).

## What these diagnostics do not show

They describe loss composition and the algebra of fitted predictors. They do not identify the biological or causal origin of the score-scale change, do not provide a validated rule for choosing a head on a new task, and do not support dropping any context or record. All outcomes were previously examined ([QUALIFICATIONS.md](QUALIFICATIONS.md) Q1).
