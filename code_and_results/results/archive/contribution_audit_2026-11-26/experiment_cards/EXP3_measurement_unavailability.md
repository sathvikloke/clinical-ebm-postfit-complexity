# EXP3: OMI model robustness when measurements are unavailable at prediction time (from candidate C2)

**Status:** proposed execution contract; nothing has run.

## 1. Hypothesis and decision value

**H3.** When structured measurement blocks are masked at prediction time, models trained to expect missingness lose less pAUC than models trained on imputed complete data. Two kinds count as trained to expect missingness: native-missing HGB, and HGB with train-time random block dropout.

The blocks are:
- PR;
- one lead's st80+tamp;
- the global 40-column block.

The ordering found on the natural PR-missing stratum is descriptive only, since that stratum has about 18 events.

**Decision value.** The result shows whether missing-input robustness is a viable contribution axis for these data. If every strategy degrades equally, or native HGB dominates as P0193 predicts, the axis is closed.

**What changes between methods.** Only the missing-input strategy and the train-time masking. The test-time masks are identical across arms.

## 2. Inputs and unit

As in EXP1 §2. Natural missingness (D1):
- PR is missing in 476 rows;
- 583 rows miss at least one full input;
- the compact inputs are nearly complete.

## 3. Arms (full 74 inputs unless stated)

| Arm | Strategy |
|---|---|
| H-native | HGB with native NaN handling (SMART v1 "raw" mode without imputation) |
| H-median+ind | HGB on median imputation + indicators (the SMART v1 tree preprocessing) |
| H-drop | H-median+ind trained with random block masking at rate ρ ∈ {0.1, 0.25}. The masks follow the same block definitions as the test scenarios and are applied only to training rows. |
| G-median+ind | Spline GAM with median imputation + indicators (C_GAM recipe, but on full inputs) |
| H-iter+ind | HGB on iterative imputation (sklearn IterativeImputer, BayesianRidge, 10 iterations, fit in-fold) + indicators |

## 4. Test-time scenarios (frozen before outcomes)

Each scenario is applied to outer-evaluation rows only, by setting the listed columns to NaN:
- **S0:** none.
- **S1:** PR.
- **S2-ℓ:** st80_ℓ and tamp_ℓ for each lead ℓ with both measurements. Leads with only tamp (II, aVR) mask tamp only.
- **S3:** the 40-column remainder block (D3 definition).
- **S4-random-m:** m random columns matched to each structured mask's size, three fixed seeds.

## 5. Splits, tuning, seeds

- SMART v1 outer splits and inner rules.
- HGB grid as in v1; ρ is tuned on inner folds.
- Mask seeds: `SeedSequence([20261202, repeat, fold, scenario_index, draw])`.

## 6. Estimands

**Primary.** Degradation Δ_s = pAUC(arm, S_s) − pAUC(arm, S0) for each scenario. Aggregation is fold-first, then the mean of repeat means. The primary contrast is Δ(H-drop) − Δ(H-median+ind) averaged over S1–S3.

**Secondary:**
- BCE degradation;
- the structured-vs-random mask contrast;
- natural PR-missing stratum metrics, pooled within repeat, labelled secondary, and reported only if the support rule of 20 positives and 20 negatives holds; otherwise INSUFFICIENT_SUPPORT.

## 7. Uncertainty, multiplicity, progression

- **Uncertainty.** Per-repeat paired degradations and their ranges. Descriptive development fold SD of pAUC is about 0.02. That is not the sampling uncertainty of a paired contrast, so inferential precision is unestablished; Codex chooses the method (see EXP1 §9.4).
- **Multiplicity.** The many lead scenarios are summarized as a mean and a worst case. Codex chooses one primary contrast before running.
- **Progression (engineering).** The primary contrast must favor H-drop by at least 0.01 pAUC in 3 of 3 repeats, with no loss on S0 greater than 0.005.

## 8. Validation and freeze

The whole experiment is development-only on the SMART derivation. These masks are synthetic (MCAR within block by construction), so they cannot validate real-world failure modes; P0195 shows that the mechanism matters.

A later external analysis of the external release's natural missingness would require reading external predictors. That is a separate Codex decision, outside this audit.

## 9. Outputs, compute, branches

**Outputs.** Per-arm, per-scenario aggregate tables, the mask inventory, receipts, and private OOF predictions.

**Compute.** 5 arms × 15 cells × at most 16 fits, plus ρ tuning. Masked evaluation is prediction-only: 5 arms × 15 cells × about 19 scenarios. The forecast is under 2 hours on 4 workers.

**Branches:**
- **Success:** H3 holds; Codex decides whether a robustness paper or a combination with C4 is worthwhile.
- **Null:** strategies within noise; the robustness axis closes.
- **Adverse:** H-drop hurts S0; report.
- **Invalid:** a mask applied to training rows by mistake, or a leak; stop and repair.

## 10. Unresolved choices for Codex

1. Masking realism, choose one:
   - (a) MCAR block masks only;
   - (b) also a "missing-like-natural" mask that samples PR missingness at its natural 11.8% rate;
   - (c) defer until external natural missingness is permitted.
2. Whether G-median+ind on full inputs is needed, or the compact GAM suffices.
3. Primary contrast: H-drop vs H-median+ind, or H-native vs H-median+ind.

## 11. Commands

None are implemented. The implementation work is:
- a masking-scenario module;
- arm builders;
- a coordinator reusing SMART v1 identities;
- tests for mask application scope, seed determinism, and the support rules.

## R05 note
See the matching candidate card's "R05 closeout additions" section for the first decisive comparison, controls, minimum result packet, resource forecast and branches; those take precedence where they refine this card. Inferential precision is unestablished; no CI or p-value was computed in this audit.
