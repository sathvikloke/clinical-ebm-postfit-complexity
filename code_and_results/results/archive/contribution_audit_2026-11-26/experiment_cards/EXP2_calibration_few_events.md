# EXP2: Calibration maps for strong OMI models with few events (from candidate C1)

**Status:** proposed execution contract. Nothing has run.

## 1. Hypothesis and decision value
- **H2.** With about 170 training events per outer fold, a low-variance calibration map (Beta or Platt) applied to the same fitted HGB gives lower outer-fold BCE than isotonic or no calibration, at pAUC unchanged within 0.005.
- **Decision value.** It settles which probability step any next OMI model should use. It also tells us whether probability quality, rather than ranking, is where a modest reproducible benefit is available.
- **What changes between methods.** Only the calibration map. The base fits are identical.

## 2. Inputs and unit
These are the same as EXP1 §2: SMART derivation, released outcome, released row unit, and exact-duplicate grouping.

## 3. Arms

All arms share one base fit per cell: the HGB selected by the SMART v1 inner rule, refit on the outer-training rows.

| Arm | Calibration |
|---|---|
| U | None (raw HGB probabilities) |
| S | Sigmoid / Platt, 3 grouped inner folds, ensemble = False. This is the frozen SMART v1 configuration. |
| S-cf | Sigmoid, cross-fitted, ensemble = True |
| I | Isotonic, 3 grouped folds |
| B | Beta calibration (three-parameter), 3 grouped folds |
| V | Venn-Abers (inductive, 3 grouped folds; point probability from the interval) |
| O | Intercept-only shift on the logit. Control: separates the base-rate offset from the shape of the map. |

The secondary family repeats the same arms on C_HGB (compact) and on the published-RF recipe.

## 4. Splits and seeds
- Reuse the SMART v1 outer splits and the inner calibration folds (`cal_research_fold`) by identity.
- No tuning of calibrators beyond their own fitting.
- Seeds as in v1.

## 5. Estimands
- **Primary.** Outer-fold BCE (clip 1e-15) for each arm, fold-first, then the mean over repeats. Paired differences vs S.
- **Secondary:**
  - Brier score;
  - calibration slope and intercept (logistic regression of the outcome on logit(p) on outer rows; descriptive only, with no fitting used for selection);
  - a smoothed, bin-free calibration error;
  - the fixed-bin discrepancy from D2, for continuity;
  - pAUC and AP as guardrails;
  - the number of clipped predictions. Isotonic yields exact 0/1 values; F_PUBLISHED_RF had 160 in D2.

## 6. Uncertainty, multiplicity and progression
- **Precision.** Descriptive only: fold BCE SD for F_HGB is 0.0116 (SMART v1), and D2 bin-dependent calibration discrepancies are at most 0.016. Fold SD across overlapping partitions is not the sampling uncertainty of a paired contrast, so inferential precision is unestablished. Report per-repeat paired differences and their ranges; the uncertainty method is Codex's choice (EXP1 §9.4).
- **Multiplicity.** Six non-baseline arms, all descriptive except one prespecified primary contrast, chosen by Codex: (a) B vs S, or (b) the best-of-inner-BCE arm vs S.
- **Progression rule** (engineering): the primary contrast improves BCE in 3 of 3 repeats, with a mean pAUC change of at least −0.005.

## 7. Validation and freeze
- **Development** is the SMART derivation (reused).
- **External stage (conditional).** Codex freezes the calibrator choice first, then evaluates S and the chosen arm once on the SMART external release. That release has a different reported prevalence (6.4% vs 5.2%), so this stage is the natural test of calibration transport. The P0035 prior-shift correction is a prespecified, label-free comparator.

## 8. Outputs, compute and branches
- **Outputs:** per-arm OOF probabilities (private), aggregate tables, the calibration-curve data as aggregate bins, and receipts.
- **Compute.** One base HGB fit per cell, reusable from the SMART v1 inner selection: the base can be refit deterministically, or the stored uncalibrated estimator can be reused if it is accessible. The calibrator fits are trivial. Total: under 30 minutes on 4 workers.
- **Branches:**
  - **Success.** Progression holds; Codex decides the external stage.
  - **Null.** All arms within 0.001 BCE; report and stop.
  - **Adverse.** Calibration worsens BCE (as in P0192); report it.
  - **Invalid.** The base fits differ across arms; stop and repair.

## 9. Unresolved choices for Codex
1. **The primary contrast,** (a) or (b) above.
2. **Base-fit source:**
   - (a) refit HGB deterministically from the v1 selected hyperparameters;
   - (b) extract the uncalibrated estimator from the saved `CalibratedClassifierCV` (ensemble = False keeps one base estimator fitted on all outer-training rows). Option (b) needs no refit, and its feasibility should be checked read-only first.
3. **Beta and Venn-Abers:** implement them in-house (small) or add dependencies (`betacal`, `venn-abers`; neither installed).

## 10. Commands
None implemented. Implementation needed:
- a calibration-comparison module reusing SMART v1 identities;
- the arm calibrators;
- metric tables;
- tests: monotonic maps, clipping counts, paired-difference arithmetic.

## R05 note
See the matching candidate card's "R05 closeout additions" section for the first decisive comparison, controls, minimum result packet, resource forecast and branches; those take precedence where they refine this card. Inferential precision is unestablished; no CI or p-value was computed in this audit.
