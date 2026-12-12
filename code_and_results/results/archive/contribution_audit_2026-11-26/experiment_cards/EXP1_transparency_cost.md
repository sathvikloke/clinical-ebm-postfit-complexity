# EXP1: The measured cost of transparency, additive vs interaction-augmented additive vs boosting (from candidate C4)

**Status:** this is a proposed execution contract. Nothing in it has run, and no training is authorized until Codex selects and freezes it.

## 1. Hypothesis and why it changes a decision
- **H1.** On SMART OMI vendor features, an additive model with k ≤ 20 data-selected pairwise interactions closes at least half of the development pAUC gap between a pure additive model (k = 0) and tuned gradient boosting on the same inputs.
- **Why it matters.** If H1 holds, a transparent OMI model costs little accuracy on these measurements, and that model becomes the natural primary for any later external evaluation. If it fails, the result documents a real trade-off, and further work on additive OMI models is deprioritized.
- **What changes between methods.** Only the model family and the interaction budget. Inputs, folds, preprocessing rules and tuning budgets are shared.

## 2. Inputs, eligibility, outcome, unit
- **Input file.** `artifacts/public_readiness/acs/SMART_Derivation_dataset.csv`, sha256 `f0f0ee99…0e91`. It has 4,026 rows and 210 events.
- **Eligibility.** All released rows. The four all-missing rows (D1) stay in, flagged, and are handled by the same missing-input rule in every arm.
- **Outcome.** `Outcome_Occlusion_MI`, as released. It is chart-adjudicated by two reviewers per the source (DATA1 inventory). It is not a STEMI label.
- **Prediction time.** The prehospital ECG as released. Waveform-to-feature extraction is not reproduced.
- **Unit.** A released row (source-described as a patient). Exact-duplicate vector groups are kept within one fold. No patient or site identifiers exist.
- **Gap between this endpoint and the intended future use.** These are vendor (Philips) measurements in one research programme. Transfer to other vendors is untested (P0001, Discussion).

## 3. Methods compared (all from the same raw inputs)

| Arm | Inputs | Description |
|---|---|---|
| A0 = C_GAM | compact 25 | Spline GAM: median imputation + indicators, quadratic B-splines with 4 knots, standardized; L2 logistic over C ∈ {0.01, 0.1, 1, 10}. This is the frozen SMART v1 recipe. |
| A1-k | compact 25 | Additive model with k selected pairwise interactions, k ∈ {5, 10, 20}. Two implementation options are left for Codex (see §9). |
| A2 = EBM k = 0 | compact 25 | EBM-style cyclic boosted additive model with no interactions. Control: separates the fitting procedure from interactions. |
| A3 = random-k | compact 25 | The same as A1-k, but with k pairs drawn uniformly from the training fold with a fixed seed. Control: shows whether *selection* matters. |
| B = C_HGB | compact 25 | HistGradientBoosting grid as in SMART v1. This is the strong comparator. |
| A1-k-full, B-full = F_HGB | full 74 | The same comparison on full inputs, as a secondary family. |
| N = nested GAM+HGB average | compact 25 | Probability average with weights selected on inner folds only. Control: tests whether complementarity explains any gain (D2 overlap). |

**Shared settings:**
- **Calibration:** sigmoid, 3 grouped inner folds, ensemble = False; all transforms sit inside the calibrated estimator. This is the same as SMART v1.
- **Thresholds:** none designed. This experiment is ranking- and probability-focused.

## 4. Splits, tuning, seeds, stopping, selection
- **Outer splits.** The existing SMART v1 split manifest is reused: 5 folds × repeats 2027, 2028 and 2029. Split digest `66bda9c9…a84a177`, group digest `fc63d257…b435a8c4`. A0, B and B-full then already exist as frozen cells, and their reuse must be verified by identity.
- **Inner tuning.** 3 grouped inner folds, with the same selection rule as v1: maximum mean pAUC, then AP, then minimum BCE, then declared order.
- **Tuning budget.** At most 12 candidates per arm per cell, matching HGB's v1 grid size.
  - A1 grid: k ∈ {5, 10, 20} × regularization ∈ 4 levels = 12.
  - A2: 4 learning-rate or leaf settings × 3 = 12.
- **Interaction selection** happens only inside training folds; for EBM, FAST ranking on the inner training rows.
- **Seeds.** `derive_seed` as in SMART v1. Random-k uses the seed `SeedSequence([20261201, repeat, fold, k])`.
- **Stopping.** All cells must run to completion. Each cell identity gets at most 2 attempts. A non-converging fit is retried once at a higher iteration count, as in v1. No early stopping on outer data.

## 5. Primary estimand and other metrics
- **Primary.** The gap-closure fraction on compact inputs at each k:
  - G_k = (pAUC(A1-k) − pAUC(A0)) / (pAUC(B) − pAUC(A0));
  - pAUC is McClish-standardized with max_fpr = 0.1;
  - computed from fold-first means, then the mean over the 3 repeats. The numerator and denominator are reported separately.
- **Secondary.** Absolute pAUC, AP, AUROC, BCE and Brier for every arm; the term count; and the interaction-stability index, i.e. the Jaccard of selected pairs across the 15 cells.
- **Aggregation.** The same as SMART v1: fold-first, then repeat means. Repeats are never pooled as independent observations.

## 6. Uncertainty, multiplicity, progression rule
- **Uncertainty.** Descriptive spread only: per-fold pAUC SD is 0.018–0.026 for these arms (SMART v1 fold_metrics), the repeat-mean range is 0.003–0.007, and each fold has 33–48 events. Fold SD across overlapping cross-validation partitions is **not** the sampling uncertainty of a paired method contrast, so no resolvability or power conclusion is drawn here. The uncertainty method for paired contrasts is an analysis choice Codex must make before running; options are listed in §9.
- Report per-repeat paired differences and their range. A grouped bootstrap of outer rows within repeat (group = duplicate-vector group) is an option for Codex; no p-values are prespecified.
- **Multiplicity.** Three k values, with k selected by inner folds as the primary. The remaining k values are descriptive.
- **Engineering progression rule** (not a clinical margin), to be frozen by Codex. Proceed to the conditional external stage only if all of these hold:
  - G_selected ≥ 0.5 in at least 2 of 3 repeats;
  - mean pAUC(A1) − pAUC(A3) > 0, so selection beats random;
  - BCE(A1) ≤ BCE(A0).
  - Justification: these are engineering thresholds that make the decision rule explicit; they are not clinical or statistical margins. Half the observed compact gap is about 0.017 pAUC (0.769 − 0.736 = 0.033). Whether a difference of that size can be distinguished from resampling variation is unestablished, and must be addressed by the uncertainty method Codex selects.

## 7. Validation labelling and freeze points
- **Development.** The SMART derivation has been used repeatedly: SMART v1 and this audit's D1–D6. Every result here is development evidence.
- **Freeze.** Before any external computation, Codex freezes the selected k rule, the final model recipe, the comparator, the external metrics and the analysis plan.
- **External.** The SMART external release (3,287 rows, 209 events, two pooled sites) is used once, for the selected A1 and for B. It is not an entitlement, and the remaining exposure history must be disclosed (see `logs/BOUNDARY_INCIDENTS.md` BI-1).
- **If the external stage is not authorized,** the claim narrows to a development-only trade-off curve.

## 8. Outputs, compute, profile, branches
- **Outputs:**
  - per-cell result receipts and OOF predictions (private);
  - fold, repeat and overall tables;
  - the term inventory per model;
  - the interaction-stability table;
  - resource table;
  - completion and verification receipts;
  - all mirroring the SMART v1 package layout.
- **Compute bounds.**
  - A1 and A3: 3 k × 15 cells × (12 inner + 4 calibration) fits.
  - A2: 15 × 16.
  - N: 15 × (inner averaging only).
  - The full-input family doubles the A1 and A1-full counts.
  - Ceiling: 4 CPU workers and 1 thread each. Forecast from v1 HGB timing (about 9 s per cell): under 2 hours total, but EBM must be profiled on one cell first.
  - Stop and report if the profile exceeds 10 minutes per cell.
- **Branches:**
  - **Success.** Progression holds; Codex decides on the external stage.
  - **Null.** G ≈ 0, or A1 ≈ A3. Report the measured trade-off and stop; no external stage.
  - **Adverse.** A1 below A0. Report it, and check whether the cause is fitting (A2) or overfitting of the interactions.
  - **Invalid.** Identity mismatch, a fold leak, or a non-reproducible baseline. Repair once within the audit rules, or stop.

## 9. Unresolved choices for Codex
1. **Interaction implementation:**
   - (a) EBM via the `interpret` package (public PyPI; not installed; a dependency decision);
   - (b) sklearn spline GAM with tensor-product spline terms for the top-k pairs, ranked by an inner-fold screening statistic. No new dependency, but a new implementation;
   - (c) both, with (b) primary.
   - Which to choose turns on whether the "EBM" term in the literature (P0088, P0089, P0196) must be matched exactly.
2. **k selection:** inner-fold selection vs a prespecified k = 10.
3. **Whether the full-input family is co-primary or secondary.**
4. **Uncertainty method for paired contrasts.** Options: (a) a grouped bootstrap over outer-evaluation rows within each repeat, with duplicate groups as units; (b) the corrected resampled t approach (Nadeau–Bengio style) over the 15 fold differences; (c) descriptive only, with no inferential claim. Fold SD alone is not sufficient.

## 10. Commands
No interface for this experiment exists yet. Implementation work needed:
- a new package (e.g. `src/ecg_transparency/`) reusing the SMART v1 split manifest by identity;
- new arm builders;
- the interaction selector;
- term-count and stability reporting;
- a coordinator mirroring `ecg_smart_reciprocal`;
- tests.

Existing verified interface for inputs: `.venv/bin/python scripts/contribution_audit.py intake` binds the identities only. No training command is provided here.

## R05 note
See the matching candidate card's "R05 closeout additions" section for the first decisive comparison, controls, minimum result packet, resource forecast and branches; those take precedence where they refine this card. Inferential precision is unestablished; no CI or p-value was computed in this audit.
