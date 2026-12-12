# C4: The measured cost of transparency for feature-based OMI detection

**Status:** candidate, provisional. **Type:** measured trade-off, with a possible adaptation: additive models with selected pairwise interactions. This is not a new algorithm.

**One-sentence question.** How much of the development discrimination gap between a fully additive OMI model and gradient boosting is closed by an additive model that allows a small number of selected pairwise interactions (GA2M/EBM)? What does each step cost in interpretability, measured as the number of terms?

## Practical problem
Clinicians and reviewers can inspect an additive model term by term, but on these OMI measurements it currently ranks patients noticeably worse than gradient boosting. If most of that gap comes from a few interactions, a model that stays inspectable could recover most of the accuracy.

## Limitation in the strongest relevant work
- **P0001** (Methods, card): compares 10 classifiers including LR and gradient boosting, but tests no additive splines or EBM.
- **EBM precedents elsewhere:**
  - P0088 (holdout results): EBM matched boosted trees on AUROC with the best Brier score.
  - P0089 (§3.2): EBM came within 0.004 AUC of HGB.
  - P0251 (Table 5): tuned LR within 0.004 of EBM.
  - P0196 (Table 3): de novo EBM and GAM match translated black-box nomograms.
- **No OMI study measures this gap on vendor features** (search coverage below; this is not proof of novelty).
- **Known risks:** EBM importance degrades with correlated features (P0254, §6.1), and concurvity among correlated features makes shape functions ambiguous (P0212, §4.3).

## Local evidence (SMART v1 and D2)
- **Development pAUC** (fold-first, mean of 3 repeats): C_GAM 0.7357, C_HGB 0.7688, F_HGB 0.7900, R_GAM (reciprocal interaction terms) 0.7352. Hand-crafted reciprocal interactions did not close the gap.
- **Error overlap** at the frozen policies (D2_error_overlap.csv): C_GAM vs C_HGB missed-positive Jaccard 0.56–0.62, against 0.90–0.95 for R_GAM vs C_GAM. The additive and boosted models make substantially different errors at their own, differing operating points (OOF specificity 0.893–0.896 vs 0.872–0.880). This is not evidence that combining them would help in deployment.
- **CPU latency (D4, narrow scope):** median loaded-model prediction calls were 1.42–1.94 ms for the GAM and 0.69–1.37 ms for HGB, on this laptop with 1 thread at batch sizes 1 and 128. Latency is therefore not proposed as this candidate's trade-off axis. That is a scoping choice, not a finding that latency could never matter.

## Intervention and mechanism
Data-selected low-order interactions. Candidates:
- an EBM with k ∈ {0, 5, 10, 20} pairwise interactions (FAST interaction detection inside training folds);
- or an equivalent: a spline GAM plus tensor-product terms for the top-k pairs ranked on inner folds.

Hypothesis: the boosting advantage is concentrated in few interactions (for example among ST80 leads, or between ST80 and basic context), so it can be captured additively.

## Closest prior work and residual difference
P0088, P0089, P0196, P0251, P0254 and P0212, plus P0001/P0002 for the task. The residual difference is a controlled accuracy-vs-terms curve on OMI with group-isolated nested tuning, matched against tuned boosting, on both compact (25) and full (74) inputs.

## Measurable benefit and estimand
- **Primary:** the fraction of the gap closed, (pAUC_model − pAUC_C_GAM) / (pAUC_HGB − pAUC_C_GAM), on matched inputs, fold-first then averaged over repeats. The absolute pAUC differences are reported alongside it.
- **Secondary:** AP, BCE and Brier; term count; and term stability, meaning how often the same pairs are selected across folds and repeats.

## Baselines, comparators, controls
- **Simplest credible baseline:** C_GAM (spline GAM, k = 0).
- **Strong comparator:** tuned HGB on the same inputs (C_HGB / F_HGB, already in SMART v1). Optionally the published RF recipe.
- **Attribution controls:**
  - a randomly chosen k pairs with the same k, to show that selection matters;
  - an EBM with k = 0, to separate EBM's boosting-style fitting from interactions;
  - a nested GAM+HGB average, to test whether complementarity alone (D2) explains the gain.
- **Equal tuning budget** (same number of candidates and inner folds).

## Separation and coverage
- **Development:** SMART derivation, the same outer folds and repeats as v1.
- **Selection:** the value of k is chosen by inner-fold pAUC. Alternatively, Codex can prespecify k.
- **External:** conditional on Codex freezing the protocol, a single evaluation on the external release of the selected interpretable model and of the boosting comparator.

## Costs
EBM fitting is slower than HGB. It should be profiled on one cell first; the forecast is minutes per cell on 4 CPU workers. Inference stays in milliseconds. Term count is the interpretability cost proxy; it is not a measure of human understanding.

## Observations that make it uninteresting
- Interactions close less than about a quarter of the gap; k = 20 remains far below HGB.
- Or random pairs perform the same as selected pairs.
- Or plain EBM with k = 0 already equals HGB, in which case the gap was a GAM fitting artifact. That would itself be a reproducible finding.

## Strongest alternative explanation
The gap may stem from high-order or threshold effects that low-order terms cannot express. Or the spline GAM's limits (4 knots, 129 columns, L2) are binding rather than the lack of interactions. The EBM k = 0 control tests the second explanation.

## Conditional story
Researchers who want inspectable OMI models need to know the accuracy price of transparency on these measurements. If a model with about 10 interactions recovers most of the gap, transparency is cheap here. If it does not, the result documents a real trade-off. Either way, the downstream clinical benefit remains hypothetical.

## Feasibility facts
| Item | Status |
|---|---|
| Data | Present |
| Endpoint | Verified |
| Measurements | Present |
| Compute | Forecast moderate; needs a profile |
| Comparators | HGB present. EBM needs the `interpret` package (not installed; public PyPI) or a sklearn tensor-spline implementation |
| Independent validation | Limited: one external release |

**Flags:** novelty is unresolved; EBM on clinical tabular data is common. The interpretability measure is a proxy.

## R05 closeout additions (2026-11-27)

**Method effects vs input-information effects.**
- C_GAM and C_HGB share the same 25 inputs, so their 0.033 pAUC gap (0.736 vs 0.769) is a **method** gap at matched inputs.
- The 0.054 gap between C_GAM and F_HGB (0.790) mixes method with **input information**, because F_HGB also receives 49 additional columns.
- The C_HGB vs F_HGB difference (0.021) is an input-information effect within one method family.
- A method contribution must therefore be judged at matched inputs: compact vs compact, and full additive vs full boosting. The full-input family must never be compared across input sets.

**What a positive result would establish.** At most a reproducible methodological finding or an adaptation: a known interaction-augmented additive model class (GA2M/EBM) applied to OMI vendor features, with a measured accuracy-vs-terms curve. It would not be a new algorithm. Novelty cannot be inferred from the absence of a prior paper using this endpoint and release.

**Credible baselines from the literature that must be included or matched.**
- EBM with interactions (P0088, P0089, P0196).
- Spline GAM, i.e. C_GAM.
- Tuned boosting (C_HGB/F_HGB).
- A nested GAM+HGB average.

**First decisive comparison.** Compact A1-k (k chosen on inner folds) vs C_HGB, at matched inputs and on identical folds. Controls: random-k (A3) and EBM k=0 (A2).

**Minimum result packet:**
- per-cell metrics for A0, A1-k, A2, A3, B and N;
- the gap-closure fraction with its numerator and denominator;
- term counts and pair stability;
- resources;
- verification against the frozen v1 cells for A0 and B.

**Resource forecast.** SMART v1 recorded about 9 s per cell for HGB and about 0.8 s for GAM. EBM is unprofiled, so the forecast is unverified until a one-cell profile exists.

**Branches.**
- Favorable: k ≤ 20 closes ≥ 0.5 of the matched-input gap, and selected pairs beat random pairs.
- Null: interactions do not beat random pairs, or close little of the gap.
- Adverse: A1 underperforms A0.

Each branch is interpreted only as development evidence.
