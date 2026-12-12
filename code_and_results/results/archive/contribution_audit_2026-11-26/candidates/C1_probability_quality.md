# C1: Probability quality of strong OMI risk models when events are few

**Status:** candidate, provisional until the second-reader checks are reconciled. **Type:** reproducible methodological finding / adaptation with a specific missing comparison. This is not a new algorithm.

**One-sentence question.** When only about 170 OMI events are available for training, which post-hoc calibration procedure gives the most reliable probabilities for a strong boosting model without degrading its ranking? Does the answer hold when the event rate shifts?

## Practical problem (plain language)
A risk tool for chest-pain patients is useful only if "10% risk" really means about one in ten. With few positive cases, the step that converts model scores into probabilities is itself fitted on very little data, and published OMI models seldom report how well that step works.

## Limitation in the strongest relevant work
- **P0001** (SMART, Results and Methods; card P0001): uses a 5-fold isotonic-calibrated RF. No calibration metric appears in the retrieved text, and its risk bands are fixed on derivation density plots.
- **P0012** (reuse of ECG-SMART at a new site, for significant CAD rather than OMI; Results, Fig 2): calibration slope 1.457 with under-prediction, and the authors say recalibration would help. Second-reader correction (K1): the reported discrimination (AUROC 0.792) belongs to a covariate-adjusted logistic model that includes the ECG-SMART score, not to the score alone. Whether the calibration figure refers to the score alone or to the adjusted model was not verified, so treat it as uncertain.
- **P0035** (Tables 2 and 4): all 11 component outputs were miscalibrated after transport, and a label-free prior-shift correction fixed most of it.
- **P0191 vs P0192 disagree on post-hoc calibration** (see the contradiction log):
  - P0191 (Table 2): Platt or isotonic calibration cuts boosted-tree cross-entropy by about 21%, and Platt beats isotonic below about 2,000 calibration cases.
  - P0192 (Results, Figs 14 and 22): for strong modern models such as CatBoost and EBM, post-hoc calibration often does not help log-loss. Venn-Abers and Beta calibration were best, and isotonic slightly hurt. The comparison confounds the calibrator with the training data lost to the held-out split. Second-reader correction (K2): the evaluated models were not hyperparameter-tuned (§5.3, author-stated), and there were no statistical tests (§5.4).

## Local evidence (development only)
From D6 row 3 (D2_probability_quality.csv):
- The weighted absolute calibration discrepancy is 0.0065–0.0163 across arms; F_HGB is at 0.0098.
- F_HGB's mean prediction is 0.0589 against an event rate of 0.0522, and C_HGB's is 0.0553. The other arms are within 0.0005.
- F_PUBLISHED_RF (isotonic) has 160 clipped-BCE predictions; every other arm has 0.
- The absolute discrepancies are small, so any gain will be modest.

## Intervention and expected mechanism
Hold the fitted boosting model fixed and compare calibration maps: none, sigmoid/Platt, isotonic, Beta, and Venn-Abers or a smoothed isotonic. Each is fitted with the same group-isolated inner folds, plus a cross-fitted "ensemble=True" variant. The hypothesized mechanism is that low-variance parametric maps (Beta or Platt) generalize better than isotonic with about 170 events. That is the P0191 small-sample regime, which P0192 does not test.

## Closest prior work and residual difference
- **P0191**: Platt vs isotonic for boosting on 8 UCI datasets.
- **P0192**: 21 learners on 30 TabArena tasks.
- **P0231**: isotonic is a strong simple baseline.
- **P0035**: prior-shift recalibration on ECG.
- **P0006**: uncertainty for ACS.

The residual difference is a low-prevalence (5%) clinical task with about 210 events, studied under group-isolated cross-fitting. Probability quality is evaluated both in development and, conditionally, under a documented prevalence shift: the SMART external release reports 6.4%. This is an application of established calibrators. The contribution would be a controlled, reproducible finding, not a new method.

## Measurable benefit and estimand
- **Primary:** BCE on outer-evaluation rows, fold-first and then averaged over repeats, for each calibrator applied to the same base fits.
- **Secondary:**
  - Brier score;
  - calibration slope and intercept from logistic recalibration of logit(p) on outer rows (descriptive only);
  - a bin-free calibration error, e.g. a kernel or smoothed ECE;
  - pAUC as a guardrail.
- **Benefit direction:** lower BCE with pAUC no more than a prespecified tolerance below the uncalibrated or sigmoid model.

## Baselines, comparators, controls
- **Simplest credible baseline:** the existing sigmoid calibration (F_HGB as frozen in SMART v1), plus an uncalibrated HGB.
- **Strong contemporary comparators:** Venn-Abers or Beta calibration (P0192), and the published isotonic RF recipe.
- **Attribution controls:**
  - the same base fits across calibrators, so only the calibration map differs;
  - a calibration-split-size control (calibration fitted on the same inner folds);
  - the prevalence-shift correction of P0035 as a no-label comparator for the external stage.
- **Equal budget:** each calibrator gets the same inner data and no extra tuning.

## Separation and coverage
- **Development:** SMART derivation, 5 folds × 3 repeats; the existing splits are reused for comparability.
- **Selection rule:** fixed before outcomes, as one of two alternatives for Codex: (a) the calibrator with the best inner-fold BCE, or (b) a prespecified single primary calibrator.
- **Final evaluation:** conditional on Codex freezing the protocol, the SMART external release. It has 3,287 rows and 209 events and differs in reported prevalence. It is two pooled sites with no identifiers, and the protocol must preserve that limit.

## Costs
Calibration fitting is negligible next to base fitting. For F_HGB the recorded training cost is about 9 s per cell in SMART v1, from the resources table. Inference latency is unchanged in kind (D4).

## Observations that would make the candidate uninteresting
- Every calibrator falls within about 0.001 BCE of the sigmoid baseline in all repeats. D2 suggests this is plausible.
- Or the benefit appears only through pAUC loss.
- Or P0192's finding that strong models do not benefit simply reproduces with no regime-specific insight.

## Strongest alternative explanation
Apparent gains could reflect the base model's over-prediction, which a constant intercept shift would fix, rather than a better map. The intercept-only control separates the two.

## Conditional story
Researchers building OMI risk tools from a few hundred events need to know whether their probability step is the weak link. If a specific, inexpensive calibration choice consistently reduces probability error at fixed ranking, and does so under a documented prevalence shift, others can adopt it. Any patient benefit remains hypothetical.

## Feasibility facts
| Item | Status |
|---|---|
| Data | Present: SMART derivation local; external reserved |
| Endpoint | Verified as released (`Outcome_Occlusion_MI`) |
| Measurements | Present |
| Compute | Forecast small; base HGB fits already profiled at about 9 s per cell |
| Comparators | sklearn sigmoid and isotonic available. Beta and Venn-Abers need implementation or packages, which are not installed |
| Independent validation | Limited: one external release, two pooled sites, no identifiers |

**Flags:** novelty is unresolved, since this is a known-method comparison. Clinical significance of discrepancies of about 0.01 is unresolved.

## R05 closeout additions (2026-11-27)

**Calibration-event support** (SMART v1 frozen splits; `diagnostics/R05_calibration_event_support.json`):

| Quantity | Events | Rows |
|---|---|---|
| Outer-training rows per cell | 162–177 | — |
| Each of the 3 research-calibration folds | 42–74 | 1,071–1,077 |
| Inner tuning folds | 40–70 | — |
| Outer-evaluation folds | 33–48 | 803–808 |

With `ensemble=False`, the sigmoid map is fitted on out-of-fold predictions covering all outer-training rows (about 162–177 events). A held-out single-split calibrator would see only about one third of those.

**Separating selection from evaluation.**
- Calibrator choice, if data-driven, uses inner-fold BCE computed only on outer-training rows.
- Outer-evaluation rows are used only for the final development comparison.
- The external release is used at most once, after Codex freezes the choice.

**Descriptive vs guaranteed.** The D2 bin-dependent discrepancy is descriptive. It is not a calibration guarantee. The observed F_HGB over-prediction (mean 0.0589 vs rate 0.0522) motivates investigation; it does not show that a replacement calibrator will help.

**Strong ordinary alternatives that could erase any gain:**
- the existing sigmoid;
- an intercept-only shift;
- isotonic;
- the P0035 prevalence-shift correction (at the external stage).

**First decisive comparison:** Beta (or the inner-selected calibrator) vs sigmoid on identical base fits, by outer BCE. Controls: an intercept-only arm and an uncalibrated arm.

**Minimum result packet:**
- per-arm BCE, Brier, slope and intercept;
- clipped counts;
- pAUC guardrail;
- calibration-event support per cell.

**Resource forecast:** under 30 minutes, if base fits are reused (unverified until the read-only extraction of the base estimator is checked).

**Branches:**
- Favorable: consistent BCE gain at stable pAUC.
- Null: within about 0.001 BCE.
- Adverse: calibration worsens BCE.
