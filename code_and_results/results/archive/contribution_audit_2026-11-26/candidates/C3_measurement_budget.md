# C3: Which released measurements account for the full-vs-compact accuracy gap

**Status:** candidate, provisional. **Type:** reproducible methodological finding (feature-budget analysis). It is heavily overlapped by prior work from the source group.

**One-sentence question.** Which groups of released ECG measurements explain the development pAUC gap between compact boosting (25 inputs, 0.769) and full boosting (74 inputs, 0.790)? How stable is that attribution when events are few?

## Practical problem
Compact models are easier to audit and port. Knowing which measurements carry the extra accuracy tells developers what they lose by simplifying.

## Limitation in the strongest relevant work
- **The source group has already compared feature subsets:**
  - P0002 (Results, Performance of the hybrid subset): expert, data-driven and hybrid subsets, finishing with the 73-feature hybrid.
  - P0001 (Methods, ECG methods): 554 features narrowed to 73.
- **Feature-reduction precedents:**
  - P0181 (Table 2): MACE AUROC 0.98 with all 636 features, 0.91 with 73 and 0.90 with 50.
  - P0090 (Table 2): a 15-predictor EBM cost about 0.05 AUROC.
- **Selection stability at low events per variable is weak** (P0201, §4–5). For P0224 (§4, Table 2), the second-reader correction applies: whether estimated Markov-boundary masks beat the full feature set depends on the estimator. Grow-Shrink beats the full set in 35–99% of Ridge tasks, while TabPFN, GES and HITON-MB rarely do. The reader's original summary, "rarely beat the full set", was overstated.

## Local evidence (D3, D6 row 6)
- **Block permutation in F_HGB** (pAUC change): ST80 −0.20, remainder (40 heterogeneous columns) −0.125, basic context −0.02, other lead morphology −0.008, T amplitude −0.005.
- **Compact arms:** they rely more on basic context (−0.08 to −0.09).
- **Caveat:** permutation measures reliance of fitted models under correlated substitution. It is not the value of measuring a block.

## Intervention and comparison
Retrain HGB and an additive model under prespecified nested input budgets:
- compact;
- compact + PR;
- compact + each remainder sub-family, using the source's measurement categories where documented. D1 shows 40 of 74 meanings unverified, so the sub-families would be defined by name prefix and recorded as such;
- full.

Matched random-column budgets serve as controls.

## Closest prior work and residual difference
P0002, P0001, P0181, P0090 and P0201. The residual difference is a controlled budget curve for OMI with fixed folds and both additive and boosting learners. This is close to replication or extension of P0002. Novelty is weak, and Codex should weigh that heavily.

## Benefit and estimand
Development pAUC as a function of input budget, by learner, with repeat-level ranges. Secondary: AP and BCE.

## Baselines and controls
Compact and full models (already in SMART v1), with random budgets of equal size as controls. Columns are not electrodes or acquisition cost: all inputs come from the same 12-lead recording.

## Costs
About 12 fits per budget per cell for HGB, given the recorded grid.

## Observations that make it uninteresting
- The gap is spread across many columns with no structured block responsible.
- Or the P0002 subsets already reproduce the curve.

## Strongest alternative explanation
Measurements derived from the same signal may substitute for each other. The gap could reflect greater capacity to fit noise rather than information, but the fixed folds limit that.

## Feasibility facts
| Item | Status |
|---|---|
| Data | Present |
| Endpoint | Verified |
| Semantics | 29 of 74 features carry a source-documented meaning (D1_feature_support.csv) |
| Compute | Forecast moderate |
| Independent validation | Limited |

**Flags:** novelty is unresolved and likely weak, because of P0002. The cost interpretation is limited to columns.
