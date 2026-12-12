# UNEXECUTED PROPOSAL — for Codex decision only

## Card A (proposal only, not executed): term-specific post-fit reweighting comparator

- **Question.** Does the single global pair factor behave differently from the nearest published operation, term-specific post-fit reweighting (Greenwell et al. 2023, L01, Algorithm 1), under the same training-only selection discipline? In particular, does the full/half calibrated-BCE reversal also appear?
- **Motivating observation.** L01 rescales each fitted EBM term by a nonnegative LASSO coefficient through `scale()`, without refitting the EBM. However:
  - lambda is chosen on the test set, which the authors acknowledge as leakage;
  - the objective is sparsity;
  - there is no recalibration, training-size comparison or repeated splits.

  Source: `literature/claim_checks.json` items 1–3.
- **Why existing evidence cannot answer it.** The v5/v6 matrices contain only global RAW and PURE pair factors. No term-specific post-fit comparator exists in the repository.
- **Single controlled operation.** For each of the 45 existing parents:
  - Use features equal to the per-term contributions of the existing calibration clones on their held rows (OOF).
  - Fit a nonnegative L1 logistic path on a fixed lambda grid declared in advance.
  - Select lambda by the same three meta-fold BCE rule (and the one-SE variant).
  - Recalibrate with the v6 sigmoid and apply the v6 cutoff rule.
  - Evaluate on the same outer rows against GLOBAL, RAW_ADAPT, ADD_F and HGB4_F.

  No EBM parent or clone refit is involved.
- **Required controls.** The existing GLOBAL/RAW arms and controls, the same clones, the same folds and the same aggregation. The lambda grid is fixed before any outcome is seen.
- **Data.**
  - Available: 45 parents, 135 clone models and the frozen partitions.
  - Missing: per-term OOF contributions. Only the summed z_base and I_raw are saved, so model loading and `eval_terms` inference on the clones are required.
- **Projected work.**
  - New inference: 135 clone component extractions plus 45 parent extractions. This was measured at about 0.006 s per call on 803 rows in v5.
  - New fits: 4 LASSO path fits per parent (180 total), plus sigmoids. With a 20-point grid that is about 20 × 4 × 45 = 3,600 sigmoid fits; the measured v6 rate was 260 in 0.18 s.
  - LASSO path runtime has not been profiled. A profiling run on one parent is required before any forecast.
- **Stopping rule.** One fixed grid, one pass, all contexts, no regridding after outcomes.
- **Branch outcomes.**
  - A similar reversal would indicate the behavior is generic to post-fit reweighting under training-only selection.
  - A clearly different pattern would make the global-factor restriction the operative distinction.
  - A null result leaves the mechanism unresolved.
  - Invalid: any outer-row use in lambda or cutoff selection.
- **Limits.** Exploratory reuse of inspected development data. It is not independent confirmation and not a faithful replication of L01, because the objective differs. It requires explicit Codex authorization: v6's decision states that no new selector search is launched automatically.
