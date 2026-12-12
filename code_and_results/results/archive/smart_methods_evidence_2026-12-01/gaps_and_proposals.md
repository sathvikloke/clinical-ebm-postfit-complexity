# Gaps and bounded proposals (unexecuted; Codex decides)

## Unresolved facts

| # | Missing fact | Attempted sources | Consequence for the contribution question | Other work runnable? |
|---|---|---|---|---|
| G1 | Primary origin and exact wording of the one-SE rule (usually attributed to Breiman et al. 1984; ESL Sec 7.10) | ESL author site served a bot-check page (L21), not bypassed; no second route tried | Citation provenance for RAW_1SE_BASELINE only; the rule is not claimed as new | Yes |
| G2 | Whether the SMART source study (L16) reported any proper-scoring-rule or calibration metric outside its main text | Historical full text P0001 (no "Brier" token); Extended Data not inspected | Determines whether "probability-loss evaluation on SMART" is already reported | Yes |
| G3 | Exact wording of the SMART OMI outcome branches (TIMI 0–1, TIMI-2/stenosis/troponin branch) | Eligibility memo summary of PMC10353937; not re-quoted from the source Methods in this sprint | Fact card F03 relies on a secondary summary | Yes |
| G4 | Published versions of L02, L03, L09, L20 and L04's KDD 2022 full paper | Only preprint/arXiv versions read | Version differences unverified; no counts are combined across versions | Yes |
| G5 | EBM interaction-term stability under resampling in the published literature | One targeted search found none; L08/L09 cover GAM/regression stability | A single search is not proof of absence | Yes |
| G6 | Patient/site identifiers and released feature units for SMART | Existing eligibility memo; unchanged | Limits physiological interpretation and independence claims (unchanged) | n/a |
| G7 | Compatible independent public OMI cohort | Bounded eligibility review (Lane B, 2026-11-29) | No fresh external confirmation possible now | n/a |

## Resolved without a card: training-selected versus outcome-best alpha

The literature lane's input 1 (the Van Calster et al. 2020 Sec 3.3 analogue) asks whether the training-selected alpha departs from the outcome-best alpha more at half than at full training. The per-context inputs already exist in the sealed v6 execution aggregates: `docs/results/smart_recipe_shrinkage_v6/selected_alpha.csv`.
- **Training side:** `RAW_ADAPT_alpha`, `RAW_1SE_BASELINE_alpha` and `train_mean_bce_<alpha>`.
- **Outer side:** `outer_cal_bce_<alpha>` and the descriptive `outer_best_alpha_descriptive` for all 45 contexts.

No fit, inference or data read is needed. Any summary or association statistic over those columns is a statistical analysis owned by Codex. This packet does not compute one.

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

Zero further cards. No proposal for new architectures, cohorts or preprocessing survived the master's constraints.
