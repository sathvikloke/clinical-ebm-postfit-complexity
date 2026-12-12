# SMART nested selection v7: execution return for Codex

**Package status:** `EXECUTION_COMPLETE_EXCEPT_DETERMINISTICALLY_BLOCKED_IDENTITIES`. This is not `EXECUTION_READY_FOR_CODEX`, because one required identity could not be fitted. `package_receipt.json` lists every blocked item.

**Disposition:** the finite matrix ran to its end. It is complete except for **one inner identity that cannot be fitted under the frozen recipe**. Five calibrators depend on it, and two selector cells depend on those. All of these are recorded as BLOCKED, never filled in. Codex decides how the blocked half-lane cells enter the analysis.

**Claude computed no outer outcomes:** no outer labels were read, no outer metric was computed, and nothing was interpreted.

## Timing and identity

| Item | Value |
|---|---|
| Acknowledged | 2026-12-02T15:24:05Z (deadline 21:24:05Z) |
| Master / config SHA256 | `b0753463…` / `a4029ddf…` (both verified) |
| HEAD at intake | `a5fe968`, branch `codex/omi-results-analysis`, clean tree |
| Runtime | Python 3.13.9, NumPy 2.1.3, SciPy 1.15.3, pandas 2.2.3, scikit-learn 1.6.1, InterpretML 0.7.8, joblib 1.4.2 (matches the pinned v6 runtime) |
| F0 freeze (before the first real fit) | `10119cb1…`, 15:37:22Z |
| First real fit / last fit | 15:37:37Z / 15:44:05Z |
| Workers | 4 maximum, 1 thread each |

## What ran

**New inner EBMs**
- **Count:** 404 of 405 accepted. No accepted fit needed a second attempt.
- **Recipe:** every accepted fit matches the fitting signature the recipe implies for its own fit rows A_jk: rows, labels, groups, matrix, seed, bag seeds, bags and parameters.
- **Sentinel:** in every fit, the bin-weight total equals |A_jk|.
- **Scoring:** each fit scored only its inner holdout W_jk.

**New nested sigmoids**
- **Count:** 670 of 675.
- **Flags:** no orientation or degenerate flags, and no solver warnings.
- **Effective slopes:** 0.38 to 1.31, median 0.86.

**Reuse and limits**
- **Reused unchanged:** the 135 original clone component tables, all 45 final parents, all 225 final calibrators, cutoffs and prediction arrays, and the 90 control cells.
- **Not done:** no new final fits, no new final calibrators, and no outer or external inference.

## Counts

| Unit | Required | Delivered |
|---|---|---|
| Training-control loss keys (3 grids × 5 α × 3 folds × 45 contexts) | 2,025 | 2,025 keys: 2,020 values + 5 BLOCKED |
| Selector records | 270 (180 new, 90 reused) | 270: 178 new, 90 reused exact aliases, 2 BLOCKED |
| Arm cells (raw and calibrated views) | 405 (810) | 405: 403 references + 2 BLOCKED |
| Fixed-profile references (both views) | 225 (450) | 225 (450) |
| Control cells (ADD_F, HGB4_F) | 90 | 90, original identities and caveats |

## The blocked identity, in plain terms

**Which identity:** `half/r2029/f0/h0/nest/c2/w1`. It is one inner fold inside the held-fold-2 complement of one half-data context. It has 715 fit rows with 33 events.

**Why it can't be fitted:**
- Before every fit, the frozen recipe makes four early-stopping splits with a fixed 6-fold grouped, stratified rule.
- For this row set, the first split's held-out part has 120 rows and **0 events**.
- The frozen helper refuses that case ("single-class internal bag") before fitting starts.
- The split depends only on the rows and the fixed seed. Recomputing it read-only gives the same result, so a second attempt would fail the same way.
- Changing the recipe, bag scheme, split or seed is not authorized, so none was changed.
- No fit started, so no fit attempt was consumed.

**Consequence:** that context's NEST_CAL grid is missing its five held-fold-2 entries. Its NEST_CAL_MIN and NEST_CAL_PAIRED records are therefore BLOCKED.

**What was still completed for that context:**
- **Selectors:** its other four, computed and frozen.
- **Arms:** GLOBAL and both controls.
- **Nested calibration:** the ten sigmoids for held folds 0 and 1.

**Code change:** this is recorded as amendment A1 (`freezes/F0_AMENDMENT_A1.json`).
- It adds two new files only.
- No F0-frozen file changed, and no scientific rule changed.
- The other 44 contexts were completed by the unamended F0 code.

**Practical effect for analysis:**
- **Full lane:** all 15 contexts are complete for every arm. This includes the primary contrast, NEST_CAL_MIN vs LEGACY_CAL_MIN on calibrated full-lane BCE.
- **Half lane:** in outer fold r2029/f0, only one of the two half models has a NEST_CAL_MIN or NEST_CAL_PAIRED arm.

## What was checked

- **Nesting:** checked per held fold j from the saved memberships.
  - No inner learner's fit rows or groups touch its own W_jk, the held V_j, the outer E or the opposite half.
  - The three W_jk cover D_j exactly once.
  - The inner folds come from the specified `grouped_folds` and `derive_seed(…, "final_calibration_assignment")` calls, and the checker reproduced them.
- **Adversarial fixture:** a test built like the old construction (sigmoid fit rows exclude V_j, but its input producers were trained on V_j) is rejected by the ancestry validator.
- **Legacy reproduction:**
  - For all 45 contexts, the saved v6 meta-fold calibrated losses were recomputed from saved arrays and saved calibrators, with exact equality.
  - LEGACY_CAL_MIN equals v6 RAW_ADAPT in 45/45 contexts, and LEGACY_CAL_ABS1SE equals RAW_1SE_BASELINE in 45/45.
- **Producer tests:** 39 passed. They were recorded in F0 before the first fit.
- **Separate checker** (`scripts/check_smart_nested_selection_v7.py`; it imports none of the v7 producer code). **PASS.**
  - It recomputed all 2,020 loss values; the largest difference is 5.6e-17.
  - It re-derived all 268 computable selector choices with its own rules.
  - It matched every profile and arm reference to the source payload by hash, row order and cutoff.
  - The Platt gradient at every saved sigmoid is at most 5.8e-9.
  - All 280 protected input files are unchanged, and the v6 F2 hash still matches.
- **Corruption fixtures:** 14, each run on a scratch copy, and all 14 were rejected. They covered:
  - an altered source hash and an altered inner payload;
  - a missing or wrong inner fold, and a duplicate row;
  - held-j ancestor contamination;
  - a wrong selector profile, a wrong tie direction, and a swapped selector grid;
  - a missing or duplicate α cell, and an altered loss;
  - a changed threshold and a mismatched alias.

  The clean copy passes.
- **Checker repair:** the first corruption run falsely rejected the clean copy. The cause was the checker's CSV reader rounding the last digit (pandas' default float parser). The checker now reads floats exactly. That receipt is kept, and producer data were unaffected.

## Training-side selection facts

These are training-control facts only, not outer performance.

**Full lane, 15 contexts**

| Selector | α = 1 (no attenuation) | α < 1 |
|---|---|---|
| NEST_CAL_MIN | 2 | 13 |
| LEGACY_CAL_MIN | 5 | 10 |
| NEST_CAL_PAIRED | 10 | 5 |
| LEGACY_CAL_PAIRED | 12 | 3 |
| RAW_BCE_MIN | 8 | 7 |
| LEGACY_CAL_ABS1SE | 15 | 0 |

**Full-lane agreement between selectors**
- **NEST_CAL_MIN vs LEGACY_CAL_MIN:** same α in 7 contexts. NEST_CAL_MIN chose a larger α in 3 and a smaller α in 5.
- **NEST_CAL_PAIRED vs LEGACY_CAL_PAIRED:** same α in 8 contexts. NEST_CAL_PAIRED chose a larger α in 2 and a smaller α in 5.

**Half lane:** the same counts for the 30 half contexts (29 for the NEST selectors) are in `selection_distribution.csv` and `selection_agreement.csv`.

**Mean nested-calibration losses are lower than the legacy ones** at every α in the full lane (for example, 0.1279 vs 0.1300 at α = 0.75). These two grids are computed on the same held rows but from different calibrator inputs.
- The nested inner learners were fit on about 4/9 of T, not 2/3 of T. So a level difference between the grids is not evidence about outer performance.
- These numbers also do not show which selector wins.

## Cost

| Measure | Value |
|---|---|
| EBM fit wall time | 854 s summed; median 1.8 s per fit, max 15.0 s |
| Sigmoid fit wall time | 0.41 s summed |
| Span from first to last fit | 388 s |
| Full 4-worker run | 283 s |
| Worker peak memory | 266 MB |
| Private storage | 572 MB |
| Internal bags | 4 per fit |
| Implementation, tests and verification | about 24 minutes from acknowledgment to the sealed return (15:24:05Z to about 15:48Z) |

**Logical cost for a fresh deployment, as the master states:**
- **Legacy procedure:** 180 EBMs.
- **Nested procedure:** 585 EBMs.
- **Sigmoids:** each procedure needs 900.
- **This run:** cheaper only because it reused the cached v6 pipeline.

## Files

**Tracked**, in `docs/results/smart_nested_selection_v7/`. These contain no row data.
- **Losses and selections:** `training_control_losses.csv` (2,025 keys), `selectors.csv` (270), `selection_distribution.csv`, `selection_agreement.csv`, `training_control_grid_means.csv`.
- **References:** `profile_references.csv` (225), `arm_references.csv` (405).
- **Diagnostics:** `nested_sigmoid_flags.json`, `runtime_cost.json`, `coverage.json`, `failure_ledger.csv`.
- **Provenance and verification:** `provenance.json`, `verification.json`, `package_receipt.json`.

**Private**, under `artifacts/smart_nested_selection/v7/`. This holds memberships, inner models and components, nested OOF tables, sigmoid receipts, freezes, references, the ledger, `ARTIFACT_INDEX.json`, F2 and `completion.json`.

**How to resolve an arm:** follow its `source_path` and `profile_key` into the existing v6 `profile_predictions.parquet`. Check the row order against `row_order_digest`, and check the views against `raw_digest` and `calibrated_digest`. Nothing was physically copied.

## Not done, by design

- **No outer work:** no outer metrics, outer-label joins, bootstrap or hindsight α by Claude.
- **No new modelling:** no term-head experiment, no new α grid or architecture, and no retries based on outcomes.
- **No writing or publishing:** no manuscript and no push.

Codex owns the primary contrast, all companion contrasts, uncertainty and interpretation, including how to treat the one-sided half-lane NEST cells in r2029/f0.
