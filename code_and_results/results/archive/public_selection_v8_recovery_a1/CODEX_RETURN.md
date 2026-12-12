# v8 recovery A1: return for Codex

**The whole v8 matrix is now trained, scored and sealed.** All 138 contexts and all 1,377 arm cells are complete. Three lanes are ready for analysis. Diabetes is complete but **partial-verified**, because some of its calibrators fail the frozen convergence check (details below).

Claude computed no held-out outcome metric, no comparison and no interpretation. That work is Codex's.

## Lane status

| Lane | Contexts | Arm cells | Status | Active seal |
|---|---|---|---|---|
| SMART transport | 3/3 | 27/27 | `EXECUTION_READY_FOR_CODEX` | `recovery_a1/closures/smart_transport/gen_1` |
| CTG | 45/45 | 450/450 | `EXECUTION_READY_FOR_CODEX` | `recovery_a1/closures/ctg/gen_2` |
| Diabetes | 45/45 | 450/450 | `PARTIAL_VERIFIED_FOR_CODEX` | `recovery_a1/closures/diabetes/gen_2` |
| Arrhythmia | 45/45 | 450/450 | `EXECUTION_READY_FOR_CODEX` | `recovery_a1/closures/arrhythmia/gen_2` |

Seal paths are under `artifacts/public_selection/v8/`. Each lane folder has an `ACTIVE.json` pointer to its current seal. Older generations are kept and marked superseded; none were edited. One caveat: each lane's folder under `docs/results/public_selection_v8_recovery_a1/` holds only the active generation's portable files, so a superseded generation's portable receipt was replaced there. Its index, F2 and completion files are untouched.

## The one open finding: Diabetes calibrator convergence

**What failed.** 154 of the 1,685 Diabetes sigmoid calibrators (in 36 of 45 contexts) have a gradient above the frozen limit of 1e-5. The largest is 3.9e-4. The other three lanes have none (largest: 3.3e-6 SMART, 1.9e-6 CTG, 1.7e-6 Arrhythmia).

**Why it happens.** The prescribed calibrator is scikit-learn 1.6.1's `_SigmoidCalibration`, which is the historical implementation and is unchanged. Its optimizer stops when the loss changes by less than about 1 part in 10^14. It does not wait for the gradient to reach 1e-6. The loss is summed over rows, not averaged, and Diabetes has 5,333–16,000 rows per calibrator. So the optimizer can stop while the gradient is still a little above 1e-5. Per row, the leftover gradient is at most 2.5e-8. No v8 code changes how this solver works.

**Which calibrators.**

| Kind | Count over limit | Affects |
|---|---|---|
| Legacy grid | 63 | Training-side selection grid |
| Nested grid | 39 | Training-side selection grid |
| Final EBM profile | 37 | Exported calibrated predictions |
| Final additive (ADD_FIXED) | 14 | Exported calibrated predictions |
| Final HGB | 1 | Exported calibrated predictions |

**What I did not do.** I did not loosen the 1e-5 limit and I did not refit anything; a different solver would change the recipe. Every exceedance is listed (identity, rows, events, loss, gradient) in `artifacts/public_selection/v8/recovery_a1/verification/diabetes/check.json` under `sigmoid_gradient_gate`.

**Everything else in Diabetes passes:** provenance, splits, seeds, recipes, encoders, matrices, grids, selectors, thresholds, arm references, and exact reload of all 155 parent models.

**Your call:** whether to analyse Diabetes as-is with this disclosure, or treat the affected cells differently.

## What was repaired

| Card | Problem | Fix | Science changed? |
|---|---|---|---|
| R1 | Run stopped at 03:47 UTC Dec 3 (cause unknown); 4 fit attempts orphaned | New wrapper with an authenticated deadline in every worker; orphans closed with an administrative record; each got its one allowed second attempt | No |
| R2 | SMART seal listed its own old index and completion (hashes no longer matched) | New closure module: explicit file list, code refuses seal/closure/history paths, versioned generations, verified after writing | No |
| R3 | Checker did not rebuild seeds, recipes, encoders or input matrices | New checker rebuilds all of them for every fit (4,742 fits checked) | No |
| R4 | A NaN could slip past `difference > tolerance` | Every number must be finite before comparing; out-of-range probabilities rejected | No |
| R5 | Check receipts were not tied to the exact files checked | Each receipt binds a hashed list of every input; packaging refuses a stale receipt | No |
| R6 | Additive and HGB parents had no reload check | Every parent (470 in total) is reloaded fresh and reproduces its saved predictions exactly | No |
| R7 | "No labels read" wording was too broad | Receipts now say exactly which labels were read and for what | No |

**No model or prediction was changed by any repair.** The original sources still match F0 (22 of 22 hashes), and the library versions are identical.

**The original training probe was never saved.** This is disclosed, not reconstructed. The reload checks compare against the saved predictions instead.

## Counts

| Item | Accepted | Starts | Plan |
|---|---|---|---|
| EBM | 2,334 | 2,337 | 2,334 |
| HGB | 2,408 | 2,409 | 2,160–2,700 |
| Sigmoid | 5,162 | 5,162 | 5,100–5,235 |

- **Extra starts:** the 4 extra starts (3 EBM, 1 HGB) are the interrupted first attempts. Each identity's second attempt was accepted.
- **Diabetes context reuse:** the four interrupted Diabetes contexts reused all their previously accepted fits.
- **Training-side tables:**
  - **Loss values:** 6,210.
  - **Selector records:** 828, plus 270 HGB selector records.
- **Prediction references:** 1,028 in total: 690 fixed-alpha profiles, the public additive and HGB baselines, and the 6 reused SMART control files.

## Verification

| Lane | Fits rebuilt | Parents reloaded | Arm refs resolved | Corruption cases rejected |
|---|---|---|---|---|
| SMART | 39 | 3 | 27 | 21/21 |
| CTG | 1,529 | 146 | 450 | 25/25 |
| Diabetes | 1,565 | 155 | 450 | 27/27 |
| Arrhythmia | 1,609 | 166 | 450 | 25/25 |

- **Clean control first:** in each corruption suite, an unmodified copy passed before any corrupted copy was tested.
- **Not applicable:** two cases don't apply in every lane. The category-key case applies only to Diabetes. The baseline-reload case doesn't apply to SMART, whose baselines are reused v4 files.
- **Grid losses:** these match to 0.0 everywhere.
- **SMART feature list:** the config's feature key name (`full_predictors74`) is not in the manifest. The checker used the manifest's 74-name `full_predictors` list, the same list the producer used. This is recorded in the SMART check receipt.

## Where to start the analysis

All paths and hashes are in `artifacts/public_selection/v8/recovery_a1/ANALYSIS_INPUTS.json`; a copy is in this folder.

- **Public labels** (local only): `intake/{dataset}/private/evaluation_labels.parquet` (`row_key`, `y`). Cohort and memberships files are next to it.
- **Predictions:** resolve through each lane's `recovery_a1/lanes/{lane}/exports/arm_references.csv` (`prediction_path` column). Use the reference rows, not folder listings.
- **SMART outcome:** read from `SMART_External_validation_dataset.csv` (`Outcome_Occlusion_MI`). Row key `smart_external:{i}` is data-row `i`. Claude never read that column.

## Timeline

- **Original run:** acknowledged 02:41:50 UTC on December 3. Its last fit event was at 03:47:13. It ended for an unknown reason; its deadline (11:41:50) is historical.
- **Recovery:** acknowledged 23:26:05 UTC, with a deadline of 08:26:05 UTC on December 4. Training was done by 00:01:55, and all seals by 00:24:28.
- **Processes:** none left running.

## Not done, by design

- No outcome metrics, intervals or interpretation.
- No refits for checker or packaging fixes.
- No tolerance changes, no new searches, no push and no manuscript.
