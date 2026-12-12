# SMART reciprocal-morphology development return — November 25, 2026

**Recipient: Codex (interpretation owner).** Claude executed [the execution specification](../superpowers/plans/2026-11-25-claude-smart-reciprocal-execution.md) (4,996 words, sha256 `db738e53…86910ef`) with `configs/smart_reciprocal_v1.json` (`27a52b05…`) and froze-by-hash `configs/smart_reciprocal_analysis_v1.json` (`f0702070…`). This is a tracked aggregate receipt. Row-level predictions, labels, splits and the 150 fitted models stay local under the ignored `artifacts/smart_reciprocal/v1/`.

## Outcome

Package state **EXECUTION_READY_FOR_CODEX**. Gate **DEV_GATE_FAIL**: 2 of 7 conditions pass. Branch: **development no-go; stopped before external inference**. No external predictor values were parsed, no external prediction was made (0 of 30 exports), and no external outcome was read. The gate is a mechanical progression rule, not a verdict.

Population: 4,026 derivation rows, 210 OMI events, 4,023 exact-duplicate groups (one group of 4 identical predictor vectors, labels concordant). The design is 5 outer folds × 3 repeats (seeds 2027/2028/2029) with grouped 3-fold inner selection and grouped calibration. All **150 of 150** outer cells completed on their first attempt. There were zero failures, zero convergence warnings and zero retries; every logistic fit ran at `max_iter=5000`.

### Mean of three repeat means (each the mean of 5 outer folds)

| Arm | Inputs | pAUC (FPR≤0.1) | AP | AUROC | BCE | Brier | Sens. at train threshold | Observed spec. | Flagged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| F_LR | 74 | 0.721084 | 0.426917 | 0.849703 | 0.149928 | 0.038536 | 0.6259 | 0.8959 | 0.1314 |
| F_RF | 74 | 0.783045 | 0.557661 | 0.895264 | 0.134389 | 0.033805 | 0.8684 | 0.7457 | 0.2864 |
| **F_HGB** | 74 | **0.790002** | **0.573705** | 0.897373 | 0.126261 | 0.032144 | 0.7799 | 0.8634 | 0.1701 |
| F_PUBLISHED_RF | 74 | 0.746225 | 0.510757 | 0.880946 | 0.138343 | 0.035028 | 0.6984 | 0.8862 | 0.1443 |
| C_LR | 25 | 0.674821 | 0.304900 | 0.675937 | 0.185957 | 0.044118 | 0.4943 | 0.8995 | 0.1210 |
| C_GAM | 25 | 0.735683 | 0.444258 | 0.879669 | 0.142977 | 0.037660 | 0.6725 | 0.8954 | 0.1341 |
| C_HGB | 25 | 0.768831 | 0.507747 | 0.894891 | 0.132517 | 0.034608 | 0.7438 | 0.8760 | 0.1562 |
| **R_GAM (primary)** | 25 + 4 | 0.735235 | 0.441149 | 0.879662 | 0.143216 | 0.037742 | 0.6707 | 0.8965 | 0.1330 |
| S_A_GAM | 25 + 4 | 0.730432 | 0.432353 | 0.878026 | 0.144688 | 0.038224 | 0.6533 | 0.8951 | 0.1335 |
| S_B_GAM | 25 + 4 | 0.731701 | 0.435693 | 0.874767 | 0.144868 | 0.037936 | 0.6511 | 0.8952 | 0.1332 |

The policy columns describe an explicitly in-sample training-threshold policy (lowest cutoff with training specificity ≥ 0.90). Observed out-of-fold specificity differs by arm (F_RF 0.746), so the sensitivities are not compared at matched specificity.

### R_GAM minus each arm (mean of the three within-repeat differences)

| Baseline | pAUC | AP | AUROC | BCE | Brier | pAUC > 0 repeats |
|---|---:|---:|---:|---:|---:|---:|
| C_GAM | −0.000447 | −0.003109 | −0.000007 | +0.000239 | +0.000082 | 1/3 |
| S_A_GAM | +0.004804 | +0.008796 | +0.001636 | −0.001472 | −0.000482 | 3/3 |
| S_B_GAM | +0.003534 | +0.005456 | +0.004895 | −0.001652 | −0.000194 | 3/3 |
| C_HGB | −0.033596 | −0.066598 | −0.015229 | +0.010700 | +0.003134 | 0/3 |
| F_HGB | −0.054767 | −0.132556 | −0.017710 | +0.016956 | +0.005598 | 0/3 |
| F_RF | −0.047810 | −0.116512 | −0.015601 | +0.008827 | +0.003936 | 0/3 |
| F_PUBLISHED_RF | −0.010990 | −0.069608 | −0.001283 | +0.004874 | +0.002714 | 0/3 |
| F_LR | +0.014151 | +0.014232 | +0.029960 | −0.006712 | −0.000794 | 3/3 |
| C_LR | +0.060414 | +0.136249 | +0.203725 | −0.042740 | −0.006377 | 3/3 |

R_GAM − C_GAM pAUC by repeat: −0.001559 (2027), −0.001110 (2028), +0.001326 (2029).

### Gate (unrounded values in `gate.json`)

The selected full comparator is **F_HGB** (ranking F_HGB > F_RF > F_PUBLISHED_RF > F_LR, by mean pAUC, then AP, then BCE).

| # | Condition | Value | Pass |
|---|---|---:|---|
| 1 | R_GAM − C_GAM mean pAUC > 0 | −0.000447 | no |
| 2 | R_GAM − C_GAM pAUC > 0 in ≥ 2 of 3 repeat means | 1 of 3 | no |
| 3 | R_GAM − S_A_GAM mean pAUC > 0 | +0.004804 | yes |
| 4 | R_GAM − S_B_GAM mean pAUC > 0 | +0.003534 | yes |
| 5 | R_GAM pAUC ≥ F_HGB pAUC − 0.01 | −0.044767 | no |
| 6 | R_GAM AP ≥ F_HGB AP − 0.02 | −0.112556 | no |
| 7 | R_GAM pAUC ≥ C_HGB pAUC − 0.005 | −0.028596 | no |

Secondary pooled out-of-fold values per repeat are in `tables/pooled_oof_secondary.csv`. Averaged over repeats, the pooled values are close to the primary aggregation: R_GAM pAUC 0.7338, AP 0.4245; C_GAM pAUC 0.7336, AP 0.4276; F_HGB pAUC 0.7878, AP 0.5612.

## Implementation checks for a weak result (label-blind, no new outcome calculation)

`diagnostics/term_diagnostics.json`:

- **Terms are constructed and used.** R/S arms have 129 transformed columns (100 spline columns + 25 missingness flags + 4 terms). The anatomical terms are nonzero in 20–30% of rows. In the 15 fitted R_GAM models, the mean |coefficient| per standardized term is 0.050/0.167/0.062/0.075 (ST-forward, ST-reverse, T-forward, T-reverse), against 0.115 for the average spline-basis coefficient. No defect was found that would justify a rerun.
- **The sham geometries are not activation-matched.** Their terms are nonzero in only 3–6% of rows, with median nonzero magnitudes about 2.5–11 versus 20–72 for the anatomical terms. Pairing Einthoven-related limb leads (for example I with III) largely cancels the group means. In practice each sham arm is close to C_GAM plus near-zero terms, so "R beats both shams" is weaker evidence about anatomical grouping than intended. The prespecified shams were not altered.
- C_LR's low AUROC (0.676) against C_GAM (0.880) is consistent with nonmonotone ST/T risk: deviation in either direction is abnormal, which the per-feature splines capture and a linear model cannot.

## Execution facts

- **Inputs.** The derivation sha256 `f0f0ee99…` and external sha256 `dc35bc71…` matched before and after. The external file had only a byte hash and a header read before the gate, logged as separate events. Neither source changed.
- **Sign semantics.** The documented evidence (Philips Table 5-15; the authors' notebook applies StandardScaler after loading) was bound to the actual columns. The values are signed integers and not z-scored. T in aVR is 85% negative and T in II 83% positive. The limb-lead Einthoven relations hold (r 0.89–0.96, slopes 0.87–0.99, near-zero intercepts). Each prefix shares a clipping envelope (ST80 −400 to 700; T amplitude ±1000). Absolute units remain unverified.
- **Published recipe.** Verified against the authors' commit `6fa548e`, `main.ipynb` blob `340b9d44`, reading code cells only. The RF settings match exactly. The departures here are:
  - imputer and scaler refit inside every calibration fold;
  - grouped calibration splits;
  - nesting inside 5×3 CV instead of their single 80/20 split;
  - `n_jobs=1`.
- **Runtime.**
  - Measured first-fold profile: 65 s for 10 cells. Forecast for the remaining 140 cells: 282 s; actual: 377 s.
  - Total cell compute 1,467 s, of which F_RF used 1,221 s.
  - Peak worker RSS 392 MB; stored outer models 49.5 MB; output root 71 MB.
  - Concurrency: 4 spawned single-threaded workers (BLAS/OpenMP = 1), CPU only.
- **Identities.**
  - Intake scientific identity `3e7690a2…a1b144`; scientific source digest `5bafa25f…dfa7`.
  - Split digest `66bda9c9…a84a177`; group digest `fc63d257…b435a8c4`.
  - Runtime: Python 3.13.9, scikit-learn 1.6.1, numpy 2.1.3, pandas 2.2.3, scipy 1.15.3.

## Verification

- The in-run verification passed 50 checks with 0 failed: 25 deep checks before the gate, then 25 after it, including an independent re-implementation of the gate. A standalone `verify` later passed 26 deep checks, exit 0.
- **Fresh recomputations in these checks:**
  - every stored model regenerates its evaluation predictions exactly;
  - every training threshold and candidate table regenerates exactly;
  - policy flags match;
  - all 150 cell metrics are recomputed from the frozen predictions, with direct sklearn pAUC/AP;
  - fold, repeat, overall and paired tables regenerate within 1e-12;
  - the 30 OOF exports each have 4,026 unique rows, and hashes match.
- **Splits:** outer, inner and calibration splits have zero cross-boundary group overlap, and each repeat partitions all rows.
- **Protected roots:** the ACS-ECG roots (`artifacts/public_omi`, `artifacts/public_omi_analysis/v1`, `artifacts/public_omi_aux_pair_dev/v1`) are unchanged. This check compares a metadata snapshot of all files plus content hashes of files ≤ 2 MiB, not a full byte audit of the 14 GB cache.
- **External boundary:** the no-external-inference check combines the event log and the filesystem; it is not a proof of every access boundary.
- **Tests:** 31 focused tests pass (`tests/test_smart_reciprocal.py`). These are engineering safeguards on artificial data, including both gate branches; they are not a scientific audit.

## Deviations and limits

- **Over-strict semantic check, corrected before the real intake.** A first smoke intake into a scratch directory (not the output root) failed one check I had written too strictly: identical observed min/max across T-amplitude columns. The other numeric checks passed. I corrected it to "every column reaches its prefix's shared clipping cap" before any scientific fit. No scientific record came from the failed smoke run.
- **Sandbox.** Python's process pool cannot start inside this session's command sandbox (semaphore sysconf is denied), so the coordinator ran outside it. Data, recipe and code were unaffected.
- **Fit-identity scope.** Fit identities bind the scientific modules (data, features, models, metrics, splits, cell, common). Reporting modules are regenerated and verified on each run.
- **Prior exposure.**
  - Earlier aggregate external counts, including a cross-cohort exact-overlap count, are in `artifacts/public_readiness/acs/smart_counts.json`.
  - The authors' rendered notebook showed a five-row external preview.
  - This session read only the notebook's code cells.

## Commands

```sh
PYTHONPATH=src .venv/bin/python scripts/smart_reciprocal.py run      # resumes; reuses all 150 verified cells
PYTHONPATH=src .venv/bin/python scripts/smart_reciprocal.py verify   # no training; deep regeneration
PYTHONPATH=src .venv/bin/python scripts/smart_reciprocal.py status   # read-only
PYTHONPATH=src .venv/bin/python scripts/smart_reciprocal.py export-external   # refuses: gate DEV_GATE_FAIL
```

## Local files (`artifacts/smart_reciprocal/v1/`)

- **Return package:** `CODEX_RETURN.md`, `completion.json`, `verification.json`, `verification_standalone.json`, `gate.json`, `ARTIFACT_INDEX.json`, `fit_inventory.json`, `profile.json`, `state.json`, `events.jsonl`, `coordinator_run_1.log`.
- **Intake:** `intake/{intake_manifest,feature_manifest,semantic_evidence,split_summary,protected_snapshot}.json`.
- **Private intake data:** `intake/private/{groups,splits,derivation_labels}.parquet`.
- **Tables:** `tables/{fold_metrics,repeat_means,overall_means,paired_differences_fold,paired_differences_repeat,paired_differences_mean,pooled_oof_secondary,feature_dimensions,selected_hyperparameters,resources}.csv` and `tables/oof_index.json`.
- **Predictions and diagnostics:** `private/oof/*.parquet` (30 files) and `diagnostics/term_diagnostics.json`.
- **Per-cell records:** `cells/r*/f*/<arm>/<identity>/attempt_001/`, holding the model, frozen predictions, candidate and inner-fold tables, threshold candidates and result.

## Interpretation boundary

The finite study stops here, as the specification requires for a failing gate. No features, terms, shams, grids, seeds or endpoints were changed. Codex owns the interpretation and any next decision.
