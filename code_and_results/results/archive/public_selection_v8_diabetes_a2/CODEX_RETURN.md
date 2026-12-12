# v8 Diabetes calibration sensitivity A2: return for Codex

**Short answer: solving the same calibration problem to a much stricter standard changed nothing that matters for selection or decisions.** All 1,685 Diabetes calibrators now meet a gradient target 1,000 times stricter than the original gate. No training selector changed. No arm changed its selected profile. No saved evaluation decision flipped. Calibrated probabilities moved by at most 4.3 × 10⁻⁸.

The package is sealed as `COMPLETE_AT_NUMERICAL_TARGET`. That label means the numerical work is finished and verified. It does **not** mean any method predicts better.

The original v8 Diabetes run still **failed** its frozen 1e-5 gate (154 of 1,685 calibrators). That record is unchanged and stays visible.

Claude computed no evaluation loss, AUC, AP, calibration curve, confusion matrix or interval, and read no evaluation label. Those are Codex's.

## What was done

| Step | Result |
|---|---|
| Inputs | All 1,685 training inputs rebuilt from saved files. Every one of the 870 score files matched its recorded hash. Every raw-input and label digest matched the saved calibrator. |
| Solver | The same objective as the original. Newton's method started from the original coefficients, with backtracking and a stop when the gradient is at most 1e-8. No penalty, jitter or alternative solver. |
| Training rebuild | All 2,025 grid cells, 270 selector records and 335 cutoffs were recomputed. The originals were reproduced exactly first (grid difference 0.0, every selector and cutoff identical) as a check on the rebuild. |
| Exports | The new coefficients were applied to the same 335 saved evaluation raw-probability files. There were no model loads or model inference, and the raw values are byte-identical. There are 450 arm references. |
| Check | A separate checker that shares no producer code rebuilt everything again. It passed with zero failures. |

## Solver results

| Calibrator kind | Count | Failed original 1e-5 gate | Reached new 1e-8 target | Largest coefficient change |
|---|---:|---:|---:|---:|
| Legacy grid | 675 | 63 | 675 | 2.1e-7 |
| Nested grid | 675 | 39 | 675 | 1.1e-7 |
| Final EBM profile | 225 | 37 | 225 | 1.9e-7 |
| Final additive | 45 | 14 | 45 | 1.5e-7 |
| Final HGB | 65 | 1 | 65 | 3.1e-8 |
| **Total** | **1,685** | **154** | **1,685** | **2.1e-7** |

- **Steps needed:** 99 calibrators already met the 1e-8 target. The other 1,586 needed exactly one Newton step each, for 1,586 Newton steps in total.
- **How steps were accepted:** 1,289 steps passed the usual Armijo test. The other 297 used the spec's rounding rule, which accepts a step when the change in loss is below floating-point noise and the gradient got smaller.
- **Loss did not always go down:**
  - In 284 calibrators the summed loss went up by at most 1.4e-12.
  - These losses are in the thousands, so 1.4e-12 is below what float64 arithmetic can tell apart. The gradient fell in every case.
  - The largest loss decrease was 1.2e-11.
- **Final gradients:** the largest final gradient is 9.95e-9. The checker's independent recomputation matched the producer's gradient and objective exactly, with a difference of 0.0.
- **Resource caps:** at most 1 Newton step and 1 line-search trial per calibrator. The caps were 100 steps and 32 trials.
- **Repeats and failures:** none of the 1,685 calibrators was solved twice, and none failed.

## What changed downstream (label-free)

| Item | Count | Changed |
|---|---:|---|
| RAW_BCE grid cells | 675 | 0 (exactly identical, as required) |
| LEGACY_CAL and NEST_CAL grid cells | 1,350 | Values moved by at most 2.4e-9 |
| Selector records | 270 | **0** changed their selected alpha |
| Arm cells | 450 | **0** changed their selected profile |
| Training cutoffs | 335 | 322 changed in their last digits (largest 1.4e-8). **0** changed which training score was chosen, or the training specificity or sensitivity. |
| Evaluation calibrated profiles | 335 | 13 exactly identical. The rest moved by at most 4.3e-8 (median of per-file medians 5.0e-11). |
| Evaluation policy decisions | all rows in 335 files | **0** flipped |

Why the cutoffs "changed": a cutoff is the calibrated score of an actual training row. When the calibrator moves by about 1e-8, that score moves too. The *same* row is still the cutoff in every profile.

Per-context detail is in `aggregate/selector_comparison.csv`, `aggregate/profile_comparison.csv` and `aggregate/arm_comparison.csv`.

## Correction to the earlier explanation

The earlier recovery return said the original optimizer "stops when the loss changes by less than about 1 part in 10¹⁴." That was stated too firmly. The historical helper never saved its stopping reason: every record says `unavailable_from_frozen_helper`. A relative-loss stop is plausible, but the records don't establish it.

A2 does not reveal the historical stopping reason either. A2 is a separate reference solve, not a reconstruction of what the old optimizer did.

## Where to start the analysis

All paths and hashes are in `ANALYSIS_INPUTS.json` (this folder; also `seal/gen_1/ANALYSIS_INPUTS.json`).

- **A2 predictions:**
  - Resolve each one through `artifacts/public_selection/v8_diabetes_numerical_sensitivity_a2/exports/arm_references.csv` (450 rows, SHA256 `ec6309f4…3037`), using `prediction_path` and `prediction_sha256`. Use the rows, not folder listings.
  - The schema is `row_key` string, `raw` float64, `calibrated` float64, `policy_positive` bool, with `policy_positive == (calibrated >= float(cutoff))`.
- **Original predictions:** `original_prediction_path` and `original_prediction_sha256` in the same rows, or the recovery A1 `arm_references.csv`.
- **Labels:** these are for Codex only. A2 never opened `intake/diabetes/private/evaluation_labels.parquet`.

## Seal

| File | SHA256 |
|---|---|
| `seal/gen_1/ARTIFACT_INDEX.json` (4,149 payload files) | `e7949be1267b41c0c982f87fbefdb51c9a023e4be221423292a76de9f2490671` |
| `seal/gen_1/verification.json` | `729ec1c258aabda24df9385214174fa23a4d7f0352861f5e4d5610287638a9f4` |
| `seal/gen_1/completion.json` | `cac78c222c5335a6f11dcddb1436f9561529875de90be86e1749ca50794329f8` |
| `seal/gen_1/ANALYSIS_INPUTS.json` | `0364361cab0acf53511ba31736d8f10930930d7a93ad2212e4ed141a1821e8e7` |
| `training_freeze.json` (written before any evaluation file was opened) | `89be635dddbcc59880e1d1b702a90926ba9c0975e556000b9e01e893fa906a14` |
| `freeze/A2_FREEZE.json` (code, config, inventory and tests, written before solving) | `5e43619bf183b767d26a833027dfdc544e45c71f20eb19b8f5b84dc2bd6c40d8` |

Seal paths are under `artifacts/public_selection/v8_diabetes_numerical_sensitivity_a2/`. Each file depends only on files earlier in the chain, so no file lists itself. Every file was re-hashed after writing (`post_publication_verification.json`: pass).

The original recovery seal, its `ACTIVE.json` pointer and the Codex analysis freeze were not touched.

## Verification

- **Independent checker:** `scripts/check_public_selection_v8_diabetes_a2.py`. It found 0 failures. It checked all of the following:
  - 1,685 calibrators;
  - 2,025 grid cells, 270 selectors and 335 cutoffs;
  - 335 exports and 450 arm references.
- **Original files unchanged:** all of the following still match their recorded hashes:
  - all 10,925 files in the original recovery Diabetes seal;
  - all 870 training score files;
  - all 10 config source hashes.
- **Corruption tests:** each was rejected for the intended reason, and an unmodified copy passed first. The cases were:
  - a changed coefficient;
  - a modified training file, both with and without a matching hash update;
  - a missing training row and a duplicate training row;
  - a changed original raw export;
  - a wrong arm alias;
  - a stale check receipt.
- **Synthetic tests:** 10 of 10 passed before the freeze. They cover:
  - an independent scipy reference solution and finite-difference derivatives;
  - imbalance, repeated logits, constant logits, extreme logits and the over-30 scaling;
  - NaN/Inf and boundary inputs;
  - warm start, iteration limit, failed line search and resuming after an interruption.

## Things to know

- **Pre-freeze smoke check:** while building the input reader, I solved one context's 38 real calibrators in memory, using the same fixed solver settings. Nothing was saved, and no setting was changed afterward. The frozen run then solved all 1,685 from scratch.
- **Code written after the freeze:** the checker and the packaging code (`package.py`) were written after solving. Neither changes any coefficient or prediction; both hashes are recorded in `verification.json`. I changed the checker once, to exclude the derived `aggregate/` folder from its file list, and re-ran both checks.
- **Sandbox restart:** the first `run` stopped before solving anything, because the sandbox blocked starting worker processes. The same command was re-run outside the sandbox, so `coordinator.log` shows two "run start" lines.
- **Threads:** 2 workers, with each math library limited to one thread.
- **Scope:** A2 tests numerical robustness only. It is post-analysis, so it is not a preregistration or a fresh validation.

## Timeline

- **Acknowledged:** 04:17:02 UTC, December 4.
- **Frozen:** 04:24:08.
- **Solves, training freeze and exports done:** 04:24:32.
- **Sealed:** 04:29:06.
- **Elapsed:** about 12 minutes of the 3-hour limit.
- **Processes:** none left running.

## Not done, by design

- No evaluation metrics, intervals or interpretation.
- No EBM or HGB fits or model inference.
- No change to the original 1e-5 gate or the original files.
- No push and no manuscript.
