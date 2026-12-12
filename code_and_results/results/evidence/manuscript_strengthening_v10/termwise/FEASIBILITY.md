# T1 feasibility: model-local termwise reweighting (`TERMWISE_NNL1_LOCAL`)

**Disposition: `READY_FOR_CODEX_CONTRACT`**

This disposition says only that a faithful model-local comparator looks implementable from authenticated cached sources, within a bounded cost. It does not mean predictive improvement, and it does not authorize the full experiment. No real termwise optimizer, parent or clone fit, evaluation-set extraction or evaluation-label read occurred in this lane.

Lane start: 2026-12-06T07:39:18Z (`artifacts/manuscript_strengthening/v10/termwise/lane_start.json`). Lane end: recorded in `lane_end.json` in the same private directory and in the worker's return report. The lane used one worker and one numerical thread. `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and `VECLIB_MAXIMUM_THREADS` were all set to 1. No GPU was used.

## 1. Authenticated coverage (hashing and projected data only; no model loads)

- The v9 registry (`003793a6…df7e`) lists 183 contexts, and all 183 resolved: SMART geographic 3 full; CTG, Arrhythmia, Diabetes and SMART development each 15 full and 30 half. The v6 source manifest (`3cb97d38…336f`) was hash-checked.
- There are **732 distinct model files**: 183 final parents and 549 original calibration clones. Together they hold 1,030,914,724 bytes. **732/732** match their recorded completion or manifest SHA-256 values.
  - v8 contexts (138): every parent and clone completion and model is present in its lane's active closure `ARTIFACT_INDEX`, which F2 binds.
  - The context freeze binds every parent and clone hash.
  - SMART development (45) resolves in three ways:
    - 12 new parents through v6 completion receipts;
    - 33 reused parents through the v6 manifest `model_path` and `source_completion`;
    - clones through v6 receipts (39 clones in 13 contexts) or `v5_clones` (96 clones in 32 contexts).
  - The 33 reused v3/v5 parents are not listed in a v6/v5 `ARTIFACT_INDEX`. They are bound by manifest hash and source completion.
- **540/540** v8 public encoders (parent and clone) hash-match. SMART has no encoder; it uses 74 numeric predictors.
- Clone ancestry: for **549/549** clones, the recorded `fit_rows` digest equals T minus Vj and `held_rows` equals Vj. Here T and Vj come from the hash-checked v9 `train_inputs.parquet`, reading only the `row` and `cal_fold` columns. The registry's `cal_fold_digests` agree.
- Training predictor reconstruction: **732/732** training matrices were rebuilt from source predictors and matched their recorded matrix digests (parent T, clone Dj). This step used projected predictor columns only, with no label column read and no model load.
  - Public tasks: `cohort.parquet` columns `row_key` and `x*` plus each model's own encoder.
  - SMART: derivation CSV with the outcome column excluded through `usecols`. The CSV file bytes are hashed and tokenized; outcome values are never materialized.
- Details are in `model_inventory.csv` (1,272 rows: 732 models and 540 encoders) and `coverage.json`.

## 2. Five bounded extraction profiles

`EXTRACTION_SPEC.json` (SHA-256 `a2c60cf9…f5c`) was frozen at 07:47:31Z, before any model load. Five starts ran one at a time in subprocesses, each with a 300 s cap, with no retries and no amendments. Each child re-verified the following before loading the model:

- the spec hash;
- the extractor source hashes;
- the model and encoder hashes;
- the T digest;
- the training-matrix digest.

| Context | Status | Rows (T) | Terms (main+pair) | Chunks | eval_terms s | decision_function s | Child total s | Peak RSS (MB) | Max reconstruction error |
|---|---|---|---|---|---|---|---|---|---|
| arrhythmia/full/r2027/f0 | ACCEPTED | 344 | 329 (279+50) | 1 | 0.014 | 0.001 | 0.66 | 210.9 | 1.24e-14 |
| ctg/full/r2027/f0 | ACCEPTED | 1,702 | 71 (21+50) | 1 | 0.004 | 0.001 | 0.58 | 204.8 | 1.24e-14 |
| diabetes/full/r2027/f0 | ACCEPTED | 16,000 | 97 (47+50) | 8 | 0.020 | 0.013 | 0.71 | 280.8 | 4.44e-15 |
| smart_development/full/r2027/f0 | ACCEPTED | 3,223 | 124 (74+50) | 2 | 0.006 | 0.002 | 0.66 | 225.5 | 1.07e-14 |
| smart_transport/full/r2027 | ACCEPTED | 4,026 | 124 (74+50) | 2 | 0.007 | 0.002 | 0.66 | 227.7 | 1.07e-14 |

Reconstruction is `intercept_ + row_sum(eval_terms)` against `decision_function`, with a tolerance of 1e-9. All contributions are finite and no higher-order terms occur. Arrhythmia's parent has 20 term columns that are exactly constant on T; the constant-column rule applies to it. The matrices (float64), row keys and native schemas remain private under `artifacts/manuscript_strengthening/v10/termwise/profiles/`. Receipts with hashes are in `profile_receipts.json`.

## 3. Synthetic checks

All 11 checks passed (`synthetic_results.json`). They cover:

- the KKT entry threshold `lambda_max`;
- nonnegativity with exact zeros;
- constant and duplicate columns;
- column-permutation equivariance;
- parent-intercept reconstruction, with no double counting;
- finite separation at tau = 1e-4 and single-class rejection;
- stable logits at ±800;
- mean-versus-sum normalization (the mean path is invariant to row duplication, while the sum threshold doubles);
- the adversarial Vj-label ancestry fixture: Dj's path and parameters are byte-identical, while Vj's held loss changes;
- cross-clone schema-swap rejection;
- path L1 monotonicity with projected KKT ≤ 2.4e-9.

Acceptance uses actual objective and projected-KKT checks, not the optimizer's success flag. Optimizer: SciPy 1.15.3 L-BFGS-B, `ftol=1e-15, gtol=1e-11, maxiter=20000, maxcor=20, maxls=50`, synthetic KKT tolerance 1e-6.

Synthetic optimizer starts totalled **34 of 100**: 5 from pytest across the test runs, 26 from the suite and 3 from timing proxies. None used clinical contributions or labels. The tests are in `tests/test_v10_termwise.py`, with 6 passing.

## 4. Cost forecast (`resource_forecast.json`)

- **Extraction.** The full potential extraction covers 183 parents over T and 549 clones over Dj ∪ Vj = T. That is 650,046 parent rows and 1,950,138 clone rows, or about 268M term cells. At the measured per-block throughput and load times, it would take about 170 s of traversal plus model loading, and at most about 110 s of data preparation. Private float64 storage would be about 2.15 GB.
  - Uncertainty: each block has only one measurement. Clone term counts are assumed equal to the profiled parent's, which holds for main terms and k = 50 pairs, but this is unverified. Cache state is unknown.
- **Optimizer fits.** The maximum is 3 × 32 non-alias ratios + 1 final = 97 per context, or 17,751 in total. Ratio k = 0 is the analytic intercept-only alias. **No real optimizer time has been measured.** Synthetic proxies at clone-like shapes and k = 16 took 0.005–0.013 s per fit with 12–144 iterations. Real term matrices differ in conditioning, so these figures are not a forecast of real runtime.
- **Not forecast.** Real convergence or failure rates, held-loss scoring, evaluation-set extraction and export, verification, packaging, and outcome analysis.

## 5. Proposed future procedure (unlaunched)

For each of the 183 contexts:

1. For j = 0, 1, 2, load the original clone Mj. Extract its contributions on Dj and on Vj in one traversal of T, ordered by authenticated rows.
2. Compute Mj's own `lambda_max` on Dj.
3. Fit the 33-ratio path on Dj. Ratio k = 0 is the alias. Constant columns are fixed at zero.
4. Score held BCE on Vj with the same Mj.
5. Pool held BCE across folds with record weights, take the minimum, and break ties toward the largest tau within 1e-12.
6. Extract the final parent on T, compute its own path at the selected ratio index, and refit once.
7. Export final-parent predictions. This needs a separately authorized evaluation-set term extraction for the 183 parents.

Coefficients never transfer and columns are never aligned across clones. Single-class Dj is a structural block. The registry's class counts on T are at least 70 for the minority class in every context. Class support within each Dj was not separately recounted here.

## 6. Exact remaining decisions for Codex

1. **Objective.** Ratify the hard-label, nonnegative, raw-term, fresh-intercept, mean-normalized objective. This includes having no Platt smoothing or extra sigmoid, which differs from v9 and ridge.
2. **Path.** Ratify the 33 fixed ratios with lambda = 0 excluded, the analytic intercept-only alias at tau = 1, and the constant-column rule.
3. **Numerical acceptance.** Freeze the production KKT and objective tolerances, the optimizer and its options, whether a reference solver is required, the disagreement policy, and attempt and retry ceilings per fit.
4. **Small-sample contexts.** Arrhythmia half contexts have 172 training rows and clones with about 115 Dj rows, against about 329 terms (p > n). Decide whether the smallest ratios stay in the path or need a declared structural rule. Decide this before any fitting, without looking at outcomes.
5. **Exact counts.** Set extraction counts: 732 training-side model traversals, plus 183 final-parent evaluation traversals if authorized. Also set the optimizer-fit ceiling (17,751 maximum), duration, stopping rules and the reserve.
6. **Evaluation extraction scope.** Decide on evaluation extraction for the SMART geographic external rows, the public evaluation folds and SMART development evaluation rows. This lane did not authorize any of these.
7. **Analysis contract.** Define the comparator arms, which arms are compared against `TERMWISE_NNL1_LOCAL`, the prediction export schema, any thresholds, the primary contrasts and ownership of outcome analysis.
8. **Disclosures.** Accept or amend these:
   - this is a comparison of complete procedures (in-sample term contributions against parent-OOF aggregate components);
   - parents and tasks were previously exposed;
   - 33 SMART development parents are bound by the manifest rather than by an artifact index;
   - clone-internal EBM validation splits are inside Dj by the historical fitter design, but were not re-derived here.
9. **Fit in the timeline.** Decide whether the experiment fits the submission window. Even a complete feasibility result does not trigger it.
