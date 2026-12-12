# Two-component calibration comparison v9: return for Codex

**Status: `EXECUTION_READY_FOR_CODEX`.** All 2,013 calibration identities in all 183 contexts were accepted, frozen, exported and verified. The package is sealed at `artifacts/two_component_calibration/v9/seal/gen_3`.

That status means the numerical and mechanical work is finished and checked. It says nothing about which method predicts better. Claude computed no evaluation loss, AUC, AP, Brier score, policy metric or interval, and joined no evaluation label. **Codex has not yet interpreted v9.**

**Start the analysis here:** `docs/results/two_component_calibration_v9/ANALYSIS_INPUTS.json`. An identical copy is at `artifacts/two_component_calibration/v9/seal/gen_3/ANALYSIS_INPUTS.json`, SHA256 `4a480543…1b40b`.

## Counts

| Item | Expected | Completed |
|---|---:|---:|
| Contexts | 183 | 183 |
| Calibration identities | 2,013 | 2,013 accepted |
| Attempts (solves) | at most 4,026 | 2,013, with no second attempts |
| Training cutoffs | at most 2,013 | 2,013 |
| Prediction profiles exported | 2,013 | 2,013 |
| Analytic intercept audits | 183 | 183 |
| Scientific parent scoring passes (v8) | 138 | 138 completed. The attempt count is 276; see the deviation section. |
| Reload verification passes | 4 | 4, all bit-identical |
| SMART development cache applications | 45 | 45, with no model inference |
| New EBM / HGB fits | 0 | 0 |
| Alias rows | n/a | 5,424: 2,232 historical references and 3,192 inherited-choice aliases |

The coverage table is complete. Every cell is expected = accepted = exported:

| Block | Full contexts | Half contexts | Identities per context |
|---|---:|---:|---|
| SMART geographic | 3 | none | 1 free, 5 exact, 5 clipped |
| CTG | 15 | 30 | 1 free, 5 exact, 5 clipped |
| Arrhythmia | 15 | 30 | 1 free, 5 exact, 5 clipped |
| Diabetes | 15 | 30 | 1 free, 5 exact, 5 clipped |
| SMART development | 15 | 30 | 1 free, 5 exact, 5 clipped |

There are no failures, so `failures.csv` has only a header. Nothing is still running.

## Timeline (UTC, December 6)

| Event | Time |
|---|---|
| Acknowledged | 03:37:57 |
| Intake (no optimization) | 03:59:33 |
| Independent reviewer report; 2 minor defects fixed before F0 | about 04:04 |
| **F0** | **04:05:44** |
| First real optimization | 04:05:51 |
| All 2,013 heads done; **F1** | **04:06:11** |
| First export run, 138 v8 contexts failed (see deviation) | 04:06:21 |
| Export patch and second export run complete | 04:07:36 |
| Verification and seals (gen_1, gen_2, gen_3) | 04:08:33 to 04:09:40 |

The run used about 32 minutes of the 9-hour limit. Compute was small: about 6 s for all solves and about 5 s for parent scoring.

## What was computed

All formulas follow master section 6 and the configuration.

- **Inputs:**
  - `z = z_base` is the full native EBM logit.
  - `I = I_raw` is the summed pair contribution.
  - `M = z − I`.
- **FREE_MI:** `p = expit(b + βM·M + βI·I)`, with all coefficients unrestricted.
- **EXACT_Axxx:** the score is `s = z + (α−1)·I`. At α = 1 the score is an exact copy of `z`. The head is `expit(c + t·s)`.
- **CLIPPED_Axxx:** the input is `u = logit(clip(expit(s), 1e-15, 1−1e-15))`, using the historical helpers `profile_raw` and `clipped_logit`. The head is `expit(d + q·u)`.
- **Targets:**
  - Positives get `(n1+1)/(n1+2)` and negatives get `1/(n0+2)`, using the full OOF training set of each context.
  - The objective is summed and unpenalized.
- **Design:**
  - An intercept column, then features centered on the training mean and divided by the training RMS deviation (denominator n).
  - The rank gate on singular values is `σmin > 1e-12·σmax`.
- **Solver:**
  - Damped Newton starting from `logit(mean T)` with all slopes zero.
  - Each step uses a direct Cholesky solve with no jitter. The line search uses Armijo constant 1e-4, a step factor of 0.5, and at most 32 trials per step.
  - Small loss increases are accepted only under the A2 rounding rule.
  - Convergence requires both a summed-gradient infinity norm ≤ 1e-8 and a mean Newton decrement squared ≤ 1e-12.
- **Cutoffs:** `design_threshold(y_train, p_train, 0.9)` applied to each head's own OOF probabilities. The cutoff is stored as `repr`, and the policy is `probability >= float(cutoff_repr)`.
- **Predictions:**
  - Logits are computed as the standardized design times θ.
  - The probability is `expit(logit)`, with no clipping.
  - Raw-coordinate coefficients are saved for interpretation only. They agree with the standardized logits to within 5.3e-15.

## Numerical receipts (training side only)

- **Convergence:**
  - All 2,013 heads converged in 4 to 8 Newton steps: 187 took 4, 638 took 5, 463 took 6, 531 took 7 and 194 took 8.
  - That is 11,985 Newton steps in total, each accepted on its first line-search trial.
  - The largest final summed gradient was 9.93e-9. The largest decrement squared was 4.9e-20.
- **Rounding rule:** 128 heads used it for one step each. The largest loss increase accepted under it was 1.8e-12.
- **Conditioning:** the largest standardized-design condition number was 2.92. There were no rank failures.
- **Nesting checks:** every check passed in every context.
  - Each scalar head scored no worse than the intercept-only reference.
  - FREE_MI scored no worse than any EXACT head. The largest gap (free minus exact) was −5.5e-9.
  - Placing an exact head's coefficients into the free model reproduced its objective to within 1.1e-16.
  - These checks only confirm that the optimizer is correct. They are not evidence of better prediction.
- **Clipping:**
  - No training or evaluation probability fell outside the 1e-15 bound.
  - Exact and clipped inputs differed by at most 2.3e-10 on training rows and 2.2e-8 on evaluation rows.
  - This holds for these saved parents only.
- **Saturation:** no training or evaluation probability rounded to exactly 0 or 1.
- **Sentinel cutoffs:** none.
- **Parent scoring:** native-score reconstruction was within 2.8e-14, and `expit(z)` matched `predict_proba` to within 2.2e-16. In the SMART development caches, `p_native` matched `expit(z_base)` to within 2.2e-16.

Per-identity coefficients, diagnostics and cutoffs are in `fit_summary.csv`. Do not treat `βI/βM` as an attenuation parameter.

## Sources and routing

- **v8 lanes:**
  - Each lane was resolved through its `recovery_a1/closures/{lane}/ACTIVE.json` and its F2, completion record and ARTIFACT_INDEX. SMART uses gen_1; CTG, Arrhythmia and Diabetes use gen_2.
  - The Diabetes gen_2 status remains `PARTIAL_VERIFIED_FOR_CODEX`. Its parents and clone held scores are unchanged by A2.
  - Every held-score file, completion record, parent model, encoder, context freeze, membership table and cohort file was checked against that index.
- **Training rows:**
  - The OOF panel is the three main-clone held files, matched by row.
  - Each training row appears exactly once. No evaluation or opposite-half row is used.
  - Each clone's held rows match its frozen calibration fold, and each clone's recorded ancestry digests match.
  - The panel reproduces the v8 `oof_digest` exactly in all 138 contexts.
- **SMART development:**
  - Resolved through `ecg_smart_nested_v7.sources.registry(make_intake(), Touched())`: 13 v6 caches and 32 inherited v5 caches.
  - OOF labels were cross-checked against the derivation labels.
  - The evaluation caches were authenticated by hash at intake. Their contents were first read after F1.
- **Aliases:**
  - The historical v8 arm tables were used, plus the Diabetes A2 arm table and the v7 A2 arm table.
  - In the v7 A2 table, both `NEST_CAL_MIN` and `NEST_CAL_PAIRED` for `half/r2029/f0/h0` resolve to the override `selector_freeze.json`, SHA256 `2a1588a8…c362`. This was confirmed at intake.
  - Diabetes keeps the original rows and the A2 rows separately, so it has 90 primary rows.
  - Primary arms are marked as follows: SMART geographic `NEST_CAL_MIN`, public tasks `NEST_CAL_PAIRED`, SMART development `NEST_CAL_MIN`.
- **Labels in memory:**
  - `load_public` builds a Cohort object that may hold labels for every row. The v4 and v5 SMART intakes hold all derivation labels.
  - v9 used labels only for training rows. Evaluation scoring went through `Cohort.predictor_view` or the SMART predictor-allowlist reader.
  - v9 code never opened `evaluation_labels.parquet` or `eval_labels.parquet`, and never read the `Outcome_Occlusion_MI` column.
- **Protected sources:** all 34 configured source hashes, and all 1,487 files read at intake, were unchanged at the end.

## Deviation and repair (one)

**The first export run failed for all 138 v8 contexts.** The cause was a bug in the new v9 code:

- `sources._public_evaluation` passed `kind=` to `Env.event`, which already has a positional `kind` parameter. The call raised a `TypeError`.
- The crash came right after each context's `scoring/attempt_1` folder was created and before any model was loaded. No inference ran and no prediction was written.
- The 45 SMART development contexts don't make that call, and they exported normally.

The repair was recorded as a post-F1 export patch (master section 9), `freezes/EXPORT_PATCH_1.json`, SHA256 `df9ed39e…5716c`. The patch:

- binds F1, the original and corrected code hashes, and the 138 affected contexts;
- includes a regression test, `test_parent_scoring_path_records_events_and_reload_check`, which fails on the F0 code with the same `TypeError` and passes on the fix;
- is checked by the export step itself. The check refuses any patch that changes the solver or F1.

No head, coefficient, cutoff or alias changed. The empty `attempt_1` folders and the 138 `export_failure_1.json` files are kept.

- **Attempt accounting:** the crashed attempts are counted against the budget. The v8 contexts used 276 scientific scoring attempts (138 crashed before loading a model, 138 completed) plus 4 reload checks, for 280. That is exactly the limit.
- **Coverage count:** the gen_1 seal's `coverage.json` reported only 138 scoring attempts, because it counted start events. gen_2 and gen_3 count attempt folders instead. gen_1 and gen_2 are kept. gen_3, the current seal, was sealed after re-running verification on the final code.

## Pre-freeze review and repairs

A separate reviewer subagent checked the solver, nesting, cutoff and verifier code before F0. It is the same model family, so it is not a human or fully independent validation. It found no blocking defects.

It found two minor defects, both fixed before F0 with a regression test:

- nonfinite components gave a crash instead of a structured `NONFINITE_SOURCE` failure in the clipped profiles;
- nonfinite evaluation values could have been exported silently.

I also adopted two of its suggestions for the verifier: it now compares the profile family recorded in the head index with the family in the fit record, and it flags any export for an identity that was not accepted.

Its notes and scope are in `verification/reviewer_pre_F0.json`.

## Verification

The checker is `ecg_two_component_v9.verify` (run through the `verify` step). It found 0 problems. It checks the package from disk without fitting anything and without joining any evaluation label.

**What it recomputes itself:**

- smoothed targets, features, means and scales;
- the summed objective, gradient and Hessian, with its own logistic and softplus;
- the gradient threshold and decrement threshold;
- the raw coefficients;
- the intercept reference and the nesting inequalities;
- cutoffs, recomputed and repr-matched;
- evaluation logits, rebuilt from the saved components and coefficients after a one-to-one join on row_key;
- probabilities and policy flags;
- key sets, schemas, every hash, the attempt pointers, and the alias choices against F1.

**What it shares with the producer:**

- the source readers;
- the historical v5–v8 authentication helpers;
- `design_threshold`;
- scipy's `expit` and `logit`.

**What it covered:** 2,013 heads, 2,013 exports and 3,192 aliases. It also re-resolved all 183 training inputs from their original sources and found them identical.

**Corruption suite** (`verification/corruption_suite.json`): a synthetic package was built and corrupted one change at a time. Every case was rejected for the intended reason:

- changed bytes; duplicate, missing or foreign row;
- wrong attempt pointer, both plain and with rehashed files;
- swapped context; altered alpha;
- an alias changed after F1, or altered consistently in both files;
- changed coefficient; wrong policy flag; broken reference;
- changed training input;
- reordered rows without resealing.

As expected, reordered rows with a correct reseal passed, and shuffled value-to-row mappings were rejected.

**Synthetic tests:** 16 of 16 pass in `tests/test_two_component_v9.py`. Fifteen passed before F0, and the regression test above was added after F0.

**Seal:** `post_publication_verification.json` passes. A final read-only check of gen_3 re-ran the seal check and the full verifier, both passing, and found the protected sources unchanged.

## Seal (gen_3)

| File | SHA256 |
|---|---|
| `seal/gen_3/ARTIFACT_INDEX.json` | `58b4cf9395fa2c2b86025f176943adc938fd498e76c7d305c627c7bed38211d5` |
| `seal/gen_3/completion.json` | `c4520a6948cf97bea05bc3b25e20060c28d7d2758a0234e561b1fd748e21b319` |
| `seal/gen_3/ANALYSIS_INPUTS.json` | `4a480543af7cb87ef90b1b2cbcacbbec6f272dbe2b02a4ea9c016abd5e41b40b` |
| `freezes/F0.json` | `75e647808113879d5b3e7eb8a94b93cccbd61aa16550b32ddf7652f2cf874cc8` |
| `freezes/F1.json` | `8b45bf526cbd5cbc9bbd3e535f3c5c74ff4ead3c43502cda3df168ef621d4f88` |
| `freezes/HEAD_INDEX.json` | `10f1676fa33bbc2fc020b020d45cb84bffee71fe3c845e7f2a026bc52a800333` |
| `exports/prediction_references.csv` | `6605a0ab4508035e6e47fca63ed6e01bf45b980160bbd4903e9e7a8456a02b03` |
| `exports/alias_references.csv` | `0aca1edcde3ca05c73c85500b99a5b971b946047bd677b0e64c11399126ae505` |

The index excludes `seal/`, `lock/` and the live `events.jsonl`. A snapshot of the events log taken at seal time, `ledger/events_at_seal_gen_3.jsonl`, is indexed. No file lists itself. All paths are relative to `artifacts/two_component_calibration/v9/`.

## Tracked copies and line endings

The CSV tables in `docs/results/two_component_calibration_v9/` are copies of the sealed `aggregate/` and `exports/` files. Those files were written with CRLF line endings. The repository's `.gitattributes` has `*.csv text eol=lf`, so git commits these copies with LF endings, and their committed hashes differ from the sealed hashes.

Stripping `\r` from each sealed file reproduces the committed blob exactly; this was checked for all 7 CSVs. `ANALYSIS_INPUTS.json` and `coverage.json` are byte-identical to the sealed files.

For hash checks, use the private paths under `artifacts/two_component_calibration/v9/` that `ANALYSIS_INPUTS.json` names.

## How to load

- **Predictions:**
  - Use `exports/prediction_references.csv`: one row per identity, giving `prediction_path` and `prediction_sha256`, both relative to the repository root.
  - The schema is `row_key` (string), `logit` (float64), `probability` (float64) and `policy_positive` (bool).
  - Each `<profile>.json` sidecar records the context, profile, head record hash, evaluation components hash and evaluation clipping counts.
- **Row keys:**
  - CTG, Arrhythmia and Diabetes: the cohort `row_key`.
  - SMART geographic: `smart_external:{data-row ordinal}`.
  - SMART development: `smart_derivation:{row_index}`.
- **Historical comparators and inherited aliases:** `exports/alias_references.csv`. Each `INHERITED_SELECTOR_CHOICE` row gives the historical arm, its selected alpha, and the matching v9 EXACT or CLIPPED file. Historical files are referenced, not copied.
- **Analysis plan:** the configuration's `analysis_reserved_for_codex` (seed 20261205 if new draws are needed). The v8 analysis freeze and the v7 analysis config are linked by path in `ANALYSIS_INPUTS.json`.

**Re-running the checks** (from the repository root):

```bash
.venv/bin/python scripts/two_component_v9.py status --config configs/two_component_calibration_v9.json
```

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_two_component_v9.py
```

```bash
PYTHONPATH=src .venv/bin/python -c "from ecg_two_component_v9 import common as C; from ecg_two_component_v9.cli import real_env; from ecg_two_component_v9.verify import verify, check_seal; e=real_env(C.CONFIG); a=C.read(e.p('seal/ACTIVE.json')); print(check_seal(C.REPO/a['generation'], e.root)['pass'], verify(e)['pass'])"
```

Running the `verify` step itself would rewrite `verification/verification.json` and invalidate the gen_3 index. Use the read-only command above instead.

## Software

Python 3.13.9. The exact versions of numpy, scipy, pandas, pyarrow, joblib, scikit-learn and interpret are recorded in `freezes/F0.json`. Math libraries were limited to 2 threads, in a single process with no worker pool. No GPU and no paid compute were used.

## Not done, by design

- No evaluation metrics, intervals, contrasts or interpretation.
- No new EBM or HGB fits, no new alpha or selector choices, no penalty or solver search.
- No change to any historical artifact.
- No manuscript text, no push, no public-release edits.
