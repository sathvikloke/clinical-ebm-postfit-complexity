# Reproducing the v10 diagnostic and reporting aggregates

This guide is separate from the repository's minimal README. It covers two levels, and neither reproduces upstream model training.

1. **Aggregate-only replay.** Rebuilds the packaged existing-result tables in `existing/` from tracked v9, v8 and v7 aggregate tables, and (after D1 export) rebuilds `loss_repeat.csv`, `loss_family.csv` and `loss_half_minus_full.csv` from `loss_context.csv`. It needs no private cache, label or prediction file.
2. **Private diagnostic reproduction.** Rebuilds every D1 table (`loss_*.csv`, `component_*.csv`, `probability_distributions.csv`, `confident_errors.csv`) from the authenticated v9 prediction files, evaluation labels, training OOF panels and evaluation component caches. Those files are local and are not redistributed.

## Tested environment

- Interpreter: CPython 3.13.9 (Anaconda build), macOS, arm64.
- A clean virtual environment without system site packages was created and populated from PyPI. In this sandbox, pip's default macOS trust-store check failed with a certificate verification error through the local proxy, so `--use-deprecated=legacy-certs` (certifi bundle) was used. Elsewhere that flag should be unnecessary.
- Locked versions: `requirements-diagnostics-lock.txt` (numpy 2.1.3, pandas 2.2.3, pyarrow 24.0.0, pytest 9.0.2 and their resolved dependencies). This lock covers the diagnostics tests and aggregate replay only. It is not a lock for the historical training pipeline (EBM/HGB), which needs the broader `requirements-tested.txt` environment.

## Commands exercised (run from the repository root)

```sh
python3 -m venv artifacts/manuscript_strengthening/v10/diagnostics/repro_env
artifacts/manuscript_strengthening/v10/diagnostics/repro_env/bin/python -m pip install -r docs/results/manuscript_strengthening_v10/diagnostics/requirements-diagnostics-lock.txt
artifacts/manuscript_strengthening/v10/diagnostics/repro_env/bin/python -m pytest -q -p no:cacheprovider tests/test_v10_diagnostics.py
artifacts/manuscript_strengthening/v10/diagnostics/repro_env/bin/python scripts/v10_diagnostics.py reproduce-aggregates --config configs/v10_diagnostics.json --output artifacts/manuscript_strengthening/v10/diagnostics/clean_replay
```

Recorded results are in the private logs under `artifacts/manuscript_strengthening/v10/diagnostics/logs/` and summarized in `PACKAGE_MANIFEST.json`. The replay output directory must be new or empty; the command refuses to overwrite. It compares canonical sorted cell values and schemas against the staged portable tables, not timestamp-bearing bytes.

`scripts/v10_diagnostics.py` prepends this checkout's `src` directory, so no `PYTHONPATH` is needed. `--help` prints all verbs; an unknown verb is rejected before any input is read.

## Private diagnostic reproduction (D1)

The ordered verbs are below. Each takes `--config configs/v10_diagnostics.json` and an explicit `--output`.

| Verb | Output | Reads outcome payloads |
|---|---|---|
| `intake` | private `intake/intake_receipt.json` | No: bytes, hashes, metadata and parquet schemas only |
| `test` | private `verification/tests.json` | No (synthetic) |
| `freeze` | private `freezes/F0.json`; requires the R1 F0 to exist and `--r1-f0-sha256` | No |
| `export` | portable D1 tables plus private `export/export_receipt.json` | Yes: historical v9 predictions and labels only |
| `verify` | private `verification/verify_receipt.json` | Yes, read-only recomputation |
| `report` | portable `existing/` tables | No (aggregate tables) |
| `package` | `SOURCE_MAP.csv`, `PACKAGE_MANIFEST.json`, private `release_staging/gen_*` | No |
| `reproduce-aggregates` | any new directory | No |
| `status` | stdout | No |

Required private inputs, all bound by hash in the configuration and the v9 analysis freeze:

- `artifacts/two_component_analysis/v9/ANALYSIS_FREEZE.json` and the 5,736 files it binds (v9 predictions, historical predictions, label sources).
- `artifacts/two_component_calibration/v9/intake/context_registry.jsonl` and its gen_3 seal (`seal/ACTIVE.json`, `ARTIFACT_INDEX.json`), which bind 183 `train_inputs.parquet` panels, 138 accepted scoring receipts and evaluation component files, and 45 SMART development caches under `artifacts/smart_recipe_shrinkage/v6/`.

## Acquiring the private sources

None of these files is redistributed. They are produced by the historical pipelines from public sources:

- SMART derivation and external validation data: the ACS-ECG/SMART public release used by this project (see `docs/CLAUDE_PUBLIC_EXECUTION.md` for exact download locations and checksums); place under `artifacts/public_readiness/acs/`.
- CTG, Arrhythmia and Diabetes 130-US: the public UCI releases named in `docs/superpowers/plans/2026-12-02-claude-public-selection-transport-replication-v8.md`, with the cohort rules stated there.
- Regenerating the v6/v7/v8/v9 model outputs requires the historical training pipelines and their environments. This sprint did not rerun them, and the hashes above will only match the original artifacts.

No credentialed source or PhysioNet dependency is used.

## Scope statement

A clean-environment pass of the synthetic tests and the aggregate-only replay is not a clean-room reproduction of the study. It shows that the packaged aggregate tables follow deterministically from tracked aggregate inputs under the locked dependencies.

## Recorded execution, December 6 (UTC)

| Step | Command (abbreviated) | Exit | Result |
|---|---|---|---|
| Intake | `intake` | 0 | 6,568 files authenticated (5,736 match the v9 analysis freeze); 183 contexts; 0 outcome payloads opened |
| D1 F0 | `freeze --r1-f0-sha256 296f615e…a390` | 0 | Written 07:59:54Z, after the R1 F0 (07:59:40Z); 6,568 sources re-authenticated |
| D1 export | `export` | 0 | 183 contexts; 10 tables; 791 historical outcome payloads opened (v9 predictions, labels, training panels, evaluation components) |
| Reconciliation with v9 | inside `export` | 0 | Max absolute discrepancy: cell_metrics 1.44e-15, repeat_metrics 5.0e-16, primary 9.62e-14, half_minus_full 6.87e-14 (tolerance 1e-10) |
| Separate checker | `verify` | 0 | All five blocks pass; largest discrepancy 1.07e-14; privacy scan 0 findings |
| Clean-environment tests | `repro_env` pytest | 0 | 15 passed |
| Clean-environment aggregate replay | `reproduce-aggregates --output .../clean_replay_phase_b` | 0 | 16 P1 tables canonically equal; D1 repeat/family/half-minus-full rebuilt from `loss_context.csv`, max discrepancy 4.4e-16 |

Counters: zero model fits, zero model inference, zero new-ridge outcome joins, zero new resampling. The checker shares the source readers (`ecg_v10_diagnostics.inputs`, `ecg_two_component_analysis_v9.inputs`), so it is not wholly independent validation.
