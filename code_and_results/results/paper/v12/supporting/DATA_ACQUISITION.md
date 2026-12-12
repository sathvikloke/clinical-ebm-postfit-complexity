# Source-data acquisition guidance

**Source data are not bundled in this release.** Public download availability is not the same as permission to redistribute data, derived cohorts or model checkpoints. Nothing in this release grants or claims redistribution permission. License status below is copied from existing project records; where those records do not establish it, it is marked **UNRESOLVED**. No new license research was performed for this guide.

Reproduction from source data is **not** executed by V12 (see [GLOSSARY.md](GLOSSARY.md)). This guide records where the historical pipelines obtained their inputs, what identity those inputs had, how cohorts were formed and where the historical code expects files. The historical commands depend on exact code and artifact hashes and on private intermediate files; they are not offered as a working one-command pipeline.

## Summary

| Task | Authoritative source | Release identity recorded by the project | Cohort | Redistribution |
|---|---|---|---|---|
| SMART (development and geographic) | Authors' GitHub repository `zeineb-bouzid/sharing-github-nature-medicine` | Local file SHA-256 values below; repository HEAD `6fa548ece670020c81355a8750f75407f351b9f3` at a 2026-12-02 metadata inspection | 4,026 / 210 derivation; 3,287 / 209 external | **UNRESOLVED**: repository states no license |
| CTG | UCI ML Repository, dataset 193 | Archive and `CTG.xls` SHA-256 below, retrieved 2026-12-03T02:42:15Z | 2,126 / 471 | **UNRESOLVED**: project intake recorded `license: null` |
| Arrhythmia | UCI ML Repository, dataset 5 | Archive and `arrhythmia.data` SHA-256 below, retrieved 2026-12-03T02:42:17Z | 430 / 185 (class 16 excluded) | **UNRESOLVED**: project intake recorded `license: null` |
| Diabetes 130-US | UCI ML Repository, dataset 296 | Archive and `diabetic_data.csv` SHA-256 below, retrieved 2026-12-03T02:42:17Z | 20,000 / 1,832 (one encounter per patient, capped) | **UNRESOLVED**: project intake recorded `license: null` |

Counts are records / events in the analyzed cohort. See also the [dataset table](../../presentation_v8_2026-12-05/tables/dataset_table.md) and [dataset inventory](../../../archive/public_selection_analysis_v8/dataset_inventory.json).

## SMART derivation and external validation

- **Study.** Al-Zaiti et al., Nature Medicine 2023, doi 10.1038/s41591-023-02396-3 ([REFERENCES.md](REFERENCES.md), `smart2023`).
- **Source.** https://github.com/zeineb-bouzid/sharing-github-nature-medicine. The project data inventory records the files as `data/Derivation_dataset.csv` and `data/External_validation_dataset.csv` on the repository's `main` branch ([datasets.csv](../../../archive/contribution_audit_2026-11-26/data_inventory/datasets.csv), rows `SMART_DERIVATION` and `SMART_EXTERNAL`). A later metadata-only inspection recorded repository HEAD `6fa548ece670020c81355a8750f75407f351b9f3` on 2026-12-02 ([source ledger](../../../archive/smart_overnight_2026-12-01/literature/source_ledger.csv), row O05). The repository has no release tag or DOI, so the commit and the file hashes are the version identity.
- **Expected local placement and identity** ([configs/public_selection_v8.json](../../../../configs/public_selection_v8.json), `datasets.smart_transport`):
  - `artifacts/public_readiness/acs/SMART_Derivation_dataset.csv`, SHA-256 `f0f0ee9906af1c5c70ef2195d1ff5f68f26ff7e302aad28a3251ef66efba0e91`, 4,026 rows, 210 events.
  - `artifacts/public_readiness/acs/SMART_External_validation_dataset.csv`, SHA-256 `dc35bc719624b16487e9a0863eaf13e162f3e2eceeae1640c2999b46b516071d`, 3,287 rows, 209 previously known events.
  - The local files were renamed relative to the repository. Whether today's repository files are byte-identical to these hashes was not re-checked in V12; compare the SHA-256 values before use.
- **Content.** One outcome column (`Outcome_Occlusion_MI`), age and 73 ECG-derived measurements; the analyses use the 74 full predictors (`feature_key: full_predictors74`). No raw waveforms, patient identifiers, site identifiers, STEMI status or acquisition timing.
- **Cohort roles.** Derivation rows form SMART development (three repeats of five outer folds, full and complementary-half training). Full-derivation models are evaluated on the external file as SMART geographic, a retrospective re-evaluation whose outcomes were opened in v4.
- **Grouping.** Exact original predictor-vector groups (4,023 in derivation; 3,287 external). These are not verified people ([QUALIFICATIONS.md](QUALIFICATIONS.md) Q5).
- **License and redistribution.** **UNRESOLVED.** Project records state that the repository has no license, data dictionary or units file, and that redistribution rights must be confirmed before any derived release ([access gaps](../../../archive/contribution_audit_2026-11-26/data_inventory/access_gaps.md) item 2; [SMART gap resolution](../../../archive/smart_overnight_2026-12-01/gap_resolution.csv) row G6). Raw SMART ECG binaries are available only by request under an institutional agreement and are not used.

## CTG (Cardiotocography)

- **Source.** UCI ML Repository dataset 193. Archive URL `https://archive.ics.uci.edu/static/public/193/cardiotocography.zip`; metadata `https://archive.ics.uci.edu/api/dataset?id=193`. Dataset DOI 10.24432/C51S4N ([REFERENCES.md](REFERENCES.md), `ctg`).
- **Recorded identity** ([CTG intake summary](../../../archive/public_selection_v8/ctg/intake_summary.json)): archive 338,866 bytes, SHA-256 `ba2853564e282779907242b7bd8a83265d9fc4e79bb008573967daa16677bb6c`; member `CTG.xls` SHA-256 `d6aa62e82625e59f9d5b05bc8fc52af9ea67bdf2a23f1faca8511d5618fcb421`; metadata SHA-256 `78962df4253f7be806016fe732205ea34e17241280fb96936eeb7385b337320b`.
- **Cohort transformation.** Sheet `Data`; the 21 numbered features (LB, AC, FM, UC, DL, DS, DP, ASTV, MSTV, ALTV, MLTV, Width, Min, Max, Nmax, Nzeros, Mode, Mean, Median, Variance, Tendency); the unnumbered raw-count block is not used. Positive: NSP 2 or 3 (non-normal expert fetal monitoring class); negative: NSP 1. NSP and CLASS excluded as predictors. 2,126 records, 471 positives, 2,112 exact-vector groups.
- **License and redistribution.** **UNRESOLVED** (intake recorded `license: null`).

## Arrhythmia

- **Source.** UCI ML Repository dataset 5. Archive URL `https://archive.ics.uci.edu/static/public/5/arrhythmia.zip`; metadata `https://archive.ics.uci.edu/api/dataset?id=5`. Dataset DOI 10.24432/C5BS32 ([REFERENCES.md](REFERENCES.md), `arrhythmia`).
- **Recorded identity** ([Arrhythmia intake summary](../../../archive/public_selection_v8_recovery_a1/arrhythmia/intake_summary.json)): archive 98,839 bytes, SHA-256 `0890adae92ea2050caeb90bd98856d22826dce28ae10013e4c9c3c858c598e5d`; `arrhythmia.data` SHA-256 `a7f0f4ca289a4c58b5ed85a9adb793189acd38425828ce3dfbb70adb45f30169`; `arrhythmia.names` SHA-256 `c99ec888e05d61fb8201f2fc426ff5f41b548d7e61536d33edc5b3d6cfce2660`.
- **Cohort transformation.** 452 records with 280 fields; target is field 280. Class 16 ("other/unclassified", 22 records) excluded by a prospective v8 decision. Positive: classes 2-15; negative: class 1. 279 features; `?` is the missing token (386 missing feature values). 430 records, 185 positives, 430 exact-vector groups.
- **License and redistribution.** **UNRESOLVED** (intake recorded `license: null`).

## Diabetes 130-US hospitals (1999-2008)

- **Source.** UCI ML Repository dataset 296. Archive URL `https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip`; metadata `https://archive.ics.uci.edu/api/dataset?id=296`. Dataset DOI 10.24432/C5230J ([REFERENCES.md](REFERENCES.md), `diabetes`; related article `strack2014`).
- **Recorded identity** ([Diabetes intake summary](../../../archive/public_selection_v8_recovery_a1/diabetes/intake_summary.json)): archive 3,170,254 bytes, SHA-256 `f82ac129da2ddd2299391ff6fbae3a6a58b3edcf59ac9d7bd480c00fe453112a`; `diabetic_data.csv` SHA-256 `0689e7ec031237dc63031b938805c48377748761a3b26acab621567afa24df97`; `IDS_mapping.csv` SHA-256 `f1bb82b471cb34649352597572c9b1fb00bd27f77b9f5a22a03dc3eb1039749e`.
- **Cohort transformation** ([configs/public_selection_v8.json](../../../../configs/public_selection_v8.json), `datasets.diabetes`; intake flow):
  1. 101,766 source rows; exact full-field duplicate encounters collapsed (none found); conflicting same-encounter records would block eligibility (none found).
  2. Exclude discharge dispositions 11, 13, 14, 19, 20 and 21 (expired or hospice; 2,423 rows), using the official `IDS_mapping.csv` namespace: 99,343 rows remain; 69,990 eligible patients.
  3. One encounter per `patient_nbr`: the smallest numeric `encounter_id`. This is deterministic and label-blind, not a verified chronological first encounter.
  4. Label-blind cap of 20,000 patients: sort by `SHA256(UTF8("omi-selection-v8-diabetes-cohort" + newline + decimal patient_nbr))` digest bytes, then numeric patient ID, and keep the smallest 20,000.
  5. Positive: `readmitted` equal to `<30`; negative: `NO` or `>30`. 47 ordered features. 20,000 records, 1,832 positives.
- **Qualification.** The original Diabetes analysis is numerical-gate-failed as executed; the A2 sensitivity is separate ([QUALIFICATIONS.md](QUALIFICATIONS.md) Q6). Feature availability at discharge was not verified (config `role` field).
- **License and redistribution.** **UNRESOLVED** (intake recorded `license: null`).

## Expected local placement for the UCI tasks

The historical v8 intake script ([scripts/public_selection_v8.py](../../../../scripts/public_selection_v8.py) lines 52-53 and 83-115; root `artifacts/public_selection/v8` from [src/ecg_public_selection_v8/common.py](../../../../src/ecg_public_selection_v8/common.py) line 22) expects:

- `artifacts/public_selection/v8/sources/raw/ctg.zip`, `arrhythmia.zip`, `diabetes.zip`, each with sidecars `<name>.zip.http` (status and resolved URL), `<name>.zip.utc` (retrieval time) and `meta_<uci_id>.json` (UCI metadata);
- extracted members under `artifacts/public_selection/v8/sources/extracted/<task>/`;
- derived private cohort, membership, seed and evaluation-label files under `artifacts/public_selection/v8/intake/<task>/private/`.

All of `artifacts/` is private and excluded from this release.

## Reproduction levels

1. **Aggregate replay** of tables and figures from released aggregates: executed in V12.
2. **Analysis reproduction** from private saved predictions and labels: owned by Codex; inputs are hash-bound in each analysis's `ANALYSIS_INPUTS.json` and freeze, and are not redistributed.
3. **Historical training** from public source data: requires the sources above, the historical training environment (`requirements-tested.txt`) and the as-executed code; not executed in V12. Regenerated outputs are not guaranteed to match recorded hashes.

## Discrepancies for Codex

1. **SMART source naming.** The [v10 diagnostics reproduction guide](../../../evidence/manuscript_strengthening_v10/diagnostics/REPRODUCING.md) says the SMART files are "the ACS-ECG/SMART public release used by this project" and points to `docs/CLAUDE_PUBLIC_EXECUTION.md`. That research document (section D11) and the project data inventory identify the SMART feature files as the authors' GitHub release, distinct from the ACS-ECG Figshare waveform dataset. The local directory is named `acs`. Both statements are recorded; this guide follows the data inventory.
2. **SMART file names.** The inventory records repository paths `data/Derivation_dataset.csv` and `data/External_validation_dataset.csv`; the analyses read locally renamed `SMART_Derivation_dataset.csv` and `SMART_External_validation_dataset.csv`. The rename is not documented as a separate step in the records reviewed here.
3. **UCI license field.** The intake recorded `license: null` from the UCI metadata response for all three UCI tasks. No existing project record states a license for these datasets. Their redistribution status remains UNRESOLVED.
