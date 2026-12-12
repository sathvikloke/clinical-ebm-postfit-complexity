# Chronology and provenance of the existing evidence (v10 P1)

Factual source notes for Codex and the human authors. This is not manuscript prose and contains no interpretation of result directions. Every statement cites a local source; Codex owns final wording and claims.

## Order of decisions

| Date | Step | Local source | Exposure status at the time |
|---|---|---|---|
| Nov 29 | SMART v5/v6 attenuation and shrinkage campaigns; historical HGB24 versus HGB4 secondary evidence recorded | `docs/results/SMART_ATTENUATION_V5_DECISION_2026-11-29.md`, `docs/results/SMART_VALIDATION_V4_ANALYSIS_2026-11-29.md` | SMART development and geographic outcomes already analyzed by Codex |
| Dec 2 | v7 nested selection on SMART development: six selectors, `NEST_CAL_MIN` minus `LEGACY_CAL_MIN` declared exploratory primary; `NEST_CAL_PAIRED` declared secondary | `docs/superpowers/plans/2026-12-02-claude-smart-nested-selection-v7.md` (selector table and paired rule) | SMART development outcomes previously exposed |
| Dec 2 | v7 A2: one half context (`half/r2029/f0/h0`) had a stopping fold without a positive event; A2 chose the first class-supported fold, completed one EBM plus five sigmoids; original strict v7 remains incomplete | `docs/CLAUDE_SMART_V7_BAG_SUPPORT_A2_2026-12-02.md`, `docs/results/smart_nested_selection_v7_a2/package_receipt.json` | Same |
| Dec 2 | Codex v7 analysis | `docs/results/smart_nested_analysis_v7/CODEX_ANALYSIS.md` | v7 results then exposed |
| Dec 2 | v8 master: public primary for each public dataset is `NEST_CAL_PAIRED` minus `GLOBAL`, full training, calibrated BCE; the master states this choice is "explicitly informed by v7's specified secondary finding" and is prospective relative to that execution only | `docs/superpowers/plans/2026-12-02-claude-public-selection-transport-replication-v8.md` (primary-comparison paragraphs) | v7 exposed; CTG, Arrhythmia and Diabetes new to this program |
| Dec 3 | v8 recovery A1 after the original run stopped; Diabetes numerical gate failure retained; A2 calibration-only sensitivity with a disclosed execution-order deviation (38 real preliminary solves before producer freeze) | `docs/superpowers/plans/2026-12-03-claude-v8-recovery-and-completion.md`, `docs/results/public_selection_v8_diabetes_a2_analysis/CODEX_ANALYSIS.md` | v8 outcomes analyzed by Codex |
| Dec 5 | v9 two-component head comparison (183 contexts, 2,013 heads) with frozen F0/F1; post-F1 export-only patch for an event-logging argument collision | `docs/superpowers/plans/2026-12-05-claude-two-component-head-v9.md`, `docs/results/two_component_analysis_v9/INDEPENDENT_METHODS_REVIEW.md` | All evaluation outcomes previously exposed |
| Dec 6 | Codex v9 analysis, independent numerical and methods reviews | `docs/results/two_component_analysis_v9/CODEX_ANALYSIS.md` | v9 outcomes exposed |
| Dec 6 | v10 D1/P1 diagnostics (this lane) | `docs/superpowers/plans/2026-12-06-v10-diagnostics-and-packaging.md` | Re-reads already-analyzed v9 outcomes; diagnostic freeze is execution control, not blinding |

## Selector provenance that must remain distinct

- Original historical selected scalar (`HIST_<selector>`) is the original v7/v8 prediction file at its historical alpha. The v9 exact-selected scalar (`EXACT_<selector>`) re-solves the scalar calibration at the inherited alpha. They are separate arms in every packaged table (`existing/arm_catalog.csv`).
- SMART geographic and SMART development use `NEST_CAL_MIN`; public tasks use `NEST_CAL_PAIRED` (`docs/results/two_component_calibration_v9/ANALYSIS_INPUTS.json`, `aliases.primary_arms`). The SMART development A2 override applies to one context only.
- Diabetes original and A2 calibration companions remain separate (`HIST_*` versus `A2_*`). The v9 inherited exact choice for Diabetes was checked to equal the original choice before aliasing (`ecg_two_component_analysis_v9.inputs._plan`).
- `selected_alpha_frequency.csv` counts are copied from the v8 and v7 selector tables, with explicit zeros, and the primary rows were checked against the v9 alias registry for every block, including the A2 override and both Diabetes sources.

## Baseline construction and limits

- Public HGB references: `HGB4` (ranking-selected among four recipes) and `HGB4_BCE` (minimum mean raw inner BCE before calibration, then AP, pAUC, grid order). `HGB4_BCE` is not tuned on calibrated BCE. SMART has no `HGB4_BCE` companion; its rows are marked `unavailable_no_companion` in `comparator_matrix.csv` (v8 master, HGB4_BCE paragraphs).
- Earlier HGB24 results showed that a wider HGB search can improve pAUC (v4 HGB24 minus HGB4 +0.004157 full); HGB4 is therefore not the strongest possible tree reference (`docs/paper/CONTRIBUTION_ASSESSMENT_2026-12-05.md`, C10 and CF03).
- Additive controls: public `ADD_FIXED` is a fixed zero-interaction EBM recipe; SMART `ADD_F` is the historical selected export. They are not the same tuning procedure.

## Cohort and grouping facts

- SMART development and geographic exact-vector overlap was checked: frozen flags report no within-external exact-vector duplicates and no exact-vector overlap with the derivation cohort. This does not establish patient identity or the absence of other dependence (`INDEPENDENT_METHODS_REVIEW.md`).
- Diabetes uses one eligible encounter per patient selected by smallest numeric `encounter_id`. This is deterministic and label-blind; it is not a verified chronological first-encounter rule (v8 master, Diabetes lane).
- CTG and Arrhythmia groups are exact original feature-vector groups; patient identity is unknown for these tasks.
- CTG, Arrhythmia and Diabetes are different endpoints and are not OMI validations. SMART geographic evaluation is a retrospective re-evaluation.

## Recovery exceptions retained

v7 strict partial plus A2; v8 original run plus recovery A1; Diabetes original numerical-gate failure plus A2 with its execution-order deviation; v9 post-F1 export-only patch. None of these is removed from the evidence tables.
