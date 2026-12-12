# Completed evidence, v9 to v11

Each directory below is a byte copy of the corresponding research record `docs/results/<name>` at research commit `4d8e69a`. One v9 verifier receipt had a home-directory path replaced by a placeholder; [results/provenance/v12/migration_evidence.json](../provenance/v12/migration_evidence.json) lists every file with its source and release hashes. No row-level data, predictions, labels or checkpoints are included. Some files reference private artifact paths such as `artifacts/...`; those are hash-bound pointers to local files that are not distributed.

Reader-facing tables and figures built from these records are in [results/paper/v12](../paper/v12/). Directory names keep their research names so the records' own relative links between sibling directories continue to resolve. Links in these records that point outside `docs/results` refer to the research checkout and do not resolve here.

## v9: free two-component head (scalar versus free)

| Directory | Role |
| --- | --- |
| [two_component_calibration_v9](two_component_calibration_v9/) | Claude execution return: fitted heads, aliases to historical scalar profiles, coverage and failures |
| [two_component_analysis_v9](two_component_analysis_v9/) | Codex analysis ([CODEX_ANALYSIS.md](two_component_analysis_v9/CODEX_ANALYSIS.md)), independent numerical and methods reviews, all tables and figures |

## v10: ridge two-component head and diagnostics

| Directory | Role |
| --- | --- |
| [regularized_head_v10](regularized_head_v10/) | Claude execution return for the nested ridge head, with [method and reproduction notes](regularized_head_v10/METHOD_AND_REPRODUCTION.md) |
| [regularized_head_v10_receipt_correction](regularized_head_v10_receipt_correction/) | Correction recording that the post-export reviewer exceeded its authorized verification-fit scope |
| [regularized_head_analysis_v10](regularized_head_analysis_v10/) | Codex ridge analysis ([CODEX_ANALYSIS.md](regularized_head_analysis_v10/CODEX_ANALYSIS.md)), [diagnostic interpretation](regularized_head_analysis_v10/DIAGNOSTIC_INTERPRETATION.md), independent review and the separately frozen alias supplement |
| [manuscript_strengthening_v10](manuscript_strengthening_v10/) | Aggregate diagnostics (loss concentration, component transfer, confident errors, existing-table catalogs, [method details](manuscript_strengthening_v10/diagnostics/METHOD_DETAILS.md), [chronology](manuscript_strengthening_v10/diagnostics/CHRONOLOGY_AND_PROVENANCE.md)) and the termwise feasibility lane |

## v11: termwise nonnegative L1 head

| Directory | Role |
| --- | --- |
| [termwise_comparison_v11](termwise_comparison_v11/) | Claude execution return, with 174 of 183 contexts exported, and [limitations](termwise_comparison_v11/LIMITATIONS.md) |
| [termwise_comparison_v11_r1](termwise_comparison_v11_r1/) | Reference-solver repair that admitted the remaining nine contexts with unchanged primary heads (combined 183 of 183) |
| [termwise_analysis_v11](termwise_analysis_v11/) | Codex termwise analysis ([CODEX_ANALYSIS.md](termwise_analysis_v11/CODEX_ANALYSIS.md)), [claim matrix](termwise_analysis_v11/CLAIM_MATRIX.md), independent numerical review and tables |

Earlier work (v4 to v8, the Diabetes calibration sensitivity and legacy ACS experiments) is preserved under [results/archive](../archive/).
