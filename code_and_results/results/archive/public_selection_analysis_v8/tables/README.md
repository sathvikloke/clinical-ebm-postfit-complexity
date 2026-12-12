# Aggregate table scope

These tables are the complete frozen v8 saved-prediction analysis, not patient-level exports. All results, including adverse and null comparisons, are retained. Read `../CODEX_ANALYSIS.md` and `../dataset_inventory.json` before using a standalone table.

SMART, CTG and Arrhythmia have verified execution packages. **Every Diabetes row is as-executed evidence with a failed numerical calibration gate**, including rows in `selector_frequency.csv` and `half_agreement.csv`, which are descriptive tables without an `evidence_status` column. Their omission of a status column does not remove this qualification. Performance, policy, primary and contrast tables explicitly carry `as_executed_numerical_gate_failed`.

Ranges are 95% descriptive fixed-prediction group-reweighting ranges, conditional on trained models and selections; they are not population confidence intervals. Negative BCE/Brier differences favor the candidate. Relative BCE is100*(candidate mean−comparator mean)/comparator mean. Ranking differences favor the candidate when positive. All10,000 draws are defined for each reported range. Endpoint differences prevent pooling datasets as clinical replications of OMI.
