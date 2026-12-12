# Independent numerical review — regularized head analysis v10

Reviewed December 6, 2026 by a separate Codex subagent after the analysis freeze and completion of all five blocks. This reviewer owned only this report; it did not edit the producer, configuration, predictions, frozen sources or result tables.

**Verdict: the primary saved-prediction analysis and completed stable-logit sensitivity pass the bounded numerical review. One real secondary coverage defect was identified and corrected through the independently checked, separately frozen, append-only supplement described below.** No numerical blocker remains in this reviewed scope. This is not an unconditional certification of the entire research program or literal compliance of the earlier experiment execution.

## Frozen evidence and coverage

Analysis freeze: `artifacts/regularized_head_analysis/v10/ANALYSIS_FREEZE.json`, SHA-256 `2dc93bd2e42aa63f63366b1acb32883a212a9d8731fa4f141d6d50028b423aa9`, recorded at `2026-12-06T21:45:28.252737+00:00`.

The reviewer independently hashed all **6,037 source files**, all **20 frozen code/test files**, and the analysis configuration. Every hash matches the freeze. All five execution receipts bind that same freeze. Their cell counts, inventories, table counts and collected first-pass receipt agree.

| Block | Logical cells | Ridge contexts | Exact lambda-zero aliases | Primary rows |
|---|---:|---:|---:|---:|
| SMART transport | 24 | 3 | 2 | 4 |
| CTG | 405 | 45 | 35 | 8 |
| Arrhythmia | 405 | 45 | 19 | 8 |
| Diabetes | 630 | 45 | 29 | 8 |
| SMART development | 360 | 45 | 29 | 8 |
| **Total** | **1,824** | **183** | **114** | **36** |

The 36 unique primary rows are nine dataset/training-family settings × two prespecified references × absolute and relative-percent BCE. No primary identity is duplicated or missing. The collected tables have 9,120 cell-metric rows, 1,824 cell-policy rows, 1,824 profile rows, 440 metric-arm summaries, 440 policy-arm summaries, 395 metric contrasts, 395 policy contrasts, 79 relative-BCE contrasts, 216 half-minus-full contrasts, and 2,640 repeat rows. All 13 collected CSV tables reproduce concatenation of their original block tables; the maximum numeric CSV round-trip difference is `5.05e-29`.

## Independent calculations

The review used separate, in-memory Python calculations. It reused the historical v9 `_plan` only to resolve authenticated source paths, context identities and frozen cutoffs; it did **not** use the v10 outcome adapter or the producer's metric, aggregation, summary or bootstrap functions for the independent calculations.

For all 1,824 cells, the reviewer directly read saved prediction files and source label files, rebuilt the row-key joins and evaluation memberships, checked exact key universes, and reconstructed frozen policy decisions. Public labels were joined by `row_key`; SMART transport used the original external row index; SMART development used context-specific label rows and split membership. All 114 lambda-zero ridge aliases exactly equal FREE_MI in aligned labels, probabilities, policy decisions and row indices, and therefore in independently calculated cell metrics and policies.

The reviewer calculated clipped-probability BCE and Brier loss directly, ranking metrics using scikit-learn, and policy rates from direct confusion counts. It independently averaged complementary halves within a fold, folds within a repeat, and the three repeats with equal weights. SMART transport uses its actual single evaluation cohort per repeat. Every cell metric/policy table and every repeat-level private point array agrees. The maximum direct cell-metric discrepancy is `1.78e-15`; the maximum repeat-level metric discrepancy is `5.56e-16`; repeat-level policy points agree exactly.

All 474 retained historical metric/policy series, including all 10,000 draws and their point vectors, are exactly equal to their v9 source arrays, including undefined-value locations. Each block's recorded new multiplicity SHA-256 equals the corresponding v9 value:

| Block | Shared weight SHA-256 |
|---|---|
| SMART transport | `d580f6e8b68edd261850dddda9e141b6c6a7b58688b91bc1d638b0e1022e86af` |
| CTG | `dd51208259f46234f1f0ca0fe8eead20d9a4248850c035c6e59d3979846db57b` |
| Arrhythmia | `6787f7139be27e9f8c003ce715370b68f9d38413eb307a38d0dc248b4c654fbd` |
| Diabetes | `dfa08f4d7dc8d18eb88bb68d0df9837087752fa17d4e9c36b7aa04470d696763` |
| SMART development | `5dd5dfa9efda66fde9183ab1871493d31e0761b30a8a8c3dc86aad528429044f` |

As an additional check beyond the producer's first three reference draws, the reviewer independently generated the **eighth draw** from the specified seed and sorted global group universe. Direct weighted calculations for ridge, FREE_MI and the selected exact scalar across every applicable context agree with the saved eighth draw: 810 aggregated metric/policy values checked, maximum metric discrepancy `3.34e-16`, policy discrepancy zero. No complete 10,000-draw bootstrap was rerun.

From the saved paired arrays and independently derived points, the reviewer separately reconstructed every arm-summary range, metric and policy contrast, relative-percent BCE contrast and half-minus-full contrast. It checked quantiles, defined/undefined draw masks, invalid-draw indices and availability thresholds. Relative BCE uses the ratio of the aggregate candidate-minus-reference mean to the aggregate reference mean; it is not a mean of per-cell percentage changes. It also reconstructed all 2,640 repeat rows from private arrays. The largest discrepancy among percentage/interaction calculations is `1.30e-13`, within the fixed `1e-10` review tolerance. The 36 primary rows exactly copy the corresponding absolute/relative comparison rows.

The checked headline quantities include SMART transport ridge versus selected exact scalar BCE `−0.2234412533%`, and Arrhythmia half-training ridge versus FREE_MI `−3.8764033131%` while ridge versus selected exact scalar is `+10.9412773718%`. These are descriptive fixed-prediction comparisons; this numerical review does not upgrade them to confirmatory or clinical claims.

## Secondary defect and disposition

**R1-ETA-01 — incomplete configured stable-logit sensitivity coverage.** The frozen configuration requests “All selected arms having saved logits.” The reused v9 adapter includes logits only when source `kind == 'v9'`, whereas `EXACT_NEST_CAL_MIN` and `EXACT_NEST_CAL_PAIRED` are `kind == 'v9_alias'` and also have saved finite logits. Consequently, the original sensitivity tables contain ridge, FREE_MI and EXACT_A100 only: **549 cell rows and 27 summaries**. They omit **183 selected-scalar cell rows and nine summaries**. The complete specified sensitivity would contain 732 cells and 36 summaries.

This omission does not affect any probability-BCE primary, bootstrap array, main contrast, policy result or selected model. The original tables and freeze remain intact. The coordinator accepted the defect and produced the missing selected-scalar sensitivity in a separately frozen, append-only supplement.

**Disposition: closed by verified supplement; original omission retained in the record.** `artifacts/regularized_head_analysis/v10/eta_alias_supplement/COMPLETION.json` reports completion at `2026-12-06T21:50:31.343109+00:00`. The supplemental freeze SHA-256 is `71af44f03a3bb7601a56b5062c241bfed3edd361ae72b8ee0530e356285c464f`. Its script hash, original-freeze linkage, source-inventory digest and all five listed payload hashes match. All 20 original frozen code hashes remain unchanged. Inspection of the supplemental script confirms that its writes are confined to the separate supplement directory and it performs no fitting, inference or bootstrap rerun.

The reviewer independently rejoined saved logits, probabilities and source labels for **all 732 complete sensitivity cells**, including both the original 549 cells and all 183 added selected-scalar cells. Stable-logit BCE was calculated separately for positive and negative outcomes, historical probability BCE was clipped at `1e-15`, and cell loss differences, maximum and mean absolute row-loss differences, sample counts, and equal-half/fold/repeat summaries were reconstructed without calling the producer's sensitivity function. All **36 complete summaries**, including the nine additions, agree; maximum arithmetic discrepancy is `2.23e-16`. Added and complete table identities are unique, and the nine added summary rows exactly match their entries in the complete table. The authoritative complete sensitivity tables are the supplement's `eta_cell_sensitivity_complete.csv` and `eta_summary_complete.csv`; the original 549/27-row tables remain as executed.

## Interpretation cross-check

The headline means, percentage differences, interval signs and rounded values in `CODEX_ANALYSIS.md` agree with the verified tables. This includes SMART's small probability-quality gain without a resolved policy benefit, adverse CTG and SMART development comparisons, tiny Diabetes changes, and Arrhythmia's partial improvement over FREE_MI while remaining worse than selected scalar and additive controls. The document appropriately retains prior outcome exposure, conditional uncertainty, clinical limitations and the earlier reviewer-refit deviation. The broader historical diagnosis and literature are separate evidence streams rather than newly certified by this numerical review. An explicit reminder of Diabetes's inherited original gate-failed/as-executed status and separate A2 sensitivity companions was also requested for the interpretation's evidence-boundary paragraph.

One phrasing correction was requested: the 86 observations in the highlighted Arrhythmia context are evaluation records, not 86 errors. The precise statement is “16 errors with at least 99% confidence among 86 evaluation records.”

## Scope and limitations

No model fitting, model inference, optimizer replay, threshold change or outcome-guided method selection was performed by this reviewer. Exploratory exposure qualifications and conditional, pointwise group-reweighting interpretation remain binding. The earlier 4,600 reviewer optimizer starts and 13,800 Newton-polish solves are a retained experiment-execution deviation, documented in the receipt-correction packet; a numerical pass does not erase it.

The review is independent of the v10 numerical producer but not wholly independent of every dependency: it shares historical source-path metadata, NumPy/pandas/scikit-learn and the prescribed statistical definitions. It independently checks points and an additional weighted draw; it authenticates and re-summarizes the existing full bootstrap arrays rather than recomputing all 10,000 draws. The source hashes, prediction joins, alias equality and arithmetic findings above support the bounded primary-analysis verdict.
