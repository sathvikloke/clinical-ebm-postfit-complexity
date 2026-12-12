# Independent numerical review — termwise analysis v11

**Verdict: PASS within the bounded numerical-review scope.** All five completed blocks, all 183 termwise contexts and the full 2,007-cell comparison matrix reproduce. No numerical defect or unresolved numerical blocker was found. This is a separate second pass, not a sixteen-pass forensic audit or an unconditional certification of the research program.

The reviewer owned only this report and the private `artifacts/termwise_analysis/v11/verification/independent_review.py` / `independent_review.json` files. It did not edit the producer, configuration, original predictions or result tables. No model fit, model inference, threshold change, additional selection or complete 10,000-draw bootstrap rerun was performed.

## Frozen evidence

The analysis freeze is `artifacts/termwise_analysis/v11/ANALYSIS_FREEZE.json`, SHA-256:

`82ab54718b49eb36c22b729b8ba40ecf8904ea62228d0c9fea6767562f441708`

The reviewer rehashed all **6,807 frozen sources**, all **25 frozen code/specification/test files**, the configuration and both frozen pre-analysis test records. Every hash matches. Each block's execution receipt binds the same analysis freeze. Outcome joins were performed by this reviewer only after that block's completed execution receipt existed.

Private reproducible review command, run from the repository root:

```sh
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python artifacts/termwise_analysis/v11/verification/independent_review.py --finalize
```

The checker SHA-256 is `21f996e5409dd13b865a08be83a3bc665336c71a0c392e1edfc35a48202d8923`; the completed JSON receipt SHA-256 is `6abeb46a61938116360ed90bf082a2ab2e2f087a337fcd99293b77e4771085bf`. The receipt retains per-block check counts, maximum discrepancies, completed-receipt hashes, weight hashes, table counts and primary results. This is private verification material, not a patient-data release.

## Coverage

| Block | Logical cells | Termwise contexts | Primary rows | Stable-logit cells |
|---|---:|---:|---:|---:|
| SMART transport | 27 | 3 | 4 | 15 |
| CTG | 450 | 45 | 8 | 225 |
| Arrhythmia | 450 | 45 | 8 | 225 |
| Diabetes | 675 | 45 | 8 | 225 |
| SMART development | 405 | 45 | 8 | 225 |
| **Total** | **2,007** | **183** | **36** | **915** |

All ten collected tables reproduce their original block tables, with maximum numeric CSV round-trip difference `5.05e-29`. Exact checked counts are:

- 10,035 cell-metric rows and 2,007 profile rows;
- 485 arm-summary rows and 1,455 repeat rows;
- 440 metric contrasts, 88 relative-BCE contrasts, and 240 half-minus-full contrasts;
- 36 unique primary rows: nine dataset/training settings × two references × absolute/relative BCE;
- 915 stable-logit cell rows and 45 stable-logit summaries.

Identity checks exclude duplicated or omitted cell, primary and sensitivity rows. No decision-policy tables are generated. The inherited original Diabetes controls and the separately named A2 companions remain distinct arms; A2 does not replace the original controls.

## Independent arithmetic

The checker uses the historical v9 `_plan` only for authenticated source-path, context and profile-reference resolution. It does **not** import the producer's outcome adapter, metric engine, aggregation, statistics or summary functions. It reconstructs row-key joins and evaluation memberships directly from source label/split files, then reads each original, ridge and termwise prediction file through its frozen hash. Public labels are matched by `row_key`; SMART transport uses its original external-row indexing; SMART development uses context-specific label rows and split membership. Complete row-key universes and consistent repeated labels are checked.

All **183 new termwise cells**, and all **1,824 comparator cells**, were recalculated with scikit-learn pAUROC at FPR≤0.10, AP, AUROC, clipped-probability log loss and Brier loss. The checker separately reconstructs metric-first complementary-half, fold and repeat means, using the actual single evaluation cohort per repeat for SMART transport. Maximum discrepancy is `2.84e-15` for cell metrics and `5.56e-16` for repeat-level private points. Profile counts, event counts, unique probabilities and saturation/clipping counts agree exactly.

All **264 retained historical repeat/arm metric series**, including their point vectors and every saved bootstrap value, are exactly equal to their v10 source arrays, including undefined-value locations. New and historical multiplicity SHA-256 values agree in every block:

| Block | Shared multiplicity SHA-256 |
|---|---|
| SMART transport | `d580f6e8b68edd261850dddda9e141b6c6a7b58688b91bc1d638b0e1022e86af` |
| CTG | `dd51208259f46234f1f0ca0fe8eead20d9a4248850c035c6e59d3979846db57b` |
| Arrhythmia | `6787f7139be27e9f8c003ce715370b68f9d38413eb307a38d0dc248b4c654fbd` |
| Diabetes | `dfa08f4d7dc8d18eb88bb68d0df9837087752fa17d4e9c36b7aa04470d696763` |
| SMART development | `5dd5dfa9efda66fde9183ab1871493d31e0761b30a8a8c3dc86aad528429044f` |

Beyond the producer's first-three-draw checks, the reviewer independently regenerated the **eighth draw** from seed 20261205 and the sorted global group universe. It counted sampled-group frequencies independently and applied the same resulting row multiplicities to **every arm and context** in each block. All 1,455 aggregated metric values match their saved eighth-draw values; maximum discrepancy is `3.34e-16`. No full bootstrap was repeated.

From independent point estimates and the authenticated saved paired arrays, the checker reconstructs every arm range, repeat range, metric contrast, repeat difference, favorable-repeat count, relative-BCE contrast and half-minus-full contrast. Relative BCE uses the difference of aggregate means divided by the aggregate reference mean. It verifies finite/undefined patterns, invalid-draw indices, the 9,900-defined-draw threshold, 10,000 total draws, linear percentile bounds and the conditional-range label. The largest discrepancy across all checks is `1.271e-13` in relative-percent arithmetic, below the fixed `1e-10` review tolerance. Primary rows exactly reproduce their corresponding absolute/relative comparison rows.

Stable-logit loss was independently calculated separately for positive and negative outcomes. All cell mean losses, clipped-probability reference losses, mean differences, maximum/mean absolute row-loss differences, sample counts and aggregated summaries reproduce. Maximum discrepancy is `2.23e-16`. The five included arms are termwise, ridge, FREE_MI, EXACT_A100 and the applicable selected exact scalar. The selected-scalar aliases are included from the outset; the v10 sensitivity omission has not recurred.

## Result-direction and scope checks

The checked primary table shows higher termwise BCE than both selected scalar and ridge in all nine evaluated settings. All nine selected-scalar ranges lie on the adverse side. Eight of nine ridge ranges do so; Arrhythmia half training spans zero. For example, SMART transport relative BCE is `+3.0684% [0.3915%, 5.9912%]` versus selected scalar and `+3.2993% [0.6415%, 6.2012%]` versus ridge. Arrhythmia half training is `+11.7326% [5.2377%, 19.1942%]` versus selected scalar and `+0.7132% [−5.5337%, 7.5751%]` versus ridge. All adverse directions are retained. Settings/repeats are not independent trials, and their direction count is not a cross-task significance test.

The analysis implements master §16: descriptive, pointwise evaluation-group reweighting conditional on saved models, splits and choices; no retraining uncertainty, p-values, pooled-task inference, new thresholds, policy analysis or outcome-selected subgroups. Historical outcome exposure remains explicit. This review establishes arithmetic consistency of this fixed procedure, not superiority or inferiority of every possible term-editing method, biological explanations, or clinical benefit.

## Retained execution qualifications

The combined input package preserves 174 original exports and nine V11-R1 exports using unchanged primary heads and selections. The original SLSQP failures remain failures; the repaired TNC reference checks establish the specified certificate for these frozen heads. Earlier v10 reviewer-refit deviations, original Diabetes gate status/A2 sensitivity and historical ancestry limitations remain disclosed.

V11-R1 also retains a test-receipt binding gap: the corrected synthetic test is recorded as passing before F0-R1 with the same code hashes, but its receipt was bound only in the final seal rather than F0-R1. The current numerical pass does not erase that chronology or claim literal complete prefreeze test binding. The readiness review separately authenticated the original/amended seals and reference/export checks.

Independence is bounded: this checker shares historical source metadata, NumPy/pandas/scikit-learn, and the prescribed definitions. It directly redoes point arithmetic, one additional weighted draw and all saved-array summary arithmetic; it authenticates rather than regenerates the entire bootstrap or historical model construction. Within this scope, no unresolved numerical issue remains.
