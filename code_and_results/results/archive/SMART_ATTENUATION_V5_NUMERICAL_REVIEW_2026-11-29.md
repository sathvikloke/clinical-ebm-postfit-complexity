# Independent v5 numerical review — November 29, 2026

The bounded numerical review found no discrepancy in the saved-prediction analysis. The independent review command exited **0**: **9,753 scalar comparisons and 2,653 Boolean checks passed**. The largest absolute numerical difference was **4.311 × 10⁻¹⁶**, below the 10⁻¹⁰ tolerance. This is an arithmetic and reporting-scope review, not a scientific verdict.

The reviewer read the analysis configuration, contract, implementation, inherited metric primitives, source manifest and frozen identities. All computation used existing development probabilities, labels, partitions and group assignments. No model was loaded or fitted; no new inference, external-data access, source edit or coordinator invocation occurred.

| Independently checked evidence | Coverage |
|---|---:|
| Named-arm original point metrics, with direct log-loss/Brier formulas and sklearn ranking metrics | 3,300 scalar values across 330 logical cells |
| Original policy confusion counts | 1,320 counts |
| Weighted metric values recomputed from saved probabilities | 2,250 repeat-level values |
| Weighted policy rates recomputed from saved decisions | 1,125 repeat-level values |
| Original equal-fold repeat points | 450 |
| Absolute arm bands | All 150 |
| Contrast bands | All 190 |
| Policy difference bands | All 95 |
| Relative primary BCE reduction | Point, lower and upper endpoints |

The five independently recomputed draws were zero-based indices **0, 127, 128, 4,999 and 9,999**, covering both sides of a chunk boundary and later draws. All 10,000 original multinomial draws were replayed separately to reproduce the exact row-multiplicity SHA-256 checksum. Sorted exact-vector groups receive shared weights across every arm, probability view, repeat and half. The 4,026-row evaluation universe contains 210 events and 4,023 exact-vector groups; every row is evaluated once per repeat, and an exact-vector group stays within one evaluation fold.

The calculations match the declared aggregation: average the two half metrics within each fold, take equal means over five folds, then equal means over three repeats. The review checked exact table and saved-array keys, paired subtraction, original points, linear 2.5th/97.5th quantiles, and valid/invalid counts. All saved metric and policy draws are finite. Separate synthetic boundary checks confirm that undefined fold/half values propagate, nonfinite draws count as invalid, and bands are withheld below 9,900 defined draws.

The independently calculated original full calibrated BCE values are **0.1281026773375116 for GLOBAL** and **0.12742409751545195 for PURE_ADAPT**. Their candidate-minus-comparator difference is **−0.0006785798220596551**.

| Full calibrated BCE contrast | Point | Group-reweighting band |
|---|---:|---:|
| PURE_ADAPT − GLOBAL | −0.000678580 | [−0.001613790, +0.000242932] |
| PURE_ADAPT − RAW_ADAPT | +0.000261558 | [−0.000496872, +0.001002567] |
| PURE_ADAPT − ADD_F | −0.000427694 | [−0.003403007, +0.002638999] |
| PURE_ADAPT − HGB24_F | −0.001847138 | [−0.006133654, +0.002754834] |
| PURE_ADAPT − HGB4_F | +0.001321880 | [−0.002861423, +0.005766046] |

The relative reduction uses **(GLOBAL − PURE_ADAPT) / GLOBAL**, both at the original point and separately within each paired draw. It is **0.529716%**, with a descriptive band **[−0.191904%, +1.232700%]**. It is not a percentage-point change in BCE.

These are **post-result fixed-prediction group-reweighting bands**, not nominal 95% population confidence intervals. The contract and completion receipt retain that distinction and prohibit p-values. They condition on the saved fitted scores and selections; they do not propagate fitting/selection uncertainty, overlapping-training dependence, historical adaptation or unknown patient/site clustering. Exact-vector groups are not verified patient identities.

The review independently recalculated five weighted draws, not all weighted metrics for all 10,000 draws. It checked every reported band against the complete stored draw arrays. Fixed-alpha profile points and the broader source-package integrity checks rely on their separate verification receipts; this review does not claim to have repeated those audits. The source chronology caveats remain unchanged.

Detailed checks, hashes, command exit status and scope limits are retained locally in `artifacts/smart_attenuation_analysis/v5/verification/independent_numerical_review.json`. No row-level data appear in this report.

The accompanying `SMART_ATTENUATION_V5_CODEX_ANALYSIS_2026-11-29.md` was subsequently inspected against the verified aggregate outputs. The primary and comparator figures, favorable directions of all five full-lane calibrated RAW_ADAPT point metrics, half-recipe caveat, calibrated rank/probability/policy agreement figures and frozen-policy percentage-point differences match the saved evidence. An important qualification is the half-lane PURE_ADAPT versus RAW_ADAPT tradeoff: BCE is lower by **0.000785**, band **[−0.001569, −0.000007]**, while pAUC is lower by **0.002988**, band **[−0.005256, −0.000462]**; both methods still have worse BCE than GLOBAL. This warrants retaining that favorable BCE comparison while avoiding a broad purification-superiority claim. Prediction-rank agreement alone does not support explanation or decision stability.
