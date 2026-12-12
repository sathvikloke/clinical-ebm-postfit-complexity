# Principal results

| Dataset | Candidate BCE | vs GLOBAL (%) | vs legacy (%) | vs additive (%) | vs HGB ranking (%) | vs HGB raw BCE (%) |
| --- | --- | --- | --- | --- | --- | --- |
| SMART geographic | 0.156909 | -1.21 [-2.17, -0.30] | 0.00 [0.00, 0.00] | -0.66 [-2.93, +1.83] | -0.81 [-4.65, +2.98] | NE |
| CTG | 0.120842 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | -9.46 [-13.48, -5.35] | +14.25 [+6.85, +22.18] | +14.25 [+6.85, +22.18] |
| Arrhythmia | 0.411724 | -4.48 [-7.78, -1.26] | -0.08 [-1.44, +1.25] | +1.62 [-0.32, +3.64] | -0.90 [-7.27, +5.94] | -2.17 [-8.61, +4.56] |
| Diabetes* | 0.294433 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | -0.54 [-0.75, -0.33] | -1.75 [-2.21, -1.30] | -1.70 [-2.16, -1.25] |

Candidate: nested minimum for SMART; nested paired allowance otherwise. Entries are relative BCE changes with 95% descriptive fixed-prediction reweighting ranges, not population confidence intervals. Negative favors the candidate; BCE uses natural logarithms. GLOBAL is the equally calibrated interaction parent; additive EBM is separately fitted. HGB references use ranking or raw-BCE selection over four recipes, not optimization of final calibrated loss. NE = not evaluated. SMART geographic evaluation is retrospective. * Diabetes: original numerical gate failed; converged A2 sensitivity changed no selections or decisions and changed overall BCE by at most 8.594e-12. See companion notes for full provenance and interpretation limits.

Absolute candidate and reference BCE values and all unrounded stored contrasts are retained in `principal_results_long.csv`. Full notes are in `captions.md`.
