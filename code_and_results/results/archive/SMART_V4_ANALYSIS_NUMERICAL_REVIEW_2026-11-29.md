# SMART v4 independent numerical review — 2026-11-29

**Verdict: PASS.** 22,072 checks; 0 discrepancies. Review conducted after the recorded authorized outcome opening. No producer analysis module was imported and no model was fitted, loaded, scored, recalibrated or rethresholded.

The primary mean matched-repeat calibrated pAUC difference is **0.001614477**, with percentile 95% interval **[-0.010781286, 0.014154671]**, using 10,000 defined paired draws. The frozen decision rule gives `superiority_inconclusive`.

## Verification

- All analysis freeze files and recorded dependency sources, F0/A1/F1/F2 lineage, 917 source indexed artifacts, six historical references, and the completed analysis index passed byte hashing. Freeze `e22b41d944218ae2e49a5a885e086cd14b4075d9a84f6a69f39ace37315b3fec` precedes the outcome-opening receipt.
- Saved outcome values match the authorized source column; all 24 saved score/decision arrays match their F2-bound exports. No row-level values are included here.
- Recomputed 1,200 unique point-metric values directly with sklearn and checked all logical populations, including aliases.
- Recomputed every reported interval: 6,440 rows, including all 3,080 contrast rows (one primary comparison and ten secondary comparisons; every fitted repeat and mean; both views and all five metrics). Matched-repeat differences precede averaging. Policy counts and rates, support gates, aliases, calibration bins and invalid-draw accounting also match.
- Independently regenerated all 10,000 cluster-weight draws and matched their recorded digest. Five additional draw indices (37, 1001, 5000, 7777, 9876) matched direct sklearn metrics for all six primary fitted models across all five unique supported populations (750 metric values), plus 750 policy values.
- Largest absolute point/interval discrepancy: 6.89e-16; selected-draw metric discrepancy: 2.22e-16. These differences are floating-point/CSV roundoff within the fixed review tolerance.

## All-population calibrated pAUC contrasts

These are mean matched-repeat differences. Secondary intervals are descriptive and do not replace the primary hypothesis.

| Candidate | Comparator | Difference | 95% interval | Defined draws |
|---|---|---:|---|---:|
| NAT_F_ADAPT | HGB4_F | 0.001614 | [-0.010781, 0.014155] | 10000 |
| NAT_F_ADAPT | HGB24_F | -0.002542 | [-0.015183, 0.009857] | 10000 |
| NAT_F_ADAPT | ADD_F | 0.001206 | [-0.008849, 0.011215] | 10000 |
| NAT_F_K10_B16 | HGB4_F | 0.002012 | [-0.010599, 0.014776] | 10000 |
| NAT_F_K10_B16 | ADD_F | 0.001604 | [-0.007793, 0.011045] | 10000 |
| NAT_F_ADAPT | NAT_F_K10_B16 | -0.000398 | [-0.006622, 0.005772] | 10000 |
| NAT_F_ADAPT | NAT_C_ADAPT | 0.013432 | [-0.004815, 0.031574] | 10000 |
| NAT_C_ADAPT | HGB4_C | -0.005694 | [-0.016852, 0.006020] | 10000 |
| NAT_C_ADAPT | HGB24_C | -0.009294 | [-0.019847, 0.001338] | 10000 |
| HGB24_F | HGB4_F | 0.004157 | [0.000325, 0.008018] | 10000 |
| HGB24_C | HGB4_C | 0.003599 | [0.000333, 0.007080] | 10000 |

## Limits

Did not recompute every bootstrap metric from individual predictions; verified every saved bootstrap summary and independently checked 5 new selected draws for the six primary fitted models across all five unique supported populations.

The audit validates the frozen numerical calculation and artifact lineage. It does not establish clinical usefulness, novelty, patient/site independence, or uncertainty over training and development selection. Empty age-missing and compact-missing populations retain support counts without metrics; no-derivation-overlap and compact-complete are explicit aliases of all rows.

Aggregate evidence: `docs/results/smart_validation_analysis_v4/independent_review.json` (SHA-256 `3e38ba72b5bd74800f8afdf00667a639cb99c64c0a44be5f525cefa26bc37e50`).
