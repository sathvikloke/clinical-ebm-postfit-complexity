# A1. Principal calibrated BCE by setting and method

| Setting | GLOBAL | Selected historical scalar | Selected exact scalar | Exact alpha=1 | FREE_MI | RIDGE_MI_NESTED | TERMWISE_NNL1_LOCAL | Additive EBM | HGB ranking-selected | HGB raw-BCE-selected |
|---|---|---|---|---|---|---|---|---|---|---|
| SMART geographic, full | 0.158836 | 0.156909 | 0.156909 | 0.158836 | 0.156734 | 0.156558 | 0.161723 | 0.157949 | 0.158198 | UA |
| SMART geographic, half | NE | NE | NE | NE | NE | NE | NE | NE | NE | NE |
| SMART development, full | 0.126942 | 0.125678 | 0.125678 | 0.126942 | 0.125578 | 0.126025 | 0.135398 | 0.127852 | 0.126102 | UA |
| SMART development, half | 0.132775 | 0.133497 | 0.133497 | 0.132775 | 0.134358 | 0.134331 | 0.145803 | 0.133670 | 0.134054 | UA |
| CTG, full | 0.120842 | 0.120842 | 0.120842 | 0.120842 | 0.121464 | 0.121876 | 0.128437 | 0.133468 | 0.105769 | 0.105769 |
| CTG, half | 0.140944 | 0.141113 | 0.141113 | 0.140944 | 0.141503 | 0.141806 | 0.157744 | 0.155190 | 0.131205 | 0.133556 |
| Arrhythmia, full | 0.431038 | 0.411724 | 0.411724 | 0.431038 | 0.416439 | 0.414030 | 0.511210 | 0.405175 | 0.415453 | 0.420865 |
| Arrhythmia, half | 0.546165 | 0.528596 | 0.528596 | 0.546165 | 0.610080 | 0.586431 | 0.590613 | 0.512767 | 0.531012 | 0.537004 |
| Diabetes, full | 0.294433 | 0.294433 | 0.294433 | 0.294433 | 0.294365 | 0.294390 | 0.297280 | 0.296036 | 0.299685 | 0.299525 |
| Diabetes, half | 0.296301 | 0.296344 | 0.296344 | 0.296301 | 0.296496 | 0.296526 | 0.299999 | 0.297907 | 0.301584 | 0.301413 |

Mean calibrated BCE (lower is better), metric-first aggregation (folds, complementary halves within fold, repeats). Values rounded half-even to 6 decimals from the exact source strings in a1_principal_loss.csv. NE = not evaluated (SMART geographic has full training only). UA = unavailable (SMART has no raw-BCE-selected HGB companion).

Selected scalar: NEST_CAL_MIN for SMART, NEST_CAL_PAIRED for CTG/Arrhythmia/Diabetes. Additive/HGB controls: SMART HIST_ADD_F/HIST_HGB4_F; public HIST_ADD_FIXED/HIST_HGB4/HIST_HGB4_BCE. SMART development-half HGB is the fixed 15-leaf, L2=1 recipe.

Diabetes rows retain the original numerical-gate-failed qualification; the separately named A2 calibration-sensitivity companions are listed below and do not replace them.

Conditional ranges for every cell are in a1_principal_loss.csv (pointwise group-reweighting ranges conditional on saved models, splits and choices).

## Diabetes A2 calibration-sensitivity companions (qualified sensitivity)

| Setting | A2 GLOBAL | A2 selected scalar | A2 additive EBM | A2 HGB ranking-selected | A2 HGB raw-BCE-selected |
|---|---|---|---|---|---|
| Diabetes, full | 0.294433 | 0.294433 | 0.296036 | 0.299685 | 0.299525 |
| Diabetes, half | 0.296301 | 0.296344 | 0.297907 | 0.301584 | 0.301413 |
