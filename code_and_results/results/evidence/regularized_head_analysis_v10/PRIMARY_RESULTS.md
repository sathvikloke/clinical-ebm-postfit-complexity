# Nested ridge: complete primary comparisons

Negative relative BCE differences favor ridge. Ranges are descriptive, pointwise and conditional on saved models, splits and choices. They are not simultaneous population confidence intervals or retraining uncertainty.

| Evaluation | Training | Ridge vs unrestricted, % [range] | Ridge vs selected scalar, % [range] |
|---|---|---:|---:|
| SMART geographic | full | -0.112 [-0.176, -0.040] | -0.223 [-0.330, -0.115] |
| CTG | full | +0.340 [+0.142, +0.543] | +0.856 [-0.092, +1.895] |
| CTG | half | +0.214 [+0.127, +0.307] | +0.492 [-0.283, +1.266] |
| Arrhythmia | full | -0.578 [-1.431, +0.320] | +0.560 [-1.803, +3.096] |
| Arrhythmia | half | -3.876 [-5.696, -1.824] | +10.941 [+5.893, +16.372] |
| Diabetes | full | +0.009 [-0.001, +0.018] | -0.014 [-0.070, +0.042] |
| Diabetes | half | +0.010 [+0.001, +0.020] | +0.062 [-0.008, +0.130] |
| SMART development | full | +0.356 [+0.036, +0.707] | +0.276 [-0.109, +0.689] |
| SMART development | half | -0.020 [-0.479, +0.463] | +0.625 [+0.169, +1.125] |

All 36 absolute/relative primary rows are retained in `tables/primary.csv`; all 79 fixed contextual contrasts are in `tables/relative_bce.csv`.
