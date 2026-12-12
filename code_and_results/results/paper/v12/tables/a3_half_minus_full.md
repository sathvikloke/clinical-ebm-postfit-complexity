# A3. Full versus complementary-half training (paired half-minus-full)

| Comparison | Task | Full cand. BCE | Full ref. BCE | Half cand. BCE | Half ref. BCE | Full rel. % | Half rel. % | Half - full (pp) [range] |
|---|---|---|---|---|---|---|---|---|
| FREE_MI - selected exact scalar (v9 primary) | SMART development | 0.125578 | 0.125678 | 0.134358 | 0.133497 | -0.080 | +0.645 | +0.725 [+0.383, +1.087] |
| FREE_MI - selected exact scalar (v9 primary) | CTG | 0.121464 | 0.120842 | 0.141503 | 0.141113 | +0.514 | +0.277 | -0.238 [-1.328, +0.797] |
| FREE_MI - selected exact scalar (v9 primary) | Arrhythmia | 0.416439 | 0.411724 | 0.610080 | 0.528596 | +1.145 | +15.415 | +14.270 [+6.792, +21.926] |
| FREE_MI - selected exact scalar (v9 primary) | Diabetes | 0.294365 | 0.294433 | 0.296496 | 0.296344 | -0.023 | +0.051 | +0.074 [+0.015, +0.133] |
| FREE_MI - exact alpha=1 (v9 primary) | SMART development | 0.125578 | 0.126942 | 0.134358 | 0.132775 | -1.075 | +1.192 | +2.267 [+1.387, +3.220] |
| FREE_MI - exact alpha=1 (v9 primary) | CTG | 0.121464 | 0.120842 | 0.141503 | 0.140944 | +0.514 | +0.397 | -0.118 [-1.237, +0.949] |
| FREE_MI - exact alpha=1 (v9 primary) | Arrhythmia | 0.416439 | 0.431038 | 0.610080 | 0.546165 | -3.387 | +11.703 | +15.090 [+6.798, +23.333] |
| FREE_MI - exact alpha=1 (v9 primary) | Diabetes | 0.294365 | 0.294433 | 0.296496 | 0.296301 | -0.023 | +0.066 | +0.089 [+0.036, +0.142] |
| RIDGE - FREE_MI (v10 primary) | SMART development | 0.126025 | 0.125578 | 0.134331 | 0.134358 | +0.356 | -0.020 | -0.375 [-0.823, +0.072] |
| RIDGE - FREE_MI (v10 primary) | CTG | 0.121876 | 0.121464 | 0.141806 | 0.141503 | +0.340 | +0.214 | -0.126 [-0.308, +0.066] |
| RIDGE - FREE_MI (v10 primary) | Arrhythmia | 0.414030 | 0.416439 | 0.586431 | 0.610080 | -0.578 | -3.876 | -3.298 [-5.062, -1.340] |
| RIDGE - FREE_MI (v10 primary) | Diabetes | 0.294390 | 0.294365 | 0.296526 | 0.296496 | +0.009 | +0.010 | +0.002 [-0.008, +0.012] |
| RIDGE - selected exact scalar (v10 primary) | SMART development | 0.126025 | 0.125678 | 0.134331 | 0.133497 | +0.276 | +0.625 | +0.349 [-0.159, +0.864] |
| RIDGE - selected exact scalar (v10 primary) | CTG | 0.121876 | 0.120842 | 0.141806 | 0.141113 | +0.856 | +0.492 | -0.364 [-1.441, +0.653] |
| RIDGE - selected exact scalar (v10 primary) | Arrhythmia | 0.414030 | 0.411724 | 0.586431 | 0.528596 | +0.560 | +10.941 | +10.381 [+4.473, +16.466] |
| RIDGE - selected exact scalar (v10 primary) | Diabetes | 0.294390 | 0.294433 | 0.296526 | 0.296344 | -0.014 | +0.062 | +0.076 [+0.014, +0.138] |
| TERMWISE - selected exact scalar (v11 primary) | SMART development | 0.135398 | 0.125678 | 0.145803 | 0.133497 | +7.734 | +9.219 | +1.484 [-1.315, +4.245] |
| TERMWISE - selected exact scalar (v11 primary) | CTG | 0.128437 | 0.120842 | 0.157744 | 0.141113 | +6.285 | +11.786 | +5.501 [+1.280, +9.706] |
| TERMWISE - selected exact scalar (v11 primary) | Arrhythmia | 0.511210 | 0.411724 | 0.590613 | 0.528596 | +24.163 | +11.733 | -12.431 [-21.106, -5.021] |
| TERMWISE - selected exact scalar (v11 primary) | Diabetes | 0.297280 | 0.294433 | 0.299999 | 0.296344 | +0.967 | +1.233 | +0.266 [+0.111, +0.418] |
| TERMWISE - RIDGE (v11 primary) | SMART development | 0.135398 | 0.126025 | 0.145803 | 0.134331 | +7.438 | +8.540 | +1.102 [-1.577, +3.718] |
| TERMWISE - RIDGE (v11 primary) | CTG | 0.128437 | 0.121876 | 0.157744 | 0.141806 | +5.383 | +11.239 | +5.856 [+1.430, +10.275] |
| TERMWISE - RIDGE (v11 primary) | Arrhythmia | 0.511210 | 0.414030 | 0.590613 | 0.586431 | +23.472 | +0.713 | -22.758 [-33.893, -13.007] |
| TERMWISE - RIDGE (v11 primary) | Diabetes | 0.297280 | 0.294390 | 0.299999 | 0.296526 | +0.982 | +1.171 | +0.190 [+0.005, +0.371] |
| Selected historical scalar - GLOBAL (v9 historical reproduction) | SMART development | 0.125678 | 0.126942 | 0.133497 | 0.132775 | -0.996 | +0.543 | +1.539 [+0.762, +2.353] |
| Selected historical scalar - GLOBAL (v9 historical reproduction) | CTG | 0.120842 | 0.120842 | 0.141113 | 0.140944 | 0.000 | +0.119 | +0.119 [-0.036, +0.276] |
| Selected historical scalar - GLOBAL (v9 historical reproduction) | Arrhythmia | 0.411724 | 0.431038 | 0.528596 | 0.546165 | -4.481 | -3.217 | +1.264 [-1.756, +4.298] |
| Selected historical scalar - GLOBAL (v9 historical reproduction) | Diabetes | 0.294433 | 0.294433 | 0.296344 | 0.296301 | 0.000 | +0.015 | +0.015 [+0.003, +0.026] |

Existing paired half-minus-full contrasts of the relative BCE difference (percentage points); the range is the existing paired conditional range, not a difference of marginal ranges. Absolute-scale rows are in a3_half_minus_full.csv.

Half-training metrics average the two complementary half-models within each fold, then folds and repeats equally; they are not metrics of pooled or ensembled probabilities.

SMART geographic has full training only and has no half-minus-full statistic. Free-minus-scalar (v9, Arrhythmia half +15.415%) and ridge-minus-scalar (v10, Arrhythmia half +10.941%) are separate comparisons.
