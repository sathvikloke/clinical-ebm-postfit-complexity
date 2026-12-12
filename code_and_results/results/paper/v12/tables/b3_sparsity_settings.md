# B3. Termwise retained-term sparsity alongside predictive loss

| Setting | Contexts | Median active | Median terms | Active range | Constant terms (range) | Path index k (range) | Termwise BCE | vs selected scalar % [range] | vs ridge % [range] |
|---|---|---|---|---|---|---|---|---|---|
| SMART geographic, full | 3 | 47 | 124 | 45-53 | 0-0 | 10-11 | 0.161723 | +3.068 [+0.391, +5.991] | +3.299 [+0.642, +6.201] |
| SMART development, full | 15 | 40 | 124 | 21-49 | 0-0 | 9-11 | 0.135398 | +7.734 [+4.627, +11.064] | +7.438 [+4.409, +10.639] |
| SMART development, half | 30 | 20.5 | 124 | 5-39 | 0-0 | 5-11 | 0.145803 | +9.219 [+6.047, +12.449] | +8.540 [+5.491, +11.523] |
| CTG, full | 15 | 20 | 71 | 18-25 | 0-0 | 18-20 | 0.128437 | +6.285 [+1.484, +11.256] | +5.383 [+0.143, +10.906] |
| CTG, half | 30 | 15 | 71 | 10-26 | 0-0 | 14-19 | 0.157744 | +11.786 [+8.072, +15.677] | +11.239 [+7.030, +15.521] |
| Arrhythmia, full | 15 | 10 | 329 | 4-20 | 17-24 | 4-10 | 0.511210 | +24.163 [+13.376, +37.391] | +23.472 [+12.806, +36.545] |
| Arrhythmia, half | 30 | 12 | 329 | 1-28 | 33-47 | 1-9 | 0.590613 | +11.733 [+5.238, +19.194] | +0.713 [-5.534, +7.575] |
| Diabetes, full | 15 | 5 | 97 | 4-6 | 4-5 | 4-6 | 0.297280 | +0.967 [+0.629, +1.314] | +0.982 [+0.627, +1.344] |
| Diabetes, half | 30 | 5 | 97 | 1-7 | 4-8 | 1-5 | 0.299999 | +1.233 [+0.942, +1.529] | +1.171 [+0.853, +1.489] |

Active = positive fitted term weight as recorded by the producer (fit_summary n_active, role=final), excluding the fresh intercept; coefficient arrays were not read here. Codex (v11 CODEX_ANALYSIS.md): "These counts describe fitted term weights, not distinct biological features, measured latency or validated interpretability." The denominator is all native main and pair terms, including exactly constant columns fixed at zero; it is not the number of distinct original features or total learned parameters.

Full-training medians match the Codex-reported values; half-training medians use the same definition but are packaging summaries not stated in the Codex report. Counts have no uncertainty and no trend or correlation is implied. These describe retained-term sparsity alongside predictive loss; they do not establish runtime, memory, file-size, usability or biological feature selection, and the prespecified adverse BCE result remains adverse.

SMART geographic has no half-training setting.
