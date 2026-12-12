# Calibrated results (complete declared scope: 2 families × 6 arms × 5 metrics)

Each cell: approved point [descriptive band lower, upper], copied from `docs/results/smart_recipe_analysis_v6/tables/arm_bands.csv` (view=calibrated); rounded to 4 decimals for display only — full precision in `calibrated_results.csv`. Lower BCE/Brier and higher AP/AUROC/pAUC are favorable. Row order is declared in the renderer, not sorted by performance. Half rows are the mean of the two half-model metric values per fold, then equal fold and repeat means.

Bands: Pointwise 2.5th–97.5th percentile fixed-prediction group-reweighting bands; not population confidence intervals.

Scope: this display subset does not replace the approved package; raw-view results, contrasts, policies, selector details and stability tables remain in `docs/results/smart_recipe_analysis_v6/tables/`.

| family | arm | BCE | Brier | AP | AUROC | pAUC |
|---|---|---|---|---|---|---|
| full | GLOBAL | 0.1269 [0.1116, 0.1437] | 0.0323 [0.0281, 0.0368] | 0.5692 [0.5080, 0.6379] | 0.8983 [0.8728, 0.9214] | 0.7960 [0.7660, 0.8258] |
| full | RAW_ZERO | 0.1275 [0.1121, 0.1439] | 0.0327 [0.0285, 0.0372] | 0.5635 [0.5008, 0.6318] | 0.8996 [0.8737, 0.9223] | 0.7918 [0.7615, 0.8223] |
| full | RAW_ADAPT | 0.1260 [0.1106, 0.1426] | 0.0321 [0.0279, 0.0365] | 0.5745 [0.5133, 0.6425] | 0.9000 [0.8745, 0.9230] | 0.7979 [0.7681, 0.8275] |
| full | RAW_1SE_BASELINE | 0.1269 [0.1116, 0.1437] | 0.0323 [0.0281, 0.0368] | 0.5692 [0.5080, 0.6379] | 0.8983 [0.8728, 0.9214] | 0.7960 [0.7660, 0.8258] |
| full | ADD_F | 0.1279 [0.1126, 0.1443] | 0.0331 [0.0288, 0.0375] | 0.5585 [0.4962, 0.6273] | 0.8975 [0.8718, 0.9204] | 0.7895 [0.7590, 0.8203] |
| full | HGB4_F | 0.1261 [0.1121, 0.1412] | 0.0321 [0.0280, 0.0365] | 0.5720 [0.5120, 0.6397] | 0.8972 [0.8714, 0.9204] | 0.7912 [0.7614, 0.8212] |
| half | GLOBAL | 0.1328 [0.1184, 0.1479] | 0.0338 [0.0296, 0.0382] | 0.5441 [0.4859, 0.6094] | 0.8895 [0.8655, 0.9113] | 0.7809 [0.7523, 0.8094] |
| half | RAW_ZERO | 0.1378 [0.1239, 0.1525] | 0.0354 [0.0313, 0.0397] | 0.5282 [0.4699, 0.5936] | 0.8900 [0.8667, 0.9110] | 0.7665 [0.7378, 0.7957] |
| half | RAW_ADAPT | 0.1343 [0.1200, 0.1492] | 0.0343 [0.0302, 0.0386] | 0.5412 [0.4832, 0.6070] | 0.8905 [0.8667, 0.9121] | 0.7796 [0.7511, 0.8079] |
| half | RAW_1SE_BASELINE | 0.1327 [0.1184, 0.1479] | 0.0338 [0.0296, 0.0382] | 0.5443 [0.4861, 0.6097] | 0.8896 [0.8657, 0.9114] | 0.7810 [0.7525, 0.8094] |
| half | ADD_F | 0.1337 [0.1188, 0.1492] | 0.0344 [0.0302, 0.0389] | 0.5282 [0.4699, 0.5936] | 0.8900 [0.8667, 0.9110] | 0.7665 [0.7378, 0.7957] |
| half | HGB4_F | 0.1341 [0.1194, 0.1495] | 0.0342 [0.0299, 0.0387] | 0.5324 [0.4754, 0.5965] | 0.8818 [0.8565, 0.9046] | 0.7664 [0.7384, 0.7949] |
