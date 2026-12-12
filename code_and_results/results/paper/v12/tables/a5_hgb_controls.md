# A5. Histogram gradient boosting controls: ranking-selected and raw-BCE-selected

| Setting | Ranking-selected arm | BCE | AUROC | AP | Raw-BCE-selected arm | BCE | AUROC | AP | Recipe note |
|---|---|---|---|---|---|---|---|---|---|
| SMART geographic, full | HIST_HGB4_F | 0.158198 | 0.8983 | 0.4947 | - | UA | UA | UA | four-recipe ranking search |
| SMART geographic, half | HIST_HGB4_F | NE | NE | NE | - | NE | NE | NE | four-recipe ranking search |
| SMART development, full | HIST_HGB4_F | 0.126102 | 0.8972 | 0.5720 | - | UA | UA | UA | four-recipe ranking search |
| SMART development, half | HIST_HGB4_F | 0.134054 | 0.8818 | 0.5324 | - | UA | UA | UA | fixed 15-leaf, L2=1 stability recipe |
| CTG, full | HIST_HGB4 | 0.105769 | 0.9896 | 0.9701 | HIST_HGB4_BCE | 0.105769 | 0.9896 | 0.9701 | four-recipe ranking search |
| CTG, half | HIST_HGB4 | 0.131205 | 0.9842 | 0.9561 | HIST_HGB4_BCE | 0.133556 | 0.9836 | 0.9545 | four-recipe ranking search |
| Arrhythmia, full | HIST_HGB4 | 0.415453 | 0.8919 | 0.8554 | HIST_HGB4_BCE | 0.420865 | 0.8915 | 0.8493 | four-recipe ranking search |
| Arrhythmia, half | HIST_HGB4 | 0.531012 | 0.8134 | 0.7799 | HIST_HGB4_BCE | 0.537004 | 0.8081 | 0.7738 | four-recipe ranking search |
| Diabetes, full | HIST_HGB4 | 0.299685 | 0.6104 | 0.1450 | HIST_HGB4_BCE | 0.299525 | 0.6118 | 0.1457 | four-recipe ranking search |
| Diabetes, half | HIST_HGB4 | 0.301584 | 0.5934 | 0.1355 | HIST_HGB4_BCE | 0.301413 | 0.5950 | 0.1365 | four-recipe ranking search |

Ranking-selected (HGB4; SMART HGB4_F) selects by mean raw pAUC(FPR<=.10), then AP, then raw BCE. The public raw-BCE-selected control (HGB4_BCE) minimizes mean raw inner BCE before calibration, not final calibrated BCE; both are then sigmoid-calibrated. SMART has no raw-BCE-selected companion (UA). SMART development-half HGB is the fixed 15-leaf, L2=1 stability recipe; HGB scope is bounded to the recorded recipes and a wider historical 24-recipe SMART search remains relevant. NE = not evaluated.

Recipe grid, selection orders and quoted provenance: a5_hgb_recipe_facts.csv. Paired raw-BCE-selected minus ranking-selected contrasts (all five metrics, with ranges): a5_hgb_controls.csv.
