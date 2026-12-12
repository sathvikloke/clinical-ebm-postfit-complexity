# A6. Frozen-threshold policy metrics

| Setting | Method | Sensitivity | Specificity | PPV | NPV | Flagged | Threshold class |
|---|---|---|---|---|---|---|---|
| SMART geographic, full | GLOBAL | 0.7337 | 0.8907 | 0.3132 | 0.9801 | 0.1490 | historical_v7_v8_training_oof_cutoff |
| SMART geographic, full | Selected historical scalar | 0.7337 | 0.8982 | 0.3292 | 0.9803 | 0.1420 | historical_v7_v8_training_oof_cutoff |
| SMART geographic, full | Selected exact scalar | 0.7337 | 0.8982 | 0.3292 | 0.9803 | 0.1420 | v9_head_training_oof_cutoff |
| SMART geographic, full | Exact alpha=1 | 0.7337 | 0.8907 | 0.3132 | 0.9801 | 0.1490 | v9_head_training_oof_cutoff |
| SMART geographic, full | FREE_MI | 0.7321 | 0.8984 | 0.3292 | 0.9802 | 0.1417 | v9_head_training_oof_cutoff |
| SMART geographic, full | RIDGE_MI_NESTED | 0.7321 | 0.8982 | 0.3287 | 0.9801 | 0.1419 | v10_ridge_training_oof_cutoff |
| SMART geographic, full | TERMWISE_NNL1_LOCAL | NPC | NPC | NPC | NPC | NPC | none |
| SMART geographic, full | Additive EBM | 0.7161 | 0.9104 | 0.3519 | 0.9793 | 0.1294 | historical_smart_control_cutoff |
| SMART geographic, full | HGB ranking-selected | 0.7767 | 0.8555 | 0.2707 | 0.9826 | 0.1847 | historical_smart_control_cutoff |
| SMART geographic, full | HGB raw-BCE-selected | UA | UA | UA | UA | UA |  |
| SMART development, full | GLOBAL | 0.7405 | 0.9059 | 0.3039 | 0.9845 | 0.1278 | historical_v7_v8_training_oof_cutoff |
| SMART development, full | Selected historical scalar | 0.7483 | 0.9089 | 0.3139 | 0.9849 | 0.1253 | historical_v7_v8_training_oof_cutoff |
| SMART development, full | Selected exact scalar | 0.7483 | 0.9089 | 0.3139 | 0.9849 | 0.1253 | v9_head_training_oof_cutoff |
| SMART development, full | Exact alpha=1 | 0.7405 | 0.9059 | 0.3039 | 0.9845 | 0.1278 | v9_head_training_oof_cutoff |
| SMART development, full | FREE_MI | 0.7482 | 0.9089 | 0.3132 | 0.9849 | 0.1253 | v9_head_training_oof_cutoff |
| SMART development, full | RIDGE_MI_NESTED | 0.7464 | 0.9083 | 0.3113 | 0.9848 | 0.1258 | v10_ridge_training_oof_cutoff |
| SMART development, full | TERMWISE_NNL1_LOCAL | NPC | NPC | NPC | NPC | NPC | none |
| SMART development, full | Additive EBM | 0.7381 | 0.9041 | 0.2993 | 0.9842 | 0.1293 | historical_smart_control_cutoff |
| SMART development, full | HGB ranking-selected | 0.7606 | 0.8797 | 0.2596 | 0.9852 | 0.1537 | historical_smart_control_cutoff |
| SMART development, full | HGB raw-BCE-selected | UA | UA | UA | UA | UA |  |
| SMART development, half | GLOBAL | 0.7300 | 0.8881 | 0.2722 | 0.9836 | 0.1441 | historical_v7_v8_training_oof_cutoff |
| SMART development, half | Selected historical scalar | 0.7366 | 0.8834 | 0.2706 | 0.9840 | 0.1489 | historical_v7_v8_training_oof_cutoff |
| SMART development, half | Selected exact scalar | 0.7366 | 0.8834 | 0.2706 | 0.9840 | 0.1489 | v9_head_training_oof_cutoff |
| SMART development, half | Exact alpha=1 | 0.7300 | 0.8881 | 0.2722 | 0.9836 | 0.1441 | v9_head_training_oof_cutoff |
| SMART development, half | FREE_MI | 0.7351 | 0.8782 | 0.2633 | 0.9838 | 0.1538 | v9_head_training_oof_cutoff |
| SMART development, half | RIDGE_MI_NESTED | 0.7349 | 0.8792 | 0.2639 | 0.9838 | 0.1528 | v10_ridge_training_oof_cutoff |
| SMART development, half | TERMWISE_NNL1_LOCAL | NPC | NPC | NPC | NPC | NPC | none |
| SMART development, half | Additive EBM | 0.7002 | 0.9000 | 0.2814 | 0.9820 | 0.1312 | historical_smart_control_cutoff |
| SMART development, half | HGB ranking-selected | 0.7025 | 0.8950 | 0.2701 | 0.9820 | 0.1361 | historical_smart_control_cutoff |
| SMART development, half | HGB raw-BCE-selected | UA | UA | UA | UA | UA |  |
| CTG, full | GLOBAL | 0.9622 | 0.9129 | 0.7604 | 0.9883 | 0.2810 | historical_v7_v8_training_oof_cutoff |
| CTG, full | Selected historical scalar | 0.9622 | 0.9129 | 0.7604 | 0.9883 | 0.2810 | historical_v7_v8_training_oof_cutoff |
| CTG, full | Selected exact scalar | 0.9622 | 0.9129 | 0.7604 | 0.9883 | 0.2810 | v9_head_training_oof_cutoff |
| CTG, full | Exact alpha=1 | 0.9622 | 0.9129 | 0.7604 | 0.9883 | 0.2810 | v9_head_training_oof_cutoff |
| CTG, full | FREE_MI | 0.9622 | 0.9155 | 0.7662 | 0.9883 | 0.2789 | v9_head_training_oof_cutoff |
| CTG, full | RIDGE_MI_NESTED | 0.9622 | 0.9159 | 0.7669 | 0.9883 | 0.2786 | v10_ridge_training_oof_cutoff |
| CTG, full | TERMWISE_NNL1_LOCAL | NPC | NPC | NPC | NPC | NPC | none |
| CTG, full | Additive EBM | 0.9484 | 0.9127 | 0.7563 | 0.9840 | 0.2780 | historical_v7_v8_training_oof_cutoff |
| CTG, full | HGB ranking-selected | 0.9736 | 0.9014 | 0.7380 | 0.9916 | 0.2924 | historical_v7_v8_training_oof_cutoff |
| CTG, full | HGB raw-BCE-selected | 0.9736 | 0.9014 | 0.7380 | 0.9916 | 0.2924 | historical_v7_v8_training_oof_cutoff |
| CTG, half | GLOBAL | 0.9435 | 0.9125 | 0.7569 | 0.9826 | 0.2770 | historical_v7_v8_training_oof_cutoff |
| CTG, half | Selected historical scalar | 0.9432 | 0.9130 | 0.7577 | 0.9825 | 0.2766 | historical_v7_v8_training_oof_cutoff |
| CTG, half | Selected exact scalar | 0.9432 | 0.9130 | 0.7577 | 0.9825 | 0.2766 | v9_head_training_oof_cutoff |
| CTG, half | Exact alpha=1 | 0.9435 | 0.9125 | 0.7569 | 0.9826 | 0.2770 | v9_head_training_oof_cutoff |
| CTG, half | FREE_MI | 0.9444 | 0.9115 | 0.7546 | 0.9828 | 0.2781 | v9_head_training_oof_cutoff |
| CTG, half | RIDGE_MI_NESTED | 0.9444 | 0.9116 | 0.7548 | 0.9828 | 0.2780 | v10_ridge_training_oof_cutoff |
| CTG, half | TERMWISE_NNL1_LOCAL | NPC | NPC | NPC | NPC | NPC | none |
| CTG, half | Additive EBM | 0.9279 | 0.9096 | 0.7461 | 0.9778 | 0.2759 | historical_v7_v8_training_oof_cutoff |
| CTG, half | HGB ranking-selected | 0.9530 | 0.9104 | 0.7525 | 0.9854 | 0.2809 | historical_v7_v8_training_oof_cutoff |
| CTG, half | HGB raw-BCE-selected | 0.9547 | 0.9063 | 0.7445 | 0.9859 | 0.2845 | historical_v7_v8_training_oof_cutoff |
| Arrhythmia, full | GLOBAL | 0.6643 | 0.9001 | 0.8397 | 0.7820 | 0.3426 | historical_v7_v8_training_oof_cutoff |
| Arrhythmia, full | Selected historical scalar | 0.7022 | 0.9093 | 0.8539 | 0.8020 | 0.3527 | historical_v7_v8_training_oof_cutoff |
| Arrhythmia, full | Selected exact scalar | 0.7022 | 0.9093 | 0.8539 | 0.8020 | 0.3527 | v9_head_training_oof_cutoff |
| Arrhythmia, full | Exact alpha=1 | 0.6643 | 0.9001 | 0.8397 | 0.7820 | 0.3426 | v9_head_training_oof_cutoff |
| Arrhythmia, full | FREE_MI | 0.7049 | 0.9059 | 0.8487 | 0.8035 | 0.3558 | v9_head_training_oof_cutoff |
| Arrhythmia, full | RIDGE_MI_NESTED | 0.7089 | 0.9087 | 0.8545 | 0.8058 | 0.3558 | v10_ridge_training_oof_cutoff |
| Arrhythmia, full | TERMWISE_NNL1_LOCAL | NPC | NPC | NPC | NPC | NPC | none |
| Arrhythmia, full | Additive EBM | 0.7172 | 0.9202 | 0.8730 | 0.8124 | 0.3535 | historical_v7_v8_training_oof_cutoff |
| Arrhythmia, full | HGB ranking-selected | 0.6921 | 0.9039 | 0.8471 | 0.7974 | 0.3527 | historical_v7_v8_training_oof_cutoff |
| Arrhythmia, full | HGB raw-BCE-selected | 0.6532 | 0.9085 | 0.8433 | 0.7759 | 0.3326 | historical_v7_v8_training_oof_cutoff |
| Arrhythmia, half | GLOBAL | 0.5546 | 0.8818 | 0.7895 | 0.7255 | 0.3050 | historical_v7_v8_training_oof_cutoff |
| Arrhythmia, half | Selected historical scalar | 0.5786 | 0.8877 | 0.8024 | 0.7366 | 0.3116 | historical_v7_v8_training_oof_cutoff |
| Arrhythmia, half | Selected exact scalar | 0.5786 | 0.8877 | 0.8024 | 0.7366 | 0.3116 | v9_head_training_oof_cutoff |
| Arrhythmia, half | Exact alpha=1 | 0.5546 | 0.8818 | 0.7895 | 0.7255 | 0.3050 | v9_head_training_oof_cutoff |
| Arrhythmia, half | FREE_MI | 0.5787 | 0.8713 | 0.7792 | 0.7354 | 0.3213 | v9_head_training_oof_cutoff |
| Arrhythmia, half | RIDGE_MI_NESTED | 0.5804 | 0.8795 | 0.7906 | 0.7373 | 0.3174 | v10_ridge_training_oof_cutoff |
| Arrhythmia, half | TERMWISE_NNL1_LOCAL | NPC | NPC | NPC | NPC | NPC | none |
| Arrhythmia, half | Additive EBM | 0.6008 | 0.8847 | 0.8035 | 0.7473 | 0.3236 | historical_v7_v8_training_oof_cutoff |
| Arrhythmia, half | HGB ranking-selected | 0.4657 | 0.9172 | 0.8110 | 0.6977 | 0.2477 | historical_v7_v8_training_oof_cutoff |
| Arrhythmia, half | HGB raw-BCE-selected | 0.4753 | 0.9114 | 0.8060 | 0.7001 | 0.2547 | historical_v7_v8_training_oof_cutoff |
| Diabetes, full | GLOBAL | 0.2440 | 0.9019 | 0.2006 | 0.9221 | 0.1115 | historical_v7_v8_training_oof_cutoff |
| Diabetes, full | Selected historical scalar | 0.2440 | 0.9019 | 0.2006 | 0.9221 | 0.1115 | historical_v7_v8_training_oof_cutoff |
| Diabetes, full | Selected exact scalar | 0.2440 | 0.9019 | 0.2006 | 0.9221 | 0.1115 | v9_head_training_oof_cutoff |
| Diabetes, full | Exact alpha=1 | 0.2440 | 0.9019 | 0.2006 | 0.9221 | 0.1115 | v9_head_training_oof_cutoff |
| Diabetes, full | FREE_MI | 0.2453 | 0.9031 | 0.2037 | 0.9223 | 0.1105 | v9_head_training_oof_cutoff |
| Diabetes, full | RIDGE_MI_NESTED | 0.2453 | 0.9031 | 0.2036 | 0.9223 | 0.1105 | v10_ridge_training_oof_cutoff |
| Diabetes, full | TERMWISE_NNL1_LOCAL | NPC | NPC | NPC | NPC | NPC | none |
| Diabetes, full | Additive EBM | 0.2341 | 0.8947 | 0.1834 | 0.9205 | 0.1171 | historical_v7_v8_training_oof_cutoff |
| Diabetes, full | HGB ranking-selected | 0.1935 | 0.9039 | 0.1688 | 0.9175 | 0.1050 | historical_v7_v8_training_oof_cutoff |
| Diabetes, full | HGB raw-BCE-selected | 0.1976 | 0.9036 | 0.1711 | 0.9178 | 0.1056 | historical_v7_v8_training_oof_cutoff |
| Diabetes, full | A2 GLOBAL | 0.2440 | 0.9019 | 0.2006 | 0.9221 | 0.1115 | diabetes_a2_calibrator_cutoff |
| Diabetes, full | A2 selected scalar | 0.2440 | 0.9019 | 0.2006 | 0.9221 | 0.1115 | diabetes_a2_calibrator_cutoff |
| Diabetes, full | A2 additive EBM | 0.2341 | 0.8947 | 0.1834 | 0.9205 | 0.1171 | diabetes_a2_calibrator_cutoff |
| Diabetes, full | A2 HGB ranking-selected | 0.1935 | 0.9039 | 0.1688 | 0.9175 | 0.1050 | diabetes_a2_calibrator_cutoff |
| Diabetes, full | A2 HGB raw-BCE-selected | 0.1976 | 0.9036 | 0.1711 | 0.9178 | 0.1056 | diabetes_a2_calibrator_cutoff |
| Diabetes, half | GLOBAL | 0.2251 | 0.9052 | 0.1945 | 0.9205 | 0.1067 | historical_v7_v8_training_oof_cutoff |
| Diabetes, half | Selected historical scalar | 0.2237 | 0.9061 | 0.1949 | 0.9205 | 0.1058 | historical_v7_v8_training_oof_cutoff |
| Diabetes, half | Selected exact scalar | 0.2237 | 0.9061 | 0.1949 | 0.9205 | 0.1058 | v9_head_training_oof_cutoff |
| Diabetes, half | Exact alpha=1 | 0.2251 | 0.9052 | 0.1945 | 0.9205 | 0.1067 | v9_head_training_oof_cutoff |
| Diabetes, half | FREE_MI | 0.2282 | 0.9022 | 0.1929 | 0.9206 | 0.1097 | v9_head_training_oof_cutoff |
| Diabetes, half | RIDGE_MI_NESTED | 0.2287 | 0.9020 | 0.1928 | 0.9206 | 0.1099 | v10_ridge_training_oof_cutoff |
| Diabetes, half | TERMWISE_NNL1_LOCAL | NPC | NPC | NPC | NPC | NPC | none |
| Diabetes, half | Additive EBM | 0.2010 | 0.9082 | 0.1823 | 0.9185 | 0.1018 | historical_v7_v8_training_oof_cutoff |
| Diabetes, half | HGB ranking-selected | 0.1823 | 0.9039 | 0.1607 | 0.9164 | 0.1040 | historical_v7_v8_training_oof_cutoff |
| Diabetes, half | HGB raw-BCE-selected | 0.1862 | 0.9043 | 0.1641 | 0.9168 | 0.1040 | historical_v7_v8_training_oof_cutoff |
| Diabetes, half | A2 GLOBAL | 0.2251 | 0.9052 | 0.1945 | 0.9205 | 0.1067 | diabetes_a2_calibrator_cutoff |
| Diabetes, half | A2 selected scalar | 0.2237 | 0.9061 | 0.1949 | 0.9205 | 0.1058 | diabetes_a2_calibrator_cutoff |
| Diabetes, half | A2 additive EBM | 0.2010 | 0.9082 | 0.1823 | 0.9185 | 0.1018 | diabetes_a2_calibrator_cutoff |
| Diabetes, half | A2 HGB ranking-selected | 0.1823 | 0.9039 | 0.1607 | 0.9164 | 0.1040 | diabetes_a2_calibrator_cutoff |
| Diabetes, half | A2 HGB raw-BCE-selected | 0.1862 | 0.9043 | 0.1641 | 0.9168 | 0.1040 | diabetes_a2_calibrator_cutoff |

Thresholds are the saved training-derived cutoffs; no threshold was recalibrated or chosen from evaluation outcomes. Values are metric-first averages over fitted contexts, so each evaluation record re-occurs across repeats (and both half-models); they are not unique-record counts. PPV/NPV depend on prevalence. NPC = no policy companion (termwise); UA = unavailable. Threshold provenance by class: a6_policy_provenance.csv.
