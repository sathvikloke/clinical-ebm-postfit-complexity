# A6. Secondary metrics by setting and method

| Setting | Method | AP | AUROC | pAUC (std., FPR<=.10) | Brier |
|---|---|---|---|---|---|
| SMART geographic, full | GLOBAL | 0.4971 | 0.8991 | 0.7575 | 0.043765 |
| SMART geographic, full | Selected historical scalar | 0.5041 | 0.9024 | 0.7625 | 0.043310 |
| SMART geographic, full | Selected exact scalar | 0.5041 | 0.9024 | 0.7625 | 0.043310 |
| SMART geographic, full | Exact alpha=1 | 0.4971 | 0.8991 | 0.7575 | 0.043765 |
| SMART geographic, full | FREE_MI | 0.5042 | 0.9027 | 0.7631 | 0.043274 |
| SMART geographic, full | RIDGE_MI_NESTED | 0.5041 | 0.9026 | 0.7630 | 0.043246 |
| SMART geographic, full | TERMWISE_NNL1_LOCAL | 0.4675 | 0.8931 | 0.7500 | 0.044431 |
| SMART geographic, full | Additive EBM | 0.4974 | 0.8981 | 0.7599 | 0.043357 |
| SMART geographic, full | HGB ranking-selected | 0.4947 | 0.8983 | 0.7595 | 0.043776 |
| SMART geographic, full | HGB raw-BCE-selected | UA | UA | UA | UA |
| SMART development, full | GLOBAL | 0.5692 | 0.8983 | 0.7960 | 0.032335 |
| SMART development, full | Selected historical scalar | 0.5748 | 0.9007 | 0.7981 | 0.032077 |
| SMART development, full | Selected exact scalar | 0.5748 | 0.9007 | 0.7981 | 0.032077 |
| SMART development, full | Exact alpha=1 | 0.5692 | 0.8983 | 0.7960 | 0.032335 |
| SMART development, full | FREE_MI | 0.5749 | 0.9006 | 0.7988 | 0.032056 |
| SMART development, full | RIDGE_MI_NESTED | 0.5754 | 0.9005 | 0.7993 | 0.032138 |
| SMART development, full | TERMWISE_NNL1_LOCAL | 0.5249 | 0.8793 | 0.7706 | 0.034401 |
| SMART development, full | Additive EBM | 0.5585 | 0.8975 | 0.7895 | 0.033066 |
| SMART development, full | HGB ranking-selected | 0.5720 | 0.8972 | 0.7912 | 0.032131 |
| SMART development, full | HGB raw-BCE-selected | UA | UA | UA | UA |
| SMART development, half | GLOBAL | 0.5441 | 0.8895 | 0.7809 | 0.033808 |
| SMART development, half | Selected historical scalar | 0.5414 | 0.8904 | 0.7791 | 0.034082 |
| SMART development, half | Selected exact scalar | 0.5414 | 0.8904 | 0.7791 | 0.034082 |
| SMART development, half | Exact alpha=1 | 0.5441 | 0.8895 | 0.7809 | 0.033808 |
| SMART development, half | FREE_MI | 0.5365 | 0.8902 | 0.7773 | 0.034331 |
| SMART development, half | RIDGE_MI_NESTED | 0.5371 | 0.8898 | 0.7775 | 0.034327 |
| SMART development, half | TERMWISE_NNL1_LOCAL | 0.4649 | 0.8594 | 0.7417 | 0.037141 |
| SMART development, half | Additive EBM | 0.5282 | 0.8900 | 0.7665 | 0.034424 |
| SMART development, half | HGB ranking-selected | 0.5324 | 0.8818 | 0.7664 | 0.034165 |
| SMART development, half | HGB raw-BCE-selected | UA | UA | UA | UA |
| CTG, full | GLOBAL | 0.9638 | 0.9863 | 0.9522 | 0.033221 |
| CTG, full | Selected historical scalar | 0.9638 | 0.9863 | 0.9522 | 0.033221 |
| CTG, full | Selected exact scalar | 0.9638 | 0.9863 | 0.9522 | 0.033221 |
| CTG, full | Exact alpha=1 | 0.9638 | 0.9863 | 0.9522 | 0.033221 |
| CTG, full | FREE_MI | 0.9633 | 0.9859 | 0.9520 | 0.033341 |
| CTG, full | RIDGE_MI_NESTED | 0.9633 | 0.9859 | 0.9520 | 0.033424 |
| CTG, full | TERMWISE_NNL1_LOCAL | 0.9590 | 0.9841 | 0.9453 | 0.035502 |
| CTG, full | Additive EBM | 0.9554 | 0.9837 | 0.9393 | 0.037565 |
| CTG, full | HGB ranking-selected | 0.9701 | 0.9896 | 0.9581 | 0.029511 |
| CTG, full | HGB raw-BCE-selected | 0.9701 | 0.9896 | 0.9581 | 0.029511 |
| CTG, half | GLOBAL | 0.9509 | 0.9817 | 0.9336 | 0.040364 |
| CTG, half | Selected historical scalar | 0.9507 | 0.9817 | 0.9334 | 0.040436 |
| CTG, half | Selected exact scalar | 0.9507 | 0.9817 | 0.9334 | 0.040436 |
| CTG, half | Exact alpha=1 | 0.9509 | 0.9817 | 0.9336 | 0.040364 |
| CTG, half | FREE_MI | 0.9508 | 0.9816 | 0.9336 | 0.040550 |
| CTG, half | RIDGE_MI_NESTED | 0.9508 | 0.9816 | 0.9335 | 0.040610 |
| CTG, half | TERMWISE_NNL1_LOCAL | 0.9382 | 0.9770 | 0.9177 | 0.045798 |
| CTG, half | Additive EBM | 0.9395 | 0.9782 | 0.9180 | 0.045540 |
| CTG, half | HGB ranking-selected | 0.9561 | 0.9842 | 0.9403 | 0.037393 |
| CTG, half | HGB raw-BCE-selected | 0.9545 | 0.9836 | 0.9385 | 0.038109 |
| Arrhythmia, full | GLOBAL | 0.8622 | 0.8856 | 0.7449 | 0.135953 |
| Arrhythmia, full | Selected historical scalar | 0.8728 | 0.8963 | 0.7570 | 0.127057 |
| Arrhythmia, full | Selected exact scalar | 0.8728 | 0.8963 | 0.7570 | 0.127057 |
| Arrhythmia, full | Exact alpha=1 | 0.8622 | 0.8856 | 0.7449 | 0.135953 |
| Arrhythmia, full | FREE_MI | 0.8724 | 0.8967 | 0.7529 | 0.127850 |
| Arrhythmia, full | RIDGE_MI_NESTED | 0.8730 | 0.8969 | 0.7540 | 0.127787 |
| Arrhythmia, full | TERMWISE_NNL1_LOCAL | 0.7976 | 0.8458 | 0.6688 | 0.166700 |
| Arrhythmia, full | Additive EBM | 0.8766 | 0.8998 | 0.7586 | 0.123765 |
| Arrhythmia, full | HGB ranking-selected | 0.8554 | 0.8919 | 0.7195 | 0.129653 |
| Arrhythmia, full | HGB raw-BCE-selected | 0.8493 | 0.8915 | 0.7131 | 0.131678 |
| Arrhythmia, half | GLOBAL | 0.7956 | 0.8116 | 0.6897 | 0.178004 |
| Arrhythmia, half | Selected historical scalar | 0.8095 | 0.8235 | 0.7044 | 0.170299 |
| Arrhythmia, half | Selected exact scalar | 0.8095 | 0.8235 | 0.7044 | 0.170299 |
| Arrhythmia, half | Exact alpha=1 | 0.7956 | 0.8116 | 0.6897 | 0.178004 |
| Arrhythmia, half | FREE_MI | 0.7949 | 0.8073 | 0.6947 | 0.178279 |
| Arrhythmia, half | RIDGE_MI_NESTED | 0.7964 | 0.8099 | 0.6960 | 0.179633 |
| Arrhythmia, half | TERMWISE_NNL1_LOCAL | 0.7086 | 0.7447 | 0.6257 | 0.199474 |
| Arrhythmia, half | Additive EBM | 0.8230 | 0.8358 | 0.7143 | 0.163108 |
| Arrhythmia, half | HGB ranking-selected | 0.7799 | 0.8134 | 0.6703 | 0.176150 |
| Arrhythmia, half | HGB raw-BCE-selected | 0.7738 | 0.8081 | 0.6652 | 0.178541 |
| Diabetes, full | GLOBAL | 0.1714 | 0.6439 | 0.5501 | 0.080873 |
| Diabetes, full | Selected historical scalar | 0.1714 | 0.6439 | 0.5501 | 0.080873 |
| Diabetes, full | Selected exact scalar | 0.1714 | 0.6439 | 0.5501 | 0.080873 |
| Diabetes, full | Exact alpha=1 | 0.1714 | 0.6439 | 0.5501 | 0.080873 |
| Diabetes, full | FREE_MI | 0.1720 | 0.6444 | 0.5508 | 0.080857 |
| Diabetes, full | RIDGE_MI_NESTED | 0.1721 | 0.6445 | 0.5508 | 0.080863 |
| Diabetes, full | TERMWISE_NNL1_LOCAL | 0.1615 | 0.6221 | 0.5447 | 0.081392 |
| Diabetes, full | Additive EBM | 0.1624 | 0.6346 | 0.5441 | 0.081241 |
| Diabetes, full | HGB ranking-selected | 0.1450 | 0.6104 | 0.5334 | 0.081984 |
| Diabetes, full | HGB raw-BCE-selected | 0.1457 | 0.6118 | 0.5337 | 0.081958 |
| Diabetes, full | A2 GLOBAL | 0.1714 | 0.6439 | 0.5501 | 0.080873 |
| Diabetes, full | A2 selected scalar | 0.1714 | 0.6439 | 0.5501 | 0.080873 |
| Diabetes, full | A2 additive EBM | 0.1624 | 0.6346 | 0.5441 | 0.081241 |
| Diabetes, full | A2 HGB ranking-selected | 0.1450 | 0.6104 | 0.5334 | 0.081984 |
| Diabetes, full | A2 HGB raw-BCE-selected | 0.1457 | 0.6118 | 0.5337 | 0.081958 |
| Diabetes, half | GLOBAL | 0.1632 | 0.6322 | 0.5468 | 0.081251 |
| Diabetes, half | Selected historical scalar | 0.1629 | 0.6319 | 0.5466 | 0.081262 |
| Diabetes, half | Selected exact scalar | 0.1629 | 0.6319 | 0.5466 | 0.081262 |
| Diabetes, half | Exact alpha=1 | 0.1632 | 0.6322 | 0.5468 | 0.081251 |
| Diabetes, half | FREE_MI | 0.1636 | 0.6322 | 0.5472 | 0.081298 |
| Diabetes, half | RIDGE_MI_NESTED | 0.1637 | 0.6322 | 0.5473 | 0.081308 |
| Diabetes, half | TERMWISE_NNL1_LOCAL | 0.1482 | 0.6030 | 0.5365 | 0.081935 |
| Diabetes, half | Additive EBM | 0.1538 | 0.6235 | 0.5396 | 0.081629 |
| Diabetes, half | HGB ranking-selected | 0.1355 | 0.5934 | 0.5291 | 0.082355 |
| Diabetes, half | HGB raw-BCE-selected | 0.1365 | 0.5950 | 0.5302 | 0.082322 |
| Diabetes, half | A2 GLOBAL | 0.1632 | 0.6322 | 0.5468 | 0.081251 |
| Diabetes, half | A2 selected scalar | 0.1629 | 0.6319 | 0.5466 | 0.081262 |
| Diabetes, half | A2 additive EBM | 0.1538 | 0.6235 | 0.5396 | 0.081629 |
| Diabetes, half | A2 HGB ranking-selected | 0.1355 | 0.5934 | 0.5291 | 0.082355 |
| Diabetes, half | A2 HGB raw-BCE-selected | 0.1365 | 0.5950 | 0.5302 | 0.082322 |

Higher AP/AUROC/standardized partial AUROC and lower Brier are favorable. Metric-first aggregation as for BCE. UA = unavailable (no SMART raw-BCE-selected HGB companion). SMART geographic half is not evaluated. Ranges: a6_secondary_metrics.csv. A2 rows are Diabetes calibration-sensitivity companions.
