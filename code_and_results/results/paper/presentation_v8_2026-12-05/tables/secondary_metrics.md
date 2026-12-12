# Secondary metrics

| Dataset | Model / role | AP | AUROC | pAUC | Brier |
| --- | --- | --- | --- | --- | --- |
| SMART geographic | Candidate | 0.5041 | 0.9024 | 0.7625 | 0.0433 |
| SMART geographic | GLOBAL | 0.4971 | 0.8991 | 0.7575 | 0.0438 |
| SMART geographic | Legacy selector | 0.5041 | 0.9024 | 0.7625 | 0.0433 |
| SMART geographic | Additive EBM | 0.4974 | 0.8981 | 0.7599 | 0.0434 |
| SMART geographic | HGB ranking | 0.4947 | 0.8983 | 0.7595 | 0.0438 |
| CTG | Candidate | 0.9638 | 0.9863 | 0.9522 | 0.0332 |
| CTG | GLOBAL | 0.9638 | 0.9863 | 0.9522 | 0.0332 |
| CTG | Legacy selector | 0.9638 | 0.9863 | 0.9522 | 0.0332 |
| CTG | Additive EBM | 0.9554 | 0.9837 | 0.9393 | 0.0376 |
| CTG | HGB ranking | 0.9701 | 0.9896 | 0.9581 | 0.0295 |
| CTG | HGB raw BCE | 0.9701 | 0.9896 | 0.9581 | 0.0295 |
| Arrhythmia | Candidate | 0.8728 | 0.8963 | 0.7570 | 0.1271 |
| Arrhythmia | GLOBAL | 0.8622 | 0.8856 | 0.7449 | 0.1360 |
| Arrhythmia | Legacy selector | 0.8753 | 0.8982 | 0.7586 | 0.1280 |
| Arrhythmia | Additive EBM | 0.8766 | 0.8998 | 0.7586 | 0.1238 |
| Arrhythmia | HGB ranking | 0.8554 | 0.8919 | 0.7195 | 0.1297 |
| Arrhythmia | HGB raw BCE | 0.8493 | 0.8915 | 0.7131 | 0.1317 |
| Diabetes* | Candidate | 0.1714 | 0.6439 | 0.5501 | 0.0809 |
| Diabetes* | GLOBAL | 0.1714 | 0.6439 | 0.5501 | 0.0809 |
| Diabetes* | Legacy selector | 0.1714 | 0.6439 | 0.5501 | 0.0809 |
| Diabetes* | Additive EBM | 0.1624 | 0.6346 | 0.5441 | 0.0812 |
| Diabetes* | HGB ranking | 0.1450 | 0.6104 | 0.5334 | 0.0820 |
| Diabetes* | HGB raw BCE | 0.1457 | 0.6118 | 0.5337 | 0.0820 |

Table S1. Secondary calibrated point metrics for the same full-training arms. Higher AP, AUROC and standardized partial AUROC (FPR <= 0.10) are favorable; lower Brier score is favorable. These are point summaries, not paired superiority tests. Saved descriptive ranges are available in secondary_metrics_long.csv. Diabetes values retain the original as-executed numerical-gate-failed analysis. The separate A2 sensitivity converged and left selected profiles, ranking metrics and decisions unchanged; maximum overall BCE change was 8.594e-12. The original gate failure and A2's 38 real prefreeze solves remain disclosed; A2 does not retroactively make the original run compliant. SMART geographic outcomes had already been examined: this is retrospective geographic re-evaluation. Repeats reuse records and do not multiply sample size. CTG, Arrhythmia and Diabetes are distinct method-replication tasks, not independent OMI validations.
