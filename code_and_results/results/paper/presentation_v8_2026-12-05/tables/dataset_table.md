# Dataset table

| Dataset / role | Positive endpoint | N | Events | Groups | Evaluation |
| --- | --- | --- | --- | --- | --- |
| SMART development | Adjudicated occlusion myocardial infarction (OMI) | 4,026 | 210 | 4,023 | 3 repeats x 5 outer folds; full and complementary-half training (v7) |
| SMART geographic | Adjudicated OMI | 3,287 | 209 | 3,287 | 3 training repeats scored on the same geographic cohort (v8); no half-training lane |
| CTG | Non-normal fetal monitoring class: NSP 2/3 versus 1 | 2,126 | 471 | 2,112 | 3 repeats x 5 outer folds; full and complementary-half training (v8) |
| Arrhythmia | ECG classes 2-15 versus normal class 1; class 16 excluded | 430 | 185 | 430 | 3 repeats x 5 outer folds; full and complementary-half training (v8) |
| Diabetes | Recorded readmission <30 days versus NO/>30 days | 20,000 | 1,832 | 20,000 | 3 repeats x 5 outer folds; full and complementary-half training (v8) |

Table 1. Data and evaluation cohorts. N and events count unique included rows, not fold/seed appearances. SMART development and geographic cohorts have distinct roles. Exact-vector groups reduce duplicate leakage but do not establish patient identity. Diabetes uses distinct patient IDs connected with original-vector grouping; one numeric-ID-selected encounter per patient and a label-blind cap are retained. The table does not pool endpoints or assert four independent OMI validations. SMART geographic outcomes had already been examined: this is retrospective geographic re-evaluation. Repeats reuse records and do not multiply sample size. CTG, Arrhythmia and Diabetes are distinct method-replication tasks, not independent OMI validations. Diabetes values retain the original as-executed numerical-gate-failed analysis. The separate A2 sensitivity converged and left selected profiles, ranking metrics and decisions unchanged; maximum overall BCE change was 8.594e-12. The original gate failure and A2's 38 real prefreeze solves remain disclosed; A2 does not retroactively make the original run compliant.

- **SMART development:** Released records; exact original-vector groups, not verified unique patients. Previously inspected development data; half lane includes the recorded bag-support A2 amendment.
- **SMART geographic:** Released records; exact original-vector groups, not verified unique patients. Outcomes previously opened; retrospective geographic re-evaluation.
- **CTG:** Released records; exact original-vector groups, not verified unique patients. Expert-classification endpoint; not independent OMI validation.
- **Arrhythmia:** Released records; exact original-vector groups, not verified unique patients. Diagnostic-class endpoint; not independent OMI validation.
- **Diabetes:** One selected eligible encounter per distinct patient ID. Label-blind 20,000-patient cap; numeric encounter-ID choice is not verified chronology; original gate failed, A2 sensitivity stable.
