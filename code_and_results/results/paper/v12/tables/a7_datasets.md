# A7. Tasks, cohorts and grouping

| Task | Endpoint | Features | Source records | Analyzed records | Events | Groups | Contexts | Patient identifier | Grouping unit |
|---|---|---|---|---|---|---|---|---|---|
| SMART geographic | Occlusion myocardial infarction | 74 | derivation 4026; geographic evaluation 3287 | 3287 | 209 | 3287 | 3 | none available; exact original feature-vector groups | Exact original feature-vector groups; patient identity unverified |
| SMART development | Occlusion myocardial infarction | 74 | derivation 4026; geographic evaluation 3287 | 4026 | 210 | 4023 | 45 | none available; exact original feature-vector groups | Exact original feature-vector groups; patient identity unverified |
| CTG | Suspect or pathological fetal state versus normal | 21 | 2126 | 2126 | 471 | 2112 | 45 | none available | Exact original feature-vector groups; patient identity unverified |
| Arrhythmia | Defined arrhythmia versus normal; class 16 excluded | 279 | 452 | 430 | 185 | 430 | 45 | none available | Exact original feature-vector groups; patient identity unverified |
| Diabetes | Readmission within 30 days versus no or later readmission | 47 | 101766 | 20000 | 1832 | 20000 | 45 | patient_nbr (patient), encounter_id (encounter) | One eligibility-selected encounter per patient; numeric-ID selection, not chronological |

Four clinical tasks give five evaluation blocks (SMART development and SMART geographic are related parts of one study); CTG, Arrhythmia and Diabetes are not OMI validations. Records are evaluation records, not verified people, except Diabetes where one eligible encounter per patient is kept by the smallest numeric encounter_id (deterministic and label-blind, not a verified chronological first encounter).

Exact-vector groups outside Diabetes do not prove unique patients. The SMART cross-release exact-vector check found no exact-vector overlap but does not rule out all dependence. Source data are not bundled. Eligibility rules and duplicate protection: a7_datasets.csv.
