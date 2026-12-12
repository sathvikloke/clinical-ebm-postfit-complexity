# A6. Frozen-threshold provenance by arm class

| Arm class | Arms | Threshold rule | Training provenance | Policy companion |
|---|---|---|---|---|
| historical_v7_v8_training_oof_cutoff | HIST_GLOBAL, HIST_<selector>, HIST_A*, HIST_ADD_FIXED, HIST_HGB4, HIST_HGB4_BCE | target_training_specificity=0.9; lowestcandidatecutoff withempiricaltrain specificity>=.90; positiveiffp>=cutoff; retainno-positive sentinel; source ecg_smart_reciprocal.metrics.design_threshold | finalcalibrated originalOOF; neverouter/testoutcomes | present (v9 policy_summary) |
| historical_smart_control_cutoff | HIST_ADD_F, HIST_HGB4_F | geographic SMART controls: unchanged training-OOF0.90specificity threshold rule, fixed before external predictor scoring (smart_validation_v4 final_training.policy); development-control rule text is not restated in the packaged inputs | historical SMART control exports; per-context cutoffs recorded with the historical prediction references | present (v9 policy_summary) |
| v9_head_training_oof_cutoff | EXACT_*, CLIPPED_*, FREE_MI | Policy cutoff: `ecg_smart_reciprocal.metrics.design_threshold(y_train, p_train, target=0.9)` on the same OOF training rows (training specificity target; in-sample relative to the head). | The policy cutoff targets at least 90% specificity on the same OOF rows used to fit the head. Evaluation specificity is not guaranteed | present (v9 policy_summary) |
| v10_ridge_training_oof_cutoff | RIDGE_MI_NESTED | The cutoff is `design_threshold(y_T, p_T, 0.9)`, using `probability >= float(cutoff_repr)`. | The saved training-derived threshold is retained for sensitivity, specificity, PPV, NPV and flagged fraction. No threshold is chosen from evaluation outcomes. | present (v10 policy_summary) |
| diabetes_a2_calibrator_cutoff | A2_* | calibrated >= float(round_trip_cutoff_repr); exact reread validation | A2 calibration-only sensitivity on the saved training inputs; separately named companion | present (v9 policy_summary) |
| none | TERMWISE_NNL1_LOCAL | No new threshold, policy, decision-curve, clinical-utility or outcome-dependent subgroup analysis is included. | not applicable | NO_POLICY_COMPANION |

Text is copied from the listed sources (JSON values or verified exact substrings). No threshold is recalibrated and no clinical-utility analysis is introduced. Rates use the same metric-first aggregation, not pooled confusion counts.
