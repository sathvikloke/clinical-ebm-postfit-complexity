# Qualification ledger

Each entry gives a plain statement, the affected objects, what was and was not resolved, and the original records. The original failure and deviation records are retained unchanged. Nothing here is a new analysis. Wording follows existing Codex-approved records, cited per entry.

## Q1. Prior outcome exposure

**Statement.** All evaluation outcomes used by the v9, v10 and v11 comparisons had been opened and examined before those comparisons. Each later analysis was frozen before its own new outcome join, but that freeze is execution control, not blinding or untouched confirmation.

**Affected.** All five evaluation blocks; every v9/v10/v11 result; SMART geographic evaluation in particular, which is a retrospective re-evaluation after the v4 analysis opened its outcomes.

**Resolved.** The order of exposure and freezes is documented ([CHRONOLOGY.md](CHRONOLOGY.md)).

**Not resolved.** No untouched or prospective confirmation exists. No new compatible untouched OMI cohort was verified.

**Records.** [v11 analysis specification](../../../evidence/termwise_analysis_v11/ANALYSIS_SPECIFICATION.md); [v10 analysis specification](../../../evidence/regularized_head_analysis_v10/ANALYSIS_SPECIFICATION.md); [chronology and provenance](../../../evidence/manuscript_strengthening_v10/diagnostics/CHRONOLOGY_AND_PROVENANCE.md).

## Q2. Outcome-informed public paired selector

**Statement.** The paired-allowance selector became the primary rule for CTG, Arrhythmia and Diabetes because of an earlier v7 secondary result on SMART development. Freezing that choice in v8 made the evaluation reproducible; it did not make it a historical preregistration. SMART uses the minimum rule.

**Affected.** `NEST_CAL_PAIRED` primaries and every selected exact scalar reference (`EXACT_NEST_CAL_PAIRED`) used by v9, v10 and v11 for the public tasks.

**Resolved.** The selector's origin and its exact formula are documented ([METHODS.md](METHODS.md) section 4; [CHRONOLOGY.md](CHRONOLOGY.md)). The paired rule is described as a deterministic selection heuristic.

**Not resolved.** The selector cannot be presented as chosen independently of earlier development outcomes.

**Records.** [v8 decision](../../../archive/PUBLIC_SELECTION_V8_DECISION_2026-12-02.md); [v7 analysis](../../../archive/smart_nested_analysis_v7/CODEX_ANALYSIS.md); research record `docs/superpowers/plans/2026-12-02-claude-public-selection-transport-replication-v8.md` (not bundled).

## Q3. Four tasks, five blocks, nine settings

**Statement.** The evidence comes from four prediction tasks (SMART OMI, CTG, Arrhythmia, Diabetes). SMART supplies two related blocks (development and geographic). Geographic has full training only, giving nine full/half settings. CTG, Arrhythmia and Diabetes are different endpoints and are not OMI validations. Settings, repeats, folds and aliases are not independent replications.

**Affected.** Every cross-setting direction count (for example "worse in all nine settings").

**Resolved.** Counts are labeled as settings, not populations ([v11 claim matrix](../../../evidence/termwise_analysis_v11/CLAIM_MATRIX.md)).

**Not resolved.** No multiplicity-adjusted or cross-task pooled inference was performed, by design.

**Records.** [v11 analysis](../../../evidence/termwise_analysis_v11/CODEX_ANALYSIS.md); [v11 analysis specification](../../../evidence/termwise_analysis_v11/ANALYSIS_SPECIFICATION.md).

## Q4. Conditional saved-model uncertainty

**Statement.** Bracketed ranges are pointwise 2.5th to 97.5th percentiles over 10,000 group reweightings of the evaluation records, holding the saved models, splits and selections fixed. They do not measure retraining variation, the full adaptive research history or population uncertainty, and they are not simultaneous intervals.

**Affected.** Every reported range in the v9, v10 and v11 tables and figures.

**Resolved.** Definition, seed (20261205), group universe and validity threshold (at least 9,900 defined draws) are documented.

**Not resolved.** No retraining-based uncertainty exists.

**Records.** [v10 analysis specification](../../../evidence/regularized_head_analysis_v10/ANALYSIS_SPECIFICATION.md); [v11 analysis specification](../../../evidence/termwise_analysis_v11/ANALYSIS_SPECIFICATION.md); [GLOSSARY.md](GLOSSARY.md).

## Q5. Patient identities outside documented sources

**Statement.** Except for Diabetes, groups are exact original predictor-vector groups, not verified people. Diabetes uses one eligible encounter per distinct patient identifier, selected by the smallest numeric `encounter_id`; this is deterministic and label-blind but not a verified chronological first encounter. The SMART cross-release exact-vector check found no within-external duplicates and no exact-vector overlap with the derivation cohort; this does not establish patient identity or rule out other dependence.

**Affected.** SMART development (4,026 records, 4,023 groups), SMART geographic (3,287 / 3,287), CTG (2,126 / 2,112), Arrhythmia (430 / 430), Diabetes (20,000 patients).

**Resolved.** Grouping rules and the SMART exact-vector check are documented.

**Not resolved.** Patient identity for SMART, CTG and Arrhythmia is unknown. Whether one SMART patient can contribute several encounters is not stated in the source release.

**Records.** [v9 methods review](../../../evidence/two_component_analysis_v9/INDEPENDENT_METHODS_REVIEW.md); [chronology and provenance](../../../evidence/manuscript_strengthening_v10/diagnostics/CHRONOLOGY_AND_PROVENANCE.md); [dataset table](../../presentation_v8_2026-12-05/tables/dataset_table.md); [SMART gap resolution](../../../archive/smart_overnight_2026-12-01/gap_resolution.csv); [DATA_ACQUISITION.md](DATA_ACQUISITION.md).

## Q6. Diabetes original gate failure and A2 sensitivity

**Statement.** In the original v8 Diabetes run, 154 calibrators exceeded the original gradient gate (1e-5). The run is retained as executed and gate-failed. A separate same-objective calibration-only sensitivity (A2) brought all 1,685 formal calibrators below 1e-8. Across all 450 selected arm cells, overall arm BCE changed by at most 8.594e-12; ranking metrics, decisions and selected profiles were unchanged.

**Execution-order qualification.** A2 solved 38 real calibrators in memory before the producer freeze, then ran the 1,685 formal solves. "No repeats" holds only within the formal ledger. The checker shares legacy sigmoid, selector, BCE and threshold helpers with the producer.

**Affected.** All Diabetes rows. A2 companions (`A2_*`) are separately named sensitivity controls and do not replace the original (`HIST_*`) controls.

**Resolved.** The numerical issue does not explain the Diabetes results; no choice or ranking changed.

**Not resolved.** A2 does not retroactively make the original run protocol-compliant. Strict prospective adherence for A2 cannot be claimed.

**Records.** [A2 analysis](../../../archive/public_selection_v8_diabetes_a2_analysis/CODEX_ANALYSIS.md); [A2 return](../../../archive/public_selection_v8_diabetes_a2/CODEX_RETURN.md); [v8 Diabetes numerical diagnosis](../../../archive/public_selection_analysis_v8/DIABETES_NUMERICAL_DIAGNOSIS.md).

## Q7. SMART missing or reconstruction-limited bag/native evidence

**Statement.** Some historical SMART bag membership and native-construction evidence is bound by source manifests rather than fully replayable. SMART geographic parent bag tensors for repeats r2027 and r2028 are recorded as `MISSING_EVIDENCE`; pair ranking and bins are `SOURCE_BOUND`. This limits independent reconstruction of those objects. It is not demonstrated evaluation-to-training leakage.

**Affected.** SMART geographic parents reused by v11 termwise; the 33 reused SMART parents authenticated by manifest and source completion.

**Resolved.** The pre-F0 ancestry audit found no contradictions.

**Not resolved.** The missing tensors cannot be re-derived from the retained evidence.

**Records.** [v11 limitations](../../../evidence/termwise_comparison_v11/LIMITATIONS.md) item 6; [termwise decision](../../../evidence/regularized_head_analysis_v10/TERMWISE_DECISION_AND_PRIOR_WORK.md) decision 8; reassessment response (research `docs/paper/REASSESSMENT_RESPONSE_2026-12-06.md`, not bundled).

## Q8. Termwise reference failures and V11-R1

**Statement.** In the original v11 run, all 27 SLSQP reference checks reported library success but failed the literal KKT certificate. Nine fixed timing contexts were blocked and 174 of 183 contexts were exported. The V11-R1 amendment ran 27 fixed TNC references with an independently written objective; all passed the unchanged literal gates on the first attempt against the unchanged primary heads. The nine contexts were admitted with their original heads and exported; five reloads were identical.

**Affected.** Nine contexts: `r2027 f0` (`h0` for half) in each block/family. All termwise analyses use the combined 183-context manifest.

**Resolved.** The numerical reference disagreement. No primary head, selected ratio or original export changed.

**Not resolved or retained.** The SLSQP failures remain failures and their cause (retry stopping after one iteration) is not explained. TNC independence is partial (shared NumPy/SciPy, readers and fitting rows). F0-R1 omitted the corrected synthetic-test receipt; the final seal binds it. This is a receipt-binding qualification, not complete prefreeze test-binding compliance.

**Records.** [v11 return](../../../evidence/termwise_comparison_v11/CODEX_RETURN.md); [v11 limitations](../../../evidence/termwise_comparison_v11/LIMITATIONS.md); [R1 diagnosis](../../../evidence/termwise_comparison_v11_r1/CODEX_DIAGNOSIS.md); [R1 return](../../../evidence/termwise_comparison_v11_r1/CODEX_RETURN.md); [R1 limitations](../../../evidence/termwise_comparison_v11_r1/LIMITATIONS.md).

## Q9. Ridge post-export reviewer exceeded verification-fit scope

**Statement.** The v10 contract allowed zero real verification refits. The post-export reviewer ran 4,600 real penalized-logistic fits on training panels (4,416 inner and 184 full-panel), each followed by three Newton-polish solves (13,800). Its report described only 4,461. The coordinator's own reviewer brief instructed the refits. The deviation is retained and not authorized after the fact.

**Affected.** v10 ridge verification only. No reviewer output fed any export or selection.

**Resolved.** F0 and F1 hashes recorded before the review equal the current files. Every F1-bound inner record, selection, coefficient and cutoff matches. The 69 new exports recompute from F1 coefficients (maximum logit difference 3.6e-15); the 114 aliases equal the v9 FREE_MI hashes; 15,493 of 15,493 seal payload hashes match. A no-fit supplemental checker passed with 0 findings.

**Not resolved.** No byte digest of the 69 new export files was recorded before the review. Their identity rests on recomputation, file times and the absence of write calls in the reviewer scripts. The checker shares source readers with the producer.

**Records.** [deviation and counts](../../../evidence/regularized_head_v10_receipt_correction/DEVIATION_AND_COUNTS.md); [receipt correction return](../../../evidence/regularized_head_v10_receipt_correction/CODEX_RETURN.md); [v10 analysis specification](../../../evidence/regularized_head_analysis_v10/ANALYSIS_SPECIFICATION.md).

## Q10. Bounded comparator recipes

**Statement.** The boosted-tree and additive controls use bounded, recorded recipes. Public HGB4 selects among four recipes by ranking metrics. Public HGB4_BCE selects by minimum mean raw inner BCE before calibration, not final calibrated BCE. SMART has no HGB4_BCE companion (`unavailable_no_companion`). SMART development half training uses a fixed 15-leaf, L2 = 1 HGB recipe. Earlier HGB24 results showed that a wider search can improve pAUC (+0.004157 full), so HGB4 is not the strongest possible tree reference. Public `ADD_FIXED` is a fixed zero-interaction EBM recipe; SMART `ADD_F` is a historical selected export; they are not the same tuning procedure.

**Affected.** All additive and HGB contextual comparisons.

**Resolved.** Recipes and selection objectives are stated with each control.

**Not resolved.** No claim of superiority over all boosted-tree or additive approaches is supported.

**Records.** [chronology and provenance](../../../evidence/manuscript_strengthening_v10/diagnostics/CHRONOLOGY_AND_PROVENANCE.md); [v9 analysis](../../../evidence/two_component_analysis_v9/CODEX_ANALYSIS.md); [v4 analysis](../../../archive/SMART_VALIDATION_V4_ANALYSIS_2026-11-29.md); [comparator matrix](../../../evidence/manuscript_strengthening_v10/diagnostics/existing/comparator_matrix.csv).

## Q11. Termwise versus aggregate fitting ancestry

**Statement.** Termwise heads fit hard labels on each parent's or clone's own in-sample native term contributions, with nonnegative L1-penalized weights. Free and ridge heads fit smoothed targets on parent-OOF aggregate components, with unrestricted coefficients. Comparisons therefore evaluate complete procedures and do not isolate the number of coefficients, shrinkage or score transfer as a cause. There is no strict scalar/free/ridge/termwise nesting hierarchy.

**Affected.** All termwise-versus-scalar and termwise-versus-ridge contrasts.

**Resolved.** The differences are documented ([METHODS.md](METHODS.md) section 7).

**Not resolved.** Causal attribution of the termwise disadvantage is unestablished; underfitting from shrinkage, clone-to-parent score change and ancestry differences remain hypotheses.

**Records.** [v11 analysis](../../../evidence/termwise_analysis_v11/CODEX_ANALYSIS.md); [v11 claim matrix](../../../evidence/termwise_analysis_v11/CLAIM_MATRIX.md); [termwise decision](../../../evidence/regularized_head_analysis_v10/TERMWISE_DECISION_AND_PRIOR_WORK.md).

## Other retained exceptions

These remain in the evidence tables and are not removed: v7 strict partial plus A2; v8 original run plus recovery A1; v9 post-F1 export-only patch (event-logging argument collision before model loading); v11 synthetic-test currency note and the L-BFGS-B `maxfun` default. Records: [chronology and provenance](../../../evidence/manuscript_strengthening_v10/diagnostics/CHRONOLOGY_AND_PROVENANCE.md), [v9 methods review](../../../evidence/two_component_analysis_v9/INDEPENDENT_METHODS_REVIEW.md), [v11 limitations](../../../evidence/termwise_comparison_v11/LIMITATIONS.md).
