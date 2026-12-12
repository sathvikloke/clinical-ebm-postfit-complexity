# Codex v7 outcome analysis and contribution decision

Completed December 2, 2026 (America/Chicago); numerical completion 2026-12-03T01:47:29Z. This is an experimental decision report, not a manuscript.

## Decision

**There is a small, favorable full-training signal, with a repeatable reduced-training limitation. The primary advantage over the previous selector remains unresolved.** Proceed with a narrowly scoped conference-methods contribution assessment. Do not claim clinical benefit, a universally better selector, independent validation, or confirmed superiority over the strongest reference model. Do not replace the prespecified primary with a favorable secondary.

The full-training nested minimum selector lowers calibrated BCE by 0.996% against the unchanged GLOBAL model. The three repeat-level differences are all favorable. Its 0.275% improvement over the legacy calibrated selector has a descriptive reweighting band spanning zero. With half training, nested minimum improves on legacy but remains 0.543% worse than GLOBAL, adverse in every repeat. The paired-allowance nested selector gives a smaller full-training gain (0.451%) and a near-zero half-training difference (−0.023%); this is an exploratory secondary result, not proof of safety or equivalence.

This supports a reader-useful methods question: **when editing interactions in calibrated interpretable ECG risk models, how much do the internal calibration construction and conservative selection rule change the benefit and failure of the edit?** The experiment holds all final models, calibration profiles, thresholds and predictions fixed, so the contrast tests which existing profile the selection procedure chooses. Generic shrinkage, EBM editing, nested validation and small-sample failure are established ideas; the contribution would be the controlled evidence and practical trade-off in this setting. Its broader novelty and transportability remain unestablished.

## Completed scope and provenance

- Original strict v7: 404/405 inner EBM fits and 670/675 sigmoids, with a deterministic zero-event internal stopping split blocking one half-training identity. Preserve this partial disposition.
- Separately specified A2: one new inner EBM and five sigmoids. The rule selects the first class-supported fold from the same six-fold generator and seeds. It changes bag 0 of one half-context fit; all 404 accepted fit identities remain compatible and unchanged. The other 403 arm references and all 225 final prediction profiles are unchanged.
- The complete amended matrix has 45 contexts, 405 arm references, 225 fixed profiles and 270 selector records. Full results are strict-v7 results; half results include the disclosed A2 amendment.
- The data contain 4,026 development records, 210 OMI events and 4,023 exact original predictor-vector groups. These groups are not verified patients. Repeats/folds do not multiply the sample size.
- Claude owned all model work. Codex made no model fits, loaded no model for inference, performed no new inference and read no new external data.
- Analysis code/config commit: `e6ad972`; A2 execution commit: `742da22`. Analysis freeze: `5f5db2549df8b4fa3ec85c8ed4b6d12a6ce9cdb299521f6a19a5350d3f50450a`, before these new comparisons.
- All comparisons finished in 79.7 seconds. There are 6,300 point-metric checks, 300 metric contrast bands, 150 policy contrast bands, 60 relative-BCE bands and 40 training-amount interaction bands; no required comparison was dropped.

## Primary and required calibrated BCE comparisons

Differences are candidate minus comparator; negative BCE is favorable. Relative changes divide by that comparator's aggregate BCE. Brackets are the 2.5th–97.5th percentile fixed-prediction group-reweighting band, not a population confidence interval.

| family | candidate | comparator | Difference / band | Relative change |
| --- | --- | --- | --- | --- |
| full | NEST_CAL_MIN | LEGACY_CAL_MIN | -0.0003465 [-0.0007794, +0.0000891] | -0.275% |
| full | NEST_CAL_MIN | GLOBAL | -0.0012643 [-0.0022892, -0.0002678] | -0.996% |
| full | NEST_CAL_PAIRED | GLOBAL | -0.0005729 [-0.0010219, -0.0001427] | -0.451% |
| full | NEST_CAL_PAIRED | LEGACY_CAL_PAIRED | -0.0000655 [-0.0004884, +0.0003440] | -0.052% |
| full | NEST_CAL_PAIRED | NEST_CAL_MIN | +0.0006915 [-0.0001476, +0.0015264] | +0.550% |
| full | NEST_CAL_MIN | HGB4_F | -0.0004244 [-0.0044035, +0.0035877] | -0.337% |
| full | NEST_CAL_MIN | ADD_F | -0.0021740 [-0.0050501, +0.0006606] | -1.700% |
| full | NEST_CAL_PAIRED | HGB4_F | +0.0002671 [-0.0037465, +0.0043811] | +0.212% |
| full | NEST_CAL_PAIRED | ADD_F | -0.0014825 [-0.0049214, +0.0019414] | -1.160% |
| half | NEST_CAL_MIN | LEGACY_CAL_MIN | -0.0007772 [-0.0011744, -0.0003856] | -0.579% |
| half | NEST_CAL_MIN | GLOBAL | +0.0007216 [+0.0001100, +0.0013351] | +0.543% |
| half | NEST_CAL_PAIRED | GLOBAL | -0.0000311 [-0.0002298, +0.0001658] | -0.023% |
| half | NEST_CAL_PAIRED | LEGACY_CAL_PAIRED | -0.0003788 [-0.0006639, -0.0001008] | -0.285% |
| half | NEST_CAL_PAIRED | NEST_CAL_MIN | -0.0007527 [-0.0012132, -0.0002864] | -0.564% |
| half | NEST_CAL_MIN | HGB4_F | -0.0005577 [-0.0036688, +0.0025751] | -0.416% |
| half | NEST_CAL_MIN | ADD_F | -0.0001738 [-0.0020588, +0.0016810] | -0.130% |
| half | NEST_CAL_PAIRED | HGB4_F | -0.0013104 [-0.0043131, +0.0017199] | -0.978% |
| half | NEST_CAL_PAIRED | ADD_F | -0.0009265 [-0.0029860, +0.0010668] | -0.693% |

The prespecified primary is **full / NEST_CAL_MIN minus LEGACY_CAL_MIN / calibrated BCE**: −0.0003464571, band [−0.0007793751, +0.0000890540]. This does not establish superiority of the nested construction over the old selector. Against GLOBAL, the full BCE band lies on the favorable side; this is a useful within-data signal under the stated fixed-score reweighting, not a confirmatory significance test. Against HGB4_F the full improvement is only 0.337%, with a much wider band spanning both directions.

## Complete calibrated arm means

| family | arm | bce | brier | ap | auroc | pauc |
| --- | --- | --- | --- | --- | --- | --- |
| full | ADD_F | 0.127852 | 0.033066 | 0.558507 | 0.897503 | 0.789514 |
| full | GLOBAL | 0.126942 | 0.032335 | 0.569229 | 0.898285 | 0.795974 |
| full | HGB4_F | 0.126102 | 0.032131 | 0.571978 | 0.897154 | 0.791223 |
| full | LEGACY_CAL_ABS1SE | 0.126942 | 0.032335 | 0.569229 | 0.898285 | 0.795974 |
| full | LEGACY_CAL_MIN | 0.126024 | 0.032120 | 0.574510 | 0.899961 | 0.797893 |
| full | LEGACY_CAL_PAIRED | 0.126435 | 0.032201 | 0.573158 | 0.898826 | 0.797633 |
| full | NEST_CAL_MIN | 0.125678 | 0.032077 | 0.574799 | 0.900661 | 0.798115 |
| full | NEST_CAL_PAIRED | 0.126369 | 0.032208 | 0.570357 | 0.899050 | 0.796288 |
| full | RAW_BCE_MIN | 0.126283 | 0.032199 | 0.573398 | 0.899299 | 0.797735 |
| half | ADD_F | 0.133670 | 0.034424 | 0.528206 | 0.889953 | 0.766479 |
| half | GLOBAL | 0.132775 | 0.033808 | 0.544104 | 0.889518 | 0.780884 |
| half | HGB4_F | 0.134054 | 0.034165 | 0.532417 | 0.881812 | 0.766407 |
| half | LEGACY_CAL_ABS1SE | 0.132750 | 0.033804 | 0.544263 | 0.889641 | 0.781028 |
| half | LEGACY_CAL_MIN | 0.134274 | 0.034319 | 0.541222 | 0.890473 | 0.779597 |
| half | LEGACY_CAL_PAIRED | 0.133123 | 0.033880 | 0.543555 | 0.889710 | 0.780013 |
| half | NEST_CAL_MIN | 0.133497 | 0.034082 | 0.541353 | 0.890441 | 0.779066 |
| half | NEST_CAL_PAIRED | 0.132744 | 0.033807 | 0.543714 | 0.889999 | 0.780752 |
| half | RAW_BCE_MIN | 0.132931 | 0.033873 | 0.543415 | 0.890188 | 0.780339 |

Full nested minimum has favorable point differences versus GLOBAL on all five metrics: pAUC +0.002141, AP +0.005570, AUROC +0.002375, BCE −0.001264 and Brier −0.000257. Only its BCE descriptive band excludes zero among these five contrasts. All five full comparisons against HGB4_F have bands spanning zero. Lower average probability loss does not by itself establish better detection, calibration at every risk level, or clinical benefit.

With half training, nested minimum improves BCE and Brier versus legacy, but versus GLOBAL it worsens BCE and Brier and has lower pAUC/AP; AUROC increases slightly. Its half pAUC advantage over HGB4_F is +0.012659, band [+0.002813, +0.022682], while the other calibrated HGB4_F comparison bands span zero. That secondary reference comparison does not remove its disadvantage against GLOBAL.

The old absolute one-SE rule is exactly GLOBAL in all 15 full contexts and selects GLOBAL in 29/30 half contexts. It remains a near-no-edit control, not a successful new intervention.

## Repeat variation and reduced-training behavior

| family | repeat | nested minus legacy | nested minus GLOBAL | paired nested minus GLOBAL |
| --- | --- | --- | --- | --- |
| full | 2027 | -0.0000393 | -0.0012215 | -0.0002613 |
| full | 2028 | +0.0001243 | -0.0014947 | -0.0014572 |
| full | 2029 | -0.0011244 | -0.0010768 | +0.0000000 |
| half | 2027 | -0.0001122 | +0.0003309 | -0.0003393 |
| half | 2028 | -0.0021974 | +0.0013901 | +0.0002687 |
| half | 2029 | -0.0000221 | +0.0004439 | -0.0000227 |

The nested minimum full advantage over GLOBAL appears in all three repeats; its advantage over legacy appears in two of three and is concentrated in repeat 2029. In half training it improves on legacy in all three repeats, but the largest change is in 2028. Every half repeat still has higher BCE than GLOBAL. These repeats share records and overlapping training sets; they are not independent replications.

For nested minimum, the calibrated half-minus-full intervention effect versus GLOBAL is +0.001986 BCE, band [+0.000995, +0.002957]. Brier, AP and pAUC also shift adversely with reduced training under this comparison. The paired nested rule reduces the mean half-data penalty to essentially zero, but its full-to-half BCE difference is still +0.000542, band [+0.000131, +0.000975]. All four specified training-amount comparisons and both score views are retained in the accompanying table.

Nested minimum selects no attenuation (alpha 1) in 2/15 full and 12/30 half contexts; paired nested selects it in 10/15 full and 24/30 half contexts. Thus the paired rule usually retains the baseline and sometimes attenuates. Its smaller full benefit and near-zero half loss are consistent with that conservative behavior; they do not establish a causal explanation or a general dominance result.

## Calibration and fixed-threshold policies

The raw-score view does not support the same simple improvement story. Nested minimum raw BCE versus GLOBAL is −0.000345 full (band spans zero) and +0.001073 half (adverse band). In half training, its raw BCE is +0.000129 worse than legacy (band spans zero), whereas calibrated BCE is better. Report both views: the observed result belongs to the complete selected-and-calibrated pipeline. It is not evidence that interaction attenuation alone always improves probabilities, nor that calibration is the sole cause.

At inherited frozen thresholds, full nested minimum sensitivity is 0.748289 versus GLOBAL 0.740482; specificity 0.908931 versus 0.905878; flagged fraction 0.125263 versus 0.127827. The sensitivity difference +0.007808 has a band spanning zero. The specificity and flagged-fraction descriptive differences are favorable; no noninferiority margin, clinical decision cost, care-pathway evaluation or patient outcome benefit was tested. Do not translate these fold-averaged metrics into claimed numbers of patients helped or visits avoided.

Half nested minimum flags more records (+0.004850) and has lower specificity (−0.004693) than GLOBAL; both bands exclude zero in their adverse direction. Paired nested also flags slightly more (+0.001245) with lower specificity (−0.001187) in half training. Near-equal BCE therefore does not imply identical clinical operating behavior. All policy counts/rates and contrasts are retained locally and in the aggregate tables where applicable.

## Cost, failure diagnosis and interpretation limits

A complete nested menu requires 585 EBM fits versus 180 for the legacy menu, or 3.25 times as many; each complete menu requires 900 sigmoid fits. This run reused existing parents/profiles, so its incremental runtime is not the from-scratch cost comparison. Final inference is unchanged. The modest primary point gain does not yet establish that the extra fitting is worth its cost across applications.

The nesting change excludes the held calibration fold from all upstream training ancestors. It also changes the upstream model training size from about 2/3 of T to 4/9 of T. The experiment cannot isolate label-path removal as the sole explanation for the outcomes. The original outer evaluation was already excluded, so the old outcomes are not automatically invalidated by the internal dependency.

A2 repaired a demonstrated feasibility failure, not a bad score. Its different internal stopping set is disclosed and limited to one half context. No unfavorable run was discarded and no positive result was guaranteed. The half-training reversal remains after this repair; it is not explained away as the blocked-fit bug.

All 10,000 reweightings were valid and share the same original exact-vector group weights across arms, views, folds and repeats. Bands condition on fixed predictions and omit fitting/selection variation, overlapping training-set dependence, historical adaptive experimentation and unknown patient/site clustering. They are descriptive, without multiplicity control, p-values, or nominal population coverage claims. The data and previous external results were already inspected during project development. Freezing this analysis does not create a fresh validation cohort.

## Verification

The final focused synthetic test receipt reports 45 passing tests. Source/closure checks authenticated the original partial package, the separate complete A2 package and all protected prediction sources. Independent sklearn point checks reproduce all 6,300 values exactly; independent weighted reference calculations cover the point and the first three shared draws, with maximum discrepancy 3.33e-16.

A separate checker importing no producer code passed on its first run: all 6,300 mapped points, 3,150 policy count/cutoff values and all 820 band endpoint pairs matched; the largest mean/difference discrepancy was 6.42e-16. Its independently regenerated weight checksum matches v6 and v7. This is independent software checking by another agent, not independent human review or a blanket audit of every historical project artifact.

One aggregate-table display command initially asked for nonexistent `low/high` columns and raised KeyError; rerunning the read with `band_lower/band_upper` displayed the existing sealed values. No analysis output, model or comparison changed.

## Contribution decision and next boundary

**Disposition: `SUPPORTED_EXPLORATORY_METHODS_SIGNAL_PRIMARY_SUPERIORITY_UNRESOLVED`.** This is stronger evidence than a report of failed implementation alone: the matched final-profile experiment exposes a meaningful selection/calibration trade-off, a small favorable full-data result and a reproducible reduced-data limitation. A quality conference methods paper is a plausible scope for developing this evidence; acceptance and broad novelty are not established.

A defensible central statement is: in this released ECG-feature development cohort, nested calibrated selection modestly improves full-training probability loss against the unedited interaction model, while minimum-loss attenuation remains harmful with reduced training; a paired conservative selector trades some full-data gain for a much smaller reduced-training penalty. The primary nested-versus-legacy comparison remains inconclusive. Treat the paired-rule observation as a specified secondary, exploratory finding.

Do not claim the project has proved a better clinical screening system, a universally reliable shrinkage rule, or state-of-the-art superiority. Do not start another adaptive search on these same evaluation results. No additional model computation is assigned by this decision. The finite v7 question is answered.

Before a broad positive-method claim, the missing substantive evidence is evaluation of a fixed selected procedure on another suitable dataset or population, with endpoint and feature compatibility explicitly checked; another random split of these same records is not that evidence. A cross-dataset methods replication could test a different clinical endpoint, but then cannot be presented as independent OMI validation. If an appropriately scoped methods paper proceeds without such replication, it must remain a one-cohort exploratory comparative study with these limitations central. Manuscript drafting remains deferred pending that final scope decision; no new validation result is implied.

## Files

All seven complete summary tables, selected-alpha records, primary result, numerical completion, analysis freeze and verification receipts are in this directory. The aggregate-only selection_tradeoff.png/svg figure is reproducible with scripts/plot_smart_nested_analysis_v7.py. All 225 fixed-profile point metrics, 405 arm point metrics, policy counts, private prediction mappings, draw arrays and full local provenance remain under `artifacts/smart_nested_analysis/v7/`. Patient-level rows and predictions remain local. No push was performed.
