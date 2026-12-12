# Codex v8 analysis and contribution decision

Analysis date: December 3, 2026 America/Chicago / December 4 UTC. Source return: `0501995`; analysis code and protocol committed at `e926db5` before evaluation. This is a research results report, not manuscript drafting.

## Decision

**The completed evidence contains real favorable results against the original interaction model, but does not establish that the new nested selection component outperforms simpler alternatives.** Continue toward a focused empirical methods conference contribution; do not present v8 as a generally superior new ECG algorithm or as demonstrated clinical benefit. The remaining justified computation is a finite Diabetes calibration-only numerical sensitivity, not another architecture search. Its purpose is to resolve a demonstrated numerical protocol failure, not to improve an unfavorable score.

SMART's frozen primary reduced calibrated probability loss by 1.213% relative to GLOBAL, with all three repeat differences favorable. The Arrhythmia frozen primary reduced it by 4.481%, again in all three repeats. CTG's primary exactly equals GLOBAL. SMART's nested and legacy minimum selectors choose identical profiles in every repeat; Arrhythmia's fixed additive comparator has lower mean BCE than the proposed selector. Those controls limit the contribution more than the favorable candidate-versus-GLOBAL comparisons suggest.

A reader-useful question remains: **does attenuating learned feature interactions improve biomedical probability estimates, and does the extra selection machinery earn its cost once calibration, additive models and boosted trees are included?** These experiments now answer that question with dataset-dependent effects, rather than a generic assertion that extra complexity helps. The possible contribution is the controlled comparison and its practical boundaries. We have not established a novel attenuation operation, a universal prescription, or a publication guarantee.

## Complete evidence and statistical scope

All 138 contexts / 1,377 logical arm cells were analyzed. This produced 13,770 cell metric values, 690 arm summaries, 1,230 prescribed contrast summaries and 246 relative-BCE summaries, plus every prescribed policy, repeat, selector, complementary-half agreement and half-minus-full contrast output. No training, calibration fit, model inference, threshold selection, source prediction modification or outcome-based cell exclusion occurred during this analysis.

| Dataset | Rows | Events | Resampling groups | Evaluation |
| --- | --- | --- | --- | --- |
| SMART geographic | 3287 | 209 | 3287 | Adjudicated OMI; previously opened geographic cohort |
| CTG | 2126 | 471 | 2112 | Expert non-normal fetal monitoring class (NSP 2/3 vs 1) |
| Arrhythmia | 430 | 185 | 430 | ECG diagnostic classes 2–15 vs 1; class16 excluded |
| Diabetes (numerically flagged) | 20000 | 1832 | 20000 | Recorded readmission <30 days vs NO/>30; selected eligible encounter |

SMART repeats evaluate the same 3,287 released records, not 9,861 independent patients. CTG, Arrhythmia and SMART record identities are not verified unique people; original-vector groups are the available grouping unit. Diabetes uses patient identities connected with original-vector grouping, one eligible numeric-ID-selected encounter per patient, and a label-blind cap. Numeric encounter order is not a documented chronological order. The three public replications use three repeats of five outer folds, with full and complementary-half training; half model metrics are averaged within fold, then folds and repeats equally. None of these new endpoints independently validates OMI detection. SMART is a retrospective geographic re-evaluation of outcomes already examined in v4, not fresh confirmation after retuning.

All ranges below are the frozen 95% **descriptive fixed-prediction group-reweighting ranges**, based on 10,000 shared unstratified group draws per dataset. They condition on trained models, splits, selection and the study's development history. They are not population confidence intervals, training-uncertainty intervals, equivalence tests or multiplicity-controlled discoveries. Three favorable repeat means are not three independent clinical replications. No endpoints were pooled and no p-values were generated. BCE uses natural-log loss; relative BCE is 100 × (candidate mean − comparator mean) / comparator mean. Negative BCE/Brier differences favor the candidate; positive ranking differences favor it.

The analysis freeze SHA256 is `d973c12963bef5e693796c76384410f8ae0db1d80b4bb8445011b99af773402a`. The outcome-opening receipt records `2026-12-04T03:58:59.025949+00:00` for this analysis; it does not reset historical exposure. The plan and synthetic tests were frozen beforehand. Diabetes's lane-wide failed numerical status was fixed before these outcomes were joined.

## Frozen primary comparisons

| Dataset | Frozen primary candidate | Candidate BCE | GLOBAL BCE | Absolute difference [range] | Relative difference % [range] | Favorable repeats |
| --- | --- | --- | --- | --- | --- | --- |
| SMART geographic | NEST_CAL_MIN | 0.156909 | 0.158836 | -0.001927 [-0.003401, -0.000484] | -1.213 [-2.167, -0.298] | 3/3 |
| CTG | NEST_CAL_PAIRED | 0.120842 | 0.120842 | +0.000000 [+0.000000, +0.000000] | +0.000 [+0.000, +0.000] | 0/3 |
| Arrhythmia | NEST_CAL_PAIRED | 0.411724 | 0.431038 | -0.019315 [-0.032327, -0.005632] | -4.481 [-7.776, -1.258] | 3/3 |
| Diabetes (numerically flagged) | NEST_CAL_PAIRED | 0.294433 | 0.294433 | +0.000000 [+0.000000, +0.000000] | +0.000 [+0.000, +0.000] | 0/3 |

The primary candidate differs across datasets because that distinction was already in the pre-evaluation contract: minimum-loss nested selection for SMART transport, paired-allowance nested selection for public replication. It was not selected per dataset after inspecting these results.

## Are the gains attributable to the new component?

| Dataset | Comparator to frozen primary | Relative calibrated BCE difference % [range] |
| --- | --- | --- |
| SMART geographic | LEGACY_CAL_MIN | +0.000 [+0.000, +0.000] |
| SMART geographic | ADD_F | -0.659 [-2.926, +1.826] |
| SMART geographic | HGB4_F | -0.815 [-4.650, +2.981] |
| CTG | LEGACY_CAL_PAIRED | +0.000 [+0.000, +0.000] |
| CTG | ADD_FIXED | -9.460 [-13.476, -5.353] |
| CTG | HGB4 | +14.251 [+6.853, +22.185] |
| CTG | HGB4_BCE | +14.251 [+6.853, +22.185] |
| Arrhythmia | LEGACY_CAL_PAIRED | -0.081 [-1.442, +1.253] |
| Arrhythmia | ADD_FIXED | +1.616 [-0.323, +3.635] |
| Arrhythmia | HGB4 | -0.898 [-7.265, +5.938] |
| Arrhythmia | HGB4_BCE | -2.172 [-8.610, +4.559] |
| Diabetes (numerically flagged) | LEGACY_CAL_PAIRED | +0.000 [+0.000, +0.000] |
| Diabetes (numerically flagged) | ADD_FIXED | -0.541 [-0.754, -0.329] |
| Diabetes (numerically flagged) | HGB4 | -1.752 [-2.211, -1.300] |
| Diabetes (numerically flagged) | HGB4_BCE | -1.700 [-2.156, -1.247] |

SMART minimum nested and minimum legacy share the same prediction path, SHA256, raw/calibrated score digests and cutoff in all three repeats: alpha0.75, 0.50 and 0.75 respectively. Their difference is structurally zero, not evidence of statistical equivalence between distinct predictions. Thus the SMART improvement supports attenuation with selection in this setting, but supplies no measured incremental gain from the nesting step.

On CTG, paired nested selection chooses alpha1 in all15 full contexts, so it is exactly GLOBAL. That is the prescribed conservative rule's behavior, not a failed model execution. It improves on fixed additive EBM but has 14.251% higher full calibrated BCE than either HGB comparator. Beating the weaker additive comparator does not establish competitiveness with the strongest tested alternative.

On Arrhythmia, paired nested selection chooses alpha0 in9/15 full contexts, and minimum nested chooses alpha0 in12/15. The selected attenuation often removes pair contributions. The separately trained additive comparator has BCE0.405175 versus paired0.411724 and minimum0.408090. These are different training constructions, so alpha0 is not an exact alias of ADD_FIXED. The new selectors' advantage over GLOBAL is consistent with interaction complexity being unhelpful in this sample, but does not uniquely demonstrate that mechanism or establish superiority over training a simpler model. The matched legacy differences and HGB comparisons remain unresolved by the displayed ranges; failure to show superiority is not proof of equivalence.

| Dataset | Full-training selector | alpha: number of contexts |
| --- | --- | --- |
| SMART geographic | NEST_CAL_MIN | 0.5: 1, 0.75: 2 |
| SMART geographic | NEST_CAL_PAIRED | 0.75: 2, 1: 1 |
| CTG | NEST_CAL_MIN | 0.75: 2, 1: 13 |
| CTG | NEST_CAL_PAIRED | 1: 15 |
| Arrhythmia | NEST_CAL_MIN | 0: 12, 0.25: 3 |
| Arrhythmia | NEST_CAL_PAIRED | 0: 9, 0.25: 1, 0.5: 2, 1: 3 |
| Diabetes (numerically flagged) | NEST_CAL_MIN | 0.75: 1, 1: 14 |
| Diabetes (numerically flagged) | NEST_CAL_PAIRED | 1: 15 |

The original absolute-one-SE rule and all six selectors remain in the complete tables, including null/adverse results. No selector was promoted because it looked best on these evaluation outcomes.

## Discrimination, probability quality and fixed policies

| Dataset | Metric | Candidate | GLOBAL | Difference [range] |
| --- | --- | --- | --- | --- |
| SMART geographic | pauc | 0.762493 | 0.757494 | +0.004999 [+0.001427, +0.008828] |
| SMART geographic | ap | 0.504098 | 0.497123 | +0.006975 [-0.000580, +0.014573] |
| SMART geographic | auroc | 0.902440 | 0.899062 | +0.003378 [+0.000572, +0.006484] |
| SMART geographic | bce | 0.156909 | 0.158836 | -0.001927 [-0.003401, -0.000484] |
| SMART geographic | brier | 0.043310 | 0.043765 | -0.000455 [-0.000848, -0.000064] |
| CTG | pauc | 0.952242 | 0.952242 | +0.000000 [+0.000000, +0.000000] |
| CTG | ap | 0.963815 | 0.963815 | +0.000000 [+0.000000, +0.000000] |
| CTG | auroc | 0.986267 | 0.986267 | +0.000000 [+0.000000, +0.000000] |
| CTG | bce | 0.120842 | 0.120842 | +0.000000 [+0.000000, +0.000000] |
| CTG | brier | 0.033221 | 0.033221 | +0.000000 [+0.000000, +0.000000] |
| Arrhythmia | pauc | 0.756959 | 0.744879 | +0.012080 [-0.003917, +0.025818] |
| Arrhythmia | ap | 0.872803 | 0.862163 | +0.010639 [+0.002172, +0.019699] |
| Arrhythmia | auroc | 0.896270 | 0.885552 | +0.010718 [+0.003301, +0.018601] |
| Arrhythmia | bce | 0.411724 | 0.431038 | -0.019315 [-0.032327, -0.005632] |
| Arrhythmia | brier | 0.127057 | 0.135953 | -0.008896 [-0.013343, -0.004463] |
| Diabetes (numerically flagged) | pauc | 0.550128 | 0.550128 | +0.000000 [+0.000000, +0.000000] |
| Diabetes (numerically flagged) | ap | 0.171363 | 0.171363 | +0.000000 [+0.000000, +0.000000] |
| Diabetes (numerically flagged) | auroc | 0.643907 | 0.643907 | +0.000000 [+0.000000, +0.000000] |
| Diabetes (numerically flagged) | bce | 0.294433 | 0.294433 | +0.000000 [+0.000000, +0.000000] |
| Diabetes (numerically flagged) | brier | 0.080873 | 0.080873 | +0.000000 [+0.000000, +0.000000] |

SMART improves the point means of all five metrics against GLOBAL. Its AP range spans zero. Arrhythmia improves all five point means; its pAUC range spans zero. BCE is a proper probability score, but a BCE improvement alone is not a direct demonstration of better calibration, clinical utility or patient benefit. CTG's full primary has identical predictions and therefore identical metrics.

The analysis also retained raw probability results. SMART candidate-minus-GLOBAL BCE is −0.002237 before calibration and −0.001927 after; the raw range spans zero. Arrhythmia's corresponding full differences are −0.025703 and −0.019315. These paired descriptions show that raw and calibrated evaluation are not interchangeable; they are not a causal decomposition assigning the entire gain to one stage.

Cutoffs were selected only from the prescribed training OOF scores to target empirical specificity0.90, then applied unchanged. The following differences are percentage points, not relative percentages.

| Dataset | Fixed-cutoff rate | Candidate − GLOBAL, percentage points [range] |
| --- | --- | --- |
| SMART geographic | sensitivity | +0.000 [-1.508, +1.601] |
| SMART geographic | specificity | +0.747 [+0.421, +1.074] |
| SMART geographic | ppv | +1.592 [+0.772, +2.458] |
| SMART geographic | npv | +0.016 [-0.093, +0.132] |
| SMART geographic | flagged | -0.700 [-1.024, -0.375] |
| CTG | sensitivity | +0.000 [+0.000, +0.000] |
| CTG | specificity | +0.000 [+0.000, +0.000] |
| CTG | ppv | +0.000 [+0.000, +0.000] |
| CTG | npv | +0.000 [+0.000, +0.000] |
| CTG | flagged | +0.000 [+0.000, +0.000] |
| Arrhythmia | sensitivity | +3.784 [+1.462, +6.257] |
| Arrhythmia | specificity | +0.917 [-0.516, +2.442] |
| Arrhythmia | ppv | +1.417 [-0.425, +3.392] |
| Arrhythmia | npv | +2.000 [+0.665, +3.407] |
| Arrhythmia | flagged | +1.008 [-0.307, +2.367] |
| Diabetes (numerically flagged) | sensitivity | +0.000 [+0.000, +0.000] |
| Diabetes (numerically flagged) | specificity | +0.000 [+0.000, +0.000] |
| Diabetes (numerically flagged) | ppv | +0.000 [+0.000, +0.000] |
| Diabetes (numerically flagged) | npv | +0.000 [+0.000, +0.000] |
| Diabetes (numerically flagged) | flagged | +0.000 [+0.000, +0.000] |

On SMART the mean sensitivity is unchanged while specificity rises by0.747percentage points and the flagged fraction falls by0.700points. This does not establish equal sensitivity or a safe reduction in referrals: the sensitivity-difference range spans about −1.51 to+1.60points, and these are retrospective records with a model-defined flag. On Arrhythmia sensitivity increases by3.784points in these fixed policies, while the flagged-fraction difference is uncertain. These are descriptive classifier behaviors, not a tested clinical workflow. No treatment decision, referral trial, prospective deployment or at-home device was studied.

## Reduced training data and reproducibility

| Dataset | Selector vs GLOBAL | Full relative BCE % [range] | Half relative BCE % [range] |
| --- | --- | --- | --- |
| CTG | NEST_CAL_MIN | +0.083 [-0.164, +0.334] | +0.281 [-0.039, +0.599] |
| CTG | NEST_CAL_PAIRED | +0.000 [+0.000, +0.000] | +0.119 [-0.034, +0.274] |
| Arrhythmia | NEST_CAL_MIN | -5.324 [-9.394, -1.343] | -4.938 [-7.237, -2.645] |
| Arrhythmia | NEST_CAL_PAIRED | -4.481 [-7.776, -1.258] | -3.217 [-4.866, -1.573] |
| Diabetes (numerically flagged) | NEST_CAL_MIN | +0.005 [-0.001, +0.011] | +0.032 [+0.009, +0.056] |
| Diabetes (numerically flagged) | NEST_CAL_PAIRED | +0.000 [+0.000, +0.000] | +0.015 [+0.003, +0.026] |

The earlier SMART full/half reversal is not a universal consequence of using half the data. Arrhythmia's nested selectors improve on GLOBAL at both training sizes; CTG is effectively unchanged in full and slightly adverse in half. The complete half-minus-full contrast table quantifies these changes without comparing nonpaired error bars. Complementary-half prediction-agreement tables describe instability of the complete procedures; differences do not isolate interaction selection from all other changes in training data, features and calibration. Fold/repeat values and all unsuccessful comparisons remain available for checking that an aggregate did not hide them.

## Diabetes failure diagnosis and disposition

Diabetes is analyzed **as executed, with a failed numerical gate**. Every performance-comparison table and the comparison figure carry this qualification. The descriptive selector-frequency and half-agreement tables retain dataset names but have no status column; their lane status is explicitly supplied in `tables/README.md` and `dataset_inventory.json`. Diabetes is not counted as a numerically verified replication. All450 cells were retained; selecting the apparently unaffected cells would give unequal, post-execution coverage across methods.

Its full primary is exactly GLOBAL because paired nested selection chose alpha1 in all15 full contexts. The numerically flagged comparison has lower BCE than HGB4 by1.752% and ADD_FIXED by0.541%, but these are also GLOBAL's results and therefore do not demonstrate an attenuation benefit. Under half training, paired nested selection is0.0147% worse than GLOBAL. These observations remain provisional as-executed results until the numerical sensitivity quantifies the effect of the calibration failure.

Training-only reconstruction independently reproduced154 of1,685 calibrators exceeding the frozen summed-gradient infinity-norm limit1e−5, across36 of45 contexts. The maximum is3.947315475e−4. Independent manual and sklearn loss-gradient calculations agree to approximately4e−13. All input digests matched; no calibrator crossed the score-scaling threshold. A sign, smoothing or gradient-normalization misunderstanding therefore does not explain away the failure.

The historical helper did not store optimizer status. A relative-loss stopping condition is a plausible explanation, but the records do not prove the actual stopping reason. The earlier definite `ftol` diagnosis is corrected. Small per-row gradients do not themselves bound prediction or selection changes. The dependency trace marks173/450 cells as potentially affected by a failing training grid or final calibrator; that is a dependency count, not173 demonstrated wrong predictions. See [the complete diagnosis](DIABETES_NUMERICAL_DIAGNOSIS.md).

The bounded follow-up should recompute **all1,685 Diabetes calibrators**, including passing controls, using the same smoothed logistic objective on the exact saved training arrays, with recorded termination and strict stationarity. It must preserve all EBM/HGB models, alpha grid, partitions, raw scores and previous results. All resulting selectors, calibration profiles and training cutoffs must be regenerated without accessing evaluation metrics, then Codex compares both versions. No new EBM/HGB training or model inference is needed. This is numerical sensitivity of an already observed experiment, not renewed untouched validation or an opportunity to retune toward a win.

## Computation and verification

| Dataset | Accepted EBM fits | Accepted HGB fits | Accepted sigmoid fits | Sum of recorded fit wall-seconds |
| --- | --- | --- | --- | --- |
| SMART geographic | 39 | 0 | 105 | 101.91 |
| CTG | 765 | 764 | 1676 | 1126.18 |
| Arrhythmia | 765 | 844 | 1696 | 2977.68 |
| Diabetes (numerically flagged) | 765 | 800 | 1685 | 4954.61 |

These are experiment-wide counts, including controls, selectors, folds and repeats. Summed per-fit wall time is not campaign elapsed time or a latency benchmark; concurrency, interruptions and non-fit work differ. Diabetes has three additional interrupted EBM starts and one interrupted HGB start, all retained. SMART reuses historical additive/HGB predictions. Adding the nested selection arm alongside legacy in this campaign requires 9 inner EBM fits and 15 inner sigmoid fits per context. Replacing legacy with nested instead adds 9 EBM fits; both procedures require their own 15 internal sigmoids, so 15 is not an incremental sigmoid cost in that replacement comparison. The extra model computation has not produced a clear incremental performance advantage here. No inference-speed or deployment-cost claim is established by a scalar parameter count.

All34 focused synthetic analysis tests passed before opening. Every actual cell's point metrics were compared with an independent sklearn calculation; the first three shared weighted draws were independently replayed with matching undefined masks and a1e−10 tolerance. A separate reviewer independently reconstructs aggregate hierarchy, comparisons, quantiles, primary registries and sampled source-array calculations without importing the v8 producer or analysis implementation. The final verdict and exact counts are in [the independent numerical review](INDEPENDENT_NUMERICAL_REVIEW.md), not inferred from successful process exit.

## Conference contribution and next boundary

**Supported:** modest probability/ranking improvements over the original interaction model in SMART geographic re-evaluation and Arrhythmia; substantial dependence on the comparator and dataset; conservative fallback on CTG; full/half effects that vary across problems; a reproducible controlled assessment distinguishing attenuation, selection, calibration and simpler model choices.

**Not supported:** a general new best-performing method; a demonstrated performance benefit from nesting itself; blanket small-sample failure; five independent OMI cohorts; clinically improved outcomes; a guarantee of conference or journal acceptance. Generic EBM editing and shrinkage have prior literature, so neither operation should be presented as newly invented. The prior source audit and [conference evidence outline](../../paper/CONFERENCE_EVIDENCE_OUTLINE_2026-12-01.md) remain relevant; a new literature novelty certification was not performed in this analysis.

My conference-scope judgment is to continue with the focused empirical methods direction, conditional on honest differentiation from existing editing/calibration work. The useful story is a concrete model-development decision: small gains from editing an interpretable biomedical model must survive calibrated, additive and strong-tree controls, and extra selection machinery can cost substantially more without giving measurable additional benefit. The positive candidate-versus-GLOBAL findings belong in that story alongside the failed superiority comparisons. A paper framed only as a new nested algorithm that wins would not be supported.

Finish the bounded Diabetes numerical sensitivity, then make one final scope decision using all four datasets. Do not respond to these results with an unbounded architecture search or promote a hindsight-best alpha. Manuscript drafting remains deferred. Any later new method selected from these outcomes needs explicitly separate validation; more repeated analysis of these same outcomes does not supply it.

## Files

- [Frozen analysis plan](../../superpowers/plans/2026-12-03-codex-public-selection-analysis-v8.md)
- [Analysis receipt](analysis_receipt.json), [numerical verification](numerical_verification.json), [dataset inventory](dataset_inventory.json)
- [All primary rows](tables/primary.csv), [all contrasts](tables/contrasts.csv), [relative BCE](tables/relative_bce.csv), [all arm metrics](tables/arm_metrics.csv)
- [Policies](tables/policy_contrasts.csv), [repeat metrics](tables/repeat_metrics.csv), [half-minus-full](tables/half_minus_full_contrasts.csv), [half agreement](tables/half_agreement.csv), [selector frequencies](tables/selector_frequency.csv)
- [Comparison figure](figures/full_calibrated_relative_bce.png)

Patient-level labels, predictions, models and reweighting arrays remain local and ignored by Git. No push was performed.
