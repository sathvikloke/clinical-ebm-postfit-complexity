# SMART attenuation v5: Codex analysis and contribution decision

The saved results reproduce. There is a small exploratory improvement over the unchanged EBM with global calibration, but no consistent advantage from purification over raw shrinkage. Simpler raw interaction shrinkage is the more favorable full-training control. Neither shrinkage method improves BCE in the half-training lane. The historical HGB4 model still has better full-lane BCE, AP and Brier point estimates. The proposed purified method has not established a competitive, robust predictive advantage.

This is not a conclusion that a 0.53% gain is automatically too small to matter. The 1% routing threshold was an engineering priority rule, not a clinical minimum or significance test. The substantive concerns are the matched raw control, mixed metrics, reversal in the half-training lane, stronger comparator results and lack of independent validation for this post-result development.

**Scientific claim support:** mixed; a small within-development effect is supported, purification-specific superiority is unsupported. **Reproducibility:** saved-prediction metrics and statistical arithmetic reproduced as specified; no model training or inference was rerun. **Submission readiness:** not assessed from a manuscript, because drafting is deferred. **Venue fit:** not newly assessed; EMBC 2027 remains the working target. The final independent numerical review is recorded separately in `SMART_ATTENUATION_V5_NUMERICAL_REVIEW_2026-11-29.md`.

## What was evaluated

The public SMART derivation release contributes 4,026 records, 210 OMI labels and 4,023 exact-predictor-vector groups. These groups are not verified patient or site identifiers. Three repeats of five original folds reuse those records. The half lane evaluates two separately trained models on the same outer rows; it does not double the number of clinical observations.

Claude completed the 135 calibration-clone fits and 1,620 sigmoid fits, reusing 45 EBM parents and 105 control cells. All 405 fixed profiles and 330 logical cells are preserved. Codex then read only the saved probabilities, labels, original partition/group manifests and aggregate receipts. No new model fit, model load, inference, external dataset access, alpha selection or threshold adjustment occurred in this analysis.

The primary remains full-lane **PURE_ADAPT minus GLOBAL, calibrated BCE**, with lower BCE favoring PURE_ADAPT. GLOBAL is the unchanged interaction model with matched sigmoid calibration. RAW_ADAPT shrinks the original pair-table contribution; PURE_ADAPT shrinks its supported purified component. The separately trained additive model and both HGB controls remain in the comparison.

## Primary result and complete metric direction

| Full-lane PURE_ADAPT minus GLOBAL | Point difference | Pointwise reweighting range |
|---|---:|---:|
| BCE, lower is better | −0.000679 | [−0.001614, +0.000243] |
| Standardized pAUC, FPR ≤ 0.10 | +0.000792 | [−0.003049, +0.004642] |
| AP | −0.001875 | [−0.008788, +0.005238] |
| AUROC | +0.002407 | [+0.000486, +0.004434] |
| Brier, lower is better | +0.000088 | [−0.000194, +0.000377] |

BCE changes from **0.128103 to 0.127424**, a **0.530% relative reduction**, and its point difference is favorable in each of the three repeats. The descriptive relative-reduction range is **−0.192% to +1.233%**. Thus the primary gain is small and sensitive to which records receive weight. AP and Brier move in the unfavorable direction. The favorable AUROC result does not replace the primary or establish improvement at the high-specificity operating region.

These ranges are the 2.5th and 97.5th percentiles of 10,000 shared exact-vector-group reweightings. **They are not population confidence intervals, not simultaneous bands, and not a significance test.** Point results were already known when this descriptive analysis was specified. The analysis freeze prevents subsequent numerical rule changes; it does not confer prospective confirmation.

## What the controls distinguish

| Calibrated full-lane arm | BCE ↓ | AP ↑ | pAUC ↑ | Brier ↓ |
|---|---:|---:|---:|---:|
| GLOBAL | 0.128103 | 0.568292 | 0.792887 | 0.032488 |
| PURE_ADAPT | 0.127424 | 0.566416 | 0.793680 | 0.032576 |
| RAW_ADAPT | 0.127163 | 0.569379 | 0.793459 | 0.032362 |
| ADD_F | 0.127852 | 0.558507 | 0.789514 | 0.033066 |
| HGB24_F | 0.129271 | 0.566320 | 0.788367 | 0.032493 |
| HGB4_F | 0.126102 | 0.571978 | 0.791223 | 0.032131 |

RAW_ADAPT improves all five full-lane calibrated **point metrics** against GLOBAL: BCE −0.000940 (about 0.73% relative), pAUC +0.000572, AP +0.001088, AUROC +0.002649 and Brier −0.000126. Its BCE reweighting range is [−0.001847, −0.000014]. This is a useful secondary development signal to preserve. The near-zero upper endpoint is not permission to label the method statistically superior or select it as a retrospectively declared primary.

Purification does not improve the full-lane BCE comparison with raw shrinkage: PURE_ADAPT minus RAW_ADAPT is **+0.000262**, range [−0.000497, +0.001003]. PURE_ADAPT has lower full-lane BCE than ADD_F and HGB24_F in point estimates, but these do not establish superiority to the strongest control. Against HGB4_F its BCE difference is **+0.001322**, range [−0.002861, +0.005766], and AP is lower. HGB4 is not uniformly best on every metric; the model comparison is a trade-off, not a single universal ranking.

Removing the purified component entirely is also unfavorable in the full lane: PURE_ZERO minus GLOBAL BCE **+0.002307**, AP **−0.023854**. This supports retaining some contribution under the tested procedure; it does not identify a physiological interaction mechanism. Raw pair tables can contain lower-order effects, so RAW and PURE interventions change different score components. Their differences cannot be interpreted as a direct causal contrast of true biological interactions.

The fixed-alpha curves are retained in the evidence package. Some fixed values look better than the training-selected procedure. Choosing the best value from these outer results would define a new, post-result method; it would not improve the validity of this completed evaluation.

## Half-training results and stability

Within the fixed-k50 half-training lane, PURE_ADAPT minus GLOBAL BCE is **+0.000714**, reweighting range [+0.000055, +0.001342]. RAW_ADAPT is **+0.001499**, range [+0.000690, +0.002334]. The within-lane point comparisons therefore do not support a probability-quality gain from either adaptive shrinkage method over GLOBAL. There is nevertheless a favorable half-lane PURE-versus-RAW BCE difference: **−0.000785**, range [−0.001569, −0.000007]. Its pAUC comparison moves the other way: PURE minus RAW **−0.002988**, range [−0.005256, −0.000462]. Purification therefore has a condition-specific trade-off relative to raw shrinkage, rather than uniformly adding no value or establishing general superiority.

The full parents inherit adaptive capacity choices, while half parents use a fixed k50 recipe. The cross-lane reversal consequently changes both training amount and parent recipe. It is **not evidence that reduced sample size alone causes the reversal**. A causal sample-size story would need matched full/half recipes; that experiment is not part of the current evidence.

| Complementary-half agreement, mean of 15 contexts | GLOBAL | PURE_ADAPT | RAW_ADAPT |
|---|---:|---:|---:|
| Calibrated prediction Spearman | 0.631979 | 0.650227 | 0.647394 |
| Mean absolute probability difference ↓ | 0.038504 | 0.039215 | 0.041618 |
| Frozen-policy agreement ↑ | 0.885887 | 0.885226 | 0.876935 |

Rank agreement improves modestly, while absolute probability agreement and policy agreement worsen. Thus “better stability” is too broad: the favorable finding concerns rank correlation only. The two halves choose the same alpha in 2/15 PURE and 8/15 RAW contexts. Pair-selection identities are unchanged by positive attenuation, so improved pair selection cannot be claimed.

## Clinical meaning and the defensible story

The relevant research problem is whether an interpretable ECG-derived OMI predictor can give useful risk estimates without unstable interaction contributions degrading probability quality or decisions. Measuring proper scores, high-specificity ranking, frozen thresholds and repeated-training agreement addresses different parts of that question. A small proper-score improvement could be useful, but the current study does not show patient benefit, better doctor decisions, safe rule-out, home-device applicability or deployment readiness.

At each model's original frozen threshold, full-lane PURE_ADAPT versus GLOBAL has sensitivity **+0.552 percentage points**, specificity **+0.114 points** and flagged fraction **−0.075 points** in macro-averaged point estimates. Each corresponding reweighting range includes zero. Against HGB4_F, PURE_ADAPT flags **2.700 percentage points fewer** records but has **1.923 points lower sensitivity**, alongside higher specificity. These are different achieved operating points; one cannot conclude “fewer referrals without missing additional OMI” or superiority at equal specificity.

The most defensible present story is a **controlled evaluation of interaction shrinkage in ECG-derived OMI prediction**: a post-fit intervention produces a small full-lane probability-quality signal, but purification does not consistently outperform raw shrinkage, and rank agreement can improve while probability quality and decision agreement worsen. This is useful methodological evidence. The present results do not yet support a strong new purified-risk-model claim or independently validated clinical improvement.

Novelty remains bounded. Functional-ANOVA purification predates this project, as does post-fit EBM term reweighting. The potentially distinct part must come from the clinical application, controlled comparisons or a subsequently validated improvement, not claiming invention of those generic operations. This was a targeted prior-art check, not a fresh exhaustive novelty review. See [Lengerich et al., AISTATS 2020](https://proceedings.mlr.press/v108/lengerich20a.html) and [Greenwell et al., 2023](https://arxiv.org/abs/2311.07452).

## Claim ledger and decision

| ID | Claim | Assessment | Evidence / consequence |
|---|---|---|---|
| C1 | Purified shrinkage improves matched full-lane BCE | Supported as a small development point effect; uncertain under record reweighting | −0.000679; primary range crosses zero; no independent validation |
| C2 | Purification consistently adds value beyond raw shrinkage | Mixed, no general superiority | RAW has better full-lane BCE/AP; PURE has better half-lane BCE but worse half-lane pAUC; both half methods worsen BCE versus GLOBAL |
| C3 | The method beats competitive HGB baselines | Unsupported as a general superiority claim | Better point metrics than some controls; HGB4 retains better full-lane BCE/AP/Brier |
| C4 | Shrinkage robustly improves probability quality across training conditions | Contradicted for the tested two lanes | Both adaptive methods worsen half-lane BCE; cross-lane cause not isolated |
| C5 | Shrinkage improves explanation or decision stability | Unsupported by these results | Prediction rank agreement improves separately; probability difference/policy agreement do not improve, and selected pair identities remain unchanged |
| C6 | The measured technical improvement benefits patients | Not assessed | No prospective workflow or patient-outcome evaluation |
| C7 | Saved computation and point outputs are reproducible | Supported within the checks performed | Exact source/prediction integrity and independent saved-array numerical checks; no retraining reproduction |

**Decision:** close v5 as complete with mixed exploratory evidence. Keep RAW_ADAPT as a candidate for later validation, and retire the present purification-specific superiority claim. Do not discard the small positive result merely because it misses the engineering threshold; do not promote it into a stronger claim than the controls allow. Preserve the entire experiment and code as part of the methods record.

**No additional model run is assigned by this decision.** Repeating the same successful fits is unnecessary. A future computation assignment needs a concrete evidence question: for example, a recipe-matched full/half comparison to distinguish the cross-lane confound, or evaluation of a frozen simple shrinkage procedure in another eligible cohort. The former would resolve attribution, not create independent validation. The already opened SMART external outcomes cannot become an untouched test after further tuning. A new search or arbitrary fixed-alpha choice on these same outer results is not the required evidence. No manuscript drafting or automatic journal/venue claim follows from this package.

## Verification, provenance and limits

The analysis scope was frozen at `23304350cd67bc7fc51a787a45f58b19ad1e51043d511e48ce74931a0ec37f12`; code commit `22110b4`. It completed 10,000 unstratified group draws with seed 2026112905, producing **190** overall metric-contrast bands, **95** policy-contrast bands and **150** absolute-arm bands; all have 10,000 defined draws. Global multiplicity checksum: `720b01f80f55c5cba175a749eaff058147b1a8aa20f17c7749a476f3092eeada`.

The paired statistic uses each original fold separately, equal fold weights, equal repeat weights and, in the half lane, equal means of the two model metrics within each fold. Probabilities are never averaged into a new ensemble. Groups are resampled once globally for each draw; that weight vector is reused everywhere. The resampling leaves the fitted models and all selections fixed. It does not capture model fitting, inherited tuning, alpha selection, shared-training dependence, earlier adaptive development or unidentified patient/site clustering. K-fold error correlations are a known obstacle to naive variance claims; these descriptive ranges do not solve that problem. See [Bengio and Grandvalet, JMLR 2004](https://jmlr.org/papers/v5/grandvalet04a.html).

Checks completed by Codex and delegated reviewers:

- 62 synthetic tests passed before the analysis freeze.
- Independent source integrity: 15,938 checks, zero failures; 3,121 sealed payloads, 1,015 historical files and 105 control predictions matched. Models were hashed as bytes, never loaded.
- Independent sklearn point reconstruction: all 7,350 named-arm/profile metric values matched within 1.2e-16.
- Policy reference: 6,615 count/rate checks; subgroup reference: 6,600 prescribed point checks; half stability: 525 checks; aggregate paired contrasts: 190 checks.
- Independent original-point and three-draw reference: 1,800 metric and 900 policy quantities matched within 3.4e-16.
- A separate numerical reviewer completed 9,753 scalar comparisons and 2,653 Boolean checks with zero discrepancies, replayed the complete global weight checksum and five independently computed draws (including the last draw), and verified every reported band. Maximum numerical difference was 4.4e-16. Its separate context, shared inputs, scope and limitations are recorded in the accompanying review file; this is not independent empirical replication.

Three hand-entered amendment timestamps conflict with the source closure chronology. Current file modification times support the reported ordering, but cannot prove historical execution. These are **reporting/provenance defects**, not demonstrated changes to prediction values: all sealed hashes match. Also, a missing-file corruption fixture was narrowed after a different missing file caused a checker crash; the final pass does not establish graceful handling of every possible missing payload. Both limitations remain open in the provenance record and do not justify silently changing source files.

The half recipe mismatch, historical adaptive reuse, uncertain patient/site independence, incomplete feature semantics/units and absence of new external validation restrict scientific inference. Off-support evaluation appearances total 14 full and 36 half, with zero OMI events in those appearances; the declared subgroup event requirement is unmet, so no off-support performance claim is made. Latency is measured on shared hardware, and the canonical wrapper is slower than native scoring (reported approximately 1.87 versus 0.40 ms at batch one). No efficiency advantage is claimed.

Private saved predictions and bootstrap arrays remain under `artifacts/smart_attenuation_analysis/v5`. Portable aggregate tables, figures, the analysis freeze and verification summaries are under `docs/results/smart_attenuation_analysis_v5`. No patient-level artifact is committed.

![Matched BCE comparisons](smart_attenuation_analysis_v5/figures/bce_contrasts.png)

![Fixed-alpha descriptive curves](smart_attenuation_analysis_v5/figures/fixed_alpha_curves.png)
