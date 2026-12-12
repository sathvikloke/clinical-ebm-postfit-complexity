# Two-component recalibration: results and contribution decision

The fixed two-component comparison supports continuing the focused empirical methods paper. Its main value is that it answers a direct alternative to scalar attenuation: why restrict the relative main/pair weights instead of estimating both freely? The unrestricted head achieves lower training loss in every matched context, but its evaluation benefit is small on SMART geographic records and its reduced-training behavior is substantially worse on Arrhythmia. This strengthens the comparative evidence. It does not establish a generally superior new algorithm.

This report covers all five evaluation blocks, all 7,947 logical cells and all 2,013 new prediction profiles. Logical cells include reused aliases and repeated evaluations. They are not additional people or independently trained models. There were no new model fits or inference calls during this analysis. Claude produced the frozen heads and exports; Codex performed the outcome statistics and interpretation. The original models, choices, cutoffs, exports and failure history remain unchanged.

## What the new comparison establishes

The original calibrated scalar procedure evaluates five relative pair weights, with a separate sigmoid calibrator for each. The free head estimates an intercept, main-component coefficient and pair-component coefficient from the same ordinary training OOF component scores. Coefficients are unconstrained in sign. Its extra degree of freedom contains the five exact scalar profiles, so a lower training objective is expected. The scientific question is whether that freedom improves evaluation predictions.

The two prespecified primary contrasts compare FREE_MI with the exact scalar profile at the original selected alpha and with the exact unattenuated profile, EXACT_A100. All existing alpha choices remain inherited. Exact-versus-clipped and new-versus-historical solver controls distinguish component flexibility from numerical procedure. The final tables retain the original scalar, earlier and nested selection, separately fitted additive, boosted-tree, fixed-alpha and Diabetes A2 results.

Negative relative BCE differences favor the free head. The following ranges are pointwise 2.5th–97.5th percentile group-reweighting ranges conditional on saved models, partitions, selections and the development history. They are not population confidence intervals or uncertainty from retraining. All outcomes were previously exposed.

| Evaluation | Training | Free BCE | Free vs selected exact scalar, % | Free vs exact unattenuated, % |
|---|---|---:|---:|---:|
| SMART geographic | full | 0.156734 | -0.112 [-0.207, -0.023] | -1.323 [-2.386, -0.326] |
| CTG | full | 0.121464 | +0.514 [-0.448, +1.542] | +0.514 [-0.448, +1.542] |
| CTG | half | 0.141503 | +0.277 [-0.490, +1.039] | +0.397 [-0.354, +1.131] |
| Arrhythmia | full | 0.416439 | +1.145 [-1.698, +4.143] | -3.387 [-8.535, +1.684] |
| Arrhythmia | half | 0.610080 | +15.415 [+9.034, +22.123] | +11.703 [+5.172, +18.390] |
| Diabetes | full | 0.294365 | -0.023 [-0.078, +0.031] | -0.023 [-0.078, +0.031] |
| Diabetes | half | 0.296496 | +0.051 [-0.019, +0.121] | +0.066 [+0.003, +0.129] |
| SMART development | full | 0.125578 | -0.080 [-0.329, +0.177] | -1.075 [-1.901, -0.235] |
| SMART development | half | 0.134358 | +0.645 [+0.362, +0.950] | +1.192 [+0.540, +1.890] |

SMART geographic has a small additional gain over the selected exact scalar profile: 0.1115% relative BCE, or an absolute decrease of approximately 0.000175. Its range excludes zero within this conditional calculation. The gain is much smaller than its 1.3235% comparison with the unattenuated exact parent. The distinction matters because crediting the entire parent comparison to unrestricted recalibration would overlook the gain already obtained by scalar attenuation.

CTG and Arrhythmia full-training mean changes favor the selected scalar procedure, but their ranges include zero. Diabetes has a small favorable full-training mean difference with a range including zero. SMART development also has a small uncertain full-training increment. These results do not establish equivalence or support selecting a different winner for each task after inspecting these outcomes.

## Training amount changes the result

Under half training, free-head BCE is 15.415% higher than the selected scalar profile on Arrhythmia, with a range of [9.034, 22.123]%. It is also 11.703% higher than the unattenuated exact parent. The paired change in its selected-scalar contrast from full to half training is +14.270 percentage points [6.792, 21.926]. This is a direct paired comparison, rather than an inference from comparing two separate ranges.

SMART development moves from a free-head difference of −0.080% against selected scalar under full training to +0.645% under half training. Its paired half-minus-full effect is +0.725 percentage points [0.383, 1.087]. Diabetes moves from −0.023% to +0.051%, with a small paired effect of +0.074 percentage points [0.015, 0.133]. CTG's paired effect is uncertain. The four tasks therefore do not support a universal training-size law.

These are model-development findings on the fixed evaluations. The Arrhythmia half-training degradation also appears in Brier score, AP and AUROC, so it is not confined to one probability-loss definition. Its differences against selected scalar are +0.007980 Brier, −0.014645 AP and −0.016214 AUROC, with the corresponding conditional ranges excluding zero. The partial-AUROC range includes zero. All secondary metrics and all policy results remain in the complete tables.

## Separately trained alternatives still matter

| Full-training evaluation | Free vs additive, % | Free vs HGB ranking, % | Free vs HGB raw-BCE selection, % |
|---|---:|---:|---:|
| SMART geographic | -0.769 [-3.052, +1.640] | -0.925 [-4.769, +2.950] | Not available |
| CTG | -8.994 [-13.658, -4.178] | +14.839 [+7.307, +22.668] | +14.839 [+7.307, +22.668] |
| Arrhythmia | +2.780 [+1.055, +4.664] | +0.237 [-6.808, +7.704] | -1.052 [-8.210, +6.434] |
| Diabetes | -0.564 [-0.822, -0.311] | -1.775 [-2.244, -1.312] | -1.723 [-2.188, -1.262] |
| SMART development | -1.779 [-3.972, +0.409] | -0.416 [-3.634, +2.657] | Not available |

The free head does not establish a clear advantage over the separately fitted additive or HGB controls on SMART. Arrhythmia's full additive model has lower mean BCE than the free head, with a free-minus-additive difference of +2.780% [1.055, 4.664]. Under half training the free head is worse than each tested additive and HGB control. CTG favors HGB over both scalar and free-head versions. Diabetes favors its EBM family over the tested alternatives, while the extra free-head increment against the scalar parent remains uncertain under full training. Thus, an EBM-versus-HGB advantage on Diabetes should not be presented as evidence for the new head.

HGB scope is limited to the recorded recipes and selection criteria. Public HGB_BCE tunes raw BCE before calibration, not final calibrated BCE. SMART full/geographic HGB uses its earlier four-recipe ranking search, and SMART development-half HGB uses the fixed 15-leaf, L2=1 stability recipe. Prior SMART evidence from a wider 24-recipe HGB search remains relevant. None of these comparisons establishes superiority over all boosted-tree approaches.

## Historical selection findings and the half-training exception

All 435 historical mean metrics reproduced exactly. With the new shared reweighting seed, the original full-training scalar gains remain approximately 1.21% on SMART geographic records and 4.48% on Arrhythmia. CTG and Diabetes retain the unattenuated profile in all full contexts. Additional nesting has no resolved incremental advantage in the full-training primary comparisons.

That last statement must not be extended to every condition. SMART geographic nested and earlier minimum selectors are exactly identical, but the development selectors are not. SMART development half-training nested minimum changes BCE by −0.579% [−0.896, −0.275] against the earlier minimum selector, while remaining +0.543% [0.075, 1.046] worse than GLOBAL. Both comparisons are required to describe the result accurately. Nesting also changes inner training size while removing an internal label-ancestry path, so its performance difference does not isolate either mechanism causally.

## Failure diagnosis and numerical controls

No demonstrated analysis defect explains the weak or adverse free-head results. The evidence for that conclusion is specific:

- All 2,013 producer heads meet the recorded numerical criteria. In all 915 context-by-exact-alpha comparisons, the free head has no greater smoothed training objective than the restricted head. The largest free-minus-restricted training difference is −5.49e−9.
- Across overall block/training-amount BCE means, exact-versus-clipped controls differ by at most 1.11e−16, and robust clipped-versus-historical scalar controls by at most 3.91e−10. These scales cannot explain the substantive head comparisons.
- The separately retained exact-logit BCE sensitivity changes the corresponding overall probability-BCE means by at most 5.81e−12, including the adverse Arrhythmia half condition. Saturation or the clipping convention therefore does not account for that observed loss increase.
- Source mappings, keyed joins, full/half evaluation membership, all cell metrics and the summary arithmetic were checked separately. Every primary comparison is retained, regardless of its direction.

Coefficient behavior supplies a diagnostic description, not a proven causal explanation. All free main coefficients are positive. The interaction coefficient is negative in 9/15 Arrhythmia full contexts and 21/30 half contexts. Half-context raw interaction coefficients range from −2.689 to 10.673. Standardized design conditioning is finite and moderate, but that does not prove coefficient stability across samples. The observations are consistent with additional estimation freedom generalizing poorly in this setting. They do not identify a single cause or justify a post hoc sign constraint as an already validated improvement.

The producer's 138 first export attempts failed before model loading because of an event-logging argument collision. The retained patch corrected that collision and strengthened export-code authentication without changing heads or cutoffs. The package has 138 completed scientific parent scoring passes, four identical reload checks and 45 cached development contexts. Failed attempts are not successful inference passes. The separate original Diabetes numerical-gate failure and A2 sensitivity remain labeled and preserved.

## What the paper contributes

The strongest contribution is a controlled empirical comparison of restrictions on post-fit EBM interaction weighting after calibration. Three results make it useful to a reader developing such a model:

1. Scalar attenuation can reduce the loss of a calibrated interaction parent on the evaluated SMART and Arrhythmia tasks.
2. A direct unrestricted component head answers the natural alternative of learning both weights. It adds a small geographic SMART increment, but does not consistently improve on selected scalar attenuation and substantially worsens reduced-training Arrhythmia predictions.
3. Separately trained alternatives and shared-profile selector comparisons show why parent-model improvement, model choice and additional selection are different questions. The half-training nesting exception is part of this evidence, rather than an inconvenient result to omit.

Ordinary logistic recalibration, post-fit term editing and the possibility of small-sample shrinkage failure are established. The closest-work assessment remains in `docs/paper/CONTRIBUTION_ASSESSMENT_2026-12-05.md`. The new contribution is the controlled evidence and reproducible comparisons for this defined procedure, not invention of the free head or discovery of bias–variance tradeoffs. No exact literature-priority claim is made.

The clinical connection is the quality of probability prediction in the included tasks, including OMI from released ECG measurements. The study did not test treatment outcomes, referral savings, home ECG use or clinical deployment. CTG, Arrhythmia and Diabetes are different tasks, not independent OMI validations. Only Diabetes has the patient identifiers used for grouping, so the other sample sizes must remain record counts.

## Two-pass verification and disposition

The first pass froze configuration, code and sources at analysis commit `2afd0ab`, after 98 passing focused tests and before the new outcome joins. The second pass used separate agent contexts for methods/provenance and numerical reconstruction. See `INDEPENDENT_METHODS_REVIEW.md` and `INDEPENDENT_NUMERICAL_REVIEW.md` for exact coverage and remaining limits. These are separate computational reviews, not independent human review or clinical replication.

The numerical reviewer imports no production analysis code. It reconstructs the source mappings, all cell metrics, every saved-point summary, every registered contrast and percentile range, all 10,000 row-weight stream bytes, and additional primary-arm weighted draws beyond the production checks. The primary bootstrap engine's first three draw checks and the second implementation's later draw checks are distinct. Neither is misrepresented as a second full recomputation of every metric at all 10,000 draws.

The retained verifier correction concerns floating-point signs in nearly zero secondary differences. It did not change production outputs. Three Arrhythmia half/HGB PPV draws are correctly undefined because no records receive a positive weighted flag. They remain missing and leave 9,997 valid draws. Tiny numerical-control signs do not constitute scientific wins.

All five numerical reviews are complete. The final completion record binds the reviewed tables, figures and supporting records. No further model fitting is needed to answer its question. I recommend proceeding with the accurately scoped conference manuscript and human coauthor revision. A constrained or penalized component head would be a new exploratory study requiring its own specification and evaluation logic, not a repair mandated by the present evidence. No new Claude model-computation assignment is issued by this decision.
