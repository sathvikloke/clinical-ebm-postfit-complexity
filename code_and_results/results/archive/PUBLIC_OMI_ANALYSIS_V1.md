# Public OMI analysis: the proposed full method does not beat the frozen comparator

**Decision, 2026-11-18:** the current M_FULL superiority claim is contradicted by the prespecified internal evaluation. Keep the completed results and the stronger auxiliary-STEMI baseline; do not present M_FULL as a successful positive contribution or begin a manuscript around that claim. A narrow controlled interaction is supported, but it does not rescue the overall performance claim. A bounded development follow-up can test whether the pair loss adds anything to auxiliary supervision; any such follow-up is exploratory after this outcome exposure.

Codex implemented and executed the complete final analysis on all 81 frozen exports from the 117-fit public program. This report concerns actual saved predictions and labels, not synthetic model results. The primary population is **3,404 representative patients, with 219 OMI-positive patients**, evaluated with three frozen fitted seeds. There is one source cohort; timing windows, training fractions, seeds and input resolutions are not external datasets.

**Revalidated November 22, 2026:** an independent calculation reproduced all five main representative-population metrics for every exported cell and reconstructed all 396 contrast distributions from the saved cell bootstrap blocks. The scientific decision is unchanged. The dated delivery supplement supplies complete metadata, evidence selectors, clinical interpretation and corrected display figures; it does not replace the November 18 freeze or create a new unseen test set. See [completion and reproduction receipt](PUBLIC_OMI_COMPLETION_2026-11-22.md).

## Primary answer

The primary estimate is the mean of the three within-seed differences in standardized partial AUROC at FPR≤0.10. B* was fixed as C_AUX_STEMI by validation AP before final outcome evaluation.

| Procedure | Mean standardized partial AUROC | Mean full AUROC | Mean average precision |
|---|---:|---:|---:|
| Plain BCE | 0.701490 | 0.867707 | 0.382311 |
| Frozen auxiliary-STEMI baseline | **0.715807** | **0.883874** | **0.426599** |
| Proposed M_FULL | 0.699907 | 0.866577 | 0.391885 |

**M_FULL minus B*: −0.0158998; paired 95% bootstrap interval [−0.0284330, −0.0035187].** All three seed differences are negative: −0.0062176, −0.0207768 and −0.0207051. This interval favors the frozen comparator under the stated conditional analysis. M_FULL also does not demonstrate a partial-AUROC improvement over plain BCE: −0.0015833, interval [−0.0134311, 0.0102660]. That latter interval does not prove equality. The latter display rounding was corrected on November 22 from the unchanged full-precision table.

Uncertainty uses 10,000 paired OMI-stratified patient draws shared across all models and seeds. It is conditional on the three fitted models and the observed class prevalence, and does not include retraining, selection, site transport or prevalence uncertainty. The locked cohort has now informed scientific decisions; it cannot be treated as unseen confirmation for adaptations motivated by these results.

The full competitive table is retained, including favorable and unfavorable comparisons. The clearest positive M_FULL comparison is against C_MATCHED_BCE, +0.051393, descriptive interval [0.035150, 0.067810]. That sampling/exposure control is substantially weaker than the stronger evaluated alternatives. Beating it does not establish the intended incremental benefit.

## Clinical operating points and probability quality

At each model's own frozen validation-specificity cutoff, mean OMI sensitivity is **61.04% for M_FULL versus 65.45% for B***. The paired difference is −4.414 percentage points, interval [−7.610, −1.370]. Observed locked specificity is 90.41% versus 89.99%, respectively. This is a comparison of validation-fixed policies, not sensitivity at exactly equal test specificity.

At a fixed global top-10% workload, sensitivity is 55.25% versus 55.71%; the difference interval includes zero. At top-20%, sensitivity is 73.97% versus 76.71%; its interval also includes zero. These retrospective capacity scenarios do not establish a preferred clinical referral policy, reduced procedures, home-device use, or improved patient outcomes.

Overall probability quality also favors the comparator: Brier difference +0.002875 [0.001092, 0.004598] and BCE difference +0.039185 [0.032529, 0.045601], where positive means worse loss for M_FULL. Seed 2028 is especially poor on BCE. We retained it under the frozen seed rule. Some subgroup metrics move differently: within documented STEMI=0, M_FULL has lower Brier score but lower average precision and higher BCE. That mixed probability behavior does not supply an overall superiority claim.

The clinical relevance remains a real question—discriminating the released angiographic occlusion label from ECG—but the proposed training intervention has not improved that task over its strongest selected comparator. The source labels OMI using acute culprit-vessel TIMI 0–1 before PCI and derives STEMI from discharge diagnoses; ECGs can precede angiography by up to seven days. This is an angiography-selected retrospective population. [Source methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC13347058/)

The [clinical-relevance table](PUBLIC_OMI_CLINICAL_RELEVANCE.md) connects each measured result to its possible research use, missing validation and unsupported claims. For the 78 OMI-positive patients with documented STEMI=0, the frozen cutoff detects a mean 33.33 cases with M_FULL versus 37.00 with B*, across the three fitted seeds. Sensitivity is 42.74% versus 47.44%, difference −4.70 percentage points, descriptive interval [−10.13, 0.46]. These fractional counts are means of integer per-seed counts, not fractions of individual patients. The complementary STEMI=1 stratum contains 141 positive patients: sensitivity 71.16% versus 75.41%, difference −4.26 points [−8.16, −0.43]. The policies remain fixed from validation; neither comparison establishes sensitivity at equal subgroup specificity.

## What the controls show

| Question | Observed result | Interpretation |
|---|---|---|
| E2: does conditioned negative selection help with random positives? | −0.017482; family-adjusted interval [−0.032230, −0.002857] | Harm in that fixed setting. |
| E2: do cross-STEMI positives help with conditioned negatives? | +0.015863; family-adjusted interval [0.002579, 0.029641] | Supported component effect within this setting. |
| E2: component interaction | +0.024156; family-adjusted interval [0.004165, 0.044274] | The components interact on this metric scale. |
| E3: real assignment versus mean of two shuffles | −0.005147; family-adjusted interval [−0.015512, 0.005015] | No demonstrated real-assignment advantage under these controls. |
| E5: M−B* at 25% training patients | −0.013522; family-adjusted interval [−0.031291, 0.004061] | No demonstrated data-efficiency advantage. |
| E5: M−B* at 50% training patients | −0.024514; family-adjusted interval [−0.046503, −0.001481] | Comparator favored. |
| E6: M−B* at native 500 Hz | −0.013937; descriptive interval [−0.028691, 0.000523] | No demonstrated native-resolution advantage. |
| E6: change in M−B* from 250 to 500 Hz | +0.001963; interval [−0.012979, 0.017622] | No demonstrated differential resolution benefit. |

E2's positive interaction must be interpreted with the arm means: F00=0.696981 and F11=0.695362. It shows that the combination mitigates adverse isolated effects in this fixed setting; it does not show that F11 exceeds F00 or the independently tuned auxiliary baseline. E2/E3 use 1,122 updates and shared support, so they answer different questions from independently tuned E1 methods.

All E2/E3 fits and reduced-budget M_FULL fits report full pair-anchor support and four negatives per anchor. Missing pair support is not an established explanation for the unsuccessful primary result. Approximately 89.3% of assignments remain unchanged globally in E3's within-OMI shuffles because the label combinations are imbalanced. These are the specified controls, but they are not wholesale label replacement or a sufficiently large permutation distribution for an exact randomization test.

Reduced-budget subsets contain 5,951 and 2,972 training patients. At native resolution, kernels remain fixed in samples, so physical receptive-field duration changes alongside sampling frequency. The E6 result is an input-and-effective-scale sensitivity, not an isolated causal sampling-rate effect.

## Timing, repeated records and subgroups

M−B* partial-AUROC remains negative in the six-hour representative subset: −0.023247 [−0.045912, −0.000891], N=744 with 87 events; and the twenty-four-hour subset: −0.023166 [−0.039297, −0.007412], N=1,499 with 151 events. These are descriptive, overlapping sensitivity populations.

The all-record result is −0.015695 [−0.028728, −0.003431], from 3,575 records belonging to 3,404 patients. Its point estimate is record-weighted and its uncertainty resamples complete patient clusters. Repeated ECGs do not inflate independent sample size.

We completed the declared STEMI, age, recorded-gender, paced, VF/VT and prior-PCI analyses. Seventeen of eighteen populations met the declared minimum event/non-event rule for intervals. Paced=1 contains 65 patients but only two events, so it remains descriptive. STEMI=0 contains 78 OMI-positive patients; its partial-AUROC difference is −0.019135 [−0.039001, 0.000107]. No claim of benefit in this motivating subgroup is supported. Full tables retain all categories rather than selecting favorable results.

## Computational value and novelty

The simpler auxiliary-STEMI procedure is a useful baseline to preserve. An explicitly exploratory post-primary baseline contrast gives AUX−BCE partial-AUROC +0.014316 [0.002153, 0.026797] and AP +0.044289 [0.018237, 0.071153]. Those are positive measured findings about an established baseline, not proof that our proposed method is novel or successful.

The inference graph is identical across BCE, AUX and M_FULL: an ECG-only path with 2,655,361 parameters. Auxiliary and projector branches are training-only. Inference latency was not measured. Recorded total fit-wall durations sum to 83.742 hours; contention, recovery and allocator changes prevent interpreting this sum or cross-method wall times as clean hardware-efficiency benchmarks. See the [cost and support report](PUBLIC_OMI_COMPUTE_COST.md).

The pairing principle has close prior art in [Correct-N-Contrast](https://proceedings.mlr.press/v162/zhang22z.html). The potential distinction here is the use of documented STEMI and the controlled OMI evaluation. The present results do not establish a superior clinically specific adaptation. The [12-paper focused comparison](PUBLIC_OMI_NOVELTY_CHECK_2026-11-18.md) records actual reading depth; it does not claim that the earlier requested 200-paper review is complete.

## Decision and next action

Do not write a positive M_FULL paper, remove the strong comparator, select the favorable matched-BCE result as the new primary, or relaunch the same recipe with new seeds until a gain appears. Preserve this completed analysis as an adverse result for the original hypothesis.

The smallest defensible computation question is whether adding the pair intervention to the stronger auxiliary-supervision objective supplies incremental **development** value. The original experiment compares these strategies but does not test their combination. A tightly bounded matched comparison is specified separately for Claude, with no new locked inference. It is a diagnostic extension of the research program, not an already established new contribution. A favorable development result would still require a suitable future confirmation plan and a stronger novelty argument.

IEEE BIBM remains the target, but this analysis does not establish a positive BIBM claim or venue readiness. No manuscript was reviewed or drafted and no journal-fit/impact-factor prediction was made. A new project direction remains appropriate if the bounded follow-up is uninformative.

## Reproduction and verification

The local package is `artifacts/public_omi_analysis/v1/`. The numerical tables, 10,000-draw distributions, six PDF/PNG figures, input hashes, frozen plan, first-outcome-opening record and execution events are preserved there. Patient-level files remain ignored by Git. Run the staged `ecg_public_analysis` interface with `configs/public_omi_analysis_v1.json`; existing matching outputs are reused. `scripts/public_omi_analysis_supplement.py` reproduces the two explicitly labeled supplementary contrasts from the same saved paired draws.

The original statistical plan remains immutable. Two November 18 source amendments strengthened completion/provenance validation; a third on November 22 repairs completed-output reuse and preserves historical receipts. None changes estimators, populations, predictions, selection, thresholds or numerical results. Their timing after outcome exposure is explicit. A focused independent review reproduced the primary point estimate, E2 interaction, a confusion matrix, original bootstrap draws and the complete primary interval, and checked all 396 contrast rows and final provenance. See [review scope and evidence](OMI_ANALYSIS_REVIEW.md) and the [expanded November 22 recheck](PUBLIC_OMI_COMPLETION_2026-11-22.md). These are scoped computational checks, not a full independent rerun of training or clinical validation.
