# Final comparison claims

The current contribution is an exploratory empirical comparison of calibrated EBM model choices. The complete v11 comparison closes the last planned model extension. Counts refer to experimental settings, not independent populations.

| Claim | Evidence | Decision and scope |
|---|---|---|
| Scalar attenuation can improve its calibrated interaction parent | Historical full-training SMART geographic BCE −1.21%; Arrhythmia −4.48%, with favorable conditional ranges | Retain these task-specific positive findings. Do not imply gains on every task or superiority over every separately fitted alternative. |
| A regularized two-component head adds a SMART geographic improvement | Ridge versus selected exact scalar BCE −0.223%, range [−0.330%, −0.115%] | Retain as a small probability-loss gain. It does not establish clinical benefit or a generally preferred head. |
| Regularization resolves the free head's reduced-training Arrhythmia problem | Ridge improves versus FREE_MI by 3.876%, but remains 10.941% above selected scalar | Reject “resolves.” Report partial improvement and the remaining disadvantage. |
| Individual nonnegative term weights improve selected scalar or ridge | V11 has higher BCE in all 18 primary point contrasts; 17 adverse pointwise ranges, one including zero | Not supported for this specified adaptation. All four secondary point metrics also favor the primary references. |
| Termwise loses to every control | CTG full favors termwise over additive; Diabetes favors it over tested HGB; Arrhythmia half has a favorable but unresolved BCE point versus FREE_MI | False. Retain contextual gains while showing the stronger controls. |
| Lower loss against FREE_MI makes termwise a useful Arrhythmia rescue | Half-training BCE contrast is unresolved; ranking and Brier worsen; selected scalar remains better | Not supported. Do not substitute the weakest comparator for the primary comparison. |
| The termwise disadvantage is caused by a solver bug or probability clipping | Required independent references pass, primary heads and exports are unchanged, saved-logit sensitivity agrees at floating-point scale | No demonstrated numerical explanation remains. Successful optimization does not itself imply good generalization. |
| More parameters, shrinkage or score transfer caused the disadvantage | Complete procedures differ in fitting ancestry, target smoothing, constraints and penalty as well as parameterization | Causal attribution is unestablished. Present these as hypotheses only. |
| Sparse weights make the method faster or clinically easier to use | Saved fits have fewer active term weights | Active-term counts alone do not establish runtime, memory, clinician usability or biological validity. |
| The paper introduces fitted-term editing | Related work already studies nonnegative penalized EBM term reweighting | Reject novelty of the operation. Credit prior work and describe the declared local-selection adaptation. |
| Readers gain actionable comparative evidence | Matched parent edits, exact/solver controls, full/half training, separate additive/HGB references, nested selectors, free/ridge/termwise heads | Retain as the central empirical contribution. It informs which comparisons to make, rather than providing a validated universal method-selection rule. |
| The study establishes clinical benefit or independent OMI replication | No intervention, prospective benefit study or independent new OMI cohort; four different tasks | Not established. Frame clinical relevance as reliable model development for risk prediction. |

The main question for the manuscript is: **When editing a fitted interpretable interaction model, how much post-fit flexibility improves the resulting predictions, and when is a different predictor the better choice?** The empirical answer is task-dependent. Parent-model gains, gains over competing predictors and gains from a more elaborate head or selector are distinct findings.

No essential comparator gap was identified for this bounded claim. A wider search or new dataset would support a different, broader study. Current remaining work is manuscript integration, reproducible release packaging and human review.
