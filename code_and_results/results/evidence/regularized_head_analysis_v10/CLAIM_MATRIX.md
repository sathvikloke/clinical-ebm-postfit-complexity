# Claims after the nested ridge comparison

| Candidate claim | Assessment | Evidence and usable scope |
|---|---|---|
| Training-selected ridge improves SMART geographic probability quality over selected scalar | Supported, small and exploratory | BCE −0.223% [−0.330%, −0.115%]; Brier difference −0.000064 with a favorable conditional range. All historical exposure and fixed-model uncertainty limits apply. |
| The SMART improvement establishes better clinical decisions | Unsupported | All five frozen-policy contrast ranges include zero. No intervention or patient-outcome benefit was tested. |
| Ridge reduces the unrestricted head's half-training Arrhythmia failure | Supported | BCE −3.876% [−5.696%, −1.824%] against FREE_MI. The dominant context improves but remains poor. |
| Ridge makes that head competitive with the selected scalar in half-training Arrhythmia | Contradicted by this comparison | Ridge BCE is +10.941% [5.893%, 16.372%] worse than selected scalar, with adverse Brier/AP/AUROC comparisons. |
| The unrestricted head failed because interaction-score scale transfer changed | Partially supported as description, unestablished as causal explanation | The dominant context combines 20.19-fold interaction-score SD expansion with high-confidence errors. Counterexamples and mixed contexts rule out treating the observation as a universal guardrail. |
| Regularization improves every task | Contradicted | CTG full/half and SMART-development full BCE favor FREE_MI over ridge; Diabetes differences are tiny. |
| A parent-model gain implies superiority over separately fitted alternatives | Contradicted as a general inference | SMART ridge beats GLOBAL but its additive/HGB comparisons have ranges including zero; Arrhythmia additive models outperform ridge. |
| This study invents fitted EBM term editing or regularized calibration | Unsupported | Existing work already covers these ideas. Our current value is the controlled empirical comparison and documented behavior of complete procedures. |
| A nearest-prior-work termwise baseline could materially strengthen the study | Supported as a design judgment, outcome unknown | T1 verified feasible native extraction. One fixed clone-local nonnegative L1 comparator is assigned separately; no results are presumed. |
| We have four independent OMI validations | Contradicted | Four different tasks, with related SMART development/geographic blocks. Public-task evidence is methodological rather than independent OMI validation. |
| The evidence supports a focused empirical methods paper | Reasoned contribution decision | The study distinguishes parent gains, alternative-model competitiveness and the value/cost of added flexibility, with adverse cases retained. Novelty priority, acceptance and oral selection remain unestablished. |

All ranges above are descriptive pointwise group-reweighting ranges conditional on saved models, splits and choices. They are not simultaneous confirmatory intervals. Exact values and full matrices are in `tables/primary.csv`, `tables/relative_bce.csv`, `tables/contrasts.csv` and `tables/policy_contrasts.csv`. The narrative and prior-work comparison are in `CODEX_ANALYSIS.md` and `TERMWISE_DECISION_AND_PRIOR_WORK.md`.
