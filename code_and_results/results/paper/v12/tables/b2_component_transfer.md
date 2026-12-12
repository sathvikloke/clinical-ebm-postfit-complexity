# B2. Component-scale transfer in two named Arrhythmia half contexts

| Context | Role | Component | OOF (training) SD | Final-parent evaluation SD | SD ratio | Fraction above training q99 | FREE_MI - scalar BCE |
|---|---|---|---|---|---|---|---|
| arrhythmia/half/r2028/f3/h1 | worst_context_selected_post_hoc | I | 0.055618 | 1.123020 | 20.192 | 0.3488 | +1.908127 |
| arrhythmia/half/r2028/f3/h1 | worst_context_selected_post_hoc | M | 1.586994 | 2.341037 | 1.475 | 0.0581 | +1.908127 |
| arrhythmia/half/r2028/f3/h1 | worst_context_selected_post_hoc | z | 1.607433 | 3.232533 | 2.011 | 0.1163 | +1.908127 |
| arrhythmia/half/r2027/f0/h1 | favorable_counterexample | I | 0.423491 | 1.835390 | 4.334 | 0.2558 | -0.072064 |
| arrhythmia/half/r2027/f0/h1 | favorable_counterexample | M | 1.772420 | 1.548365 | 0.874 | 0.0116 | -0.072064 |
| arrhythmia/half/r2027/f0/h1 | favorable_counterexample | z | 2.060138 | 3.060959 | 1.486 | 0.0465 | -0.072064 |

M = main component (parent intercept included), I = pair-interaction component, z = parent logit. The training SD is computed on the head's OOF fitting inputs; the evaluation SD on final-parent evaluation inputs. The ratio combines different upstream fitted models and different record sets, and its large value partly reflects a small denominator; it is not a validated causal mechanism, a covariate-shift test or an acceptance threshold. The favorable counterexample has a ratio of 4.334 with lower FREE_MI loss.
