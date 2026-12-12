# Interpretation of the historical-v9 D1 diagnostics

This report interprets the completed D1 diagnostic exports for the historical unpenalized two-component head. It does not inspect or compare new ridge predictions. The clearest additional finding is that Arrhythmia's aggregate half-training deterioration is uneven across fitted contexts and records. The largest adverse context combines a much wider evaluated interaction-score distribution with confidently wrong probabilities. These observations explain the composition and algebraic amplification of the observed loss; they do not establish the causal origin of the score-distribution change or a general rule for selecting a head.

## Scope, evidence and aggregation

The evidence is the aggregate CSVs under `docs/results/manuscript_strengthening_v10/diagnostics/`, the existing v9 coefficient/alias tables cited below, the current manuscript and the previously completed v9 analysis. No individual prediction or outcome file was opened for this interpretation. Computation here was limited to filtering, summing, taking medians/ranges and other stated arithmetic on saved aggregate rows. No fits, inference, resampling, hypothesis tests, new-ridge outcome access or manuscript edits were performed.

The D1 lane receipt at `artifacts/manuscript_strengthening/v10/diagnostics/LANE_RECEIPT.json` records complete coverage of 183 contexts, zero fitting/inference/new resampling/new-ridge outcome joins, and successful historical arithmetic reconciliation. Its diagnostic freeze is `d6b79eecd3b9e936c707d7c697adb19359e301380555c4de45a0d2f9581c7c00`. The stored checker shares source readers and numerical libraries, so it is not wholly independent end-to-end validation. These receipts were inspected, not rerun by this interpretation task.

All contrasts below are **FREE_MI minus the inherited selected exact scalar**: `EXACT_NEST_CAL_MIN` for both SMART evaluations and `EXACT_NEST_CAL_PAIRED` for the public tasks. Positive BCE differences favor the scalar reference. This is distinct from the original historical scalar-versus-parent comparison and from choosing among additive/HGB predictors.

For a context c, D_c is its mean paired record loss difference. Full and half families average contexts with weights 1/(R F H), where R=3 repeats, F=5 folds and H=1 full or H=2 complementary halves. SMART geographic has F=H=1. Half-model metrics are averaged within fold, then folds, then repeats; probabilities are not ensembled. Relative changes divide the aggregate difference by the aggregate reference loss. Record concentration collapses repeated evaluations to canonical records. Repeated scores and complementary-half evaluations do not increase cohort size. The exported `records_evaluated` field counts record-evaluation occurrences, not unique people.

Exact source keys for all tables in this report are specified in the source ledger at the end. Rounded values are for readability; source CSVs retain full precision.

## The complete direction of the comparisons

| Evaluation | Training | Free − selected BCE | Relative change, % | Non-event contribution E0 | Event contribution E1 | Top nominal 5% share of positive excess mass |
|---|---|---:|---:|---:|---:|---:|
| SMART geographic | Full | −0.000175014 | −0.111539 | −0.000414033 | +0.000239018 | 71.76% |
| CTG | Full | +0.000621673 | +0.514450 | −0.000637685 | +0.001259358 | 75.64% |
| CTG | Half | +0.000390779 | +0.276927 | +0.000852171 | −0.000461392 | 61.12% |
| Arrhythmia | Full | +0.004715128 | +1.145216 | +0.003302661 | +0.001412466 | 43.57% |
| Arrhythmia | Half | +0.081484263 | +15.415237 | +0.023771157 | +0.057713106 | 47.93% |
| Diabetes | Full | −0.000067877 | −0.023053 | −0.000197674 | +0.000129797 | 56.79% |
| Diabetes | Half | +0.000151713 | +0.051195 | +0.000502428 | −0.000350715 | 46.97% |
| SMART development | Full | −0.000099964 | −0.079540 | +0.000157392 | −0.000257355 | 71.24% |
| SMART development | Half | +0.000861086 | +0.645025 | +0.001304423 | −0.000443338 | 55.27% |

Sources: D1-1, D1-2 and D1-3. E0 and E1 use the original context/record weights and sum to the overall BCE contrast; they are not unweighted class means. Top fractions use ceil(0.05 times unique records), so the actual selected fraction can exceed 5% slightly. These concentration percentages concern positive loss differences only, even when the net comparison favors the free head.

These rows show why neither a uniform harm story nor a uniform benefit story is appropriate. SMART geographic and full Diabetes have favorable aggregate free-head differences while their event contributions are adverse. Full SMART development has the opposite class pattern: event improvement outweighs a non-event increase. Half SMART development remains favorable on the event contribution while its larger non-event increase makes the overall contrast adverse. CTG and Diabetes switch the class contributing improvement between full and half training. Arrhythmia is distinctive here because both classes contribute adverse net differences in both families, with a much larger event contribution under half training. These are descriptive decompositions, not subgroup treatment effects or separately tested subgroup claims.

The existing v9 conditional ranges remain the uncertainty statement for the original contrasts. In `loss_family.csv`, the Arrhythmia half absolute range is [0.047678807, 0.116299731]; SMART development half is [0.000494379, 0.001224545]; SMART geographic full is [−0.000314196, −0.000035817]. The other six family ranges include zero. These are copied pointwise evaluation-record sensitivity ranges conditional on the saved models, splits and choices, not intervals for the full training procedure or fresh confirmatory evidence. No uncertainty interval was newly calculated for concentration, class contributions or score-transfer descriptions. [D1-1]

## Arrhythmia: repeat heterogeneity and one dominant context

The full scalar/free BCE means are 0.411723708/0.416438835; the half means are 0.528595572/0.610079835. Thus the adverse contrast grows from +0.004715128 to +0.081484263, a paired half-minus-full absolute change of +0.076769135. Its relative contrast changes by +14.270021 percentage points. These describe the whole evaluated procedures at two training amounts, including upstream fitting, head calibration and scalar selection. [D1-1, D1-4]

| Repeat | Full BCE difference | Half BCE difference | Half relative difference |
|---|---:|---:|---:|
| 2027 | −0.005488225 | −0.009328796 | −1.849489% |
| 2028 | +0.008978271 | +0.191040189 | +35.853287% |
| 2029 | +0.010655337 | +0.062741395 | +11.437692% |

Source: D1-5, Arrhythmia rows. The aggregate deterioration is not deterioration in every repeat. Nor is it uniform across half contexts: 15 of the 30 half-context differences are positive and 15 negative; their median is −0.000013214. Full contexts contain nine positive and six negative differences. These sign counts/median are arithmetic over D1-6 `d_mean`, not independent-replicate statistics.

The largest adverse context is `arrhythmia/half/r2028/f3/h1`: free BCE 2.419481815 versus scalar BCE 0.511354859, difference +1.908126957 across 86 evaluation records. Its contribution at the original weight 1/30 is +0.063604232, leaving +0.017880031 from the other contexts at their original weights. The first quantity is approximately 78.06% of the aggregate *signed net* increase. This is explicitly signed accounting, not a positive-mass concentration percentage, an exclusion analysis, or a recomputed performance estimate after deleting a context. All contexts remain in the result. In this same context, 25 records have adverse paired differences and 61 favorable differences: fewer records with larger adverse losses can outweigh more records with improvements. [D1-6; contribution arithmetic uses `pooled_context_weight*d_mean`, then subtraction from D1-1]

This context is highlighted because its observed loss difference is the largest. Its subsequent detailed description is an exploratory case explanation, not an independently selected mechanistic confirmation.

## Arrhythmia: what loss concentration and class contributions mean

For record i, D1 accumulates positive paired-loss mass P_i and improvement mass N_i across its evaluations using the original weights. The aggregate contrast is D=sum(P_i)−sum(N_i). Half-training positive mass is 0.171632900 and improvement mass is 0.090148637, producing net +0.081484263. Full-training values are 0.038417385 and 0.033702257, producing +0.004715128. The half result therefore includes substantial improvements as well as excess loss. [D1-3]

| Arrhythmia half subset, ranked by P_i | Share of 430 records | Share of positive mass P | Signed contribution of those records |
|---|---:|---:|---:|
| Top 5 | 1.163% | 18.817% | +0.027783336 |
| Top 22 | 5.116% | 47.933% | +0.074263154 |
| Top 43 | 10.000% | 60.551% | +0.088527934 |
| Top 86 | 20.000% | 76.101% | +0.107706713 |

Source: D1-3, `block=arrhythmia,family=half,scope=pooled_repeats`, q=.01/.05/.10/.20. The signed contribution can exceed the total net contrast because other records provide offsetting improvements. It must not be reported as a fraction of positive mass or as the number of records that “caused” the result. Positive excess mass is not confined to these subsets: 412 records have some positive mass, 425 some improvement mass, and 407 both across the repeated/half evaluations. These overlapping counts concern different fitted predictions for the same records; they are not contradictory classifications. [D1-3]

Concentration varies across repeats too. For half training, the top 22 records hold 39.61%, 77.46% and 42.47% of positive mass in repeats 2027, 2028 and 2029 respectively. The repeated appearance of record-level cancellation cautions against labeling a fixed subgroup as intrinsically difficult without further evidence. The pooled result does not establish that the same records dominate every fitted model. [D1-3, `scope=repeat,q=.05`]

The half-training non-event contribution is +0.023771157 and event contribution +0.057713106. Their class weights are 0.569767442 and 0.430232558. Dividing each contribution by its own class weight yields conditional class BCE differences +0.041720806 and +0.134143976 respectively. Both directions are adverse; the event increase is larger even after accounting for class size. These are weighted loss descriptions, not clinical cost weights or evidence that a particular referral policy harmed patients. [D1-2]

Concentration itself is not a unique diagnostic signature of failure: SMART geographic's aggregate free-head difference is favorable while its top nominal 5% accounts for 71.76% of positive excess mass. It would be misleading to use “high concentration” alone as a prospective rule for rejecting a head. [D1-1, D1-3]

## The dominant context combines score-scale expansion with confidently wrong predictions

For `arrhythmia/half/r2028/f3/h1`, the training-OOF pair component has SD 0.055617887 and the final-parent evaluation pair component has SD 1.123020112, an evaluation/train ratio of 20.191707. The OOF 1st–99th percentile interval is [−0.131290676, 0.152276887]. Of 86 evaluation records, 49 fall below this interval and 30 above it: 79/86, or 91.86%, outside. For comparison, the main-component SD ratio in this same context is 1.475139 and the total native-score ratio 2.010991. [D1-7, exact context and component M/I/z]

The saved free head has raw pair slope 10.673173368, but its standardized OOF pair slope is 0.593619356. The large raw coefficient should therefore not, by itself, be called extreme estimation instability: it is expressed per unit of a component that was narrow on its fitting panel. Applying that same coefficient to a much wider pair-score distribution amplifies the pair term in evaluated logits. The raw main slope is 0.530781710 and intercept −0.161041854. This is a description of the fixed affine mapping and observed score scales, not a refit or causal experiment. [V9-1]

Crucially, this context's inherited selected alpha is **1**, mapped to `EXACT_A100`. The comparison's large local difference therefore does not demonstrate that removing/attenuating the pair contribution rescued this context. The scalar restriction ties the relative component weights together while its calibration estimates overall slope/intercept. The evidence concerns that restriction versus independently estimated weights. [V9-2]

The evaluated free-head probabilities are sharply polarized: non-events have maximum probability 0.9999999953, while events have minimum probability approximately 3.645e−10. At confidence threshold .99, the free head has five confidently wrong non-events and eleven confidently wrong events, 16/86 total; the scalar reference has none. At .90, the corresponding totals are 20/86 versus 3/86. “Confidently wrong” here uses the frozen diagnostic definition p>=tau for y=0 or p<=1−tau for y=1; it is not the study's clinical policy cutoff. [D1-8, D1-9]

Neither head has probabilities equal to 0/1 or outside the BCE clipping bounds in this context. Thus an absence of literal saturation does not imply an absence of extreme confident errors. The predicted probabilities remain inside the numerical bounds while wrong predictions can still receive large finite BCE penalties. These class-level extremes and error counts characterize the observed loss; they do not establish an entire calibration curve or the exact fraction of BCE contributed by the threshold-defined errors. [D1-8]

Across all Arrhythmia contexts, the fixed-weight .99 confident-error rates are 0.233% free versus 0.155% scalar under full training, and 1.085% versus 0.388% under half training. These are equal-context means of `rate_all_records`, preserving the original aggregation. The corresponding totals—three versus two full, twenty-eight versus ten half—are repeated record-prediction occurrences, not unique people. At .90 the full rates are 2.636% versus 2.481%, and half 3.643% versus 2.403%. This is consistent with a broader increase in confidently wrong predictions under the evaluated half-training procedure, with an especially conspicuous contribution from the dominant context. [D1-9; explicit aggregate arithmetic over block/family/arm/tau]

## Score transfer is heterogeneous and is not a selection guarantee

The pair-component evaluation/train SD ratios below summarize **context-level ratios**, not pooled score distributions. Medians and ranges are computed over all saved contexts within the indicated block/family. [D1-7, `component=I`]

| Evaluation | Full median [minimum, maximum] | Half median [minimum, maximum] |
|---|---:|---:|
| SMART geographic | 1.193 [1.183, 1.237] | Not evaluated |
| CTG | 0.930 [0.331, 1.407] | 0.921 [0.323, 2.751] |
| Arrhythmia | 0.922 [0.360, 3.051] | 1.088 [0.013, 20.192] |
| Diabetes | 0.863 [0.613, 1.333] | 0.973 [0.446, 2.092] |
| SMART development | 0.988 [0.671, 2.052] | 0.840 [0.277, 1.566] |

The median Arrhythmia half ratio is close to one; the 20-fold expansion is not typical of every half context. A counterexample also limits a simple explanation: `arrhythmia/half/r2027/f0/h1` has a pair-score SD ratio of 4.333956 but a favorable free-minus-scalar BCE difference −0.072064354. Hence a wider evaluated pair component is not sufficient, by itself, to predict adverse loss. Conversely, the smaller aggregate adverse change on half SMART development occurs without the extreme pair expansion seen in the dominant Arrhythmia context. [D1-7, D1-6, D1-1]

OOF scores and final-parent scores come from different fitted upstream models and are evaluated on different record sets. Training-size effects, early stopping, component-function differences, sampling/composition and head estimation remain entangled. This report does not identify which explains the upstream scale change, nor does it establish an evaluation-data threshold for selecting or repairing a head. Selecting a guardrail using these examined evaluation outputs would be another exploratory development step requiring its own honest evaluation.

The existing finite/moderate standardized-design condition ranges—Arrhythmia 1.368–2.334 full and 1.445–2.337 half—address numerical conditioning of the fitting design. They do not certify that component scale transfers to final-parent evaluation scores, and they do not prove stability across training samples. Numerical conditioning and score transfer answer different questions. [V9-3]

## Reader-useful conclusions within the evidence

1. The reduced-training Arrhythmia comparison is a mixture of favorable and adverse fitted contexts, with a large adverse contribution from one context. Report this heterogeneity alongside the retained aggregate result.
2. Loss concentration requires both positive and improvement mass. “The top records account for most of the loss increase” is ambiguous unless its denominator and cancellation are stated.
3. The dominant context supplies a concrete warning about applying a component head fitted on OOF scores to final-parent component scores with different scale. The fixed coefficient mapping and confident errors make the observation interpretable; they do not prove why that discrepancy arose or validate a universal guardrail.
4. The local scalar reference retained alpha one. The evidence therefore distinguishes restricting relative weighting from simply deleting interactions.
5. Aggregate BCE gains can mask opposing event/non-event contributions. These decompositions improve methodological interpretation but do not establish clinical utility, subgroup fairness or patient outcomes.

All outcomes were previously examined, and the diagnostics condition on saved models, partitions, choices and the project's development history. No records or contexts should be dropped on the basis of these descriptions. No conclusion about the newly regularized head belongs in this report; that remains a separately frozen Codex analysis.

## Exact source ledger

All D1 CSV paths below are relative to `docs/results/manuscript_strengthening_v10/diagnostics/`. Their `definition_version` is `v10_d1_2026_12_06_a` and their `d1_f0_sha256` matches the freeze stated above. Dataset/family labels in the text map to `block`/`family` without pooling blocks.

| ID | File and exact row selectors | Quantities used |
|---|---|---|
| D1-1 | `loss_family.csv`; `scope=pooled_repeats`, named block/family | `candidate_bce`, `reference_bce`, `contrast_D`, `relative_percent`, copied `v9_ci_*` |
| D1-2 | `loss_by_class.csv`; `scope=pooled_repeats`, named block/family, `class=0` or `1` | `W_y`, `E_y`, `conditional_contrast`; class contributions retain the original weighting |
| D1-3 | `loss_concentration.csv`; named block/family, `scope=pooled_repeats` and q=.01/.05/.10/.20; named repeats use `scope=repeat` | `P`, `N`, `D`, `n_records`, `records_positive`, `records_negative`, `records_both`, `k`, `k_fraction`, `concentration_share`, `top_signed_D` |
| D1-4 | `loss_half_minus_full.csv`; `block=arrhythmia`, `scale=absolute` or `relative_percent` | `half_effect`, `full_effect`, `half_minus_full` |
| D1-5 | `loss_repeat.csv`; `block=arrhythmia`, family full/half, repeat 2027/2028/2029 | `contrast_D`, `relative_percent` |
| D1-6 | `loss_context.csv`; explicit `context` strings in the text; sign/median summaries filter `block=arrhythmia,family=full` or `half` | `n`, `candidate_bce`, `reference_bce`, `d_mean`, `positive_d`, `negative_d`, `pooled_context_weight` |
| D1-7 | `component_transfer.csv`; explicit context/component or named block/family with `component=I` | `train_sd`, `evaluation_sd`, `sd_ratio`, `train_q01`, `train_q99`, `evaluation_below_train_q01`, `evaluation_above_train_q99`, `n_evaluation`; table uses min/median/max of saved `sd_ratio` |
| D1-8 | `probability_distributions.csv`; `context=arrhythmia/half/r2028/f3/h1`, arm FREE_MI/EXACT_NEST_CAL_PAIRED, class 0/1/all | `minimum`, `maximum`, `exact_zero`, `exact_one`, `below_clip`, `above_clip` |
| D1-9 | `confident_errors.csv`; explicit dominant context or all `block=arrhythmia`, with named family/arm/tau | Class and total confident-error counts, `n`, `rate_all_records`; aggregate rates are equal means over the full selected context set |
| V9-1 | `docs/results/two_component_analysis_v9/tables/coefficients_by_context.csv`; `context=arrhythmia/half/r2028/f3/h1,profile=FREE_MI`, named raw/standardized scale and term | `coefficient` |
| V9-2 | `docs/results/two_component_calibration_v9/alias_references.csv`; `context_id=arrhythmia/half/r2028/f3/h1,arm=NEST_CAL_PAIRED,alias_kind=INHERITED_SELECTOR_CHOICE,v9_profile=EXACT_A100` | `historical_alpha=1.0`, exact-profile identity |
| V9-3 | `docs/results/two_component_analysis_v9/tables/conditioning_summary.csv`; multiheader index `block=arrhythmia,lane=full/half,profile=FREE_MI` | `condition` minimum/maximum |

Interpretation status: completed for historical-v9 D1 diagnostics only. New-ridge inference, manuscript integration, clinical implications and human approval remain outside this document.
