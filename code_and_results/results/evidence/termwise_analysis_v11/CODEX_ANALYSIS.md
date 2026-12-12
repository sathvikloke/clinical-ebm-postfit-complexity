# Termwise comparison: results and contribution decision

December 6, 2026, America/Chicago. The UTC execution receipts cross into December 7.

## Decision

The completed termwise comparison supports retaining the focused empirical paper about post-fit model choice. It does not support replacing the selected scalar procedure with individual term reweighting. The termwise procedure has higher mean binary cross-entropy (BCE) than both selected scalar attenuation and ridge in all nine evaluated settings. Discrimination and Brier point estimates also favor those two references in every setting.

The useful addition is a direct comparison with a relevant prior approach to editing EBM terms. The paper can now distinguish restricted scalar editing, a free two-component head, a regularized two-component head and individual nonnegative penalized term weights. It can show where an edit improves its parent, whether that improvement survives comparison with separately trained models, and what additional head flexibility contributes. These are comparisons of complete procedures. The termwise fitting ancestry differs from the aggregate heads, so the results do not identify parameter granularity alone as the cause.

No further model campaign is justified by this completed comparison. The next work is to integrate the existing scalar, free-head, ridge and termwise evidence into a compact manuscript and reproducible release. Manuscript v2 predates ridge and termwise and must be revised before it is represented as the current paper.

## What completed

The combined original and V11-R1 package provides all 183 termwise contexts: three SMART geographic fits and 45 contexts each for SMART development, CTG, Arrhythmia and Diabetes. Codex analyzed 2,007 logical method/context cells, including all inherited controls, without model fitting or native inference. The complete matrix contains 18 primary comparisons (36 absolute/relative BCE rows), 88 total candidate/reference comparisons, 440 metric contrast rows and 240 half-minus-full rows. All required descriptive ranges have enough defined draws.

The analysis was fixed before the first new termwise outcome join. The freeze is `82ab54718b49eb36c22b729b8ba40ecf8904ea62228d0c9fea6767562f441708`, with code at `900300e`, 6,807 authenticated source files and 68 passing synthetic tests. Each block uses 10,000 paired unstratified group reweightings. Their row-weight hashes match the historical analysis exactly, allowing unchanged historical draws to be reused.

See [specification](ANALYSIS_SPECIFICATION.md), [complete primary comparisons](tables/primary.csv), [all contrasts](tables/contrasts.csv), [principal results](principal_results.csv) and [comparison figure](primary_comparison.pdf). The separate numerical review and completion receipt accompany this report. Patient-level inputs, predictions and draw arrays remain local.

## Primary findings

The table reports the relative BCE change of termwise reweighting minus the reference. Positive values mean higher loss for termwise reweighting. Brackets are pointwise 95% group-reweighting ranges conditional on the saved models, partitions and choices.

| Evaluation | Termwise BCE | Versus selected scalar, % [range] | Versus ridge, % [range] |
|---|---:|---:|---:|
| SMART geographic, full | 0.161723 | +3.07 [+0.39, +5.99] | +3.30 [+0.64, +6.20] |
| SMART development, full | 0.135398 | +7.73 [+4.63, +11.06] | +7.44 [+4.41, +10.64] |
| SMART development, half | 0.145803 | +9.22 [+6.05, +12.45] | +8.54 [+5.49, +11.52] |
| CTG, full | 0.128437 | +6.28 [+1.48, +11.26] | +5.38 [+0.14, +10.91] |
| CTG, half | 0.157744 | +11.79 [+8.07, +15.68] | +11.24 [+7.03, +15.52] |
| Arrhythmia, full | 0.511210 | +24.16 [+13.38, +37.39] | +23.47 [+12.81, +36.54] |
| Arrhythmia, half | 0.590613 | +11.73 [+5.24, +19.19] | +0.71 [−5.53, +7.58] |
| Diabetes, full | 0.297280 | +0.97 [+0.63, +1.31] | +0.98 [+0.63, +1.34] |
| Diabetes, half | 0.299999 | +1.23 [+0.94, +1.53] | +1.17 [+0.85, +1.49] |

The scalar references are EXACT_NEST_CAL_MIN for SMART and EXACT_NEST_CAL_PAIRED for the three public benchmark tasks. Ridge is RIDGE_MI_NESTED. The Diabetes rows retain the original numerical-gate qualification. Separately named A2 sensitivity controls remain in the complete tables and yield the same displayed comparison against selected scalar.

All nine selected-scalar BCE ranges favor the reference. Eight ridge BCE ranges favor ridge, while Arrhythmia half training includes zero. This is a descriptive pattern across related evaluations, not nine independent confirmations or a multiplicity-adjusted claim.

## Secondary outcomes and contextual controls

Termwise AP, AUROC and standardized partial AUROC are lower than both primary references in every setting, with each corresponding pointwise range on the reference-favorable side. Brier point estimates are also worse in all settings. Its SMART geographic range versus selected scalar includes zero. For example, geographic AP is lower by 0.03665 and AUROC by 0.00930 relative to selected scalar. The results therefore do not support exchanging worse probability loss for a demonstrated discrimination advantage.

There are favorable contextual comparisons, and they are retained. Termwise full-training CTG BCE is 3.77% below the separate additive model, but 6.28% above selected scalar and 21.43% above ranking-selected HGB. Diabetes termwise BCE is 0.80% lower than ranking-selected HGB with full training and 0.53% lower with half training, while remaining worse than GLOBAL, selected scalar and the separate additive model. Arrhythmia half-training loss is 3.19% below the free head, with a range of [−10.33%, +5.02%], while still 11.73% above selected scalar. A favorable comparison with one weaker control is insufficient to establish this candidate as the preferred procedure.

The native-logit sensitivity includes 915 cells and 45 method/setting summaries, including selected-scalar aliases. Termwise native-logit and clipped-probability BCE differ by at most 1.11e−16 across setting means. The maximum across every included method is 5.81e−12. Probability clipping does not account for the observed termwise differences.

## Diagnosis of the failures

Two distinct issues must remain separate. The original SLSQP reference solver failed its mathematical checks despite reporting success. The subsequent fixed TNC references passed all 27 required checks against the unchanged primary heads, with maximum objective discrepancy 2.61e−12 and maximum projected KKT residual 3.88e−9. All five reloads matched exactly. That repair resolved a verification failure. It did not change scientific heads or turn an adverse predictive result into a favorable one.

The present predictive disadvantage survives source, row-key, probability/logit, numerical objective and metric checks. Every primary head passed the original acceptance gates. The selected path indices span 1–20 of the 0–32 grid, so no selected solution sits at either grid boundary. There is no demonstrated implementation defect that justifies rerunning the model campaign or expanding the path to seek a favorable outcome.

The exported fits show substantial sparsity: median active term counts are 47 of 124 in SMART geographic, 40 of 124 in SMART development full training, 20 of 71 in CTG full training, 10 of 329 in Arrhythmia full training and 5 of 97 in Diabetes full training. These counts describe fitted term weights, not distinct biological features, measured latency or validated interpretability. They are compatible with a substantial restriction of the fitted score, but do not prove that sparsity caused the loss increase.

The termwise head fits hard labels on each parent or clone's own training contributions, selects a penalty ratio on held clone folds and refits that ratio locally. The aggregate heads instead use OOF main/pair contributions and smoothed targets. Their comparison includes these intentional differences. Underfitting from shrinkage, score changes between clone and parent, and the different fitting ancestry are plausible hypotheses, not established mechanisms. A future study could separate them using a new protocol and fresh evaluation data. Such a study is not essential to report this completed empirical comparison honestly.

## What the overall paper contributes

The original positive scalar findings remain: historical selected attenuation reduced calibrated parent BCE by 1.21% on SMART geographic records and 4.48% on full-training Arrhythmia. Those improvements do not establish superiority over all separately trained alternatives. Arrhythmia's additive model remains competitive, CTG favors the tested HGB controls, and Diabetes retains the unattenuated interaction parent under full training.

Ridge supplies a small additional SMART geographic improvement: 0.223% lower BCE than selected exact scalar, with a conditional range of [−0.330%, −0.115%]. It also reduces the free head's Arrhythmia half-training loss by 3.876%, yet remains 10.941% worse than selected scalar. The new termwise comparator does not displace these findings and does not supply a better general-purpose method.

The practical contribution is an empirical comparison that prevents three questions from being conflated: whether editing improves an existing interaction model, whether that model competes with a simpler or differently trained predictor, and whether a more elaborate selector or head improves the chosen edit. Shared final profiles support the selector comparison. Exact-score and solver controls support the component-head comparison. Matched full and half training expose consequential changes that a full-training average alone would miss. The termwise extension closes an important related-work comparison.

Researchers developing interpretable clinical risk predictors can use the released comparison structure, code and aggregate results to assess these choices after calibration. The evidence supports testing a small hierarchy of model choices and retaining strong separate baselines. It does not supply a validated automatic rule for choosing the best method on a new task. This is a focused empirical methods contribution, not a new invention of EBM editing or a demonstrated clinical intervention.

## Limits that remain attached to the evidence

All historical outcomes were exposed before these extensions. The resampling ranges condition on the saved development process and exclude retraining uncertainty. SMART development and geographic data are related parts of one study; the three other tasks are not OMI validations. Except for Diabetes, grouping uses identical original predictor vectors rather than verified patient identifiers. The HGB controls use bounded existing searches and do not exhaust stronger tree models.

Preserve the original Diabetes gate-failed run and A2 sensitivity, the v10 reviewer-refit deviation, SMART ancestry evidence gaps and the original failed SLSQP attempts. F0-R1 omitted the corrected synthetic-test receipt even though its recorded time precedes F0, its code hashes match and the final seal binds it. This prevents claiming complete prefreeze receipt binding, but the independent readiness review found no numerical or coverage blocker.

There is no demonstrated treatment benefit, clinical deployment advantage, prospective validation or guaranteed venue outcome. These limits should remain visible without replacing the central presentation of the comparative results.

## Next action

Close the experimental extension. No further Claude training or model inference is requested. Update the manuscript's abstract, methods, principal table, comparison figure and discussion to include ridge and termwise. Remove its now-obsolete statement that term-specific reweighting was not evaluated. Keep the paper centered on the supported model-choice findings, with the complete matrix and qualifications available in the repository. Human rewriting, coauthor verification, final formatting and submission declarations still remain.
