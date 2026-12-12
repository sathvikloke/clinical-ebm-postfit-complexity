# Frozen termwise outcome analysis

This implements section 16 of the delivered December 6 v11 master without changing its comparisons or estimands. Codex owns these outcome joins and statistics. Claude completed model execution and export. No model fitting, model inference, threshold change or new selection occurs here.

## Inputs and exposure

Use the combined V11-R1 manifest and all 183 row-keyed prediction exports. Preserve 174 original exports by hash and the nine amendment exports. Authenticate the original and amendment seals, F0/F1/F2, selected heads, selected penalties, sidecars and historical source chain. Historical v10 controls and their saved bootstrap arrays are reused unchanged. New draws must reproduce the historical row-weight checksum before any contrast is accepted.

The five blocks are SMART geographic transport (three contexts) and CTG, Arrhythmia, Diabetes and SMART development (45 contexts each). There are nine dataset/training settings and 2,007 logical method/context cells. SMART development and geographic transport are related parts of one clinical study. These are four different prediction tasks, not four independent OMI validations. Historical task outcomes and v9/v10 comparisons were exposed before this extension. The current termwise results are exploratory.

Freeze this specification, configuration, complete analysis code, passing synthetic tests, environment and consumed input hashes before the first new termwise prediction/outcome join. Record that opening time separately for each block. Retain failed attempts and corrections rather than overwriting their evidence.

## Complete comparisons

The candidate is TERMWISE_NNL1_LOCAL. The two primary references in every setting are RIDGE_MI_NESTED and the inherited selected exact scalar: EXACT_NEST_CAL_MIN in SMART and EXACT_NEST_CAL_PAIRED in the three public benchmark tasks. This gives 18 primary comparisons and 36 absolute/relative BCE rows. Contextual references are the available FREE_MI, EXACT_A100, HIST_GLOBAL, separate additive model, available ranking/BCE-selected HGB, historical nested selector and separately named Diabetes A2 companions. The literal per-block arms are inherited from v10. No unavailable HGB control is invented and A2 does not replace original Diabetes results.

There are 88 candidate/reference comparisons and 440 metric contrast rows. Report all directions. More flexible term weights are a complete procedure with different head-fitting ancestry from the OOF aggregate heads, so contrasts do not isolate a causal effect of parameter granularity alone. Termwise EBM editing with nonnegative penalization has prior work and is a comparator here, not an invention claimed by this paper.

## Metrics and aggregation

Primary BCE clips probabilities to [1e-15,1-1e-15]. Absolute effects are candidate minus reference. Relative effects are 100 times the difference of final means divided by the reference mean, not a mean of cell-relative effects. Secondary metrics are standardized partial AUROC at FPR ≤ 0.10, average precision, AUROC and Brier score. Lower BCE/Brier and higher discrimination favor the candidate.

Average the two complementary half-training metrics within each fold, then the five folds within repeat, then repeats 2027, 2028 and 2029 equally. Full training has five folds per repeat. Geographic transport has one cohort per repeat, averaged across the three repeats. Preserve repeat-level values and half-minus-full differences in candidate/reference effects. Do not pool tasks.

Saved native-logit BCE is a separate descriptive sensitivity. Include selected-scalar alias logits as well as termwise, ridge and other selected arms for which native logits are available. Do not derive missing logits by inverting saturated probabilities. No new threshold, policy, decision-curve, clinical-utility or outcome-dependent subgroup analysis is included.

## Conditional uncertainty

Use 10,000 unstratified group multinomial reweightings, seed 20261205 and chunks of 128. Use the inherited globally sorted group universe. The same draw's group multiplicities apply across methods, folds, halves and repeats within a block. Hash C-order little-endian int32 row weights and match the saved v10 checksum. Bootstrap the new candidate once and reuse authenticated historical metric draws.

Report linear 2.5th and 97.5th percentiles with at least 9,900 defined draws. Retain invalid indices and counts, with no redraw, imputation or nanmean. Undefined components propagate through aggregation. These are descriptive pointwise ranges conditional on saved models, splits and selections, not retraining uncertainty, independent population confirmation or simultaneous intervals. No p-values or cross-task pooling.

## Verification and retained qualifications

Compare every cell's five point metrics against sklearn. Independently replay the original weights and the first three group reweightings for every method using a separate frequency-count construction and direct fold aggregation. A second reviewer will replay additional draws and reconcile aggregate tables against saved arrays. Synthetic tests check parity of the new metrics-only engine with the inherited engine and check coverage, aliases, shared weights and interval arithmetic.

The V11-R1 readiness review found all 79,259 original and 254 amendment indexed files intact, 27 certified references and five identical reloads. Preserve the original failed SLSQP references. F0-R1 omitted the corrected passing synthetic-run receipt, although its recorded time precedes F0, its code hashes match and the final seal authenticates it. This is a receipt-binding qualification, not complete prefreeze test-binding compliance. Preserve original SMART ancestry gaps, Diabetes gate-failed execution and separate A2 companions, prior v10 reviewer-refit deviation, and prior outcome exposure.

All row-level artifacts and draw arrays stay under ignored artifacts/. Track only code, specifications, aggregate tables, receipts without patient-level content and the final interpretation. No push or manuscript submission is authorized by this analysis operation.
