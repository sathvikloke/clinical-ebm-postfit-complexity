# Codex SMART development decision — 2026-11-26

Reviewed local commit c072674 and Claude's completed OMI chat response. This is a development-stage interpretation and targeted verification, not an independent external validation or a complete forensic audit.

## Decision

Do not advance SMART reciprocal v1 to external inference. All 150 outer evaluation cells completed (10 arms × 5 folds × 3 repeats), using 4,026 released derivation rows and 210 OMI events. Repeated folds are not additional patients or independent cohorts. The frozen progression rule passes 2 of 7 conditions. No positive contribution from the proposed reciprocal terms has been established.

The primary comparison is R_GAM against the same compact additive model without reciprocal terms, C_GAM. Mean standardized pAUC at FPR ≤ 0.10 is 0.735235 versus 0.735683 (difference −0.000447); average precision is 0.441149 versus 0.444258 (difference −0.003109). pAUC improves in only one of three repeats; AP improves in none. This is a near-null adverse point estimate, not proof of equivalence or statistically established harm. No new significance test is claimed.

The stronger compact tree baseline reaches pAUC 0.768831 / AP 0.507747; the full-feature tree baseline reaches 0.790002 / 0.573705. The proposed model therefore also fails its practical competitiveness criteria. The full-feature tree result is useful as a development reference. Applying an established estimator and beating the adapted published recipe is not, by itself, a demonstrated novel method or clinical benefit.

R_GAM beats both alternative grouping controls by pAUC +0.004804 and +0.003534. These wins do not repair the failed incremental comparison. Activation frequencies differ substantially (anatomical terms 20–30%, controls 3–6%), limiting attribution specifically to anatomical grouping. Correction to the execution receipt: smaller raw amplitudes do not establish that the controls are near zero inside the fitted model, because each term is standardized. Sparsity remains a real design limitation; it does not justify changing controls after observing results.

## Targeted verification

Codex independently joined the 30 frozen development OOF exports to derivation labels and recomputed eight metrics for all 150 cells (1,200 values), the repeat/overall means, all primary-versus-baseline mean differences and all seven gate decisions. Maximum metric discrepancy was 2.23e-16. All 30 export hashes matched, derivation labels matched the source, and both input byte hashes matched. Local receipt: `artifacts/smart_reciprocal_review/2026-11-26/numerical_verification.json`. External bytes were hashed only; no external table was parsed.

A separate read-only implementation reviewer reconstructed the four anatomical terms directly from derivation predictors in all 15 saved R_GAM models. Transformed columns matched exactly, all geometries were correct and every term had a nonzero fitted coefficient. Reviewed nested selection and calibration showed no demonstrated implementation defect warranting rerun. This is a scoped check, not a proof that every line is defect-free.

## Next decision

Close this exact reciprocal recipe without external inference or additional tuning. Preserve all outcomes and the external evaluation opportunity. No SMART or AUX-pair job was running at review time; no new job was launched.

If further development is pursued, first identify a specific failure of the strongest baseline that available measurements could plausibly address. Use derivation-only diagnostics to define one bounded new hypothesis and its fair controls before training. Such work is exploratory and must retain the failed branches. Repeating this recipe, weakening the gate, or selecting only the two favorable controls would not establish the requested contribution. Manuscript drafting remains deferred.
