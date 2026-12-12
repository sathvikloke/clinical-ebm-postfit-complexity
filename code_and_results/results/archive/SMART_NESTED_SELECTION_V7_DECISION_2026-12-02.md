# Codex decision: complete the matched selection comparison

The synthetic repair at `b0598f6` is accepted for its bounded purpose. A read-only check matched all 38 packet payload hashes and byte counts, all five current code hashes, and the saved final test and sweep receipts. No tests or models were rerun by Codex. The commit did not alter v6 clinical or analysis code/results. These fixes do not explain or reverse the existing clinical performance findings.

Timing correction: acknowledgment at 05:45:51Z and commit at 06:12:58Z on December 2 support 27m07s. The old return's approximate 06:20Z / 35-minute statement conflicts with the recorded timestamps. Preserve the old sealed return; this note records the discrepancy.

## Scientific diagnosis

The existing RAW_ADAPT selector already minimizes calibrated meta-fold BCE; RAW describes the component basis. Code review identified an indirect label path in its internal selection construction: the meta-j sigmoid trains on OOF scores from other clones that were fitted using fold-j labels. Fold-j is excluded from the sigmoid fit directly, but not from all its ancestors. The original outer evaluation is still excluded from training within each context. This is not evidence that prior outer results are invalid or that the observed reversal was caused by this path.

The next experiment is selection-only. For each original held calibration fold, generate a new three-fold OOF panel entirely inside its training complement, fit five nested sigmoids there, and evaluate the five calibrated profiles on the original held fold. Select alpha, then alias the exact existing final profile. All final parents, final calibrators, thresholds, and raw/calibrated prediction arrays stay immutable.

The full/half matrix contains 45 contexts. New work is 405 inner EBM and 675 sigmoid identities. Six selectors crossed with the necessary GLOBAL and two historical references give 405 arm cells; all 225 fixed profiles remain available. The four-cell legacy/nested by minimum/paired comparison separates the selection-rule change from the internal calibration construction. The raw-loss minimum and old absolute-allowance selector are controls. This is not the previously proposed term-head study.

Primary: NEST_CAL_MIN minus LEGACY_CAL_MIN on calibrated full-lane BCE. GLOBAL comparisons, all five metrics, both views, and reduced-training behavior are mandatory. An improvement over legacy alone is not sufficient if the candidate remains worse than GLOBAL. A secondary win cannot replace an unfavorable primary. The experiment is exploratory on already inspected development records.

The changed construction trains inner models on roughly four ninths rather than two thirds of context training data. Therefore it cannot isolate removal of label dependence as the sole cause of a later change. Its purpose is to test a correctly separated selection procedure, not to claim a causal explanation in advance.

## Decision and ownership

Proceed with the bounded [Claude master](../superpowers/plans/2026-12-02-claude-smart-nested-selection-v7.md) and [configuration](../../configs/smart_nested_selection_v7.json). Claude implements, profiles, executes, verifies and exports. Codex computes final outcome comparisons and interpretation. No new independent cohort, model architecture search, term-head fit, or manuscript is required in this assignment.

Two read-only agents checked the source interfaces and experimental design. They agreed on the nesting dependency, exact new fit counts, immutable final-pipeline control, and limitations. Another read-only agent authenticated the repair receipt. These are agent checks, not independent human review or a full audit of all prior research.

The experiment should answer whether a useful conference contribution survives: a defensible procedure or practical boundary condition for editing interpretable ECG models. Existing broad novelty limits remain. Generic editing and generic small-sample shrinkage instability are not new contributions. The repaired software and new test counts are assurance, not the paper's headline.

This decision specifies execution; it does not itself assert delivery, acknowledgment, fitting, completion, a positive result, or publication readiness. Those milestones are recorded separately.
