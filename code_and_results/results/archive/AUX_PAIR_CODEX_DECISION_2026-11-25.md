# Codex decision on the completed AUX_PLUS_PAIR experiment

**Decision, November 25, 2026:** retire the tested conditional-pair-loss branch from further promotion. The three-fit follow-up is complete and does not demonstrate incremental development value over the frozen auxiliary-STEMI baseline. Do not launch more seeds, a new locked evaluation, or a manuscript claiming this method improves OMI detection on the basis of this return. Preserve the stronger baseline, public-data pipeline and every result for a different, explicitly motivated research question.

## What is established

Claude completed three new fits at seeds 2027–2029, reusing the corresponding original AUX controls. The original 117-fit program and this three-fit follow-up therefore contain 120 completed scientific fits in this OMI program, excluding engineering preflight and historical AS work. The follow-up evaluated 1,702 validation patients with 107 OMI events. All three fits ended through the specified early-stopping rule; no attempt failed or needed recovery.

| Metric | AUX baseline mean | AUX plus pair mean | New minus baseline |
|---|---:|---:|---:|
| Average precision | 0.431299 | 0.423159 | −0.008140 |
| Standardized pAUC, FPR ≤ 0.10 | 0.736660 | 0.720161 | −0.016499 |
| AUROC | 0.909942 | 0.907249 | −0.002693 |
| BCE loss | 0.159591 | 0.162056 | +0.002464 |
| Brier score | 0.045779 | 0.047088 | +0.001309 |

Higher is better for the first three metrics; lower is better for the last two. Every mean moves against the new procedure. Seed 2028 improves AP and pAUC, but seeds 2027 and 2029 do not. Brier score is worse for the new procedure at every seed. These are means across separately evaluated fitted models, not an ensemble or three independent clinical cohorts.

The earlier locked evaluation already favored AUX over the original M_FULL method. This follow-up answers the remaining question of whether combining their objectives supplies development value: at the fixed tested recipe, it does not. That closes this particular route to the proposed contribution. It does not prove that every contrastive approach, other loss weight, or ECG research direction must fail.

## Targeted evidence check

Codex independently recomputed all 30 per-cell metrics, 15 paired seed differences and five means directly from the six local prediction exports and validation labels, without importing the coordinator's metric implementation. Maximum metric discrepancy was 1.11e-16. All three packaged baseline predictions exactly matched their original validation exports. All 22 non-waveform-cache input hashes recorded at intake still matched. Claude's stored package verification reports 99 checks and zero failures.

A separate read-only code review checked the objective, six actual recipes, baseline selection, joins, metrics and checkpoint-selection logic. It found no demonstrated defect that invalidates these results or provides a bug-based reason to retrain. Full partner support, finite training diagnostics and saved exact checkpoint-regeneration comparisons do not support missing partners or a failed execution as an explanation for the adverse result. The causal reason the pair term hurt performance remains unestablished; gradient conflict or inappropriate invariance would be hypotheses, not findings.

This was a scoped verification, not a fresh training replication or full system audit. Codex did not rerun inference. The standalone verifier relies on saved per-cell verification records; absence of prohibited paths in event logs is not operating-system-level proof of every file access. No new confidence intervals, significance tests or locked evaluation were computed in this review.

Reproduction and local receipt: `artifacts/public_omi_aux_pair_review/2026-11-25/recompute.py` and `recomputation.json`. Run `.venv/bin/python artifacts/public_omi_aux_pair_review/2026-11-25/recompute.py` from the repository. Patient-level artifacts remain local and ignored by Git.

## Contribution and next decision

The proposed addition has not demonstrated a computational performance advantage or an improvement that can support a downstream clinical-benefit claim. The pre-existing AUX-versus-BCE improvement remains a useful baseline finding, not evidence that the proposed pair-loss contribution succeeded. This comparison used development patients already involved in model selection, so it is not independent confirmation and supplies no claim of statistical significance.

Do not allocate another training sweep to this recipe without new mechanism-based evidence. The next scientific task is to choose a materially different contribution against the retained AUX baseline, establish its distinction from existing work, and identify an appropriate evaluation strategy before training. The already inspected locked cohort cannot provide unseen confirmation for subsequent adaptations. No new computation assignment is issued by this decision. IEEE BIBM remains the primary target; manuscript work and a journal extension remain deferred.

Source execution return: [Claude's aggregate receipt](AUX_PAIR_DEV_RETURN_2026-11-25.md). Historical main analysis: [original OMI decision](PUBLIC_OMI_ANALYSIS_V1.md).
