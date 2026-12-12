# Second diagnosis: what remains after the EBM training repair

Date: November 27, 2026, America/Chicago. Owner: ChatGPT/Codex. Scope: read-only scientific/source review, experimental specification, and Claude handoff. No new fits, model scoring, mechanistic probes, or diagnostic calculations were executed by Codex for this review. Claude owns all subsequent implementation and experimentation.

## Current assessment

The repair worked substantially as a training-recipe improvement. Frequency10 moved from pAUC0.70688 to0.76226 and AP0.38457 to0.49320. Its calibration slope is approximately0.95, and the severe near-deterministic training behavior is much reduced. The latest package contains120 completed development cells, a standalone verification with zero errors, and a separate saved-model checker reporting exact prediction reproduction for120 new and90 historical evaluations. These receipt scopes do not certify every possible scientific claim.

The custom selector remains unproven. Repaired Frequency10 is0.00014 below repaired reference FAST on mean pAUC and0.00130 below it on AP. Both remain below compact HGB; full HGB is stronger still. We should therefore improve the modeling comparison and test specific restrictions, rather than treat frequency aggregation as a successful contribution or assume the underlying model family has been exhausted.

This diagnosis checked the completed return, aggregate metrics and contrasts, candidate/stopping summaries, v2 configuration and runner, the dynamic-input limitations in v1 helpers, pinned-library selector semantics, the original experiment rationale, and focused primary documentation. It did not repeat the completed broad literature review or reopen external outcomes. The hypotheses below are prospective questions for a new development campaign.

## Finding R01: information and model family are partly confounded

Type: verified design restriction and unresolved performance explanation. Confidence: high for the restriction; unknown for its effect on EBM performance. Severity: moderate for current comparison; major if used to conclude full-feature EBM cannot compete.

Evidence: all repaired EBM models use25 predictors, while the full HGB uses74. Within HGB, compact pAUC is0.76915 and full pAUC is0.79122. The v2 runner repeatedly fixes compact matrix access, and its feature count is25. The source selector universe is300 pairs.

Consequence: the compact HGB comparison is valid and still favors HGB. The full HGB gap additionally contains an input-representation difference. HGB's gain from more inputs does not prove EBM will gain, but it establishes that full-input EBM is a consequential missing comparison.

Resolution: native REG EBM and additive controls on both exact feature lists, with matched-input HGB. The new full-feature path must verify74 fitted columns and2,701 available unordered pairs. No feature identities or full-vector duplicate groups change.

## Finding R02: capacity remains restricted under the repaired recipe

Type: verified design restriction and untested hypothesis. Confidence: high for the restriction; unknown for benefit from expansion. Severity: moderate.

Evidence: v2 fixes ten pairs and sixteen interaction bins. The v1 capacity curve used a substantially weaker training recipe. SHORT selected100 rounds for all interaction cells, while every REG bag-stage stopped before its cap. These observations do not favor another blind increase in training duration.

Consequence: the current experiment does not distinguish insufficient interaction number or bin resolution from a limitation of pairwise EBM. Increasing `max_leaves` would not directly test these interaction controls in the pinned implementation.

Resolution: test k10/25/50 crossed with interaction bins16/32 under the unchanged REG main-effect grid and group-safe early stopping. Report all fixed capacities and a two-stage inner-selected adaptive procedure. Expand HGB to24 candidates per input so a larger EBM search is not compared only with the old small HGB search.

## Finding R03: an established native selector is missing

Type: verified comparator gap. Confidence: high from source review. Severity: major for a claim that frequency selection improves on established EBM selection.

Evidence: our REG_FAST ranks against a separately fitted additive reference and passes an explicit pair list to its learner. Pinned InterpretML0.7.8 with integer interactions instead ranks pairs from each actual main-effect bag, passes the current candidate's regularization, averages ranks across bags, and fits the chosen pairs. Explicit group-safe bags are supported in this native path.

Consequence: our wrapper is a legitimate specified reference-FAST control, but it does not represent every established strong EBM selector. Generic bagged rank aggregation already exists. A frequency-specific novelty or superiority claim cannot rest on beating only a mismatched external reference.

Resolution: include native selection at all matched capacities and compare its compact k10/bins16 anchor directly with the v2 reference FAST. Native improvements are improvements from using an existing method correctly, not invention of native selection. Do not call native bag-conditioned ranking independent out-of-bag utility scoring.

## Finding R04: reference and gain settings differ from learner candidates

Type: verified methodological mismatch; causal importance unresolved. Confidence: high for source behavior. Severity: moderate until controlled evidence establishes impact.

Evidence: the v2 reference is fixed at128 main bins/lambda1, while its learner grid includes64 bins and lambda0. The external `measure_interactions` call omits `reg_lambda`, whose default is0. Native EBM forwards candidate regularization to its rank calculation.

Consequence: pair choices need not be optimal for the learner fitted afterward. This is not a proven software bug, and previous results remain valid evidence for the procedure actually specified. It cannot explain a measured accuracy gap without a controlled comparison.

Resolution: candidate-matched reference FAST and Frequency10, with regularized gain matched as well, on compact inputs at fixed capacity. Eight predetermined training-only reference probes isolate lambda in the scoring call while holding the fitted reference fixed. They establish rank sensitivity, not a causal explanation of outer performance. The performance comparison changes both reference alignment and gain alignment and must be described as that combined intervention.

## Finding R05: frequency counts are not direct utility estimates

Type: verified algorithm property and unresolved explanation. Confidence: high for the rule; unknown for whether it causes lost utility. Severity: moderate for selector interpretation.

Evidence: the frequency rule reduces each ranking to top-k membership counts and uses mean rank to break ties. It does not directly optimize outer pAUC, preserve all strength magnitudes, or re-evaluate each selected pair's conditional contribution after other pairs enter. The latest predictive differences provide no demonstrated advantage over ordinary selection.

Resolution: extract count ties, strength/rank disagreement, selected-pair overlap, and saved-prediction disagreement across the existing eligible contexts. Continue with the predeclared alignment comparison regardless of those diagnostic values. A novel utility-weighted or sequential selector is not automatically authorized by an interesting diagnostic and is not part of this campaign.

## Decision and potential contribution

Proceed with `configs/smart_capacity_alignment_v3.json` through Claude. The package assigns255 new outer evaluations,15 reused additive evaluations,30 adaptive aliases, and at most9,788 new fit calls before retries. It deliberately separates missing standard controls from the custom-selector question. Four internal EBM bags make fit-call counts unequal units of computation; the return must report actual costs.

A favorable result may support a more competitive, inspectable OMI model or a quantified complexity-performance trade-off. It does not automatically establish a new algorithm, a clinically validated decision aid, or publication readiness. Candidate-matched frequency selection would need incremental value beyond candidate-matched FAST and the native control. Improvement over the old weak recipe is no longer the decisive comparator.

All new results remain exploratory because development results guided this revision. Overlapping folds do not justify treating15 scores as independent observations. The prior return's phrase that no significance inference is possible is too absolute: no uncertainty inference was performed, and any future analysis must use an appropriate dependence-aware estimand and disclose limits. No external outcome analysis is assigned now.

The new campaign does not rerun the original complementary-half setting. Therefore even an absence of zero interactions in v3 cannot close that exact earlier failure. It also does not establish clinician understanding, fewer leads, fewer doctor visits, device transfer, or patient outcomes. Those limitations constrain the story; they do not prevent testing a rigorous computational improvement.

The operational decision is to implement and run this specific comparison, retain all results, and return a complete numerical package. Claude executes; Codex interprets. Manuscript drafting stays deferred, and IEEE BIBM remains the primary target.
