# Codex decision after the overnight SMART return

The overnight packet at `1e08642` provides useful source corrections, structural metadata and a synthetic prototype. It does not add a new real-data improvement. Do not execute the proposed 405-fit term-head comparison in its present form. Preserve the prototype and prospective contract; no replacement model campaign is assigned by this decision.

## What is verified and what it means

A separate read-only Codex worker authenticated all 25 portable packet payloads and six code hashes, checked exact receipt coverage, and reconstructed structural summaries from the metadata tables. This was a narrow receipt/metadata check, not a new audit of every source or test. Claude's 39 tests and 16 synthetic convergence results remain the producer's reported verification; no clinical benefit follows from them.

Across 15 full contexts, the median intersection of the parent and all three clone pair sets is 2 and the median union is 149. Across 30 half contexts those medians are 1 and 153. Every fit selected 50 pairs. Critically, the median number of parent pairs absent from *every* clone is 17 full and 20 half: 34% and 40%, respectively. The four-way intersection and coverage by any clone answer different questions. They must not be substituted for each other.

The overnight alignment document says the proposed zero-default would remove “most” parent pairs. Its reported absent-from-all counts do not establish that wording: they imply about one-third to two-fifths of the parent terms receive that default, not a majority. Other learned coefficients might also become zero, but no clinical head was fitted to demonstrate it. Preserve the original document and use this qualification in future descriptions.

Canonical term names fix positional mismatch; they do not make separately fitted term functions identical. Different pair selections also do not prove biological instability, poor predictions, or incorrect labels. Correlated measurements and alternative functions can encode related predictive information. The observed metadata concern is transfer of a learned coefficient between changing representations.

## Why the proposed clinical experiment is not justified as written

The term head introduces term-specific weights, a penalty/default convention, a dictionary choice, and a different whole-system calibration construction. Its proposed unchanged controls retain older calibration procedures. A changed result would therefore not isolate term-wise reweighting. Matching these design elements would require a revised experiment with explicitly matched calibration controls, a supported term-transfer policy and a concrete scientific question beyond generic EBM editing.

The 405 new EBM fits, plus 1,620 additional fits for nested penalty selection, are proposed counts, not measured runtime or evidence of value. Choosing unseen-pair defaults from our observed results would add further adaptive development. There is no reason to spend that computation merely because a prototype exists. The nearest prior-work evidence also means generic post-fit editing cannot be claimed as an invention.

## New diagnostic from existing v6 aggregates

Codex specified and ran a small post-result diagnostic using only `docs/results/smart_recipe_shrinkage_v6/selected_alpha.csv`; no patient rows, predictions, models, new fits, inference or resampling were used. The dated specification and source/code hashes were saved before deriving these diagnostic summaries. This does not make the analysis confirmatory: the v6 outcomes and reversal were already known.

For each context, compare the training-selected RAW_ADAPT alpha against the minimum observed outer-fold calibrated BCE across the existing five-alpha grid. That minimum is a hindsight-selected, optimistic diagnostic bound. It is not a runnable or validated method and must not be used to pick a new alpha for performance claims.

| Descriptive quantity | Full training | Half training |
|---|---:|---:|
| Mean apparent training-control BCE gain (GLOBAL minus selected) | +0.000697 | +0.000945 |
| Mean evaluation BCE change (selected minus GLOBAL; lower is better) | −0.000918 | +0.001499 |
| Mean selected loss minus observed grid-minimum loss | 0.001893 | 0.002632 |
| Mean GLOBAL loss minus observed grid-minimum loss | 0.002811 | 0.001133 |
| Selected profile achieves observed minimum | 3/15 | 7/30 |
| GLOBAL achieves observed minimum | 1/15 | 12/30 |
| Selected method favorable / tied / adverse versus GLOBAL | 8 / 5 / 2 | 8 / 13 / 9 |

These means use the original fold/repeat aggregation: average the two half-context values within fold, then average folds and repeats equally. The identity `selected-minus-GLOBAL = selection regret - hindsight headroom` holds. The completed v6 mean effects are reproduced within the recorded tolerance.

The half-data lane has less *observed hindsight headroom* and a larger mean cost of missing the observed minimum, even while its training-control gain appears larger. The exact-minimum match rate is not lower with half data (7/30 versus 3/15); do not conflate larger loss consequences with a lower agreement rate. Descriptive rank associations between selected alpha and observed-best alpha are −0.217 full and −0.370 half. Those small, dependent collections of contexts do not support a population correlation or causal conclusion; no p-values or intervals were computed.

This pattern is compatible with selection unreliability and/or changing fitted profiles. It does not identify which part of calibration, fitting variation, limited evaluation events, subset composition or selection drives the reversal. The hindsight minima are themselves noisy and optimistically chosen. It also does not establish that the phenomenon is novel relative to the prior-work dossier. A causal attribution to interaction-set turnover would require a different matched intervention.

## Contribution and next-work disposition

The positive full-training signal remains real but small and uncertain. The primary conservative method remains exactly GLOBAL on full training. The present evidence supports an exploratory account of selection and representation sensitivity in interaction attenuation; it does not yet establish a new, independently validated clinical method or a strong general baseline advantage.

Retire the current zero-default Card A execution proposal rather than implicitly selecting one of its unresolved alternatives. Preserve it as development history. A future term-head experiment would need a separate corrected contract and a reason it could change the contribution decision; it is not automatically the next task.

The useful scientific statement to assess against the closest papers is narrow: training-selected interaction attenuation can show favorable full-data development means while producing adverse probability loss under reduced training, and exact term identity must be handled explicitly when transferring term-level edits. The latter is a documented implementation constraint, not automatically a novel research result. Source completeness and synthetic correctness strengthen the evidence record; they do not by themselves make that statement a publishable contribution.

Manuscript drafting remains deferred. The completed execution assignments should not be restarted. No further Claude training or inference is assigned here. Codex retains interpretation and the choice of any genuinely decisive additional comparison.

Diagnostic outputs: `docs/results/smart_selection_diagnostic_2026-12-01/`; executable aggregate-only calculation: `scripts/smart_selection_diagnostic_20261201.py`.

Independent arithmetic verification reconstructed every family-summary field from the source CSV without importing the producer diagnostic. Maximum discrepancy was 5.55e-17; the regret-minus-headroom identity agreed to 2.17e-19. This verifies arithmetic, not the causal explanation or novelty.
