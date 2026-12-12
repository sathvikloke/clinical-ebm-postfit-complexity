# Independent saved-table review and protocol qualification

December 5, 2026. Verdict: **PASS for the deterministic numerical-impact calculations**, with the A2 execution deviation retained.

A separate Codex agent performed a read-only review. It did not modify files, fit or optimize anything, load models, read labels or recompute outcome metrics from labels. This is a separate AI-agent review, not human or institutional independence.

The reviewer independently rebuilt all 200 arm means from 4,500 cell metric pairs using `math.fsum`, averaging halves within fold, five folds within repeat, then three repeats. It reconstructed all 360 contrasts and 72 relative-BCE comparison pairs. These calculations match the reported tables exactly. All 200 original means reproduce the previous v8 tables within `1.11e-16`.

AP, AUROC, pAUC and all raw-view results change by exactly zero. All summary maxima match the saved tables. The largest cell BCE change is full/r2029/f1 ADD_FIXED, `+1.9473e-10`; the largest arm BCE change is full GLOBAL, `−8.5938e-12`; the largest contrast change is full NEST_CAL_PAIRED minus ADD_FIXED, `−1.2739e-11`. The corresponding largest relative-contrast change is `−4.2958e-9` percentage points.

Additional read-only checks confirmed 450 unique arm references, 335 unique context/profile references, authenticated hashes for all 335 original/A2 prediction pairs, finite [0,1] probabilities, identical raw arrays and zero policy flips. The maximum probability change is `4.2764e-8`. All 16 analysis source bindings match the freeze. The freeze at16:30:47UTC preceded the A2 outcome-opening receipt at16:31:02UTC.

The reviewer separately authenticated all 4,149 A2 payload files and 11 frozen producer-source files, the terminal hash chain and formal solve/training/export ordering. It identified the five provenance/reporting qualifications recorded in `CODEX_ANALYSIS.md`: 38 real prefreeze solves; representable 1–3ULP loss rises; partially shared checker helpers; full cohort labels in memory with use restricted to training roles; checker/packager written after the producer freeze.

The numerical changes are negligible for the existing comparison and do not change the contribution decision. The verdict does not certify literature novelty, prospective protocol adherence, independent clinical validation or generalization. The original failed gate and the disclosed preliminary solves remain part of the evidence.
