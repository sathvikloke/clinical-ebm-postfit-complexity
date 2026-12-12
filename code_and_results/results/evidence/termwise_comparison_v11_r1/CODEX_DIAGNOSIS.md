# V11 reference failure diagnosis and bounded repair decision

December 6, 2026. This diagnosis used saved training-side receipts, source code and coefficient-file checks. No new termwise outcome analysis, fitting or inference was performed by Codex. A separate read-only agent checked 108 coefficient/primary-receipt hashes and all 54 reference attempt receipts.

The original SLSQP reference implementation underconverged relative to the specified certificate. All 27 second attempts returned heads bitwise-identical to attempt one, with one iteration and one function evaluation each. Increasing only the iteration ceiling therefore did not resolve the actual stopping condition.

All 54 returned reference heads were finite and feasible, with constant coefficients exactly zero. Across the 27 slots, the literal KKT violation ranged from 5.2206e-6 to0.0614635, versus a maximum1.1614e-8 for their primary counterparts. There were1,428 positive reference coefficients<=1e-12 (largest5.9164e-14). Excluding these solely as a diagnostic still left25/27 above1e-7. One tiny reference coefficient corresponds to a primary coefficient0.45737, so assuming shared support or automatically zeroing reference coefficients is not justified.

All reference objectives were higher than the primary objectives. Eleven gaps exceed1e-8: all nine k32 slots and both Diabetes k16 slots. The full gap range is1.7542e-14 to1.6847e-6. All selected-final objective gaps satisfy1e-8, but seven finals still fail the diagnostic residual-stationarity check. Thus the incomplete reference solutions do not demonstrate conflicting certified optima or establish implementation dependence.

Decision: retain every original failure and use one fixed TNC reference implementation on exactly the same27training identities. This changes only the numerical verification procedure. Exact feasibility, constants, raw-coordinate literalKKT<=1e-7, objective agreement<=1e-8 and objective descent requirements remain unchanged. The primary heads, selected ratios, 174existing exports and scientific analysis specification remain immutable.

The new amendment has54additional real-start maximum,100additional synthetic-start maximum, at most nine missing exports and five original reloads, and90elapsedminutes including15closure. It cannot extend the original hard deadline. The original17,813real starts remain counted, so the combined maximum is17,867. Original reference optimizer time totaled237.18seconds, with a90.54-second slowest attempt. This is context for a bounded repair, not a TNC runtime guarantee.

The assigned Claude contract contains the full parameters, newfreeze/seal requirements and unchanged gates. No outcome comparison will be interpreted as a complete183-context result until the missing coverage is properly resolved. Remaining failures stay explicit; no success is presumed.
