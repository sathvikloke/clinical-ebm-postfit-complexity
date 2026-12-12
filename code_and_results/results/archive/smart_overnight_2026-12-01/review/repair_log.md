# Repair log (O4 review → coordinator repairs)

The review in `O4_review.md` was written by a separate Claude instance of the same model family, not an independent human reviewer. Pre-repair copies of the changed receipts are in `pre_repair_cycle1/`.

## Cycle 1 (2026-12-02 UTC)

| Finding | Action | Verification |
|---|---|---|
| D1: dictionary not validated; non-integral positions coerced | `metadata.validate_dictionary`; `canonical_pairs` rejects non-integral, string and boolean positions; the adapter validates its dictionary | new tests `test_adapter_rejects_invalid_dictionary` (5 cases) and `test_non_integral_positions_rejected` (3 cases) pass |
| D2: ledger double-counted extraction calls | 13 per context / 585 in total (unique model and row extractions) | arithmetic re-derived in `resource_and_fit_ledger.json` |
| D3: case mislabelled "rare_events_~8pct" (actual 10.0%) | replaced by `rarer_events_intercept_-4.0`; each run now records its realized event rate (2.3%) | `synthetic_results.json` |
| C1: separable λ=0 reported as converged | **First fix failed:** the weight-threshold heuristic still reported a separable toy case as converged (w=946, KKT 1e-7). The failure was observed by the new test and preserved in this log. Replaced with an exact LP separability pre-check, so a separable problem now returns `separable_no_finite_optimum`. The contract requires λ > 0 for real data. | `test_separable_lambda_zero_flagged_nonconverged` passes; ordinary overlapping data is not flagged |
| C3: a reference-solver failure was hidden | the script records `reference_success_flag` and `reference_kkt_residual`. The ρ=0.999, λ=0 gap (−4.1e-5) comes from a reference reporting success with KKT 2.0e-3; the prototype reaches KKT 3.6e-8 and a lower objective. | `synthetic_results.json` |
| C4: lambda type handling | numpy numeric types are accepted; booleans are rejected | `test_lambda_numeric_types` |
| Feature digest not checked in code | `inventory()` compares each trace's `feature_digest` with the manifest's; all 180 match | rerun of the inventory |
| Native pair order lost | `native_pairs_in_trace_order` exported | `term_pairs_by_fit.jsonl` |
| Parent-only pairs zeroed under every dictionary; D2 ambiguous; option (b) interacts with scaling | documented in `alignment_contract.md`; D2 redefined to include the layer's own base model | — |
| Zero-scale not enforced; absolute tolerance | `apply()` forces zero-scale columns to 0; tolerance is now relative, rms ≤ 1e-12·max(1, \|mean\|) | `test_zero_scale_enforced_on_evaluation_rows` |
| Exposure docs: transform placement, lambda nesting, reuse roles, L-b costs | rows added; reuse explained; L-b extraction and head costs listed | — |
| Overclaim in the contract's outcome branches | rewritten as descriptive, with the confounders listed and no threshold | — |
| C2: departs from textbook FISTA | docstring now says "FISTA-like" (projected extrapolation, step growth) | — |
| Minor: `__init__` dated 2026-12-02 | no change; this is the actual UTC date of the work | — |

Result: 39/39 synthetic tests pass (was 28/28 before the new regression tests). All 16 synthetic runs converged; the reference KKT residual is recorded for each. No defect remains open after one cycle, so no second cycle was needed.
