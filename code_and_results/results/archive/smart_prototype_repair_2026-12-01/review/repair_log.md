# Repair log (two repair cycles; the cap was two)

## Repair 1: initial (about 05:48–06:00Z)
- **What it implemented:** control validation, explicit backtracking cap, nonfinite-state stop, finite-acceptance guard, and the LP verdict as success / not_separable / indeterminate.
- **Hung test attempt:** the first pre-fix test run hung because one test called the old `fit(step0=NaN)` in-process. Receipt: `receipts/pytest_repair_tests_PRE_FIX_attempt1_HUNG_killed.txt`. The test was moved into a subprocess.
- **Overflow guard:** while testing, step0 = 1e300 exposed an overflow-accepted step that was pre-existing in `1e08642`. The finite-acceptance guard was added for it.
- **Results:** 92/92 tests passed (`receipts/pytest_POST_FIX_repair1.txt`). The 16 toy cases were bitwise identical to `1e08642`.
- **Preserved state:** the provisional repair-1 code and outputs are in `pre_review_repair1/`. The optimizer is `optimizer_repair1.py.txt`, SHA256 `46658d41…`.

## Separate review of repair 1 (`separate_review.md`)
The review found 5 numbered items plus concerns. They are dispositioned below.

| Item | Disposition (repair 2) | Evidence |
|---|---|---|
| D1: re-verification accepted a bogus direction when \|X\| ≳ 1e6 | Fixed. The LP now runs on column-normalized `Xn = X / max\|X_j\|`, and re-verification uses a per-row tolerance `1e-7·(1 + \|db\| + \|Xn_i\|·\|dw\|)`. | `test_bogus_intercept_direction_rejected_for_large_X` |
| D2: false `not_separable` at \|X\| ≈ 1e-10 to 1e-12, and the λ = 0 fit then "converged" (also present in `1e08642`) | Fixed by column normalization. Separability with dw ≥ 0 is invariant to positive column scaling. The docstring overclaimed an exact certificate and now says the verdicts are numerical, under HiGHS tolerances. | `test_separability_verdict_is_scale_invariant` (6 scales). Sweep: separable at 1e-10 was 0/60 correct (old) and is 60/60 (repair 2). |
| D3: HiGHS falsely reported "infeasible" at about 1e-6 scale | Removed by normalization. | Sweep at 1e-6: repair 1 was indeterminate for 21/60 separable and 2/60 overlapping datasets; repair 2 is 0/60 and 0/60, all correct. Old code was wrong on 21/60 separable. |
| D4: a huge Python int raised `OverflowError` | Fixed: it now raises `InvalidProblem`. | `test_huge_python_ints_rejected` |
| D5: complex or string X and o were silently coerced | Fixed. X must have dtype kind b/i/u/f, so boolean indicator columns remain valid; o must be i/u/f. | `test_complex_or_string_X_and_o_rejected` |
| Runner did not protect the scratch fixture | Fixed. It refuses if either `synthetic_results.json` or `last_fixture.npz` exists, unless `--overwrite` is passed. The overnight scratch fixture was never touched. | `receipts/runner_16_cases_refusal_without_overwrite.txt` (exit 2) |
| `step_underflow` was untested | A test was added. | `test_step_underflow_status_reachable` |
| `separable()` raises on an indeterminate result (API change) | Kept deliberately and documented, so that callers cannot confuse failure with nonseparability. Only tests call it. | — |
| `nonfinite_numerical_state` reports the incomplete iteration index | Not changed. This matches the historical `step_underflow` convention. Cosmetic. | — |
| Dense n×n identity block in the LP | Not changed (pre-existing). It is a remaining concern for large n: about 3 GB at n = 20k. | — |
| step0 below 1e-20 starts under the underflow floor | Not changed. It is a valid finite positive input and converges; no defect. | — |

## Repair 2 results (after about 06:05Z)
- **Tests:** 122/122 pass, exit 0 (`receipts/pytest_POST_FIX_repair2.txt`). These are the 39 existing tests plus 83 new ones.
- **16 documented toy cases:** bitwise-identical objectives and identical iterations and termination versus `1e08642`. Maximum KKT is 9.78e-8. The λ = 0 cases carry `precheck = "not_separable"`.
- **Reproduction harness on repaired code:** no timeouts, and every invalid control is rejected with `InvalidProblem`. Unsuccessful LP stubs return `separability_precheck_indeterminate` (`reproduction/repaired_paths.json`).
- **Valid-input sweep:** 840 old-versus-repair-2 fit configurations (λ ∈ {0, 1e-4, 0.01, 0.3}, step0 and warm-start variants, X scale 1e-2 to 1e3) show **0 differences** (`reproduction/sweep_repair2.json`). The reviewer separately reported 0 differences in 2,000 configurations against repair 1. Repair 2 changed only the LP and X/o validation.

No third repair cycle was run.
