# Repair summary: `src/ecg_smart_term_reweighting_prototype/optimizer.py` (synthetic prototype)

The repair is to input validation and termination correctness only. The objective, the proximal-gradient iteration and the stopping rule for valid inputs are unchanged. The baseline is the code at `1e08642`, optimizer SHA256 `ec327bb1…`.

## Changes

1. **Controls are validated before any work**, including the λ = 0 LP pre-check (`validate_controls`, raising `InvalidProblem`):
   - `tol` and `step0` must be finite real scalars > 0.
   - `b0` must be a finite real scalar.
   - `max_iter` and the new `max_backtracks` must be positive integers.
   - Booleans, strings, `None`, arrays and complex values are rejected rather than coerced. NumPy integer and float scalars are accepted.
2. **`w0` checks:** `w0` must be `None` or a real numeric vector (dtype kind i, u or f) of shape exactly `(p,)` with finite entries.
   - Bool, string, object and complex arrays are rejected, as are scalars, wrong lengths and 2-D arrays. Nothing is broadcast, and NaN is never replaced.
   - **Decision on a finite negative warm start: it is projected onto w ≥ 0, as before.** This preserves historical behavior and matches the feasible set. The new field `Fit.warm_start_projected` records the projection.
3. **Bounded backtracking.** An explicit per-iteration cap (`max_backtracks`, default 2000) returns the nonconverged status `backtracking_limit_nonconverged`.
   - The default exceeds the about 1,090 halvings needed to take the largest finite double below the existing `1e-20` underflow floor. For any valid `step0`, `step_underflow` therefore stays the first inner stop.
   - Reaching either cap is never reported as success.
4. **Finite acceptance.** A trial step is accepted only if the trial loss and the sufficient-decrease bound are both finite. An overflowed bound previously accepted a garbage step for `step0 = 1e300`. When all quantities are finite, the test is identical to before.
5. **Nonfinite smooth state.** A nonfinite loss or gradient at the extrapolated point stops with `nonfinite_numerical_state`, nonconverged.
6. **LP status disposition** (`separability_check` returns a `SeparabilityResult`; `separable()` raises `SeparabilityCheckFailed` when the result is indeterminate). In the formulation as written, the zero vector is always feasible and every variable is boxed, so the LP is always feasible and bounded. Therefore:
   - SciPy status 0 with optimum ≤ 1e-9 gives **not_separable**. The optimal value of 0, within HiGHS tolerance on the column-normalized X used since repair 2, is the certificate.
   - Status 0 with a positive optimum gives **separable**, but only after the returned direction is re-verified: dw ≥ 0, every signed margin ≥ −feasibility tolerance, and the largest margin > 1e-9.
   - Status 2 (infeasible) and 3 (unbounded) cannot be correct answers for this LP, so they give **indeterminate**. Status 1 (iteration limit), status 4 (numerical difficulties), any other status, a nonfinite optimum, or a missing or failed direction also give **indeterminate**.
   - Under this formulation an infeasibility certificate is never evidence of nonseparability; only an optimal value of 0 is.
   - `fit(λ=0)` with an indeterminate check returns the nonconverged status `separability_precheck_indeterminate` without iterating. The new field `Fit.precheck` records the verdict when λ = 0.
7. **Repair 2, after the separate review** (`review/repair_log.md`):
   - The separability LP runs on column-normalized X, with a per-row tolerance for re-verifying the direction. This fixes false verdicts at extreme X scales, which were present since `1e08642`.
   - `OverflowError` for huge integers is now `InvalidProblem`.
   - X and o reject complex, string and object dtypes. Boolean X columns are allowed.
   - The runner also protects its scratch fixture.
8. **Runner** (`scripts/smart_term_reweighting_synthetic.py`):
   - New fields: `precheck` and `warm_start_projected`.
   - New options: `--out-dir` and `--scratch-dir`. It now runs both test files.
   - It refuses to replace an existing `synthetic_results.json` without `--overwrite`. The default paths point to the preserved overnight packet; the refusal is recorded with exit 2 in `receipts/runner_default_paths_refusal.txt`.

The existing test file `tests/test_smart_term_reweighting_synthetic.py` is unchanged and its 39 tests still pass. The new file `tests/test_smart_term_reweighting_repair.py` contains 83 tests: 53 from repair 1 and 30 from repair 2. The NaN/inf `step0` cases and the pre-check-order case run in subprocesses with a 20 s timeout.

## Valid-input regression evidence
- **Same 16 documented toy cases (final code)** (4 fixtures × λ ∈ {0, 0.001, 0.01, 0.1}): objectives are **bitwise identical** to the overnight run (maximum absolute difference 0.0), with identical iteration counts and termination. All converged with KKT ≤ 9.8e-8.
  - The λ = 0 cases now carry `precheck = "not_separable"`.
  - The reference gap is unchanged; the largest is −4.1e-5 at ρ = 0.999, λ = 0, a reference-solver shortfall already documented.
  - See `synthetic_rerun/synthetic_results.json` and `synthetic_rerun/old_vs_new_16_cases.json`.
- **Real HiGHS fixtures:** separable data still gives `separable_no_finite_optimum`, and overlapping data still converges. The repair-2 sweep covered 480 LP datasets (separable and overlapping; n ∈ {30, 300, 1500}; scale ∈ {1e-10, 1e-6, 1, 1e6}). All verdicts are correct and none is indeterminate (`reproduction/sweep_repair2.json`).
- **Fit configurations:** 840 old-versus-final fit configurations show 0 differences in termination, iterations, b, w and objective.
- **Valid numeric control types:** NumPy scalars, integer `step0`, integer-dtype `w0` and tuples give the same objective, within 1e-10.

## What this does not establish
This is synthetic interface and termination correctness. It does not improve, validate or explain any clinical prediction. It establishes nothing about the half-data reversal, and it does not make a term-head experiment advisable.

## Remaining concerns (not repaired)
- **Numerical, not exact, verdicts.** LP verdicts hold under HiGHS tolerances on the normalized X. A single column whose entries span many orders of magnitude could still sit near those tolerances.
- **LP memory.** The LP builds a dense n×n identity block, which is pre-existing. Memory grows quadratically, to about 3 GB at n = 20k. Any real-data λ = 0 use would need a sparse formulation, and the contracts already say real-data heads use λ > 0.
- **Iteration count at early stops.** `iterations` at an early numerical stop counts the incomplete iteration, as `step_underflow` always did.
