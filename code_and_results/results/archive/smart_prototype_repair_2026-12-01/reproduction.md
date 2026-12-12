# Reproduction of the prototype optimizer defects (synthetic toy data only)

**Harness.** `reproduction/reproduce_paths.py` runs every case in its own subprocess with a 10 s timeout, so a non-terminating path cannot hang the caller. The inputs are generated toy data: seed 7, n = 60, p = 3. Linear-programming (LP) failure statuses are produced by a controlled stub that replaces `scipy.optimize.linprog`.

The same harness ran against two versions of the source:
- **Before:** `artifacts/smart_prototype_repair/2026-12-01/old_src/` (git-ignored), extracted with `git show 1e08642:…`. Its `optimizer.py` SHA256 is `ec327bb1…`, identical to the overnight receipt.
- **After:** the repaired `src/`.

| Output | Run at (UTC) |
|---|---|
| `reproduction/old_1e08642_paths.json` | 05:47:17–05:47:44Z |
| `reproduction/repaired_paths.json` | after repair 2 (the repair-1 run is preserved at `review/pre_review_repair1/repaired_paths_repair1.json`) |

## Old behavior at 1e08642, observed rather than inferred

| Case | Observed old outcome | Defect |
|---|---|---|
| `step0=NaN` | **killed at the 10 s timeout** | backtracking never terminates: `step*=0.5` stays NaN, so `NaN<1e-20` and the acceptance test are both always false |
| `step0=inf` | **killed at the 10 s timeout** | same loop: the trial point is NaN, the step stays inf and is never < 1e-20 |
| `step0=0` / `-1` | returned `step_underflow` after 1 iteration | invalid control reported as a numerical outcome rather than rejected |
| `step0=True` | converged | boolean silently coerced to 1.0 |
| `b0=NaN` / `inf` | `step_underflow` with a nonfinite intercept and `objective=None` | poisoned arithmetic, no argument error |
| `w0=[0.5]` / length 4 / 2-D | late numpy `matmul` ValueError | no shape validation; the error is unhelpful and raised after the λ=0 pre-check |
| `w0` with NaN | `step_underflow`, nonfinite weights | poisoned arithmetic |
| `w0` bool / string | **converged** | coerced to floats silently |
| `w0=[-1, .5, .5]` | converged (projected to 0) | historical projection; kept by decision, now recorded |
| `tol` NaN / 0 / negative | `max_iter_nonconverged` after 50 | can never converge, so it is accepted but meaningless |
| `max_iter=True` | 1 iteration | boolean coerced to 1 |
| `max_iter=2.5` | late `TypeError` | no validation |
| `max_iter=0` / `-3` | returned with `iterations` of 0 / **−3** | invalid budget accepted |
| LP status 1 / 2 / 3 / 4 (stub), λ = 0 | **converged** (`kkt_tolerance`) | an unsuccessful LP was read as "not separable" and fitting proceeded |
| LP status 0 with optimum 0 (stub) | converged | correct |
| real overlapping data, λ = 0 | converged | correct |
| real separable data, λ = 0 | `separable_no_finite_optimum` | correct |

The pre-fix regression-test receipts are `receipts/pytest_repair_tests_PRE_FIX_attempt1_HUNG_killed.txt` and `receipts/pytest_repair_tests_PRE_FIX_attempt2.txt`. In attempt 1, one test called the old `fit(step0=NaN)` in-process and the run hung until it was stopped. That test was moved into a timeout-guarded subprocess. Attempt 2 finished with 52 failed and 1 passed (exit 1). The one pass is `test_valid_inputs_unchanged_versus_reference`, which is designed to pass both before and after the repair. The failures include two `subprocess.TimeoutExpired` failures at 20 s for NaN and inf `step0` and one for the λ = 0 pre-check-order test.

## A further pre-existing defect found while testing the repair

A huge finite `step0` (1e300) overflowed the sufficient-decrease bound `(db²+‖dw‖²)/(2·step)` to inf, so a garbage first step was accepted. The fit ended with objective ≈ 4.1e298 and `max_iter_nonconverged`; it was nonconverged, not a false success. Old and repaired-before-the-guard code behaved identically. Steps 1e6, 1e20 and 1e150 were unaffected. A trial step is now accepted only when both the trial loss and the bound are finite (`repair_summary.md`).

## Scope
- These defects lie in synthetic prototype code at `1e08642`. Its only executions were the overnight synthetic fixtures and tests.
- They did not generate, alter or touch any v6 clinical result. They cannot explain the half-data reversal or any other clinical finding.
- Old clinical results are not relabelled.

## Pre-existing LP scale defects found by the separate review
The separate review found that the `1e08642` LP pre-check returned scale-dependent wrong verdicts. On separable toy data:
- **X ≈ 1e-10:** 0 of 60 correct. The λ = 0 fit then reported convergence on a problem with no finite optimum.
- **X ≈ 1e-6:** 21 of 60 wrong.

These are fixed by repair 2; see `reproduction/sweep_repair2.json` and `review/repair_log.md`.
