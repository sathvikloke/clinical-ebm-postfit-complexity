# Separate review of the optimizer repair (repair-1 code)

**Reviewer:** one separate Claude subagent (same model family; this is not independent human review). The reviewer worked read-only on the working tree, read the `1e08642` diff, and ran its own toy repro scripts in a temporary directory. It was given the code and the assignment's requirements, not the coordinator's conclusions.

**Code reviewed:** repair-1 `optimizer.py`, SHA256 `46658d41…`, preserved at `pre_review_repair1/optimizer_repair1.py.txt`. The reviewer's report follows, reformatted as headings and lists but not shortened or edited for substance. The coordinator's disposition of each item is in `repair_log.md`.

## What holds up
- **Valid inputs are bitwise unchanged.** Old (1e08642) and new code were compared on 2,000 configurations:
  - 40 random toy problems: n 20–400, p 1–7, X scale 1e-2 to 1e3, plus rho 0.99 and offset 20 variants.
  - λ ∈ {0, 1e-4, 0.01, 0.3, 5}.
  - step0 ∈ {1e-25, 1e-3, 1, 1e3, 1e6, 1e12}.
  - Positive and negative warm starts, max_iter=7 and tol=1e-12.

  There were 0 differences in termination, iterations, b, w, objective, step_sizes or objective_trace.
- **The 2,000 backtrack cap never pre-empts the 1e-20 underflow stop.** step0 equal to the largest double needs 1,022 halvings, against a ceiling of about 1,091. After the first iteration, the step is capped at 1e6.
- **No test can hang in-process on a regression.** Every non-subprocess invalid case still terminates in the old code, through underflow, max_iter or a TypeError.
- **Treating LP status 2 as indeterminate catches real HiGHS misreports** (see defect 3).

## Defects

1. **The LP direction re-verification accepts a bogus "separable" verdict when X is large in magnitude.**
   - The tolerance is `1e-7*(1+max|X|)`, independent of dw.
   - A pure-intercept direction (dw=0) gives residuals of ±db. It can never separate two-class labels, yet it passes once max|X| ≳ 1e6.
   - Repro: Xb=rng.normal(size=(50,2))*1e6 with random 0/1 labels. Real HiGHS returns `not_separable`. A stub returning status 0, fun=-1 and x=[0.05,0,0,…] gives `separable`, and `fit` then reports `separable_no_finite_optimum`.
   - Suggested fix: a per-row tolerance scaled by `1+|db|+|X_i|·dw`, or normalizing the X columns before the LP.
2. **Tiny-magnitude X gets a false `not_separable` verdict, and `fit` then reports converged=True on a problem with no finite optimum.**
   - The old code did this too, but the new docstring claims that an optimal value of 0 certifies nonseparability, which is false.
   - Repro: x=rng(0).normal(20), y=(x>0), X=(x*1e-10)[:,None]. The check returns `not_separable` (status 0, optimum −0.0), and `fit` returns converged `kkt_tolerance` after 11 iterations with w≈1.15e-9.
   - The verdict is correct at scale 1e-8 and wrong at 1e-10 and 1e-12, in 30 of 30 seeds.
   - Likely cause: HiGHS drops tiny matrix entries, combined with the absolute 1e-9 threshold.
   - Suggested fix: scale each column positively (for example by its max |value|) before the LP. Separability with dw ≥ 0 is invariant to positive column scaling.
3. **Behavior change, not a defect: real HiGHS returns status 2 (infeasible) for this always-feasible LP when X is around 1e-6 in scale.**
   - The sweep covered 60 seeds × n ∈ {30, 300, 1500}.
   - **Separable datasets:** 25 of 180 were reported infeasible. The old code fitted them as "not separable"; the new code correctly returns indeterminate.
   - **Non-separable datasets:** 16 of 180 were reported infeasible. With λ=0 they now return `separability_precheck_indeterminate` instead of fitting.
   - The normalization from defect 2 should remove this.
4. **Huge Python ints raise `OverflowError` rather than `InvalidProblem`.** `step0=10**400`, `b0=10**400` and `tol=10**400` all fail with "int too large to convert to float". The failure is early but has the wrong exception type.
5. **`validate()` still silently coerces X and o.** Complex X is accepted with only a ComplexWarning, so `fit(X+1e3j, …)` reports converged with the imaginary part dropped. String arrays are parsed as numbers. This is outside the listed controls but contrary to "no silent coercion".

## Concerns and nits
- **Runner overwrite guard.** The guard protects only `out_dir/synthetic_results.json`. With a new `--out-dir` and the default `--scratch-dir`, the git-ignored `artifacts/smart_overnight/2026-12-01/term_reweighting/last_fixture.npz` would be overwritten. Its current mtime is 22:24, so it has not been touched.
- **Untested status.** No test covers `step_underflow`, although `fit(X*1e200, y, None, 0.01)` triggers it.
- **API change.** `separable()` now raises `SeparabilityCheckFailed` instead of always returning a bool. Only the tests call it.
- **Iteration count.** `nonfinite_numerical_state` reports `iterations=it` for an iteration that did not complete. This is cosmetic.
- **Pre-existing memory cost.** The LP's dense n×n identity block uses about 3 GB at n=20k.
- **Sub-floor step0.** A step0 below 1e-20 is accepted and starts below the underflow floor. It still works: a subnormal step0 converged in 1,846 iterations.
