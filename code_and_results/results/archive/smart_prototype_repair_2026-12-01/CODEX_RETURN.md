# Return: targeted synthetic optimizer repair and two conference diagnostic figures

**Status: complete.**
- **Timing:** acknowledged 2026-12-02T05:45:51Z against a two-hour cap of 07:45:51Z. Finished at about 06:20Z, roughly 35 minutes elapsed.
- **Basis:** assignment SHA256 `365a3476…`, verified. HEAD at acknowledgment was `7c87c78` with a clean tree.
- **Boundaries:** clinical fits, clinical inference, outcome reads, model pickles loaded, new statistical analyses and statistical scripts rerun are all 0. No push.
- **Delegation:** one separate reviewer subagent (same model family; not independent human review).
- **Concurrent commit:** `5d1693c`, a Codex delivery record touching only the delivery JSON, STATE and TASKS, landed during the run. It is benign, and no owned file overlapped.

## Priority 1: the prototype optimizer repair (`src/ecg_smart_term_reweighting_prototype/optimizer.py`)

**Reproduced on toy data in timeout-guarded subprocesses** (`reproduction.md`, `reproduction/old_1e08642_paths.json`):
- With the code at `1e08642`, `step0=NaN` and `step0=inf` **never returned and were killed at 10 s**.
- LP solver statuses 1, 2, 3 and 4, injected by a controlled stub, were each read as "not separable", and the λ = 0 fit then reported **converged**.
- Invalid `b0`, `w0`, `tol` and `max_iter` values gave nonfinite results, late or unhelpful errors, silent bool/string coercion, or `iterations = −3`.
- The pre-fix regression receipt is 52 failed / 1 passed, with TimeoutExpired on the NaN/inf cases. The first pre-fix attempt hung in-process and is preserved as a failed receipt.

**Repairs** (two cycles; details in `repair_summary.md` and `review/repair_log.md`):
1. **Input validation before any work.** `tol` and `step0` must be finite and > 0. `b0` must be finite. `max_iter` and `max_backtracks` must be positive integers. Booleans, strings, `None`, complex values and overflow-sized integers are rejected. `w0` must be a finite real vector of exactly length p.
   - **Decision:** a finite negative `w0` is still projected to w ≥ 0, as before, and this is now recorded in `Fit.warm_start_projected`.
   - X and o now reject complex, string and object dtypes.
2. **Bounded backtracking.** An explicit cap returns `backtracking_limit_nonconverged`; its default can never pre-empt the existing underflow stop. A step is accepted only if the trial loss and the bound are finite, which fixes an overflow-accepted step at `step0 = 1e300` that dates from `1e08642`. A nonfinite state returns `nonfinite_numerical_state`. No cap is reported as success.
3. **Explicit LP disposition.**
   - The formulation (maximize Σt subject to t ≤ s, with boxed variables) is always feasible and bounded. So a certified-infeasible status cannot mean "no direction" here; only an optimal value of 0 does.
   - Status 0 gives `not_separable`, or `separable` only after the returned direction is re-verified.
   - Statuses 1, 2, 3 and 4, a nonfinite optimum, or a failed direction give `indeterminate`.
   - `fit(λ=0)` then returns `separability_precheck_indeterminate`, and `separable()` raises `SeparabilityCheckFailed` instead of returning False.
   - **Repair 2:** the LP now runs on column-normalized X. The separate review showed that the `1e08642` check was wrong on separable toy data at extreme scales: 0 of 60 correct at ~1e-10 and 21 of 60 wrong at ~1e-6. After repair 2, 480 of 480 sweep datasets are correct.
4. **Runner.** It emits `precheck` and `warm_start_projected`, writes to explicit output paths, and refuses to overwrite existing results or its scratch fixture without `--overwrite`.

**Valid-input regression**
- **Tests:** 122 pass, exit 0. That is the 39 existing tests unchanged plus 83 new ones (`receipts/pytest_POST_FIX_repair2.txt`).
- **The same 16 documented toy cases:** objectives **bitwise identical** to the overnight run, with identical iterations and termination, all converged, and KKT ≤ 9.8e-8. The −4.1e-5 gap to the reference solver at ρ = 0.999, λ = 0 is unchanged; it was already attributed to the reference solver's shortfall.
- **Sweep:** 840 old-versus-final fit configurations show 0 differences.

**Remaining concerns, not repaired**
- The LP verdicts are numerical, made under HiGHS tolerances.
- The LP's dense n×n block is pre-existing and needs about 3 GB at n = 20k.
- The iteration count at early stops includes the incomplete iteration, as before.

**Provenance**
- `intake.json` records the `1e08642` code hashes (optimizer `ec327bb1…`, runner `39c319a2…`, tests `b571c6cf…`).
- The overnight receipt still records those hashes and has not been rewritten. It now describes historical code, not the working tree.
- This packet's `package_receipt.json` authenticates the repaired code.

**Scope of the defects:** they were in synthetic prototype code only. They did not generate, alter or touch any v6 clinical result, and they say nothing about the half-data reversal.

## Priority 2: two diagnostic figures (`figures/`)

Both figures were rendered by the new `scripts/smart_conference_diagnostics/render.py`, using only the authenticated tables in `smart_conference_failure_diagnosis_2026-12-01/`. Source hashes, exact row keys, and original and display values are in `figures/source_map.json` and `figures/plot_inputs.csv`. The captions are in `figures/captions.md`.

- **`figA_fixed_alpha_bce` (PNG and SVG).**
  - **Content:** evaluation BCE difference versus α = 1 for every α ∈ {0, .25, .5, .75, 1}. Full and half training, with separate raw and calibrated panels on a shared y-axis, signs preserved.
  - **Labels:** post-result descriptive means.
  - **What is not drawn:** no error bars (the table has none), and no winner marking.
- **`figB_conservative_allowance` (PNG and SVG).**
  - **Panel a:** gap against allowance for all 45 contexts, with an identity line. Zero-gap contexts are hollow, and the single ineligible context, `half/r2029/f3/h0`, is labelled.
  - **Panel b:** the stored allowance/gap ratio for the 10 full and 17 half positive-gap contexts on a log scale, with the stored medians of 8.04 and 9.02. Zero-gap contexts are omitted because they have no finite ratio.
  - **Caption:** states that the allowance is the SE of three absolute fold losses, not of paired differences.

Both images were inspected for clipping, overlap, sign and omissions. One layout fix cycle was applied to Figure B. A re-render gives identical hashes.

## Verification
`verification.json` reports all 32 checks passing. They cover:
- the assignment hash;
- unchanged diagnosis, overnight, methods-evidence and v6 packages;
- historical hashes;
- figure and source-map hashes;
- test, runner and sweep receipts;
- CRLF, whitespace and email checks.

## For Codex
- **Interpretation:** all of it is yours. The figures copy approved values and add no claim.
- **Term-head and nested scalar experiments:** none was assigned and none was run.
- **Before any future real-data λ = 0 use:** the LP would need a sparse formulation and an explicit policy for indeterminate verdicts. The contracts already specify λ > 0.
