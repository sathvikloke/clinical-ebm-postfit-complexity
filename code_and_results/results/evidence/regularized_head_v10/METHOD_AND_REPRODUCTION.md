# v10 R1: nested ridge two-component head — method and reproduction

This note covers the implementation and how to rerun it. It is not an interpretation of results; Codex owns outcome comparisons.

## Inputs

For each of the 183 v9 contexts:

- **Ordinary training panel T:** the accepted v9 `train_inputs.parquet`, with columns `row_key, row, cal_fold, z_base, I_raw, label`. It is authenticated through the v9 gen_3 seal (`ACTIVE.json` → `ARTIFACT_INDEX.json`) and the v9 intake registry.
- **Nested panels, for each calibration fold j:** three held panels W_jk from parents trained on D_j minus W_jk, where D_j = T minus V_j.
  - v8 contexts: `fits/ebm__main__nest__c{j}__w{k}`.
    - Authenticated by the active v8 closure index and `context_freeze.models.main_nested`.
    - Fit and held row digests are matched to `ecg_public_selection_v8.data.memberships` (or to SMART transport `memberships.json`) via v8 `ids_digest`.
  - SMART development: v7 `private/inner/{pid}/c{j}/w{k}`.
    - Authenticated by the v7 index, which is bound by v7 F2 and, through it, by the config-pinned A2 F2.
    - Digests are checked with v7 `array_digest`.
    - Exactly one identity, `half/r2029/f0/h0/c2/w1`, is read from the A2 package.
  - Labels come from a keyed join to T on the explicit saved `row` column.
- **Tuning folds V_j:** the original clone c_j held components, which equal the T panel rows with `cal_fold == j`. For v8, the clone completion identity confirms the clone was fitted on D_j and held out V_j.
- **Evaluation components (read only after F1):**
  - v8 contexts: the accepted v9 scoring receipt's `components_path`.
  - SMART development: the registry `eval_cache_path`.
  - Keys must equal the accepted v9 `FREE_MI` export keys exactly.

## Model

- **Features:** `F = [M, I]` with `M = z_base − I_raw` and `I = I_raw`.
- **Standardization:** each fitting subset uses its own mean and population RMS. At positive lambda a zero-RMS column gets scale 1, so its centred values are exactly zero; its slope is kept and penalized.
- **Targets:** smoothed within each fitting subset, `(n1+1)/(n1+2)` and `1/(n0+2)`.
- **Objective:** `J = Σ[T·log(1+e^{−η}) + (1−T)·log(1+e^{η})] + n·λ/2·(w_M² + w_I²)`, with an unpenalized intercept.
- **Derivatives:** gradient `Xᵀ(σ(η)−T) + nλPθ` and Hessian `Xᵀ diag(σ(1−σ)) X + nλP`, with `P = diag(0,1,1)`.
- **Solver:** damped Newton with Cholesky and no jitter.
  - Start from `logit(mean T)` with zero slopes.
  - Armijo constant 1e-4, step factor 0.5, at most 32 trials and 100 iterations.
  - Uses the v9 rounding-resolution rule.
  - Converged when `max|g| ≤ 1e-8` and `gᵀH⁻¹g/n ≤ 1e-12`.
- **Acceptance:** the penalized mean objective must not exceed the intercept-only mean objective by more than 1e-10. Raw and standardized logits must agree within `1e-10 + 1e-12·|η|`.
- **λ = 0:** keeps the v9 zero-scale and rank rejection (`σmin ≤ 1e-12·σmax`).

## Selection

The fixed grid is λ ∈ {0, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1, 10}.

1. For each λ and each fold j, fit on the D_j nested panel.
2. Score V_j using that head's stored transforms.
3. Take the hard-label probability BCE, with probabilities clipped to [1e-15, 1−1e-15] (`ecg_smart_reciprocal.metrics.bce`).
4. Compute the equal-weight mean of the three fold BCEs.
5. Select the minimum. Ties within 1e-12 go to the largest λ.

If any of a context's 24 candidate identities fails, that context's selection is blocked (`BLOCKED_INCOMPLETE_GRID`). For a selected context:

- **λ > 0:** refit once on the full T panel. The cutoff is `design_threshold(y_T, p_T, 0.9)`, using `probability >= float(cutoff_repr)`.
- **λ = 0:** reuse the accepted v9 `FREE_MI` record and export after these equality checks: transforms, objective, convergence on the v10 objective, smoothing and cutoff. Its evaluation output is an exact alias of the v9 file.

## Freezes

- **F0** (`freezes/F0.json`) binds:
  - intake, the source manifest and the context matrix;
  - producer and checker code;
  - config, bundle and manifest hashes;
  - test and reviewer receipts;
  - solver and selection constants;
  - access boundaries and the deadline.
- **F1** (`freezes/F1.json`) binds every inner and final disposition, held loss, selection, coefficient and cutoff, before any evaluation component values are read.

## Commands

Run all commands from the repository root. Each one requires the config.

```sh
.venv/bin/python scripts/regularized_head_v10.py --help
.venv/bin/python scripts/regularized_head_v10.py status --config configs/regularized_head_v10.json
PYTHONPATH=src .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_regularized_head_v10_solver.py tests/test_regularized_head_v10_pipeline.py
```

Read-only re-verification of the sealed package needs no fitting and no writes:

```sh
PYTHONPATH=src .venv/bin/python -c "from pathlib import Path; from ecg_regularized_head_v10 import common as C, package as K; from ecg_regularized_head_v10.cli import real_env; from ecg_regularized_head_v10.verify import verify; e=real_env(C.CONFIG); a=C.read(e.p('seal/ACTIVE.json')); print(K.post_check(e, C.REPO/a['generation'])['pass'], verify(e)['pass'])"
```

The verbs `intake`, `freeze`, `fit`, `freeze-heads`, `export`, `verify` and `seal` write records. They are resumable but never overwrite accepted records, and they refuse duplicate coordinators through `lock/OWNER.json`.
