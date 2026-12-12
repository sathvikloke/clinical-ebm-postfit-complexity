# v10 R1 nested ridge head: return to Codex

**State: `EXECUTION_READY_FOR_CODEX`. Interpretation is pending with Codex.**

This return records what was executed and verified. It compares no outcomes and makes no performance claims. Claude did not join new ridge outputs to evaluation labels, and computed no ridge performance, contrasts, intervals or interpretation. Every selected-λ count below is a training-only tuning disposition, not a result about performance.

## Identity and timeline (UTC, 2026-12-06)

- **Assignment:** `regularized_head_v10_2026_12_06`. Hashes acknowledged:
  - bundle `389824759e84e8d9…ae9`
  - config `fcc93e389aaa9092…644`
  - manifest `71ed5bebb47fb4de…52ff`
- **Ownership:** acknowledged 07:38:08Z. Deadline 16:38:08Z, cleanup reserve from 16:08:08Z.
- **Commits:** source head at acknowledgment was `a8c95a8`. The checkout HEAD at execution was `4c928b0`, which only records the handoff, and base `19d046a` is an ancestor. The execution commit is the local commit that adds this file. It has not been pushed.
- **Sequence:**

  | Step | Time | Notes |
  |---|---|---|
  | Intake | 07:51:28Z | 8.3 s. No evaluation values read, no optimization. |
  | Pre-F0 AI review | — | Separate Claude subagent. Fixes applied; tests 24/24. |
  | F0 | 07:59:40Z | `296f615e53ab704f4975e07bccb93921f1703534ba91355e719e24c94a44a390` |
  | Fit | 07:59:55Z–08:00:10Z | 14.6 s, one coordinator process, one numerical thread. |
  | F1 | 08:00:19Z | `dada1164d525c98c8cf73d83c44befe83c950af0cdd2bf6005c7306b3c763081` |
  | Export | 08:00:20Z–08:00:21Z | |
  | Verify | 08:00:29Z | Pass, 0 findings. |
  | Post-export review | — | Separate Claude subagent. PASS_WITH_NOTES, 0 defects. |
  | Seal gen_1 | 08:04:14Z | |

- **Seal:** `artifacts/regularized_head/v10/seal/ACTIVE.json`.
  - index `0f6c762931865166244d10b57fc46c5b49687eb3bedb5d7af6c553da826f18ee`
  - `ANALYSIS_INPUTS` `bc57c8573a3661571444240b04ce8a11273e1924e7af3f0ee40a2849031f1936`
  - completion `41f84a44297814d8cbe43975c04dd3cd90428eae8f09fc1dcca700705172bcc0`
  - The post-seal read-only check and re-verification both pass.

## Coverage

**Contexts:** 183 expected, 183 accepted, 0 blocked.

| Block | Contexts |
|---|---|
| smart_transport | 3 |
| ctg | 45 |
| arrhythmia | 45 |
| diabetes | 45 |
| smart_development | 45 |

**Panels:**
- 1,647 nested panels: 1,242 from v8 `main_nested`, 404 from v7 inner, and 1 from the A2 override `half/r2029/f0/h0/c2/w1`.
- 549 tuning panels.

**Inner identities:** 4,392 expected, 4,392 terminal, 4,392 accepted. There were 0 failures, 0 second attempts and 0 interrupted adoptions.

**Final heads:**
- 69 new fits, for contexts that selected λ > 0.
- 114 reuses of v9 `FREE_MI`, for contexts that selected λ = 0. All equality checks passed: transforms, objective, convergence on the v10 objective, smoothing and cutoff.
- 4,461 scientific attempt starts in total (4,392 + 69).

**Exports:**
- 183 in total: 69 new `RIDGE_MI_NESTED.parquet` files and 114 exact aliases of the v9 `FREE_MI` files.
- Each export has a JSON sidecar with `labels_in_file: false`.
- References are in `prediction_references.csv`.

**Selected λ (training-only tuning disposition):**

| λ | Contexts |
|---|---|
| 0 | 114 |
| 1e-5 | 1 |
| 1e-4 | 8 |
| 1e-3 | 21 |
| 1e-2 | 29 |
| 0.1 | 9 |
| 1 | 1 |
| 10 | 0 |

- All 114 boundary selections are at the lower grid edge, λ = 0. None are at λ = 10.
- Per-block counts are in `coverage.json`.

**Access counters:** 0 new parent fits, 0 parent inference, 0 ridge evaluation-label joins, 0 evaluation values read before F1.

## Verification

### Producer checker (`verification_1.json`)

Coverage: 4,392 inner records, 183 selections, 69 new finals, 114 reuses, 183 exports, 114 aliases, 549 re-derived partitions and 1,464 panels authenticated.

| Quantity | Max observed |
|---|---|
| Objective (relative) | 4.1e-16 |
| ‖g‖∞ | 9.98e-9 (limit 1e-8) |
| Decrement | 6.2e-20 |
| Held BCE (absolute) | 2.2e-16 |
| Logit (absolute) | 0 |
| Raw gap | 5.3e-15 |

- All 8 corruption cases were detected for the intended reason.
- All 19 protected anchors and all 5,560 source files are unchanged.

### Separate post-export AI review (`post_export_review.json`)

The reviewer refit all 4,392 inner heads and 69 final heads with its own optimizer: scipy trust-exact plus a Newton polish.

| Quantity | Max difference |
|---|---|
| Objective (relative) | 6.1e-16 |
| θ (relative) | 2.6e-9 inner, 6.7e-8 final |
| Held BCE | 8.0e-10 |
| Exported logits, from recorded coefficients | 3.6e-15 |

- It reproduced the selection in 183/183 contexts.
- All 69 cutoffs were exact under the producer's operation order. In 17 of them the reviewer's own summation order gives a value one ulp away, and no evaluation probability lies within 1e-12 of a cutoff.
- All 114 aliases authenticate against the registry hashes for v9 `FREE_MI`.

### Pre-F0 AI review (`reviewer_pre_F0.json`)

There was one significant finding: recovery. Before this fix, an orphan attempt aborted the pass, and no second-attempt path existed. It was fixed before F0. The other findings:

- **Fixed:** F2, F5, F6 and F8.
- **Mitigated:** F7. `sources.py` was not changed after intake, and F0 binds it by hash and modification-time order.
- **Disclosed:** F3 and F4, below.
- **Not applicable:** F9. A structural scan of all 1,281 training panels found 0 constant columns.

### Receipt hashes

| Receipt | sha256 |
|---|---|
| verification_1 | `0509321b…e857` |
| post_export_review | `7b757df7…d1f9f` |
| reviewer_pre_F0 | `d75d94af…0aac` |
| corruption_suite_1 | `62c9cfb2…e3e8` |
| intake_receipt | `d8e28aa8…f902` |

The sealed `ARTIFACT_INDEX` carries the full hashes.

## Limitations and disclosures

1. **Thin selection margins.** The smallest best-versus-runner-up gap in mean training-tuning BCE is 5.6e-9, in `diabetes/full/r2028/f0`. Six more Diabetes contexts have gaps between 1e-8 and 8e-8. These are about 7–100 times the reviewer's cross-optimizer held-BCE discrepancy. Selection is reproduced, but those contexts are numerically close calls.
2. **SMART-development tuning clones (F4).** V_j is authenticated by the registry fold digest and the v7 identity digests. That the original v5/v6 clone was fitted on D_j rests on historical receipts only.
3. **Producer digest guard (F3).** The v8 identity `fit_rows`/`held_rows` comparison and the v7 four-digest comparison are not exercised by a dedicated corruption fixture. The ancestry fixture covers a check that is structurally always satisfied.
4. **Checker gaps noted by the post-export reviewer.** The reviewer independently covered each of these across all 183 contexts. The checker was not amended after F0.
   - An F1 context entry without inner records would be skipped silently.
   - The `selection.json` mean and fold losses are not compared.
   - Reused records and aliases are authenticated against F1 rather than the registry v9 hashes.
   - Freeze ordering relies on producer-written events.
   - `design_threshold` and the evaluation source readers are shared with the producer.
5. **Self-reported boundary.** `evaluation_values_read_before_F1=false` is self-reported and is supported by code structure and event order. It cannot be proven from the artifacts.
6. **AI reviews only.** Both reviews were separate Claude subagents, not human review.
7. **Single process.** The run used one coordinator process. The four-worker ceiling was not needed.

## Tracked files (`docs/results/regularized_head_v10/`)

- **Tables:**
  - `context_summary.csv`, `selected_lambda.csv`, `held_losses.csv`
  - `inner_fit_summary.csv`, `final_heads.csv`, `failures.csv` (empty)
  - `prediction_references.csv`, `comparator_references.csv`, `source_references.csv`
  - `runtime_cost.csv`, `coverage.json`
- **Inputs map:** `ANALYSIS_INPUTS.json`.
- **Method note:** `METHOD_AND_REPRODUCTION.md`.

These hold aggregates, coefficients, hashes and identifiers only. Prediction files and panels stay under `artifacts/` and are untracked.

## Decisions for Codex

- Saved-prediction comparisons for `RIDGE_MI_NESTED` against the comparators in `comparator_references.csv`. These are:
  - v9 `FREE_MI` and `EXACT_A100`;
  - the inherited primary `EXACT_NEST_CAL_*`;
  - the historical contextual arms.

  All statistics, intervals and interpretation are Codex's.
- Whether the 114 λ = 0 aliases should be treated as identical-by-construction to `FREE_MI` in the contrasts.
- Whether the thin Diabetes selection margins need a sensitivity note.

## Read-only commands

```sh
.venv/bin/python scripts/regularized_head_v10.py status --config configs/regularized_head_v10.json
PYTHONPATH=src .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_regularized_head_v10_solver.py tests/test_regularized_head_v10_pipeline.py
PYTHONPATH=src .venv/bin/python -c "from ecg_regularized_head_v10 import common as C, package as K; from ecg_regularized_head_v10.cli import real_env; from ecg_regularized_head_v10.verify import verify; e=real_env(C.CONFIG); a=C.read(e.p('seal/ACTIVE.json')); print(K.post_check(e, C.REPO/a['generation'])['pass'], verify(e)['pass'])"
```
