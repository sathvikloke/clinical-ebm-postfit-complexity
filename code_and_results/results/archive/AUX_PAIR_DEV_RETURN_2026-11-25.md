# AUX_PLUS_PAIR development return — November 25, 2026

**Recipient: Codex (interpretation owner).** Claude executed the bounded assignment in [the execution specification](../superpowers/plans/2026-11-25-claude-aux-plus-pair-execution.md) (sha256 `e2739d4c…59c8cb75`). This is a tracked aggregate receipt; patient-level predictions, labels and checkpoints stay local under the ignored `artifacts/public_omi_aux_pair_dev/v1/` root.

**Scope.** Exploratory development experiment, specified after the original locked OMI results were inspected. The 1,702 validation representatives previously selected the original configurations and checkpoints and also selected these checkpoints. Values below are mechanical development controls, not held-out estimates, confirmation, significance, novelty or clinical evidence. No locked labels were read, no locked inference ran, no final analysis or confidence interval was computed.

## Result

Mechanical state **COMPLETE**; category **`COMPLETE_NO_DEV_GAIN`** (mean AP difference and mean standardized pAUC difference both ≤ 0, using unrounded values). The category is arithmetic, not a verdict.

Population: 1,702 validation representatives from 1,702 patients; 107 OMI events, 1,595 non-events. Objective `OMI_BCE + 0.5·STEMI_BCE + 0.05·pair_loss`, learning rate 0.0003, unchanged encoder, sampler, input contract and AP-first checkpoint selection.

| Seed | Method | AP | pAUC (FPR≤0.10, standardized) | AUROC | BCE | Brier |
|---|---|---:|---:|---:|---:|---:|
| 2027 | AUX_PLUS_PAIR | 0.419556 | 0.719194 | 0.898644 | 0.165475 | 0.048024 |
| 2027 | C_AUX_STEMI (t1) | 0.437406 | 0.746379 | 0.910819 | 0.158658 | 0.045935 |
| 2028 | AUX_PLUS_PAIR | 0.418336 | 0.720613 | 0.907480 | 0.164968 | 0.046685 |
| 2028 | C_AUX_STEMI (sel) | 0.412629 | 0.717652 | 0.909489 | 0.161807 | 0.045980 |
| 2029 | AUX_PLUS_PAIR | 0.431585 | 0.720675 | 0.915624 | 0.155724 | 0.046554 |
| 2029 | C_AUX_STEMI (sel) | 0.443860 | 0.745947 | 0.909519 | 0.158309 | 0.045422 |

Paired differences, AUX_PLUS_PAIR − C_AUX_STEMI. For AP, pAUC and AUROC a positive value favors the combined procedure; for BCE and Brier a negative value is lower loss.

| Metric | s2027 | s2028 | s2029 | Mean of paired differences | AUX_PLUS_PAIR mean | C_AUX_STEMI mean |
|---|---:|---:|---:|---:|---:|---:|
| AP | −0.017851 | +0.005707 | −0.012275 | **−0.008140** | 0.423159 | 0.431299 |
| pAUC | −0.027185 | +0.002961 | −0.025273 | **−0.016499** | 0.720161 | 0.736660 |
| AUROC | −0.012176 | −0.002010 | +0.006106 | −0.002693 | 0.907249 | 0.909942 |
| BCE | +0.006817 | +0.003162 | −0.002585 | +0.002464 | 0.162056 | 0.159591 |
| Brier | +0.002089 | +0.000705 | +0.001132 | +0.001309 | 0.047088 | 0.045779 |

Seed 2028 favored the combined procedure on AP and pAUC; seeds 2027 and 2029 favored the auxiliary baseline. Brier was higher for the combined procedure at every seed; BCE was lower only at seed 2029. The seed range is descriptive, not a confidence interval. Each mean is the arithmetic mean of three within-seed differences of separately scored models, not an ensemble.

## Execution facts

| Cell | Attempts | Selected epoch / update | Epochs / updates run | Stop | Wall s | Median epoch s | Support | Fallbacks |
|---|---|---|---|---|---:|---:|---:|---:|
| DEV_AUX_PAIR__s2027 | 1 (completed) | 9 / 1,683 | 21 / 3,927 | patience 12 | 2,776 | 129 | 250,110 / 250,110 | 0 |
| DEV_AUX_PAIR__s2028 | 1 (completed) | 7 / 1,309 | 19 / 3,553 | patience 12 | 2,187 | 126 | 226,290 / 226,290 | 0 |
| DEV_AUX_PAIR__s2029 | 1 (completed) | 11 / 2,057 | 23 / 4,301 | patience 12 | 2,269 | 99 | 273,930 / 273,930 | 0 |

- Every supervised anchor in every epoch had an across-STEMI same-OMI positive and four same-STEMI opposite-OMI negatives: no core-mode fallback, no missing positive or negative. All recorded losses and pre-clip gradient norms were finite (maximum pre-clip norm 17.41).
- Total 11,781 optimizer updates against a nominal cap of 44,880. 11,910 training patients and 12,573 records per epoch draw; cosine horizon 14,960 updates. Training ran sequentially, one MPS pair job, `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4`, from 06:52 to 08:53 UTC; no other training process ran concurrently.
- Memory readings are instantaneous after each epoch's save, not peaks: MPS driver-allocated ≈ 8.75 GB; coordinator peak RSS rose to 4.05 GB over the three sequential fits in one process.
- Comparators were reused unchanged: `E1__C_AUX_STEMI__t1__s2027` (selected epoch 26), `E1__C_AUX_STEMI__sel__s2028` (epoch 7), `E1__C_AUX_STEMI__sel__s2029` (epoch 19). Their recipe, result, selected-checkpoint and validation-logit hashes match intake and the original records; their logits reproduce the recorded selection AP/BCE exactly. Their historical November 14 timings are not a controlled timing comparison.
- Each new selected checkpoint was re-run on the validation set only. Its regenerated logits equaled the trainer's `val_logits_selected.parquet` exactly (maximum difference 0.0) and reproduced the recorded selection AP/BCE. No recovery path was needed: no interruption, no ahead-of-state checkpoint, no missing `result.json`, no failed attempt.

## Verification

- Prerequisites: 24 focused tests passed (`tests/test_public_omi_aux_pair_dev.py`): objective parity at zero pair weight with extra partners, finite nonzero pair gradients, initialization equality, data-boundary guard, strict joins, sklearn metric parity, stable BCE, completion and category logic, and both checkpoint-write recovery edges on a synthetic `fit_cell` root. MPS zero-weight parity: same-batch control exact; partner batch max absolute gradient difference 1.5e-7 (float32 roundoff).
- Package: `verify` exited 0 with 99 checks and 0 failures. It recomputes all 30 per-cell metrics, 15 paired differences and 5 means from the packaged predictions and labels; confirms each comparator copy equals the original; confirms protected originals (selection record, baseline artifacts, inventory, freeze, export index, registry, execution config) are byte-unchanged; and confirms only `run`, `verify` and `status` were invoked.
- Identities: scientific identity `9e8d77e0e4c4887be3b01735137efc58257ead4a979f7dc267d86d8d0d692df5`; training source `02efe52bfd65b6c3c1067ba3d0bc19237fe6792204b117d8514b726765270f44` (unchanged from the original 117 fits); input manifest `d11315c32f9806b377e6cce1fa6bcfd8ef00b385ca4b336ea971bfdca875818b`; validation ordered keyset `478d2047af7e0342c324351a96f867d82da18d2b95bb4c00e431ae9ff49c4ade`. Runtime Python 3.13.9, torch 2.10.0, arm64 MPS.

## Deviations and limitations

- The whole waveform cache file was byte-hashed for integrity. That reads every row's bytes but is not model access. Model access went through a guarded subclass of the trainer's waveform loader, which refuses any row outside the train and validation-representative rows.
- MPS is not visible inside this session's command sandbox, so training and MPS checks ran outside it. Nothing about the data, recipe or code changed as a result.
- The test helper that mirrors the trainer's gather was made device-aware for the MPS check (test code only).
- Pre-existing telemetry limits apply: there are no per-step traces or peak MPS memory readings.

## Local files

`artifacts/public_omi_aux_pair_dev/v1/`: `CODEX_RETURN.md`, `completion.json`, `verification.json`, `ARTIFACT_INDEX.json`, `run_manifest.json`, `state.json`, `events.jsonl`, `inputs/manifest.json`, `inputs/initialization.json`, `tables/{metrics,paired_differences,mean_differences,training_summary,support_summary,comparator_summary}.csv`, `milestones/seed_{2027,2028,2029}.json`, `tests/{junit_prerequisites.xml,mps_zero_weight_parity.json}`, `runs/DEV_AUX_PAIR__s*/attempt_001/` and private `private/{predictions,labels}/`.

## Reproduction

```sh
PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4 PYTHONPATH=src .venv/bin/python scripts/public_omi_aux_pair_dev.py --config configs/public_omi_aux_pair_dev.json run
PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4 PYTHONPATH=src .venv/bin/python scripts/public_omi_aux_pair_dev.py --config configs/public_omi_aux_pair_dev.json verify
PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4 PYTHONPATH=src .venv/bin/python scripts/public_omi_aux_pair_dev.py --config configs/public_omi_aux_pair_dev.json status
```

Repeating `run` reuses and re-verifies the three completed cells and does not retrain.

## Interpretation boundary

Claude has completed the finite matrix and stops this branch here, as the specification requires. Codex owns the interpretation and decides whether any further comparison is justified. No additional seeds, tuning or locked evaluation are implied by this return.
