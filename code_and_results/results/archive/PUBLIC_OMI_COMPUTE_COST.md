# Public OMI computation cost and pair support

The 117 completed fits accumulated **83.742 recorded fit-wall hours**. This is a sum of the per-fit execution timers, not elapsed calendar time, exclusive accelerator hours, energy use, or inference latency. M_FULL, auxiliary STEMI supervision, and ordinary BCE have the same ECG-to-OMI inference graph and **2,655,361 parameters on that graph**. Their training objectives and training-only modules differ.

This supplement was derived from existing run recipes/results and source code on November 18, 2026. It did not read patient predictions or waveforms, run inference, retrain models, or benchmark hardware. It supplements the scientific comparison without interpreting held-out efficacy.

## Completed computation accounting

| Family | Distinct fits | Recorded fit-wall hours | Optimizer updates |
|---|---:|---:|---:|
| E1: tuning and selected additional seeds | 72 | 64.415 | 379,236 |
| E2: factorial controls | 12 | 2.131 | 13,464 |
| E3: assignment controls | 9 | 1.596 | 10,098 |
| E5: reduced training budgets | 18 | 5.193 | 36,215 |
| E6: native resolution | 6 | 10.407 | 30,668 |
| Total | 117 | 83.742 | 469,681 |

The execution inventory contains 12 additional selected-seed aliases. They contribute no additional fit to this accounting. The retained result histories may omit discarded work from interrupted epochs or attempts, so the summed timers need not capture every unit of research expenditure. All 117 completed fits are included, rather than only selected or favorable models.

| E1 method | Four tuning fits, hours | Three selected fits, hours | All six unique fits, hours |
|---|---:|---:|---:|
| C_BCE | 1.902 | 1.280 | 2.641 |
| C_AUX_STEMI | 2.183 | 1.382 | 2.947 |
| M_FULL | 4.041 | 2.798 | 5.603 |

The selected-three column overlaps the four-trial column: the selected seed-2027 fit is one of those tuning trials. **Do not add these columns.** All-six includes the four tuning trials and the selected seed-2028/2029 fits exactly once. Timers include training and validation activity with the implementation's checkpoint/resume timing behavior. They are execution observations, not controlled speed comparisons.

## Selected E1 checkpoints and their completed training cost

| Method | Seed | Selected epoch | Selected updates | Completed epochs | Recorded fit minutes |
|---|---:|---:|---:|---:|---:|
| C_BCE | 2027 | 23 | 4,301 | 35 | 32.47 |
| C_BCE | 2028 | 15 | 2,805 | 27 | 23.11 |
| C_BCE | 2029 | 13 | 2,431 | 25 | 21.24 |
| C_AUX_STEMI | 2027 | 26 | 4,862 | 38 | 37.09 |
| C_AUX_STEMI | 2028 | 7 | 1,309 | 19 | 17.50 |
| C_AUX_STEMI | 2029 | 19 | 3,553 | 31 | 28.35 |
| M_FULL | 2027 | 6 | 1,122 | 18 | 74.21 |
| M_FULL | 2028 | 22 | 4,114 | 34 | 60.71 |
| M_FULL | 2029 | 7 | 1,309 | 19 | 32.97 |

Cost includes the subsequent patience epochs needed to select and stop the run; the selected checkpoint's epoch is not its full training expenditure. M_FULL seed 2027 selected epoch 6/update 1,122, which supplies the fixed budget for E2/E3. All 21 E2/E3 fits reached that 1,122-update budget and used their final checkpoints, with the original 14,960-update cosine horizon retained.

## Architecture and inference requirements

| Method | Total training parameters | ECG-to-OMI path parameters | Additional training module |
|---|---:|---:|---|
| C_BCE | 2,655,361 | 2,655,361 | None |
| C_AUX_STEMI | 2,655,618 | 2,655,361 | 257-parameter auxiliary STEMI head |
| M_FULL | 2,696,513 | 2,655,361 | 41,152-parameter contrastive projector |

Parameter counts were independently recomputed by instantiating the source models on CPU and counting parameters; they match the stored E1 run results. The common backbone contributes 2,655,104 parameters and the OMI linear head contributes 257. The backbone is a 1D residual convolutional network with GroupNorm and global average pooling. It accepts a waveform with shape `[batch, 12, time]`. Its forward path applies only the backbone and OMI head; it does not accept STEMI, angiography timing, clinical labels, or other metadata. The projector and auxiliary head are invoked by the training objective, not by this inference path.

Structural parity supports the limited statement that these methods do not require extra inference features or an additional inference network branch. **Measured latency, throughput, peak memory, and energy parity remain unmeasured.** No latency or hardware-efficiency claim follows solely from equal parameter counts. Native 500 Hz inputs preserve parameter count while doubling time samples and changing effective temporal receptive fields; they are not computationally equivalent inputs.

## Pair support and reduced-data coverage

| Experiment | Fits checked | Training patients / records | Pair support among supervised anchors | Negative count per eligible anchor |
|---|---:|---:|---:|---:|
| E2: all four arms, all seeds | 12 | 11,910 / 12,573 | 100% in every epoch | 4 |
| E3: REAL and both shuffles, all seeds | 9 | 11,910 / 12,573 | 100% in every epoch | 4 |
| E5: M_FULL, 50% budget | 3 | 5,951 / 6,280 | 100% in every epoch | 4 |
| E5: M_FULL, 25% budget | 3 | 2,972 / 3,153 | 100% in every epoch | 4 |

The corresponding E5 BCE and B* fits used the same patient/record counts at each budget and no pair loss. All checked E2/E3/E5 histories recorded zero missing-positive and missing-negative events. Thus a result cannot be explained by a complete absence of pair supervision in these runs. This is evidence from recorded training diagnostics, not a reconstruction of every sampled pair or an independent rerun of candidate-pool membership. Eligibility and excluded-patient membership remain governed by the frozen split/subset manifests and the execution checks.

In E3's REAL-arm histories, the two within-OMI shuffle streams left a mean **89.334%** and **89.347%** of individual STEMI assignments unchanged across the 18 recorded seed/epoch contexts. The ranges were 89.135–89.605% and 89.152–89.673%, respectively. This is compatible with shuffling an imbalanced binary assignment while preserving its within-OMI counts; it is not evidence that the RNG failed. Approximately 10.7% of assignments changed globally. Describe the controls as the specified within-class shuffles, rather than claiming that every assignment was replaced or that these two streams establish a permutation null distribution.

## Timing and memory limits

The recorded runs used MPS on the local Apple-silicon machine. The decision history documents substantial contention when two pair-loss jobs ran concurrently and allocator-related swap slowdown before the `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4` scheduling/runtime change. M_FULL seed 2027 includes that transition. Resumes and concurrent workloads further limit direct timing comparisons. The measured six-fit totals are useful expenditure accounting, but do not establish an intrinsic twofold training slowdown or a portable hardware-cost ratio.

The run field `driver_allocated_bytes` is a terminal `torch.mps.driver_allocated_memory()` observation. It is not a recorded peak and cannot support peak-memory rankings. These observations remain available in the detailed cost CSV, with that meaning preserved. No new benchmark was needed to determine the existing graph structure or retained execution expenditure.

## Evidence and reproducibility

November 22 independent reproduction: `.venv/bin/python scripts/verify_public_omi_cost.py` checks all eight saved outputs against the hashed recipes/results and source model. All 238 source hashes and 4,083 numerical checks passed. The original ad-hoc generation command was not retained; this new script closes the reproducibility gap without rewriting the historical cost tables. The aggregate receipt is `artifacts/public_omi_analysis/v1/rechecks/2026-11-22/cost_evidence.json`.

Aggregate machine-readable outputs are local under `artifacts/public_omi_analysis/v1/cost/`: `summary.json`, `fit_costs.csv`, `selected_e1.csv`, `family_costs.csv`, `e1_search_cost.csv`, `architecture.csv`, `support.csv`, and `support_summary.json`. The summary includes SHA256 identities for every consumed run recipe/result, plus the model and training sources. No patient rows or native patient identifiers are included.

Accounting uses `queue/inventory.json` entries with `kind == "fit"`, reads each matching `runs/<cell_id>/result.json`, sums `wall_seconds` and `updates`, and joins selected E1 exports to their `artifact_cell` in the freeze. Pair support is `sum(history.pair_anchors) / sum(history.supervised_slots)` for the actual recorded histories. Negative-count assertions compare the fourth-count bin to pair-anchor totals in each epoch. The architecture count sums parameter elements in `OMINet.backbone` and `OMINet.head` separately from `projector` and `aux`.

Relevant definitions are in [the model implementation](../../src/ecg_public/model.py), [training records and timing](../../src/ecg_public/train.py), [the execution decisions](../../status/DECISIONS.md), and [the frozen analysis handoff](../superpowers/plans/2026-11-18-codex-results-analysis.md). Cost extraction leaves the frozen input package and running statistical analysis unchanged.
