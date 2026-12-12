# CODEX_RETURN: SMART capacity and candidate-alignment v3 (smart_capacity_alignment_v3)

**Terminal category: `DEVELOPMENT_READY_FOR_CODEX`.** The finite package is complete: 255 new evaluations, the 15 reused compact additive controls, 30 adaptive aliases and 8 training-only rank probes. The producer verification returned complete with 0 errors. The separate independent checker returned PASS.

This category records that the evidence exists and was mechanically checked. It does not mean any hypothesis succeeded. All values are exploratory development evidence on data that has already informed several design rounds. Statistical inference, clinical meaning and contribution decisions belong to ChatGPT/Codex.

No external predictors or outcomes were read. No external model was scored. The BI-1 external-preview caveat is unchanged. All v1/v2 artifacts and sources are byte-identical to a snapshot of 5,043 files taken before the first v3 cell completed. No process from this campaign is still running.

## 1. Execution receipt

| Item | Value |
|---|---|
| Handoff packet | All 6 hashes matched `status/SMART_CAPACITY_ALIGNMENT_HANDOFF_2026-11-27.json` (main `e7b2b286…`, config `449585b4…`). HEAD was `38d89c3`. |
| Coordinator check | No v3 coordinator existed and the output root was absent. One coordinator was used (fcntl lock, heartbeat). |
| New code | `src/ecg_smart_capacity_v3/science.py` (frozen scientific core, `75adcafb41e5…`). `analysis.py` and `verify.py` are operational, not frozen. Runner `scripts/smart_capacity_alignment_v3.py` with `run`/`status`/`verify`. Independent checker `scripts/check_smart_capacity_v3.py`. Table printer `scripts/summarize_smart_capacity_v3.py`. |
| Synthetic tests | `tests/test_smart_capacity_v3.py`: 24 invariant tests pass (synthetic data in temporary directories only). |
| Freeze | `freeze.json` digest `4f06b08bc281…a928ed`, created 2026-11-27T17:16:02Z, before any real fit. It covers 18 hashed scientific sources and inputs, 7 pinned library sources, the runtime, every resolved constructor parameter, the resolutions and the v2 reuse receipts. |
| Runtime | interpret 0.7.8, scikit-learn 1.6.1, numpy 2.1.3, scipy 1.15.3, pandas 2.2.3, Python 3.13.9 (arm64), one thread per worker |
| Profiling | 1 worker ran 2 required tasks, both kept in the matrix: the 8 probes in 16.7 s, and `NAT_F_K10_B16` r2027 f0 in 39.4 s. Peak RSS was 281 MB. |
| Main run | 4 workers; 238 tasks; 3,736 s wall time |
| Post-fit | Bridge, diagnostics, aliases, latency, aggregation and verification took 747 s, of which verification was 554 s. |
| Active time charged | **1.261 h** of the 24 h cap. There was no unclean session. |
| Fit calls | **9,372** of the 9,788 allowed (detail in section 9). |
| Retries | 0 failed, 0 interrupted, 0 second attempts, 0 abandoned fits. |
| Bag/estimator instances | 28,368 of the 32,312 cap |

### Resolutions recorded before fitting

1. **Feature-list names.** The config names `compact_predictors25` and `full_predictors74` are the manifest keys `compact_predictors` (25) and `full_predictors` (74). Inputs are bound to those exact ordered lists. Pairs are ordered ascending (i, j): 300 compact, 2,701 full. The original full74 exact-vector groups and the original outer/inner/calibration partitions are used for both inputs.
2. **Seeds and bags.** The v2 `seed()` and `grouped_bags()` are imported read-only from the frozen v2 runner, after a byte check, keeping the salt `smart_repair_dev_v2`. The learner seed comes from (repeat, rows, `learner`). Selector, input, capacity and candidate are excluded, so draws are paired. The bridge rebuilt all 240 v2 REG_NONE fit-row and bag digests exactly.
3. **Recipe equality.** The v3 compact additive recipe produces `get_params()` identical to v2 REG_NONE for all four candidates.
4. **Native selection.** Native selection passes integer `interactions=k` with explicit (n, 4) group bags. Pinned-source locations: explicit bag column `_ebm.py:920`; per-bag `rank_interactions` call at line 1294, forwarding `reg_lambda` at line 1315; mean-rank merge at line 1347; `heapq.nsmallest` at line 1351; interaction stage at line 1428.
5. **Aligned scoring.** `measure_interactions(init_score=reference, reg_lambda=candidate λ, min_samples_leaf=20, min_hessian=1e-4, reg_alpha=0, max_delta_step=0, max_interaction_bins=16, objective=log_loss)`.
6. **HGB seed.** HGB uses the v2 learner seed. HGB with no early stopping and fewer than 200,000 rows does not depend on the seed. At the four historical candidates, v3 inner scores reproduce the v1 HGB inner scores in all 360 fold-candidate rows (maximum difference 1.1e-16; `tables/hgb_historical_candidate_bridge.json`).
7. **`best_iteration_`.** It counts executed boosting steps per stage and bag. The stage cap is max_rounds × the number of terms in that stage.

## 2. Matrix completed

| Block | Arms | Cells | Base fits |
|---|---|---|---|
| A: native REG EBM, fixed capacity | `NAT_{C,F}_K{10,25,50}_B{16,32}` | 180 | 2,880 |
| B: full additive (new) | `ADD_F` | 15 | 240 |
| B: compact additive (reused v2 REG_NONE, bridged) | `ADD_C` | 15 | 0 new |
| C: expanded 24-candidate HGB | `HGB24_C`, `HGB24_F` | 30 | 2,280 |
| D: candidate-aligned selectors (compact, k10/b16) | `ALN_FAST_C`, `ALN_FREQ_C` | 30 | 480 |
| Adaptive native aliases (no fits) | `NAT_C_ADAPT`, `NAT_F_ADAPT` | 30 aliases | 0 |
| E: training-only rank probes | 2 contexts × 2 inputs × 2 candidates | 8 | 8 reference fits |
| Historical controls (verified, not counted) | `V1_{C,F}_HGB_NATIVE`, `V2_REG_{FAST,FREQ,MEAN}` | 75 | 0 |

## 3. Calibrated development metrics

Each value is the mean over 3 repeats of the 5-fold mean within each repeat. The range columns are the repeat minimum and maximum of pAUC. Full raw and calibrated tables are in `tables/overall_metrics.csv`. Raw and calibrated pAUC and AP are identical because calibration is monotone.

| Arm | pAUC | AP | AUROC | BCE | Brier | pAUC repeat range |
|---|---|---|---|---|---|---|
| NAT_F_K10_B16 | 0.79531 | 0.56233 | 0.89772 | 0.12680 | 0.03253 | 0.7896–0.8029 |
| NAT_F_K50_B16 | 0.79519 | 0.57103 | 0.89731 | 0.12735 | 0.03240 | 0.7930–0.7982 |
| NAT_F_K25_B16 | 0.79367 | 0.56450 | 0.89641 | 0.12763 | 0.03257 | 0.7884–0.7985 |
| **NAT_F_ADAPT** | **0.79289** | 0.56829 | 0.89566 | 0.12810 | 0.03249 | 0.7903–0.7980 |
| NAT_F_K50_B32 | 0.79249 | 0.56649 | 0.89619 | 0.12795 | 0.03258 | 0.7880–0.7951 |
| NAT_F_K25_B32 | 0.79187 | 0.56807 | 0.89758 | 0.12687 | 0.03251 | 0.7894–0.7959 |
| V1_F_HGB_NATIVE (historical 4-candidate) | 0.79122 | 0.57198 | 0.89715 | 0.12610 | 0.03213 | 0.7871–0.7934 |
| ADD_F | 0.78951 | 0.55851 | 0.89750 | 0.12785 | 0.03307 | 0.7883–0.7918 |
| **HGB24_F** | **0.78837** | 0.56632 | 0.89566 | 0.12927 | 0.03249 | 0.7810–0.7941 |
| NAT_F_K10_B32 | 0.78679 | 0.55306 | 0.89401 | 0.12858 | 0.03297 | 0.7796–0.7951 |
| V1_C_HGB_NATIVE (historical 4-candidate) | 0.76915 | 0.51208 | 0.89426 | 0.13247 | 0.03447 | 0.7641–0.7745 |
| **HGB24_C** | **0.76746** | 0.51089 | 0.89194 | 0.13401 | 0.03467 | 0.7628–0.7713 |
| NAT_C_K50_B16 | 0.76687 | 0.49777 | 0.88967 | 0.13410 | 0.03495 | 0.7598–0.7725 |
| **NAT_C_ADAPT** | **0.76675** | 0.50050 | 0.89103 | 0.13365 | 0.03484 | 0.7623–0.7703 |
| NAT_C_K50_B32 | 0.76655 | 0.50124 | 0.89081 | 0.13392 | 0.03494 | 0.7585–0.7716 |
| NAT_C_K25_B16 | 0.76488 | 0.49896 | 0.88929 | 0.13427 | 0.03498 | 0.7553–0.7725 |
| NAT_C_K25_B32 | 0.76471 | 0.50171 | 0.88971 | 0.13398 | 0.03490 | 0.7597–0.7688 |
| NAT_C_K10_B16 | 0.76400 | 0.49722 | 0.88616 | 0.13484 | 0.03494 | 0.7588–0.7702 |
| **ALN_FREQ_C** | **0.76397** | 0.49592 | 0.88616 | 0.13530 | 0.03504 | 0.7579–0.7717 |
| NAT_C_K10_B32 | 0.76266 | 0.49407 | 0.88446 | 0.13569 | 0.03519 | 0.7578–0.7669 |
| V2_REG_FAST | 0.76240 | 0.49450 | 0.88686 | 0.13546 | 0.03515 | 0.7583–0.7703 |
| V2_REG_FREQ | 0.76226 | 0.49320 | 0.88480 | 0.13572 | 0.03520 | 0.7567–0.7685 |
| **ALN_FAST_C** | **0.76083** | 0.49104 | 0.88582 | 0.13570 | 0.03534 | 0.7545–0.7704 |
| V2_REG_MEAN | 0.76062 | 0.48873 | 0.88415 | 0.13632 | 0.03538 | 0.7535–0.7672 |
| ADD_C (reused v2 REG_NONE) | 0.74879 | 0.46450 | 0.88095 | 0.13958 | 0.03657 | 0.7418–0.7588 |

The fixed-capacity rows are descriptive. Picking the best of the six fixed outer scores is not a cross-validated estimate. **The adaptive rows (`*_ADAPT`) are the inner-selected estimates.**

## 4. Prescribed paired contrasts (calibrated; a − b)

The "Favouring a" column counts repeats in which a is better: higher is better for pAUC and AP, lower is better for BCE. Every contrast row, across all five metrics and both views, is in `tables/overall_contrasts.csv`, with repeat-level values in `repeat_contrasts.csv` and fold-level values in `fold_contrasts.csv`. The repeats share data (overlapping folds), so these are paired development summaries, not independent replications. No uncertainty inference was performed.

### Primary comparisons

| a | b | ΔpAUC (repeat range) | Favouring a | ΔAP | ΔBCE |
|---|---|---|---|---|---|
| NAT_C_K10_B16 | V2_REG_FAST | +0.00160 (−0.00009, +0.00472) | 2/3 | +0.00273 | −0.00062 |
| NAT_C_ADAPT | HGB24_C | −0.00071 (−0.00606, +0.00484) | 1/3 | −0.01039 (0/3) | −0.00036 |
| NAT_F_ADAPT | HGB24_F | +0.00452 (+0.00022, +0.00940) | 3/3 | +0.00197 (2/3) | −0.00117 |
| NAT_C_ADAPT | NAT_C_K10_B16 | +0.00275 (−0.00257, +0.00731) | 2/3 | +0.00328 | −0.00120 (3/3) |
| NAT_F_ADAPT | NAT_F_K10_B16 | −0.00243 (−0.00485, +0.00081) | 1/3 | +0.00596 (3/3) | +0.00131 |
| ALN_FREQ_C | ALN_FAST_C | +0.00315 (+0.00028, +0.00784) | 3/3 | +0.00488 (2/3) | −0.00039 |
| ALN_FAST_C | V2_REG_FAST | −0.00157 (−0.00381, +0.00007) | 1/3 | −0.00346 | +0.00024 |
| ALN_FREQ_C | V2_REG_FREQ | +0.00171 (+0.00071, +0.00322) | 3/3 | +0.00272 (3/3) | −0.00042 (3/3) |

### Additive, cross-input and selector comparisons (ΔpAUC)

| a | b | ΔpAUC | Favouring a | Comparison type |
|---|---|---|---|---|
| ADD_F | ADD_C | +0.04072 | 3/3 | cross-input additive |
| NAT_C_ADAPT | ADD_C | +0.01796 | 3/3 | same input |
| NAT_F_ADAPT | ADD_F | +0.00337 | 2/3 | same input |
| NAT_F_K10_B16 | ADD_F | +0.00580 | 3/3 | same input |
| NAT_F_K50_B16 | ADD_F | +0.00568 | 3/3 | same input |
| NAT_F_K10_B32 | ADD_F | −0.00273 | 1/3 | same input |
| NAT_F_ADAPT | NAT_C_ADAPT | +0.02614 | 3/3 | cross-input |
| NAT_F_K10_B16 | NAT_C_K10_B16 | +0.03131 | 3/3 | cross-input, same capacity |
| HGB24_F | HGB24_C | +0.02090 | 3/3 | cross-input HGB |
| NAT_C_ADAPT | HGB24_F | −0.02162 | 0/3 | cross-input (not a same-input algorithm contrast) |
| HGB24_C | V1_C_HGB_NATIVE | −0.00169 | 1/3 | expanded vs historical HGB search |
| HGB24_F | V1_F_HGB_NATIVE | −0.00286 | 1/3 | expanded vs historical HGB search |
| NAT_F_ADAPT | V1_F_HGB_NATIVE | +0.00166 | 2/3 | same input, historical HGB |
| NAT_C_ADAPT | V1_C_HGB_NATIVE | −0.00241 | 2/3 | same input, historical HGB |
| ALN_FREQ_C | NAT_C_K10_B16 | −0.00003 | 1/3 | selector |
| ALN_FAST_C | NAT_C_K10_B16 | −0.00317 | 1/3 | selector |
| ALN_FREQ_C | HGB24_C | −0.00349 | 1/3 | same input |

**Same-input expanded-HGB contrast for each fixed native capacity (ΔpAUC):**

| Capacity | Compact | Full |
|---|---|---|
| K10/B16 | −0.00346 | +0.00695 (3/3) |
| K10/B32 | −0.00480 | −0.00158 |
| K25/B16 | −0.00258 | +0.00530 |
| K25/B32 | −0.00275 | +0.00351 (3/3) |
| K50/B16 | −0.00059 | +0.00682 (3/3) |
| K50/B32 | −0.00091 | +0.00412 |

## 5. Mechanical observations

These are restatements of the tables above, not interpretations.

1. **Inputs.** At every matched capacity, full-input native EBM is above compact-input native EBM by 0.024 to 0.031 pAUC, in 3/3 repeats. Full additive is above compact additive by 0.041 (3/3). Full HGB24 is above compact HGB24 by 0.021.
2. **Same input, full.** Adaptive native F is above HGB24_F on pAUC by +0.0045 (3/3) and on AP by +0.0020 (2/3). It is above the historical 4-candidate full HGB on pAUC by +0.0017 (2/3) and below it on AP by −0.0037. Against matched full additive it is +0.0034 pAUC (2/3) and +0.0098 AP (3/3).
3. **Same input, compact.** Adaptive native C is below HGB24_C on pAUC by −0.0007 (1/3) and on AP by −0.0104 (0/3). It is below historical compact HGB on both.
4. **HGB search size.** The expanded 24-candidate HGB search is slightly below the historical 4-candidate search on both inputs (pAUC −0.0017 compact, −0.0029 full). HGB24 inner fits reach training pAUC 0.97–1.00, giving a train-minus-outer gap of 0.20–0.21. Its calibration slopes reach as low as 0.46.
5. **Adaptive vs fixed k10/b16.** For compact the adaptive choice is +0.0028 pAUC (2/3). For full it is −0.0024 pAUC (1/3) but +0.0060 AP (3/3). The inner rule chose k50 in 13 of 15 compact partitions and 9 of 15 full partitions. Mostly 16 bins were chosen for full; compact was split between 16 and 32 (`tables/adaptive_capacity_counts.csv`).
6. **Native vs v2 reference FAST (compact k10/b16).** +0.0016 pAUC (2/3) and +0.0027 AP.
7. **Candidate-aligned selectors.**
   - ALN_FREQ is above ALN_FAST by +0.0032 pAUC (3/3; repeat range +0.0003 to +0.0078) and +0.0049 AP (2/3).
   - ALN_FREQ is above v2 Frequency10 by +0.0017 (3/3). ALN_FAST is below v2 reference FAST by −0.0016 (1/3).
   - ALN_FREQ is essentially equal to native compact k10/b16 (−0.00003, 1/3) and below HGB24_C (−0.0035).
   - As the master states, the alignment change bundles a candidate-matched reference with regularized gain. It does not isolate either factor.
8. **Degeneration.**
   - 0 zero-pair final models and 0 zero-pair fits among all EBM interaction fits.
   - 0 all-zero full or subsample rankings in 268 aligned contexts.
   - Every native model contains exactly k unique pairs, and every pair term has nonzero scores.

## 6. Diagnostics (Experiment E)

### Existing-artifact selector extraction (v2; 210 contexts and 120 cells; read-only)

| Family | FAST∩FREQ (of 10) | FAST∩MEAN | FREQ∩MEAN | Pairs at boundary count | Boundary tie broken by mean rank | Pairs in all 12 subsample top-10s | Spearman(mean rank, mean strength) | Spearman(full, mean-sub strength) | Subsample top-10 pairwise Jaccard |
|---|---|---|---|---|---|---|---|---|---|
| REG | 6.98 | 6.88 | 8.72 | 3.87 | 70.5% of contexts | 0.65 | 0.997 | 0.888 | 0.285 |
| SHORT | 6.95 | 7.04 | 8.45 | 3.99 | 80.0% of contexts | 0.30 | 0.998 | 0.900 | 0.239 |

Disagreement between final v2 models in the same partition (REG; means over 15 partitions):

| Pair of arms | Pairs shared (of 10) | Identical pair lists | Mean \|Δ calibrated prob\| | Spearman of raw predictions | Agreement of policy flags | ΔpAUC |
|---|---|---|---|---|---|---|
| FAST vs FREQ | 6.8 | 0/15 | 0.0074 | 0.983 | 0.977 | +0.0001 |
| FREQ vs MEAN | 9.1 | 3/15 | 0.0052 | 0.990 | 0.984 | +0.0016 |
| FREQ vs NONE | 0 | 0/15 | 0.0143 | 0.964 | 0.965 | +0.0135 |

Distinct pair lists give closely agreeing predictions: Spearman 0.98–0.99 against 0.96 relative to the additive model. Tables: `tables/diagnostics/v2_context_selector_*.csv`, `v2_selector_prediction_disagreement*.csv` and `v2_cell_selection_calibration_stopping.csv`.

### Training-only lambda rank probes (8 reference fits; no outer scoring)

Each probe fits one candidate-matched additive reference on fixed rows. FAST gains are then computed twice on the identical fitted reference and rows, with λ0 and with λ1.

| Probe | Pairs | Spearman | Kendall | Top-10 overlap | Top-25 | Top-50 | λ1/λ0 median strength |
|---|---|---|---|---|---|---|---|
| outer train, C, bins 64 | 300 | 0.986 | 0.915 | 10 | 24 | 47 | 0.919 |
| outer train, C, bins 128 | 300 | 0.986 | 0.916 | 10 | 23 | 47 | 0.923 |
| outer train, F, bins 64 | 2,701 | 0.961 | 0.851 | 9 | 20 | 40 | 0.903 |
| outer train, F, bins 128 | 2,701 | 0.963 | 0.854 | 10 | 22 | 42 | 0.906 |
| inner0 train, C, bins 64 | 300 | 0.987 | 0.913 | 9 | 24 | 49 | 0.903 |
| inner0 train, C, bins 128 | 300 | 0.987 | 0.915 | 10 | 24 | 49 | 0.900 |
| inner0 train, F, bins 64 | 2,701 | 0.961 | 0.844 | 8 | 20 | 41 | 0.885 |
| inner0 train, F, bins 128 | 2,701 | 0.960 | 0.843 | 8 | 20 | 43 | 0.885 |

Further probe facts:
- No ranking was identical between λ0 and λ1.
- There were no negative strengths and no tied strength values.
- Each full-input ranking has exactly one zero-strength pair. The compact rankings have none.
- **Bridge:** the compact, bins-128, outer-train λ0 ranking equals v2's saved reference ranking for r2027 f0 exactly (max |Δ| = 0; identical order). This confirms that the seed, bags and reference recipe reproduce.

These probes show ranking sensitivity only. They do not establish a cause of any outer-performance difference. Tables: `tables/diagnostics/rank_probes.csv` and `rank_probe_bridges.json`.

## 7. Calibration, policy, complexity and stopping

| Arm group | Effective sigmoid slope, mean (range) | Train−outer pAUC gap | Mean model bytes | Sensitivity / specificity at the frozen policy |
|---|---|---|---|---|
| NAT_C k10 → k50 | 0.97 (0.84–1.09) → 0.92 | 0.099 → 0.136 | 0.33 MB (k10/b16) → 3.06 MB (k50/b32) | 0.685/0.901 → 0.714/0.899 |
| NAT_F k10 → k50 | 0.91 (0.78–1.02) → 0.83 (0.70–0.97) | 0.137 → 0.174 | 0.70 MB → 3.35 MB | 0.741/0.904 → 0.729/0.906 |
| ADD_F | 1.05 (0.97–1.14) | 0.114 | 0.48 MB | 0.738/0.904 |
| ALN_FAST / ALN_FREQ | 0.95 / 0.95 | 0.112 / 0.103 | 0.33 MB | 0.685/0.904, 0.682/0.901 |
| HGB24_C / HGB24_F | 0.84 (0.46–1.02) / 0.70 (0.47–1.05) | 0.201 / 0.211 | 0.37 / 0.51 MB | 0.721/0.888, 0.789/0.855 |

Calibration and policy findings:
- No orientation or degenerate calibration flags appeared in any of the 255 cells.
- The no-positive sentinel never triggered.
- The specificities above are observed outer values for a 0.90 training-OOF policy. They are not tuned thresholds.

Stopping (`tables/stopping_summary.csv`):
- No EBM bag stage reached its step cap.
- Median equivalent rounds in the main stage were about 195 (full) and 258 (compact).
- The minimum, 175.0, equals 75 smoothing rounds plus 100 early-stopping rounds.

Selection:
- REG candidate choices are spread over all four candidates in every arm (`candidate_selection_counts.csv`).
- HGB24 choices are spread over 11 compact and 9 full candidates (out of 24).

Latency (`tables/latency.csv`): median warm in-memory time per call, single thread, model plus calibrator. Parsing, disk loading and feature extraction are excluded. The load average was about 2.3–5.1, from other projects.

| Model | Batch 1 | Batch 128 |
|---|---|---|
| ADD_C | 0.11 ms | 0.12 ms |
| NAT_C k10 | 0.14 ms | 0.15 ms |
| NAT_C k50 | 0.20 ms | 0.23 ms |
| ADD_F | 0.25 ms | 0.29 ms |
| NAT_F k10 | 0.29 ms | 0.34 ms |
| NAT_F k50 | 0.40 ms | 0.46 ms |
| HGB24_C | 0.50 ms | 0.72 ms |
| HGB24_F | 0.50 ms | 1.03 ms |

These are descriptive figures for this machine only, not a deployment benchmark. Term counts are not a measure of how well clinicians understand a model. 45 full-feature names remain physiologically unverified, so no clinical meaning is assigned to selected full-input pairs (`tables/pair_inventory_counts.csv` lists them by released name only).

## 8. Verification

**Producer verification** (`verification.json`; runner `verify`; no fits):
- **Cells:** 255/255 complete, from 5,880 base fit records.
- **Screening:** 268/268 expected contexts, with 3,484 screening fit records; subsample membership was regenerated and bag digests were rebuilt with group integrity checked per column.
- **Probes and aliases:** 8 probes; all 30 aliases recomputed.
- **Reproduction:** maximum prediction error 0.0, maximum metric error 0.0, maximum EBM reconstruction error 2.1e-14.
- **Fit traces:** every trace was checked against independently reconstructed permitted rows, labels, groups and matrix digests. Learner and reference seeds were recomputed.
- **Selections and calibration:** aligned pair lists were recomputed from saved rankings. Candidate selections, calibrator refits and thresholds were recomputed.
- **Bridges:** both the v2 bridge and the historical-control checks are complete.

**Independent checker** (`independent_check_verification.json`; `scripts/check_smart_capacity_v3.py`; no v3 package import; first execution): **PASS**.
- **Preservation:** 18 frozen sources, 5,043 v1/v2 snapshot files, the v2 freeze sources and 182 earlier-checked v1 files were all unchanged.
- **Inputs:** manifest-bound 25/74 inputs and 300/2,701 pair universes.
- **Cells:** for all 255, it checked eval keysets, nested fit identities (no outer rows), inner selection, the sigmoid refit and formula, the threshold rule, saved-model reproduction (error 0.0), all metrics, term inventories and aligned pair lists recomputed from saved strengths.
- **Aliases:** the 30 aliases were recomputed by its own two-stage implementation.
- **Controls:** the 90 reused and historical controls were reproduced.
- **Aggregation:** 250 overall rows and 540 contrast rows reconcile, with maximum errors of 9.7e-17 and 1.0e-16.
- **Not performed by the checker:** bag and subsample regeneration (the producer verifier covers this), latency re-measurement and any interpretation.

## 9. Cost and fit accounting

| Kind | Requested ceiling | Started | Completed | Published | Summed fit seconds |
|---|---|---|---|---|---|
| Base | 5,880 | 5,880 | 5,880 | 5,880 | 7,545.5 |
| Aligned screening | 3,900 | 3,484 | 3,484 | 3,484 | 1,903.1 (+23.1 s of `measure_interactions`) |
| Probes | 8 | 8 | 8 | 8 | 8.9 |

The aligned screening total comes from 268 contexts instead of the 300-context ceiling. Contexts were reused exactly when FAST and FREQ selected the same candidate; reuse was verified by context identity, and no required context was skipped.

- **Cost attribution:** FAST ran first in each partition, so it paid for the shared contexts. That is why mean screening time is 249 s per ALN_FAST cell against 31 s per ALN_FREQ cell.
- **Bags:** 28,368 native bag/estimator instances were completed.
- **Wall time:** the coordinator took 1.261 h in active wall time. Summed worker fit seconds (about 9,458 s) are not elapsed time.
- **Speed comparison:** equal candidate counts do not mean equal computation, so no claim of computational superiority is made.

## 10. Remaining scientific questions for Codex

- Do full-input native EBMs (including the adaptive one, +0.0045 pAUC against HGB24_F in 3/3 repeats) differ from matched HGB enough to justify a later frozen validation? The compact native model remains slightly below compact HGB.
- Should the +0.0032 pAUC (3/3) of ALN_FREQ over ALN_FAST be weighed alongside ALN_FREQ ≈ native compact k10/b16 (Δ −0.00003)?
- Is the larger train–outer gap and lower calibration slope at higher full-input capacity acceptable, given that the inner selector chose k50 most often?
- Expanded HGB did not beat the historical 4-candidate HGB on development data. Which HGB comparator is the appropriate reference?
- Appropriate dependence-aware uncertainty for overlapping repeats and folds is Codex's choice.
- All of the above stays exploratory. These development rows have shaped successive designs; half-sample stability was not reassessed; the BI-1 caveat applies to any future external step.

## 11. Files

- **Tracked aggregates:** `docs/results/smart_capacity_alignment_v3/` contains the `tables/` and `tables/diagnostics/` folders, `verification.json`, `independent_check_verification.json`, `completion.json`, `freeze_summary.json`, `intake_receipt.json` and `artifact_index.json` (byte sizes and sha256 for 37 tracked files and 570 local receipts).
- **Local, ignored:** `artifacts/smart_capacity_alignment/v3/` holds cells, models, predictions, screening caches, probes, aliases, the fit ledger and logs.
- **Commands (tested):**
  - `.venv/bin/python scripts/smart_capacity_alignment_v3.py status`
  - `.venv/bin/python scripts/smart_capacity_alignment_v3.py verify`
  - `.venv/bin/python scripts/check_smart_capacity_v3.py`
  - `.venv/bin/python -m pytest tests/test_smart_capacity_v3.py`
