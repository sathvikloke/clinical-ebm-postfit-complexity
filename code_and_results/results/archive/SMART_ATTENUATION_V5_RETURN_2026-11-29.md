# SMART interaction attenuation v5 — Claude execution return (2026-11-29/30 UTC)

**Disposition: `EXECUTION_READY_FOR_CODEX`.** The complete bounded matrix is executed, mechanically verified and sealed. This is exploratory development work on repeatedly inspected derivation records, motivated partly by the completed v4 analysis (whose external outcomes Codex opened). No external read, scoring or new external statistic occurred. No confidence intervals, p-values, clinical interpretation or contribution claim are made here; Codex owns those.

## Milestones (separate states)

| Milestone | UTC |
|---|---|
| Prompt received; full 21,905-word master + JSON appendix read; hashes verified (master `cb7cdca7…`, config `8498b59f…`, appendix == config) | 2026-11-30 ~01:40 |
| Implementation started | ~01:45 |
| Synthetic suite passed (run 4: 27 tests, 94 itemized assertions; failed run 1 and partial run 3 preserved) | 01:58:02 |
| F0 frozen `2489afde8f440ec332e3ee63c01f84149aa1a7eb02ee54865ceb86a865994f6a` | 01:58:10 |
| First real fit (`full/r2027/f0` clone c0, 1 worker): raw OOF bridge exact (0.0), all trace fields equal | 01:58:47 |
| All 135 clones accepted; 45 parent freezes + outer scoring; aggregates | 02:00:36 |
| Producer verification 382/382 | 02:00:50 |
| Checker amendments A1 02:02:12, A2 02:03:25, A3 02:04:17; independent science 5,656/5,656 at 02:04:26; corruption 21/21 pre-closure at 02:04:39 | 02:02–02:05 |
| ARTIFACT_INDEX 02:05:32 → F2 02:05:33 → A4 02:06:44 → package check 5,662/5,662 at 02:06:53 → post-closure corruption 25/25 at 02:07:10 | 02:05–02:07 |

File modification times are authoritative; the hand-entered `utc` strings inside the amendment JSON files are approximate (a few minutes late).
| Analysis by Codex | **pending** |

## Accounting

| Unit | Requested | Result |
|---|---:|---:|
| Reused EBM parents (15 v3 NAT_F_ADAPT aliases, 30 v4 STAB_NATIVE50_F halves) | 45 | 45 authenticated, 0 blocked |
| New EBM calibration-clone fits (identities / starts / failures) | 135 | 135 / 135 / 0 (cap 270) |
| Internal EBM bag instances | 540 | 540 |
| Sigmoid fits (1,215 meta-fold + 405 final; identities / starts / failures) | 1,620 | 1,620 / 1,620 / 0 (cap 3,240) |
| Unique profiles evaluated (9 per parent; alpha one shared) | 405 | 405 |
| Logical arm cells (120 full + 210 half; aliases only, 0 new fits) | 330 | 330 |
| Reused control cells (full ADD_F, HGB24_F, HGB4_F→F_HGB_NATIVE; half STAB_ADD_F, STAB_HGB4_F) | 105 | 105 authenticated |
| New parent / baseline / recovery / verifier fits | 0 | 0 |
| Synthetic EBM fits (separately labelled, not study work) | — | 3 per suite run |
| Active wall time (cap 24 h) | — | 0.029 h (fit wall sum 294 s; peak worker RSS 394 MB; ≤4 one-thread workers) |

Every clone reproduced its historical source clone exactly: worst raw-OOF bridge |diff| = **0.0** (tolerance 1e-10) for all 135, with identical rows/labels/groups/matrix digests, learner seed, four bag seeds, bag digest, parameter digest and fitted pair list. The v5 GLOBAL profile reproduced every historical parent calibrator to ≤8.9e-16 in calibrated probability with 100% policy agreement (cutoffs bitwise equal in 31/45 parents; the rest differ only in the last bits, no decision changed). Purification: closed form vs pinned `interpret.utils.purify` agree to ~1e-16; score reconstruction ≤1.2e-14.

## Mechanical point results (calibrated view; equal 5-fold mean within repeat, equal 3-repeat mean)

**Primary, full lane — PURE_ADAPT minus GLOBAL:** BCE −0.000679 (GLOBAL 0.128103 → PURE_ADAPT 0.127424), **relative BCE reduction 0.530%**; BCE lower in all three repeats (−0.000530, −0.001039, −0.000466); pAUC +0.000792 (repeats +0.00254, −0.00072, +0.00055); AP −0.001875 (repeats +0.00107, −0.00581, −0.00088); Brier +0.00009; AUROC +0.00241.

**Route: `WEAK_OR_MIXED_DEV_SIGNAL`.** No adverse predicate holds. All promising guardrails pass except the 1% relative-BCE threshold (0.0053 < 0.01). This is engineering triage only.

Full-lane calibrated contrasts (A minus B): BCE / pAUC / AP

| A − B | BCE | pAUC | AP |
|---|---:|---:|---:|
| RAW_ADAPT − GLOBAL | −0.00094 | +0.00057 | +0.00109 |
| PURE_ADAPT − RAW_ADAPT | +0.00026 | +0.00022 | −0.00296 |
| PURE_ZERO − GLOBAL | +0.00231 | −0.00680 | −0.02385 |
| RAW_ZERO − GLOBAL | +0.00004 | −0.00323 | −0.00414 |
| PURE_ADAPT − PURE_ZERO | −0.00299 | +0.00759 | +0.02198 |
| RAW_ADAPT − RAW_ZERO | −0.00098 | +0.00380 | +0.00523 |
| PURE_ADAPT − ADD_F | −0.00043 | +0.00417 | +0.00791 |
| PURE_ADAPT − HGB24_F | −0.00185 | +0.00531 | +0.00010 |
| PURE_ADAPT − HGB4_F | **+0.00132** | +0.00246 | **−0.00556** |

Full-lane arm means (BCE / pAUC / AP): GLOBAL 0.1281/0.7929/0.5683; PURE_ADAPT 0.1274/0.7937/0.5664; RAW_ADAPT 0.1272/0.7935/0.5694; PURE_ZERO 0.1304/0.7861/0.5444; RAW_ZERO 0.1281/0.7897/0.5642; ADD_F 0.1279/0.7895/0.5585; HGB24_F 0.1293/0.7884/0.5663; HGB4_F 0.1261/0.7912/0.5720. HGB4_F has the lowest full-lane BCE and highest AP.

Selected alpha (training meta-fold BCE rule), full lane: PURE {0:0, .25:2, .5:4, .75:7, 1:2}; RAW {0:0, .25:2, .5:4, .75:6, 1:3}. Half lane: PURE {1,5,6,8,10}; RAW {2,1,3,11,13}. Fixed-alpha outer curves vs GLOBAL (full, BCE): PURE 0/.25/.5/.75 = +0.00231/−0.00024/−0.00134/−0.00118; RAW = +0.00004/−0.00175/−0.00209/−0.00140 (descriptive only; never used to choose alpha).

**Half lane (fixed k50 recipe, 30 halves):** PURE_ADAPT − GLOBAL BCE **+0.00071**, pAUC −0.00427, AP −0.00644; GLOBAL has the lowest half-lane BCE of all seven arms. Complementary-half calibrated Spearman: GLOBAL 0.632, PURE_ADAPT 0.650, RAW_ADAPT 0.647, PURE_ZERO 0.700, RAW_ZERO 0.723, ADD_F 0.723, HGB4_F 0.601. Selected-alpha agreement between halves: PURE 2/15, RAW 8/15. Pair Jaccard between halves 0.026 (unchanged by attenuation by construction). Mean pair-component RMS (alpha 1): full RAW 0.810 / PURE 0.771; half RAW 0.690 / PURE 0.560.

Frozen policies (full means): sensitivity/specificity/PPV/flagged — GLOBAL 0.736/0.906/0.302/0.127; PURE_ADAPT 0.741/0.907/0.308/0.127; HGB4_F 0.761/0.880/0.260/0.154. Different frozen policies reach different operating points.

Support: 14 full and 36 half outer evaluation rows are off any pair's active product support (max 5 per context); every off-support subgroup has <20 events, so all 3,300 off-support subgroup metrics are null with reason; all-active subgroups are reported. Sigmoids: 0 orientation or degenerate flags (minimum effective slope 0.580).

Cost: canonical wrapped PURE_ADAPT scoring 1.87 ms (batch 1) / 2.30 ms (batch 128) vs native GLOBAL 0.40 / 0.46 ms on a shared machine; sidecar npz ~10 ms cold load. No speed, size or explainability advantage is claimed.

## Deviations and repairs (all preserved)

- Synthetic test run 1 failed one assertion (floating-point fixture bug in the test, not the producer); run 3's receipt writer failed on a NaN observation. Both runs kept; F0 bound run 4.
- `ProcessPoolExecutor` cannot start inside the sandbox (`os.sysconf` denied); the coordinator ran outside the sandbox. No fit had started.
- F0 amendments A1–A3 (checker only; no producer source, fitted model, table or tolerance affected): CSV parse crash, `.diff` attribute collision, read-only disposable copy, stale-freeze injection naming. A4 (post-closure, references F2): missing-payload injection victim. Each failed receipt is preserved under `independent_check/`.
- `training_controls.csv` constant column `label` (`training_control_not_validation`) renamed `evidence_label` in the tracked copy only (privacy heuristic); private table unchanged.
- The sigmoid ledger records wall time but CPU time 0 (not measured per call); solver status `unavailable_from_frozen_helper`, stationarity verified independently.

## Limitations Codex must carry

Exploratory after adaptive historical reuse; meta-fold BCE is a training control, not nested validation; outer folds overlap across repeats and halves share outer rows; exact-vector groups are not verified patients/sites; PURE_ZERO is additive only on active product support; purified components are relative to a product-of-marginals reference, not physiology; feature units and meanings remain unverified; latency measured under shared load.

## Hashes and locations

F0 `2489afde8f440ec332e3ee63c01f84149aa1a7eb02ee54865ceb86a865994f6a`; A1 `8d135cb2…`, A2 `d99bba23…`, A3 `8eb8df01…`, A4 `9b5071ae…`; ARTIFACT_INDEX `46afcafc8b984d96a34da6a97d9889055382ba659dd51f317b4bca701d679d27`; F2 `1c1c197e10b560962dbefed507e8f51bf711d9ce50d673ea029672dc16889dc3`. Packet commit `f10ebcd`.

Codex entry point: `tables/routing.json`, `tables/contrasts.csv`, `tables/arm_metrics.csv`, `tables/profile_metrics.csv`, `tables/half_agreement.csv`, `tables/coverage.json`. Private row-level inputs for uncertainty work: `private/parents/<pid>/{profile_predictions,eval_labels,eval_components,support_mask,component_oof,oof_labels}.parquet` and `parent_freeze.json`; control predictions via `intake/control_inventory.jsonl`. Commands: `PYTHONPATH=src .venv/bin/python scripts/check_smart_interaction_attenuation_v5.py science|package|corruption`.
