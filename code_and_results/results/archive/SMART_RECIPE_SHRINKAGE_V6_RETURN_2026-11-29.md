# SMART matched-recipe shrinkage v6 — Claude execution return

**Disposition: `EXECUTION_READY_FOR_CODEX`. Mechanical route: `COMPLETE_MIXED_OR_NULL`.**

This is exploratory development on repeatedly inspected SMART derivation records. Nothing external was read or scored, and there are no CIs, p-values, interpretation or manuscript prose. Codex owns those.

## Timeline (UTC, 2026-11-30; file times are authoritative)

| Milestone | Time |
|---|---|
| Acknowledged the master `55cdc1ee…ffb9` (10,196 words, read in full) and config `571784e1…3a70` | 04:22:19 |
| Lane B delegated, running in parallel; closed after 7/8 page opens and ~15/60 min | 04:23–04:27 |
| Intake: 45 parents, 0 blocked, 90 controls, identity graph 51 EBM / 260 sigmoid | 04:33:52 |
| Synthetic suite: 16 tests, 33 assertions, 1 synthetic EBM fit | 04:33:54 |
| F0 `188f4799abd40025e32be802c5645ca91d560dceca83da218ebffc1daaa0ccb8` | 04:34:12 |
| First real fit: `full/r2027/f0` parent, 1 worker, 4.1 s, 274 MB; every signature field matched | 04:34:26 |
| All 96 tasks accepted with 4 workers | 04:35:22 |
| Producer verification 314/314 | 04:35:44 |
| A1 (checker-only) → independent science 1,295/1,295 → corruption 9/9 | 04:36:11–04:36:17 |
| ARTIFACT_INDEX `b83dd26c…` → F2 `37ae6576…` → package check 1,297/1,297 → post-closure corruption 9/9 | 04:37:22–04:37:30 |

From acknowledgment, implementation took 12 minutes and the evidence was sealed in about 15 minutes, so no schedule bottleneck arose. Active execution time was 0.015 h of the 20 h cap.

## Accounting

| Unit | Expected | Accepted |
|---|---:|---:|
| New EBM identities (12 parents + 39 clones), starts / failures | 51 | 51 / 51 / 0 (cap 102) |
| Internal bag instances | 204 | 204 |
| New sigmoid identities (195 meta + 65 final), starts / failures | 260 | 260 / 260 / 0 (cap 520) |
| Reused parents (3 v3 full, signature-matched; 30 v4 half) / clones (6 full + 90 half, from v5) | 33 / 96 | authenticated |
| Profiles (65 new + 160 reused) / sigmoid identities reused | 225 / 640 | 225 / 640 |
| Logical arm cells / reused control cells | 270 / 90 | 270 / 90 |
| Selector records | 45 | 45 |
| GLOBAL extra sigmoid, half, baseline, PURE or recovery fits | 0 | 0 |

- **Fit cost:** EBM fit wall time totalled 141 s and sigmoid fits 0.18 s. Peak worker RSS was 358 MB, and the private root holds 81 MB.
- **Latency (synthetic 128×74 fixture):** native GLOBAL 0.44 ms versus the RAW wrapper 1.32 ms, on a shared machine.
- **r2028/f4 clones:** they bridge to the v3 same-recipe calibration OOF exactly (0.0) with all trace fields equal.
- **12 new parents and 36 clones:** no historical same-recipe source exists, so native predict_proba was checked against the intercept-plus-terms reconstruction (≤1e-9 / 1e-12) instead.
- **Reuse integrity:** the three reused full parents match the fixed recipe's seed, bag seeds and digests, parameter digest, and row/label/group/matrix digests. The 32 reused contexts' profile predictions are byte-equal to sealed v5 payloads, and v5 F2 binds its index.

## Results (calibrated view; equal 5-fold mean within repeat, then equal 3-repeat mean; half lane averages h0/h1 metric values per fold)

**Q2 / primary — RAW_1SE_BASELINE minus GLOBAL, full lane, BCE: exactly 0.000000.**
- **Full lane:** the 1-SE rule selects alpha 1 in all 15 full contexts, so the arm is an exact alias of GLOBAL (0.126942 both). All five metrics' differences are zero.
- **Half lane:** it selects alpha 1 in 29 of 30 contexts. The exception is `half/r2029/f3/h0`, where RAW_ADAPT chose 0 and the 1-SE rule chose 0.5. The half difference is BCE −0.000025 (−0.019%), AP +0.00016 and pAUC +0.00014.
- **Versus RAW_ADAPT:** the 1-SE alpha differs from RAW_ADAPT in 10 of 15 full and 17 of 30 half contexts.

**Q1 — RAW_ADAPT minus GLOBAL:**

| Lane | BCE (rel.) | Repeat BCE diffs | AP | pAUC | Brier | AUROC |
|---|---|---|---:|---:|---:|---:|
| full fixed | −0.000918 (−0.723%) | −0.00118, −0.00162, +0.00005 | +0.00528 | +0.00192 | −0.00021 | +0.00168 |
| half fixed | +0.001499 (+1.129%) | +0.00044, +0.00359, +0.00047 | −0.00288 | −0.00129 | +0.00051 | +0.00096 |

**Training-amount interaction** (half contrast vs GLOBAL minus full contrast vs GLOBAL):
- **RAW_ADAPT:** BCE +0.00242, AP −0.00816, pAUC −0.00321, Brier +0.00073.
- **RAW_1SE_BASELINE:** BCE −0.000025.

The half-lane reversal persists under the matched fixed recipe.

**Historical context** (RAW_ADAPT − GLOBAL BCE, descriptive and not merged): v5 adaptive full −0.000940, v6 fixed full −0.000918; v5 half +0.001499, v6 half +0.001499 (identical by reuse). Fixed-full GLOBAL BCE is 0.1269, against 0.1281 for v5's adaptive-full GLOBAL.

**Q4 — competitive controls (full lane):**

| Arm | BCE | AP | pAUC | Brier |
|---|---:|---:|---:|---:|
| GLOBAL = RAW_1SE | 0.1269 | 0.5692 | 0.7960 | 0.0323 |
| RAW_ADAPT | 0.1260 | 0.5745 | 0.7979 | 0.0321 |
| RAW_ZERO | 0.1275 | 0.5635 | 0.7918 | 0.0327 |
| ADD_F | 0.1279 | 0.5585 | 0.7895 | 0.0331 |
| HGB4_F | 0.1261 | 0.5720 | 0.7912 | 0.0321 |

- **Full lane differences:** RAW_ADAPT − HGB4_F is BCE −0.000078, AP +0.00253, pAUC +0.00667. RAW_1SE − HGB4_F is BCE +0.00084, AP −0.00275.
- **Half lane:** RAW_1SE is below both ADD_F and HGB4_F on BCE (−0.00092, −0.00130), while RAW_ADAPT is above ADD_F (+0.00060).
- **Training differences:** the controls carry their own historical tuning and are not matched-recipe training-size controls.

**Q3 — threshold behavior (macro means):** full lane sensitivity/specificity/PPV/flagged — GLOBAL 0.740/0.906/0.304/0.128; RAW_ADAPT 0.745/0.908/0.312/0.126; HGB4_F 0.761/0.880/0.260/0.154. Half lane RAW_ADAPT is 0.738/0.879/0.267/0.153 versus GLOBAL 0.730/0.888/0.272/0.144. Separately learned cutoffs make these trade-offs, not matched-specificity comparisons. Pooled counts are in `policy_rates.csv`.

**Selected alpha and stability:**
- **RAW_ADAPT selections:** full {0.25:1, 0.5:5, 0.75:4, 1:5}; half {0:2, 0.25:1, 0.5:3, 0.75:11, 1:13}.
- **Outer-best fixed alpha (descriptive, never used):** full {0:2, 0.25:5, 0.5:3, 0.75:4, 1:1}; half {0:1, 0.25:6, 0.5:5, 0.75:6, 1:12}.
- **Half-pair agreement** (calibrated Spearman / MAD / policy agreement): GLOBAL 0.632/0.0385/0.886, RAW_1SE 0.633/0.0386/0.886, RAW_ADAPT 0.647/0.0416/0.877.
- **Selected-alpha agreement between halves:** RAW_1SE 14/15, RAW_ADAPT 8/15. The 1-SE agreement comes from both halves choosing alpha 1.

**Q5:** no compatible independent public cohort is verified (`data_eligibility.csv`). Four candidates are incompatible. PeerJ cs-3576 is uncertain pending a readable copy of the article and its supplement (HTTP 403 again). The Figshare API confirms ACS-ECG has no measurement table. No rows were downloaded, no labels read, and nothing was fit.

**Q6:**
- **Producer:** 314/314.
- **Independent checker:** 1,297/1,297. It recomputes all 4,950 point metrics from saved exports to ≤1e-12, along with selectors, cutoffs, Platt stationarity, contrasts, interactions and routing.
- **Corruption:** 8 named injections plus a clean baseline, all detected. A missing file yields the structured `missing_payload` failure.

## Deviations (preserved)
- **Synthetic fixtures:** two had incorrect expectations (V04 spread, V03 float-exact SE). They were fixed before the receipt; the selector code was unchanged.
- **Sandbox:** the coordinator ran outside the sandbox because the process pool is blocked there.
- **A1 (checker only):** the dropped-rows injection crashed the checker after the correct named failure. The checker now records `context_rowwise_checks_skipped` and stops that context's row-wise comparisons. The failed receipts are preserved as `independent_check/corruption_attempt1_dropped_rows_crash.json` and `science_pre_A1.json`.
- **Sigmoid timing:** sigmoid CPU time is not measured per call (wall time only).

## Limitations
- **Inherited choices:** meta-fold BCE is a training control, not nested validation. The selector was motivated after v5 results.
- **Overlap:** outer folds overlap across repeats, and the halves share outer rows. Full and half fits differ in their realized seeds and bags.
- **Grouping and features:** exact-vector groups are not patients, and feature units remain unresolved.
- **Controls:** the controls are not matched on tuning budget.
- **Validation:** no independent validation exists.

## Locations and hashes
- **Private root:** `artifacts/smart_recipe_shrinkage/v6/`. Contexts are in `private/contexts/<pid>/` (`profile_predictions`, `eval_labels`, `scoring_freeze`), plus `tables/`, `intake/`, `freezes/` and `lane_b/`.
- **Tracked:** `docs/results/smart_recipe_shrinkage_v6/` and this return.
- **Hashes:** F0 `188f4799abd40025e32be802c5645ca91d560dceca83da218ebffc1daaa0ccb8`; A1 `90cadf69…`; ARTIFACT_INDEX `b83dd26cbe1ab8e0e5b291fecb9c25694e6d7e30af6bfd7dae739116186e8353`; F2 `37ae657661dafefd4e25aa90c4994612dc77e5db55f8f844b21d779df40f1469`.
- **Launch HEAD:** `b7e6506`.
- **Processes:** none running.
- **Next owner:** Codex makes the contribution decision before the Dec 7 scope checkpoint.
