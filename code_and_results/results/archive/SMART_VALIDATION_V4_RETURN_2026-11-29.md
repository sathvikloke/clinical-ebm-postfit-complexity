# CODEX_RETURN: SMART validation v4 (smart_validation_v4)

**Terminal mechanical category: `EXECUTION_READY_FOR_CODEX`.** No mandatory item is missing. The finite package is complete and mechanically verified:
- 24 final logical entries;
- 120 fixed-recipe half-model cells;
- extraction, complexity and latency evidence;
- the 74-field feature dictionary and 12 targeted sources;
- F0, F1 and F2;
- 24 outcome-free external predictor exports.

Two producer verifications passed: pre-export and post-export. The independent checker also passed at both stages: 215 of 215 pre-export checks and 30 of 30 post-export checks. That passing run came after one recorded checker-only amendment, A1, described in section 6.

This category means the inputs for Codex's final analysis are complete and verified. It does not mean the hypothesis succeeded, the method is clinically useful or the method is novel.

**External outcomes were not semantically accessed by Claude.** No external metric, interval, p-value, prevalence or subgroup outcome was computed. The BI-1 disclosure stands, as does the existence of the historical v1 predictor-only exports. This v4 opening is a new freeze, not first-ever access.

No coordinator or worker process remains alive.

## 1. Milestones (kept separate)

| Milestone | Evidence |
|---|---|
| Assignment delivered | Pasted user message, 2026-11-29. Master `27f612b1…`, config `61f93779…`, analysis contract `f1137b15…`; all receipt hashes verified. |
| Full read acknowledged | Master (20,221 words), both configs, launch note and decision memo all read before implementation (`milestones.json`). |
| Implementation | `src/ecg_smart_validation_v4/` (core, final, stability, external, extract, verify), `scripts/smart_validation_v4.py` and `scripts/check_smart_validation_v4.py`. |
| Synthetic invariants | 18/18 before F0 (`verification/synthetic_tests.json`); 19/19 after A1 (`verification/synthetic_tests_A1.json`). |
| F0 | 2026-11-29T07:17:26Z. Identity digest `cd42b8bd…2a45`; file sha256 `c6bd6c60df9fe19c55d9feeceacf19f73f06cbb06a0a78dcf2a284790d35f616`. |
| First real fit | 2026-11-29T07:17:26Z (one-worker profile of required tasks, retained in the matrix) |
| All fits complete | 2026-11-29 ≈07:34Z |
| F1 (immediately before the first new v4 external predictor read) | 2026-11-29T07:40:06Z; sha256 `cf90cdfa423d379fe79fb42f74db96ca413ce9eb89a9c8ed0b2d626608fac5c8` |
| Exports verified, F2 | 2026-11-29T07:40:09Z; F2 sha256 `b6cb00ff32d832d43fd4823040e79b9503b5ad79a0e1c64f30766e4a790ce445` |
| ARTIFACT_INDEX | sha256 `1bb8396a7e7c75c9522d4ef95570af83440f61c92503b5e15d5e0e6f61c4510c`, bound inside F2 (one-way order: index → F2 → this return) |
| Amendment A1 | `freezes/F0_AMENDMENT_A1.json`, sha256 `02becb0f…ebfea`; recorded in F1 |

## 2. Accounting (exact)

| Unit | Ceiling | Observed |
|---|---|---|
| New estimator fit calls | 1,452 standard (1,548 with recovery) | **1,448**: 968 final + 480 stability |
| Final-block calls | 972 | 968. Adaptive 6×76 = 456, ADD_F 48, HGB24 456, NAT_F_K10_B16 8. One exact alias saved 4 calls. |
| HGB4 recovery calls | 96 | **0**. All 6 historical models were authenticated, so recovery was not eligible or needed. |
| Fit attempts (start events) | 3,096 | 1,448 |
| Failed / interrupted / retried / abandoned fits | — | 0 / 0 / 0 / 0. No failure receipts in any attempt directory. |
| Bag-or-estimator instances | 4,080 (4,176 with recovery) | 4,064 (final 2,504; stability 1,560) |
| Final logical entries | 24 | 24 (17 new physical, 1 exact alias, 6 historical reuse) |
| Unique physical models | — | 23 |
| Stability cells | 120 | 120 (480 fits) |
| External exports | 24 | 24 × 3,287 rows |
| Latency timing calls | — | 23 physical models × 4 paths × (5 warm-up + 20 timed). The alias reuses its source measurement, explicitly linked. |
| Active coordinator time | 24 h cap | **0.323 h**: three sessions — 1-worker profile 457 s; 4-worker fits plus pre-export gate 618 s; post-amendment resume (gate, F1, exports, F2) 88 s. Summed worker fit seconds were 1,896.7, which is not elapsed time. |
| Peak worker RSS | — | ≈341 MB (1-worker profile) |

Workers: one coordinator (fcntl lock and heartbeat) with at most four single-threaded workers. During the main run, other projects held a load average of about 9–11.

## 3. Final inventory (`tables/final_inventory.csv`; selection detail in `tables/final_selection.csv`)

| Arm | Role | r2027 | r2028 | r2029 |
|---|---|---|---|---|
| **NAT_F_ADAPT** (primary) | Adaptive native EBM, 74 inputs | k10/b16, bins 64, λ1 | k50/b16, bins 128, λ0 | k50/b32, bins 128, λ1 |
| NAT_C_ADAPT | Input ablation, 25 inputs | k10/b32, bins 64, λ1 | k50/b32, bins 128, λ1 | k50/b32, bins 64, λ0 |
| NAT_F_K10_B16 | Fixed-capacity secondary | **exact alias of NAT_F_ADAPT r2027** (Case A) | own fits: bins 128, λ0 | own fits: bins 128, λ1 |
| ADD_F | Main-effect control | bins 128, λ1 | bins 128, λ1 | bins 64, λ1 |
| HGB24_F | Expanded-search comparator | leaves 31, L2 1, msl 10 | 7/1/10 | 15/1/20 |
| HGB24_C | Compact expanded comparator | 7/10/20 | 7/1/20 | 7/1/10 |
| **HGB4_F** (primary comparator) | Historical v1 E7 F_HGB_NATIVE, reused | 7/10 | 7/1 | 15/1 |
| HGB4_C | Historical v1 E7 C_HGB_NATIVE, reused | 7/10 | 7/1 | 7/10 |

How the inventory was built:
- **New entries** were selected only on the original final inner folds with the frozen rule. Adaptive arms used the v3 two-stage hierarchy: within each capacity, then across capacities.
- **Calibration:** each new entry was calibrated on its own three-clone OOF predictions, with native selection refit inside every clone. Each then got a full-derivation refit.
- **Historical reuse:** each HGB4 model was reused only after a complete read-only bridge (`verification/hgb4_bridge/*.json`). The bridge checked:
  - the v1 state and freeze-inventory identity, and the model and calibrator hashes;
  - the calibration metadata, OOF coverage, sigmoid refit and threshold reconstruction;
  - a four-candidate selection recompute;
  - fit rows against the final manifests, with seeds under the **v1** `derive_seed(..., "final_learner")` scheme (not the v2 salt);
  - feature order, the scientific-code digest, and deserialization with derivation scoring.

Case C observation, recorded as fact only: in three repeat/input slots, HGB24 selected the same constructor settings as historical HGB4. These are HGB24_C r2027, HGB24_C r2028 and HGB24_F r2029. Because HGB without early stopping ignores its seed, the effective slope and cutoff match too. They are **not aliased**, because their selection provenance and seed schemes differ, and both logical entries are retained. Serialized byte sizes differ between the v1 and v4 joblib payloads.

Calibration: there were no orientation or degenerate flags and no no-positive sentinels.

| Arm group | Effective sigmoid slope |
|---|---|
| ADD_F | 1.02–1.12 |
| Native F | 0.85–0.99 |
| Native C | 0.86–0.91 |
| HGB24_F | 0.72–0.98 |

The training-OOF policy reached 0.9002 specificity in every new entry by construction.

**Training controls only, not generalization estimates** (calibrated OOF pAUC, which reused parent-label selection and an all-OOF sigmoid; `tables/final_training_controls.csv`):

| Arm | r2027 | r2028 | r2029 |
|---|---|---|---|
| NAT_F_ADAPT | 0.7943 | 0.7956 | 0.7925 |
| NAT_F_K10_B16 | 0.7943 (alias) | 0.7902 | 0.7905 |
| ADD_F | 0.7957 | 0.7912 | 0.7833 |
| HGB24_F | 0.7869 | 0.7984 | 0.7868 |
| NAT_C_ADAPT | 0.7472 | 0.7573 | 0.7496 |
| HGB24_C | 0.7679 | 0.7610 | 0.7554 |

In-sample full-refit raw pAUC was 0.91–0.97 for native F and 1.000 for HGB24_F in r2027 and r2029.

## 4. Fixed-recipe half-sample stability (`tables/stability_*.csv`; descriptive only)

Setup:
- 4 fixed recipes × 15 outer partitions × 2 complementary halves.
- No tuning; native selection, bags and calibration were refit inside each half.
- Both halves were scored on the same excluded outer rows (803–808 per partition).
- Half event counts ranged from 71 to 95. The original imbalance was kept, not redrawn.

| Recipe | Mean cal. pAUC (range) | Mean pair Jaccard between halves (defined/15) | Mean pair overlap | Spearman of cal. predictions | Mean \|Δp\| | Policy agreement |
|---|---|---|---|---|---|---|
| STAB_NATIVE10_F (k10, b16, bins 128, λ1) | 0.7733 (0.717–0.824) | **0.007** (15) | 0.013 | 0.622 | 0.039 | 0.890 |
| STAB_NATIVE50_F (k50) | 0.7809 (0.736–0.836) | **0.026** (15) | 0.051 | 0.632 | 0.039 | 0.886 |
| STAB_ADD_F | 0.7665 (0.706–0.827) | structurally inapplicable | — | 0.723 | 0.034 | 0.904 |
| STAB_HGB4_F (15 leaves, L2 1, msl 20) | 0.7664 (0.723–0.806) | structurally inapplicable | — | 0.601 | 0.037 | 0.880 |

More facts from this block:
- **No collapsed models:** every native half-model has exactly k selected and k nonzero pair terms, with 0 zero-pair degeneracies. Nominal and nonzero inventories are both retained (Case E).
- **No constant predictions:** no half model's predictions are constant (each had ≥803 distinct values), so no Spearman value is undefined.
- **Calibration:** no orientation flags or sentinels. The fixed-HGB mean slope was 0.67, with a minimum of 0.55.
- **Not independent replications:** the 15 partitions overlap, and the halves share an evaluation set.

Mechanically, complementary halves selected almost disjoint pair sets, while prediction agreement was moderate (Spearman about 0.6–0.7). Codex owns interpretation.

## 5. Complexity and latency (`tables/complexity.csv`, `tables/latency.csv`, `tables/latency_samples.csv`)

**Complexity:**
- **Native F models:** 74 main terms and k pair terms (10 or 50), all nonzero.
  - Total cells: 7,184 for r2027 (k10/b16); 21,719 for r2028 (k50/b16); 60,119 for r2029 (k50/b32).
  - Joblib payload: 0.50, 1.36 and 3.52 MB respectively.
- **ADD_F:** 4,624–8,919 cells; 0.35–0.62 MB.
- **HGB:** 200 trees each.
  - HGB4_F: 2,600–5,800 nodes; 0.12–0.20 MB.
  - HGB24_F: up to 12,200 nodes at 31 leaves; 0.33–0.86 MB.
- **Calibrator:** two coefficients plus a full-precision cutoff, stored as JSON.

**Latency:** median warm in-memory time, single thread, on label-blind derivation rows (first 1 and first 128 by row index). It excludes parsing, disk loading and feature extraction, and was measured after the worker pool exited.

| Arm | Batch 1, raw | Batch 1, + calibrator | Batch 128, raw | Batch 128, + calibrator |
|---|---|---|---|---|
| NAT_C_ADAPT | 0.20 ms | 0.21 ms | 0.23 ms | 0.24 ms |
| ADD_F | 0.26 ms | 0.26 ms | 0.30 ms | 0.30 ms |
| NAT_F_K10_B16 | 0.30 ms | 0.30 ms | 0.35 ms | 0.36 ms |
| NAT_F_ADAPT | 0.41 ms | 0.42 ms | 0.47 ms | 0.48 ms |
| HGB4 | 0.51–0.52 ms | 0.51–0.53 ms | 0.72–0.75 ms | 0.73–0.76 ms |
| HGB24_F | 0.52 ms | 0.53 ms | 1.03 ms | 1.03 ms |

The load average from other projects was about 9–11, so these are descriptive figures for this machine only, not a deployment benchmark. Term counts do not measure human comprehension.

## 6. Deviation: amendment A1 (Case K/I; verification code only)

**What failed:** the first independent pre-export check failed 7 of 215 records. Every failure traced to its sigmoid-refit equality test with a 1e-10 tolerance:
- HGB4_F r2027 and r2029, HGB24_F r2029, HGB4_C r2029;
- one STAB_ADD_F cell;
- two dependent coverage and pair records.

The F1 gate correctly stayed closed, and no external read happened.

**Diagnosis:**
- The checker's independently written logit differs from `scipy.special.logit` by ≤2.2e-16.
- The pinned L-BFGS-B Platt fit then stops at coefficients up to 1.5e-8 apart.
- The producer's coefficients reproduce bitwise with scipy's logit (difference 0.0).

**Correction:** the refit-equality test was replaced by an optimizer-independent optimality test of the same convex objective. The checker independently evaluates the pinned Platt loss and gradient. It requires gradient ∞-norm ≤1e-5 at the saved coefficients, and that the saved loss is no worse than the checker's own refit. The coefficient gap is still reported. Perturbations of 1e-5 are rejected, verified on the real failing entries and in synthetic tests. Exact formula, threshold and policy checks are unchanged.

**What changed and what didn't:**
- **Amended files:** the coordinator's resume check overlays only recorded amendments that chain from the frozen hashes. F0.json was never rewritten, and cell identities keep the original F0 digest.
- **Changed hashes:** checker `c0460481…` → `755c48b5…`; coordinator `17fc323b…` → `918c3daa…`.
- **No model affected:** no fit, model, selection, calibration, threshold, stability result or table from the frozen scientific modules is touched. There was no refit.
- **Preserved receipts:**
  - `independent_check/preexport_attempt1_FAIL.json`
  - `verification/independent_preexport_exit_attempt1.json`
  - `verification/f1_gate_attempt1.json`

## 7. External exports (`external/export_inventory.json`; private files under `external/private/`)

**Reader:** the reader checked the header names for duplicates and missing predictors. It then ran `read_csv(usecols=74-name allowlist, dtype=str, keep_default_na=False, na_filter=False)`, explicitly reordered the columns, asserted the outcome was absent, and applied the inherited strict numeric parser.

**What was read:**
- **Source hash:** `dc35bc71…071d` matches the configuration. The header has 75 columns.
- **Rows:** 3,287 rows parsed.
- **Missingness:** 807 missing predictor values in total; 648 rows have some full-input missingness. These are counts only, with no reaction to them (Case H).
- **Duplicates:** 0 exact-vector duplicates within the external release, and 0 exact cross-derivation overlaps.

**Export files:**
- **Count and shape:** 24 parquet files, `{arm}__r{repeat}.parquet`, each with the configured 11 columns and the identical 3,287-row ordinal universe.
- **Producer re-scoring:** maximum reproduction difference 0.0, and the alias export is identical to its source.
- **Independent checker:** an independent re-read and re-score matched exactly, including the flags and masks.

**Private alignment for Codex** (no outcomes):
- `external/private/overlap_flags.parquet`: vector hash, within-external group size, cross-derivation overlap.
- `external/private/support_masks.parquet`: age <65, ≥65 and missing; full74-complete; compact25-complete.

## 8. Source provenance (`tables/source_evidence/`)

**Feature dictionary:** `feature_dictionary.csv` has 74 names in release order, 25 of them compact.

| Status | Count |
|---|---|
| Partially documented | 29 |
| Conflicting (VAT definitions in Bouzid 2021 vs the Philips DXL guide) | 4 |
| Unresolved | 41 |
| Fully documented | 0 |

**No released column has a verified unit.** The DXL guide reports clinical amplitudes in mV, but no source says the released columns keep that scaling. The research features, the JTc correction and the 10-of-12 st80 leads remain undefined.

**Targeted sources:** `targeted_sources.csv` lists 12 sources: 8 read in full text, 3 documentation pages and 1 abstract only. Access gaps are recorded: a PMC CAPTCHA (not bypassed), a Nature login page, and a size limit on the 2025 DXL guide. The completed 207-paper inventory was reused; this was not a new review.

## 9. Verification receipts

| Receipt | Scope |
|---|---|
| `verification/preflight.json` (V01) | Intake. 4,026 rows and 210 events; 4,023 groups, with one 4-row group; 583 rows with full and 14 with compact missingness. Manifests matched historical hashes (final `bda004ee…`, half `29f7c95e…`). 7,986-file v1/v2/v3 preservation baseline. |
| `verification/preexport.json` (V05/V06) | Producer check of all 24 entries and 120 cells. Fit rows, labels, groups and matrix digests against the manifests; bags regenerated; seeds; integer native k; selection recompute; OOF coverage; calibrator refit (≤1e-12); threshold; derivation re-score exact. |
| `independent_check/preexport.json` (V09) | PASS, 215/215. Separate implementation; regenerates no bags (stated limitation). |
| `verification/postexport.json`, `independent_check/postexport.json` (V08/V09) | PASS. 24 exports, schema, ordinals, exact reproduction, flags and masks, aliases, F1 currency. |
| `tables/fit_ledger.json` (V04) | Ledger recount reconciled independently. |
| `ARTIFACT_INDEX.json` (V10) | 917 entries: 870 private row-level and 47 aggregate or receipt, plus 6 historical model references. The failed checker receipts are indexed by name; there are no `failure.json` files. |

## 10. Next allowed Codex operation and decision inputs

Codex intake starts at F2, using `configs/smart_validation_analysis_v4.json`:
1. **Opening receipt:** record it, binding F1, F2, the config, sources, inputs and outputs.
2. **Outcome join:** perform the authorized external outcome join.
3. **Primary analysis:** calibrated pAUC differences NAT_F_ADAPT − HGB4_F for each matched repeat, then their mean, with the 10,000-draw paired cluster bootstrap (seed 2026112901).
4. **Secondary analyses:** the secondary, subgroup and overlap-sensitivity analyses.

Decision inputs:

| Question | Artifact |
|---|---|
| External discrimination | `external/private/predictions/`, plus the analysis contract |
| Term stability | `tables/stability_paired_halves.csv` |
| Cost | `tables/complexity.csv` and `tables/latency*.csv` |
| Feature semantics | `tables/source_evidence/` |
| Provenance | F0, A1, F1, F2 and `ARTIFACT_INDEX.json` |

These are inputs for Codex, not conclusions already drawn by Claude.
