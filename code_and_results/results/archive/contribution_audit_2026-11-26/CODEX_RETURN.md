# CODEX_RETURN: Contribution audit, 2026-11-26 (closeout under continuation R01–R06)

**Package state: `READY_FOR_CODEX_REVIEW`.** Every mandatory applicable output exists and has been verified; the deviations and unresolved items are listed in §6. This state means the evidence is complete. It does not mean any candidate succeeded.

**Identities**
- Master: 11,279 words, sha256 `428b1ae4…5409557`.
- Continuation: 3,209 words, sha256 `6fe1f5ed…0d5b`.
- Config: `configs/contribution_audit_2026_11_26.json`.
- HEAD at intake: `5288eeb`; scientific anchor `c072674`.
- Diagnostic spec: sha256 `b6b9920b486f264f51184ee0511643911768d3c8135ff4dd220ae6bc78c65427`, frozen before any new outcome calculation.

**Scope**
- No training fits.
- No calibrators, thresholds or ensembles fitted.
- No SMART external table parsed by audit code.
- No ACS locked rows touched.
- No future experiment launched.
- Codex keeps interpretation and the choice of the next experiment.

## 1. Numerical results (development only)

Population: SMART derivation, 4,026 rows and 210 events, using the frozen SMART v1 OOF predictions and models. The navigation layer, with 66 rows and full component values, is `RESULTS_INDEX.csv`.

| ID | Observation | Source |
|---|---|---|
| D1 | All 74 predictors are accounted for, 25 of them compact. Of 4,026 rows, 583 (26 events) miss at least one full input. PR is missing in 476 rows (11.8%; the PR-only pattern covers 445 rows and 18 events). Compact inputs are complete in 4,012 rows. The only duplicate group is 4 rows with **all 74 predictors missing** and 0 events. Groups are isolated in 15 of 15 folds. 45 of 74 feature meanings were not verified in the inspected sources. | `diagnostics/D1_*` |
| D2 probability quality (mean of 3 repeats) | Fold-mean BCE: F_HGB 0.1263, C_HGB 0.1325, F_RF 0.1344, F_PUBLISHED_RF 0.1383, C_GAM 0.1430, R_GAM 0.1432, F_LR 0.1499, C_LR 0.1860. Fixed-bin discrepancy is 0.0065–0.0163 (C_LR 0.0305). Mean prediction vs event rate (0.0522): F_HGB 0.0589, C_HGB 0.0553, all others within 0.0005. F_PUBLISHED_RF has 160 clipped predictions. | `diagnostics/D2_probability_quality.csv` |
| D2 error overlap at frozen policies | Missed-positive Jaccard: R_GAM vs C_GAM 0.90–0.95; C_HGB vs F_HGB 0.46–0.58; C_GAM vs C_HGB 0.56–0.62. False-positive Jaccard: 0.89–0.94, 0.38–0.39 and 0.41–0.43 respectively. The models run at **different operating points** (OOF specificity 0.861–0.898). | `diagnostics/D2_error_overlap.csv` |
| D2 strata | Supported in every repeat: age <65 (115 events), age ≥65 (93), compact-complete (208), full-complete (184), full-any-missing (26). Age-missing and compact-any-missing (2 events each) are `INSUFFICIENT_SUPPORT`. | `diagnostics/D2_stratum_*` |
| D3 block permutation (Δ pAUC; mean of 3 repeats, sign consistent across repeats) | F_HGB: ST80 −0.2025, remainder −0.1248, basic −0.0215, other morphology −0.0083, T-amp −0.0045. C_HGB: ST80 −0.2594, basic −0.0896, T-amp −0.0260. C_GAM: ST80 −0.2276, basic −0.0757, T-amp −0.0136. These measure fitted-model reliance; they are not causal effects and not the loss expected after retraining. | `diagnostics/D3_overall_effects.csv` |
| D4 CPU timing (14 logical CPUs, 1 thread, load ≈5.6, loaded-model call only) | Median batch-1 latency: C_HGB 0.69–0.72 ms, F_HGB 0.70–0.84 ms, C_GAM 1.42–1.56 ms, R_GAM 1.50–1.57 ms. Median batch-128: HGB 0.93–1.37 ms, GAM 1.55–1.94 ms. Model sizes: C_GAM 24,447–24,578 B; R_GAM 24,677–24,803 B; C_HGB 88,073–166,224 B; F_HGB 139,274–221,900 B. These figures apply only to these implementations and these conditions. | `diagnostics/D4_*` |
| D5 reciprocal terms | Formula reproduced exactly in 45 models. Activation: anatomical 20–30%, sham 3–6%. Mean logit contribution: anatomical 0.026–0.081, sham 0.007–0.015. Standardized sham values are larger when active. st80_reverse coefficient is positive in 15/15 R_GAM models. Term correlations: anatomical ≈0.69–0.75, sham ≤0.21. | `diagnostics/D5_*` |
| Reused (not recomputed) | Development pAUC: C_GAM 0.735683, R_GAM 0.735235, C_HGB 0.768831, F_HGB 0.790002, F_PUBLISHED_RF 0.746225. Verified by Codex's recomputation of 1,200 metric values. | `artifacts/smart_reciprocal_review/2026-11-26/` |

**Inference limits**
- No CI or p-value was computed.
- Fold SD across overlapping CV partitions is descriptive. It is not the uncertainty of a paired contrast, so inferential precision is unestablished.

**Interpretation of each observation:** `diagnostics/D6_DECISION_INPUTS.md`, which gives fact, hypothesis and the experiment needed for each.

**Execution accounting:** `verification/execution_accounting.json`.

| Diagnostic | Scientific matrix | Actual calls |
|---|---|---|
| D3 | 45 baseline + 495 perturbed; 180 not applicable | 46 baseline + 510 perturbed (a profile run repeated the first model's 16 calls with identical seeds) |
| D4 | 720 timed + 120 warm-up | Same, plus 48 stability calls outside timing |

Totals: 103 model loads. 0 fits.

**Verification**
- Historical D6: 52 of 52 (`verification/D6_verification.json`, 01:49Z).
- Closeout re-check: 52 of 52 (`verification/D6_verification_closeout.json`, 02:52Z), including protected roots before and after.
- Synthetic helper tests: 10 of 10. These are engineering checks, not scientific comparisons.
- Protection scope: size and mtime for every file in the protected roots, plus sha256 for files ≤ 2 MiB. Source CSVs fully byte-hashed. This is not a full byte audit of large files.

## 2. Literature (`literature/LITERATURE_RECONCILIATION.md`)

**Counts**

| Measure | Count |
|---|---|
| Discovered | 1,414 |
| Screened | 600 (cap) |
| Registry rows | 270 |
| Primary eligible | 261 |
| **Counted primary full-text extractions (original definition)** | **207** |
| …of which second-reader claim-checked | 68 |
| Detailed cards | 50 (48 on counted papers) |

**Second-reader checks**
- 70 check records, from separate instances of the same model family. This is not an expert panel.
- 681 claims checked: 629 confirmed, 29 corrected, 11 overstated, 9 pointer fixes, 2 not checkable locally, 1 not found. No record failed.
- P0106, a closest-40 paper, was never retrieved and has no check record.

**Systematic absence-claim repair:** 158 claims checked, of which 27 were wrong. The repair files supersede the original statements.

**Depth flags**
- 104 counted papers are screening-priority-3 (marginal or cross-domain).
- 16 counted papers have no explicit author-limitations section; this is recorded and nothing was invented.

**Other literature artifacts:** `literature/novelty_searches.json`, `literature/nearest_neighbors.csv` (24 rows), `literature/contradiction_log.md` (14 entries).

## 3. Public data (`data_inventory/`)

- 20 datasets were assessed.
- Only **two independent public sources carry an OMI reference standard**:
  - ACS-ECG: waveforms, angiographic OMI, single site.
  - SMART: Philips-derived features; the derivation and external releases come from one programme.
- No bridge exists between the two.
- No five-cohort OMI confirmation is possible.
- PhysioNet and credentialed sources are listed in `access_gaps.md` for future access only.
- The ACS-ECG licence is unresolved (CC0 vs CC BY-NC-ND).

## 4. Candidates and experiment cards (feasibility, not ranking)

**Candidate dossiers** (`candidates/INDEX.md`):

| ID | Topic | Status |
|---|---|---|
| C1 | Calibration with few events | Open |
| C2 | Unavailable measurements | Open |
| C3 | Measurement budget | Heavily overlapped by P0002 |
| C4 | Transparency cost | Open |
| C5 | TabPFN | Open; external dependency |
| C6 | Selective prediction | Narrowed by P0006 |

**Experiment cards** (`experiment_cards/`):
- EXP1 corresponds to C4.
- EXP2 corresponds to C1.
- EXP3 corresponds to C2.

Each card ends with an R05 section covering the first decisive comparison, controls, minimum packet, forecast and branches.

**None has been launched. Codex chooses.**

## 5. Corrections since the last update (`verification/CORRECTION_LEDGER.md`, 14 entries)

- Removed the claim that the fold SD made the gap "resolvable" (CL-01).
- Narrowed the latency conclusion to the measured implementations and conditions, and replaced single model sizes with per-model ranges (CL-02).
- Rewrote the external-header incident as a layered exposure record with unknowns. The earlier "opportunity unaffected" statement is withdrawn (CL-03).
- Tightened mechanism and absence wording (CL-04, CL-10).
- Propagated claim-level corrections for P0224, P0012, P0192, P0262 and P0004 (CL-05 to CL-09).
- Recorded the P0010/P0182 duplicate (CL-11).
- Removed the external missingness figure from the data inventory (CL-12).
- Separated call counts (CL-13).
- Recorded that PTB-XL site metadata exists (CL-14).

Earlier versions are in `versions/`.

## 6. Unresolved issues affecting interpretation

1. **Boundary incident BI-1** (`logs/BOUNDARY_INCIDENTS.md`).
   - What happened: a literature reader made a range request for the header of the authors' GitHub copy of the external CSV, and saw notebook `head()` previews of about 5 external rows.
   - Unknown: the bytes actually returned, and whether outcome values were visible in the previews.
   - What did not happen: no project predictions were made on external data, and no external performance was computed.
   - The audit code's allowlist does not monitor readers. Codex assesses what this means for future validation.
2. **Source overlap.** SMART-NET (P0101), the RL-RF study (P0182/P0010), P0015 and P0004 draw on the same EMS programme as SMART. Patient overlap with the release is unstated.
3. **Feature semantics.** 45 of 74 feature meanings are unverified, and the clipping caps are observed rather than documented.
4. **Precision.** No inferential precision was established for any contrast.
5. **Scope deviation.** One D3 baseline call beyond the specification (profile run).
6. **Missing papers.** P0106, P0014 and P0025 (priority 1) were not retrieved.

## 7. State

- No project-owned worker is active.
- All readers have finished.
- Local commit: see `STATE.json`. Nothing pushed.
- Elapsed work this session runs from intake at 01:38Z to closeout at about 03:00Z on 2026-11-27 (UTC). No forecast work remains.
