# v11 TERMWISE_NNL1_LOCAL — Claude execution return

**Status: `PARTIAL_READY_FOR_CODEX`.** Training ran for all 183 contexts and every primary fit was accepted. 174 contexts passed independent no-fit verification and were exported. The remaining nine are the fixed timing contexts. Each is `REFERENCE_DISAGREEMENT` because all 27 SLSQP reference slots failed the literal KKT certificate. They are not admitted by F1 and not exported. All five fixed reload slots fall on those contexts, so no reloads were performed. Claude computed no evaluation metric, outcome join, uncertainty or comparison, and read no evaluation label.

Contract: master `docs/superpowers/plans/2026-12-06-claude-termwise-v11.md` (sha `b81a608d…`), appendix `docs/superpowers/plans/2026-12-06-v11-verification-and-export.md` (sha `40645c55…`), config `configs/termwise_v11.json`.

## Clock

| Event | UTC |
|---|---|
| Acknowledged ownership | 2026-12-06T21:57:26Z |
| F0 | 22:19:46Z (`1becde98…`) |
| Timing batch (9 contexts) | 22:19:50 – 22:21:49Z |
| Remaining 174 contexts | 22:22:03 – 22:26:46Z |
| Independent training verification | completed before F1 |
| F1 | 22:27:33Z (`6d34371d…`) |
| Evaluation exports | 22:27:38 – 22:28:32Z |
| Seal gen_0001 ACTIVE | 22:29:44Z |
| Scientific cutoff / hard deadline (unused) | 2026-12-07T06:27:26Z / 06:57:26Z |

All finite work finished in about 32 minutes of the nine-hour window, with no time-bound stops.

## Counts (attempted vs successful)

| Item | Contract bound | Attempted | Accepted |
|---|---|---|---|
| Contexts | 183 | 183 | 183 primary-complete; 174 admitted/exported |
| Clone/ratio slots | 18,117 | 18,117 | 18,117 (17,568 fits + 549 analytic aliases) |
| Final heads | 183 | 183 | 183 `NEW_FIT` (no selected k=0) |
| Scientific optimizer identities | ≤17,751 | 17,751 | 17,751 |
| Primary optimizer starts | — | 17,759 | 8 identities needed the second attempt; all accepted |
| Reference slots | 27 | 27 (54 SLSQP starts) | 0 |
| Total real starts | ≤35,556 | 17,813 | — |
| Extraction bundles | 920 (≤1,840 attempts) | 906 attempts: 732 training + 174 evaluation | 906; 0 reload bundles |
| Fixed reloads | 5 | 0 | 0 (designated contexts not admitted) |
| Synthetic starts | ≤100 | 86 | — |

The 920 planned bundles are 732 training, 183 evaluation and 5 reload bundles. The 14 not attempted are the 9 non-admitted evaluation extractions and the 5 reloads. Of the 18,300 accepted head cells, 17,161 L-BFGS-B fits ended on the relative-reduction criterion, 589 on the projected-gradient criterion and one on an `ABNORMAL` line-search message. That one still passed the certificate. Eight first attempts failed, all `KKT_FAILED`: seven in Arrhythmia clone paths and one in a SMART development clone path. Each was accepted on its retry from the checkpoint. The largest L-BFGS-B iteration count was 2,519 and the largest evaluation count 2,869, well below `maxfun` 15000. The largest primary KKT violation across all accepted heads is 2.99e-8, against a gate of 1e-7. Selected k ranges over 1–20; no context selected k=0 or k≥21.

## Reference checks (the blocking finding)

All 27 slots were solved with SLSQP (ftol 1e-12, maxiter 20000, retry 40000) from the analytic start. All 27 ended `KKT_FAILED` after two attempts. The contract's KKT certificate uses no active-set tolerance. Each SLSQP last iterate left 14–150 coefficients in (0, 1e-12] where the primary has exact zeros, and those count as active. Excluding them is a diagnostic only, labelled NOT A GATE in each receipt. Even then the stationarity is 4.4e-9 to 4.0e-7, and 25 of 27 slots remain above 1e-7.

Non-gating diagnostics of the failed reference iterate against the accepted primary:

| Slot | Objective \|ΔJ\| | Max coefficient diff | Max training-probability diff | Max V0-probability diff |
|---|---|---|---|---|
| c0_k16 (9) | 2.4e-11 – 3.3e-8 | 8.2e-5 – 9.3e-2 | 2.6e-5 – 1.5e-3 | 1.6e-5 – 1.9e-3 |
| c0_k32 (9) | 5.4e-8 – 1.7e-6 | 0.22 – 5.9 | 1.5e-4 – 1.0e-2 | 4.7e-3 – 0.21 |
| final (9) | 1.8e-14 – 4.5e-10 | 2.9e-6 – 1.4e-3 | 3.7e-7 – 1.1e-4 | not computed (E not opened) |

Eleven slots also exceed the 1e-8 objective-agreement threshold: all nine c0_k32 slots and both Diabetes c0_k16 slots. Because no reference was accepted, the contract's `IMPLEMENTATION_DEPENDENCE` qualification is formally undetermined for all slots. The large k32 coefficient and V0 differences are reported as observed and are not interpreted here. The nine accepted primary final heads are bound in `F1.accepted_reference_blocked` (head path, sha, selected k, final/selection hashes; training verification arithmetic passed for the primaries). A Codex decision could admit them, which would require only the nine evaluation extractions. This was flagged before F0 from the synthetic SLSQP case and left contract-literal: no tolerance, clamping or solver change.

## Verification

See [VERIFICATION.md](VERIFICATION.md). The independent no-fit checker made zero optimizer calls, zero native model loads and zero forbidden reads.

- **Training replay:** all 174 non-timing contexts pass with zero findings. The 36 findings are the 27 non-accepted references plus nine context-status findings on the timing contexts.
- **Export replay:** 174/174 pass with `verification_complete: true`.
- **Historical cross-check:** each exported native-term reconstruction exactly reproduces the historical v9 `z_base` logit; the maximum absolute difference is 0 across all 174 contexts.
- **Predictions:** none is saturated at 0 or 1.

## Provenance and pre-F0 gates

- **Source plan:** 183/183 contexts authenticated with 0 blocked; 732/732 training matrix digests reproduce. Clone fit-row digests are verified against Dj.
- **Ancestry audit:** no contradictions and no blocked contexts. MISSING_EVIDENCE: SMART transport parent bag tensors for r2027/r2028. Pair ranking and bins are SOURCE_BOUND. Details are in `artifacts/termwise_comparison/v11/intake/ancestry/`.
- **Synthetic suite:** 14/14 cases pass, using 86/100 synthetic starts, including 3 diagnostic SLSQP/L-BFGS starts that are logged. The final rerun covered 13 cases on the final producer code. `ancestry_mutation_decreasing_path` costs about 32 starts per run, so it was carried from the immediately preceding run on pre-review driver code, and that is disclosed. Pytest: 9 passed.
- **Pre-F0 independent review:** NO_BLOCKING_DEFECTS. Two receipt/resume defects and six concerns were fixed or recorded before F0; see `receipts/pre_f0_dispositions.json`. One concern stays recorded: L-BFGS-B `maxfun` keeps the SciPy default of 15000 because it is not a contract option, and a status-1 stop is labelled ITERATION_LIMIT. No accepted fit hit it.
- **Code identity:** the producer code at closure equals F0 exactly. The closure files `seal.py` and the test file are unchanged since F0. The verifier code is frozen separately (`VERIFY_FREEZE_1.json`).

## Handoff for Codex

- `ANALYSIS_INPUTS.json`: seal binding, F0/F1, prediction references, comparator dependency hashes (v10/v9 sealed inputs, arms unchanged), the master §16 specification and coverage.
- `prediction_references.csv`: 174 `EXPORTED` rows. Each private parquet has columns `context_id`, `row_key`, `logit`, `probability` (float64) under `artifacts/termwise_comparison/v11/private/contexts/<slug>/export/`. The nine `NOT_ADMITTED` rows give the reason.
- **Tables:** `context_coverage`, `selection` (pooled training-only held losses, tie sets), `fit_summary`, `reference_checks`, `source_references`, `identity_registry`, `extraction_registry`, `runtime_cost` and `failures` (empty: no technical failure outside the reference disagreement).
- **Seal:** `artifacts/termwise_comparison/v11/seal/ACTIVE.json` → gen_0001; index `e07c1976…`, F2 `e12b2f50…`, completion `65c1fd8a…`.

Original Diabetes status and A2 companions, and the v10 reviewer-refit deviation, remain as recorded. This return does not amend them. No manuscript edit, public-release change or push. See [LIMITATIONS.md](LIMITATIONS.md).
