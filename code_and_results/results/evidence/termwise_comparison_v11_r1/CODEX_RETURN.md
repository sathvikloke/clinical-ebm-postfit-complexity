# V11-R1 reference repair — Claude execution return

**Status: `COMPLETE_READY_FOR_CODEX`.**
- All 27 fixed TNC reference slots pass the unchanged literal gates on their first attempt.
- All nine previously blocked timing contexts are admitted with their original primary heads.
- The nine missing evaluation exports and all five original fixed reloads are done; every reload is `IDENTICAL`.
- Combined coverage is 183/183: 174 original exports, referenced by hash, plus 9 amendment exports.
- No primary head, selected k, original export or original artifact changed.
- Claude read no evaluation label and computed no metric, outcome join, uncertainty or comparison.

Contract: `docs/CLAUDE_V11_REFERENCE_REPAIR_R1_2026-12-06.md` (sha `2573649b…`), base commit `ddd8223`. Codex diagnosis: [CODEX_DIAGNOSIS.md](CODEX_DIAGNOSIS.md).

## Clock

| Event | UTC |
|---|---|
| Acknowledged | 2026-12-07T00:00:42Z |
| Amendment scientific deadline / closure deadline | 01:15:42Z / 01:30:42Z (earlier than the original 06:27:26Z / 06:57:26Z) |
| Diagnosis replay (no solver) | 00:04:21Z |
| Synthetic suite / pytest | 00:08:04Z, 00:08:20Z |
| F0-R1 | 00:08:29Z (`ea9c1eaa…`) |
| 27 TNC references | 00:08:39 – 00:08:43Z |
| F1-R1 | 00:09:53Z (`fba1b4b2…`) |
| 9 exports + 5 reloads | 00:09:57 – 00:10:04Z |
| Independent checker (references, exports) | 00:10–00:11Z |
| Amendment seal gen_0001 ACTIVE | 00:11:27Z |

All finite work finished about 11 minutes after acknowledgment. Nothing was stopped by the deadline.

## Diagnosis replay (saved evidence, zero solver calls)

`receipts/diagnosis_replay.json` (`432f92ca…`) recomputes, independently, the primary head and both failed SLSQP attempts for all 27 slots. The results match Codex's diagnosis:

- **Finite and feasible:** all 54 SLSQP heads are finite and feasible with constant coefficients exactly 0. Every recomputed KKT value matches its receipt.
- **Success flag versus certificate:** all 54 attempts report `success_flag: true`, yet none passes the literal certificate. This reproduces the distinction between the library flag and mathematical acceptance.
- **Retry behaviour:** all 27 second attempts are bitwise-identical to the first, each after one iteration.
- **Literal KKT on attempt 2:** ranges from 5.22e-6 to 6.15e-2. The primaries reach at most 1.16e-8.
- **Tiny coefficients (diagnostic, not a gate):** 1,428 positive coefficients ≤ 1e-12. Excluding them, 25 of 27 slots remain above 1e-7.
- **Objective gaps:** every SLSQP objective lies above its primary. The gap ranges from 1.75e-14 to 1.68e-6. Eleven exceed 1e-8: all nine c0_k32 slots and both Diabetes c0_k16 slots.
- **Bindings:** constant masks and objectives recorded for the primaries reproduce exactly. There is no source, schema or row-binding discrepancy.

## Fixed TNC references

The solver is SciPy 1.15.3 `minimize(method='TNC', jac=True)`, run on the original mean hard-label logistic loss plus λ·Σβ:
- **Objective and gradient:** implemented independently in `src/ecg_termwise_v11_r1/tnc.py`, using stable `logaddexp`.
- **Data:** the same native columns, constant mask, λ and fitting rows: Dj (cal≠0) for the c0 slots, and the parent T for the final slot.
- **Start:** analytic intercept with zero slopes, cold.
- **Options:** frozen in F0-R1: ftol 0, xtol 0, gtol 1e-10, maxCGit 50, eta 0.25, stepmx 10, accuracy 0, minfev 0, rescale 1.3, scale ones, offset zeros, maxfun 100000.

| | Result |
|---|---|
| Slots passing | 27/27, all on attempt 1 (27 of 54 real starts; no retry) |
| Literal KKT (no tolerance) | 1.3e-11 – 3.9e-9 (gate 1e-7) |
| \|J_ref − J_primary\| | 2.8e-17 – 2.6e-12 (gate 1e-8) |
| Primary-optimality flags | 0 |
| Positive coefficients ≤ 1e-12 | 0 |
| Active-set symmetric difference vs primary | 0 in every slot |
| Max coefficient difference | c0_k16 8.3e-5; c0_k32 1.06e-2; final 1.0e-6 |
| Max training-probability difference | 4.6e-5 |
| Max V0 probability difference (c0 slots) | c0_k16 2.1e-6; c0_k32 7.2e-5 (threshold 1e-4) → `IMPLEMENTATION_DEPENDENCE` not triggered |
| Max E probability difference, reference vs primary final head | 2.1e-7 |
| TNC termination | 14 × status 0 "Local minimum reached (\|pg\| ~= 0)"; 13 × status 1 "Converged (\|f_n−f_(n−1)\| ~= 0)"; acceptance always recomputed in original coordinates |
| Optimizer time | 1.63 s total (largest 0.22 s); max 1,798 function evaluations |

The large c0_k32 coefficient and V0 differences seen with the failed SLSQP iterates are not reproduced by a certified reference. TNC agrees with the primaries on the same active sets, and its probability differences are below the 1e-4 threshold. No interpretation of predictive behaviour is made here. Per-slot values are in `reference_checks_tnc.csv`; the SLSQP replay is in `slsqp_diagnosis_replay.csv`.

## Admission, exports and reloads

`F1_R1.json` admits all nine contexts because all three slots pass in each. It binds:
- the unchanged original head path and hash, selected k and λ;
- the parent schema and model hashes;
- each `reference.json` hash.

Each export then used:
- the original parent model, encoder and ordered evaluation membership;
- predictors only;
- the original 1e-9 reconstruction gate (observed ≤ 1.4e-14);
- the original columns and float64 precision.

Native logits equal historical v9 `z_base` exactly (max difference 0) in all nine contexts. No probability is saturated. All five designated reloads (arrhythmia, ctg, diabetes and smart_development full r2027 f0, plus smart_transport full r2027) ran in fresh processes. Each is `IDENTICAL` in keys, Z, native logit and schema. There were 14 bundle attempts, all accepted on the first try, against a ceiling of 28. No training extraction was performed.

## Verification

See [VERIFICATION.md](VERIFICATION.md). The independent checker found 0 findings in both phases and made 0 optimizer calls, 0 model loads and 0 forbidden reads. It also rehashed all 79,259 files in the original seal index: 0 mismatches, 0 missing.

## Counts

| | Original v11 | V11-R1 | Bound |
|---|---|---|---|
| Real optimizer starts | 17,813 | 27 | ≤54 (combined ≤17,867) |
| Synthetic starts | 86 | 44 | ≤100 |
| Bundle attempts | 906 | 14 | ≤28 |
| Exports | 174 | 9 | ≤9 |
| Reloads | 0 | 5 IDENTICAL | 5 |

## Handoff

- **`ANALYSIS_INPUTS.json`:** the combined manifest. It binds the original gen_0001 seal and the amendment gen_0001 seal (index `03a36e52…`, F2_R1 `e4d818d1…`, completion `670f1e91…`), F0-R1/F1-R1, the checker receipts and the unchanged analysis specification and comparator dependencies.
- **`prediction_references_combined.csv`:** 183 `EXPORTED` rows. A `source_generation` column marks the 174 original rows (by hash) and the 9 amendment rows.
- **Other tables:** `reference_checks_tnc.csv`, `slsqp_diagnosis_replay.csv`, `amendment_exports.csv`.
- **Private artifacts:** `artifacts/termwise_comparison/v11_r1/`, with its own ACTIVE pointer. The original `artifacts/termwise_comparison/v11/seal/ACTIVE.json` and gen_0001 are unchanged.

Codex owns all outcome statistics and interpretation, including whether the repaired complete comparison is usable. See [LIMITATIONS.md](LIMITATIONS.md). No manuscript edit, release change or push.
