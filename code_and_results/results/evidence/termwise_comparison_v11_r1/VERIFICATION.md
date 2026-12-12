# V11-R1 verification record

## Producer gates

These gates apply to each TNC reference. All are recomputed in original coordinates in `tnc.gates` and none uses tolerances beyond the contract:
- finite values and exact feasibility, with constant coefficients exactly 0;
- the literal KKT certificate ≤ 1e-7, where the active set is β>0 strictly;
- the objective no more than 1e-10 above its start;
- |J_ref − J_primary| ≤ 1e-8;
- a primary-optimality flag if the reference is certified and lower by more than 1e-8.

A context is admitted only when all three of its slots pass. Exports enforce:
- the F1-R1 binding;
- the evaluation schema equal to the training parent schema;
- the ordered-keys digest equal to the registry;
- reconstruction ≤ 1e-9.

## Independent no-fit checker

- **Code:** `src/ecg_termwise_v11_r1/check.py`, written by a separate delegate. It imports no producer module from `ecg_termwise_v11` or `ecg_termwise_v11_r1`.
- **Tests:** `tests/test_termwise_v11_r1_check.py`, 10 passed.
- **Freeze:** `verify/VERIFY_FREEZE_1.json`.

| Receipt | Scope | Result |
|---|---|---|
| `verify/reference_check_1.json` (`d6c40b45…`) | Original seal authentication and full rehash of 79,259 indexed files; original checker receipts `training_verification_3` (F1-bound) and `export_verification_1`; independent replay of the 9 blocked contexts' 3×33 primary grids, held sums, selection and final heads; the 27 TNC references (λ, constant mask, objective, gradient, literal KKT, agreement, start increase, probability differences); admission equality with F1-R1; ledger counts | 0 findings, `verification_complete: true` |
| `verify/export_check_1.json` (`6c777f7a…`) | 9 amendment exports: head hash equal to original F1, evaluation Z/key/logit hashes, keys digest, logit = b + Zβ (difference 0), probability = expit(logit) (difference 0), no saturation, sidecar consistency, reference-final E difference; 5 reload checks compared from saved arrays; coverage 174 + 9 = 183 | 0 findings, `verification_complete: true` |

**Guards:** both runs made 0 optimizer calls, 0 native model loads or inference calls and 0 forbidden reads. Guards raise on every `scipy.optimize` entry point, `joblib`/`pickle` loads, EBM scoring or fit methods, and CSV/pickle/feather reads. Parquet reads are allowed only for v9 `train_inputs` (columns row_key, row, cal_fold, label) and for the amendment export files.

**Original 183 primary heads:** covered by the authenticated original no-fit receipts, plus a fresh independent arithmetic replay for the nine blocked contexts:
- `training_verification_3`: 174 pass; the 9 timing contexts failed only on references.
- `export_verification_1`: 174 pass.

**Shared dependencies:** NumPy, SciPy `expit`, the pandas/pyarrow readers, the producer-written receipt layout and the saved extraction matrices. Lambda is recomputed independently and agrees to 2.9e-15 relative (checker tolerance 1e-12 relative).

## Code identity

- **Producer code and config:** equal to F0-R1 at closure.
- **Original v11 producer code:** equals the original F0 (checked again by the ancestry rerun and at F0-R1).
- **Original artifacts:** nothing under `artifacts/termwise_comparison/v11/` was written. The original ACTIVE pointer and gen_0001 hashes are unchanged; checked by the seal and by the full rehash.
- **Closure code:** `seal.py` was written after F0-R1. F0-R1 records it as absent.
- **Checker code:** at F0-R1 the checker was an in-progress draft. Its final code is bound by `VERIFY_FREEZE_1.json` and the amendment seal.

Arithmetic replay shows the saved artifacts are internally consistent and that the primary heads satisfy their fixed objectives. It is not independent retraining or re-extraction.
