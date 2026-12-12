# v11 verification record

## Producer gates (before F1)

- Every accepted head passes the contract certificate:
  - exact feasibility;
  - constant columns exactly 0;
  - finite values;
  - KKT ≤ 1e-7, with a maximum observed of 2.99e-8;
  - objective not above its start.
- Selection uses the full finite 3×33 grid in every context. Each context uses pooled record-weighted held loss and picks the smallest k within 1e-12 of the minimum.
- Every reference slot was attempted. All 27 are `REFERENCE_DISAGREEMENT`, which keeps their contexts out of F1.
- **Native extraction:**
  - the reconstruction gate is ≤ 1e-9 for every bundle;
  - the schema digest includes the model sha;
  - the evaluation schema equals the parent training schema;
  - evaluation keys equal the registry digest.

## Independent no-fit checker

Code: `src/ecg_termwise_v11/verify.py`, `scripts/termwise_v11_verify.py` and `tests/test_termwise_v11_verify.py` (19 synthetic tests pass). Frozen as `artifacts/termwise_comparison/v11/verify/VERIFY_FREEZE_1.json` (`5e3816c8…`). It was written by a separate delegate and ran in a single process.

| Receipt | Scope | Result |
|---|---|---|
| `training_verification_1.json` | 9 timing contexts, dry run | reference findings only |
| `training_verification_2.json` | 71 contexts complete at 22:23Z | 62 pass; 9 timing contexts fail on references |
| `training_verification_3.json` (`fe0044cc…`, bound in F1) | all 183 | 174 pass, 0 findings; 9 fail with 36 reference findings; `verification_complete: false` because the reference-arithmetic check had no accepted reference |
| `export_verification_1.json` (`8f9e1ead…`) | 174 exports | 174 pass, 0 findings, `verification_complete: true` |

All runs made 0 optimizer calls and 0 native model loads or inference calls. They read no evaluation labels and made 0 forbidden calls. Guards raise on any optimizer, `joblib.load`, EBM scoring or fit, CSV/pickle read, and any parquet read other than `train_inputs` (4 columns) or the export file. The earlier partial receipts are retained.

**Reimplemented independently, without importing producer modules:**
- hashing and canonical digests;
- loss, gradient, KKT, constant mask, lambda_max, the tau grid, b0 and aliases;
- held sums, pooling, tie set and selection;
- head application and reconstruction;
- export logits (≤ 1e-10) and probabilities (≤ 1e-12);
- key order and disjointness;
- F1 binding.

**Shared with the producer:** numpy, SciPy `expit`, the pandas/pyarrow readers, the producer-written receipt layout and intake context-source files.

**Source-bound to the historical construction, not replayed:** EBM training, pair ranking, bins, encoders, fold memberships and cal-fold digests (historical digest convention). The ancestry audit covers these pre-F0.

**Unavailable:**
- the reference-arithmetic replay, because no reference was accepted;
- the five fixed reload comparisons, because their contexts were not admitted;
- anything requiring native model loads in the checker.

Arithmetic replay confirms that the saved artifacts are internally consistent. It is not independent retraining and does not prove every historical upstream decision.
