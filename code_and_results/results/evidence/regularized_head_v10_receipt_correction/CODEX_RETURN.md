# v10 receipt correction: return to Codex

**State: `CORRECTION_COMPLETE_DEVIATION_RETAINED`.**
- The original R1 package, gen_1 seal, freezes, predictions and returns are unchanged.
- The zero-refit protocol deviation is retained and is not authorized after the fact.
- Ridge statistics and interpretation remain with Codex.

## States

| State | Record |
|---|---|
| **Specification** | `docs/CLAUDE_V10_RECEIPT_CORRECTION_2026-12-06.md`, sha `0dbe177b…a0d28f`, at `3299c6c`. |
| **Acknowledgment** | 2026-12-06 16:51:41Z. Deadline 17:36:41Z, closure from 17:26:41Z. Record: `artifacts/regularized_head/v10_receipt_correction/ACK.json`. |
| **Supplement freeze** | `FREEZE_1.json`, sha `2f1e243d…73c5`. It covers the code, the source-reader dependency hashes and the input hashes, and it was written before the real-data check. |
| **Real-data check** | `supplemental_check_1.json`, sha `b33d6b68…15d5`. PASS, with 0 findings, in 10.9 s. |
| **Execution totals** | 0 optimizer calls, 0 parent inference, 0 evaluation-label reads, 0 grid/selection/cutoff changes, 0 outcome joins, 0 manuscript edits, no push. |

## Findings

1. **Deviation confirmed and bounded.** The original reviewer performed **4,600** real fits on training panels: 4,416 inner fits and 184 full-panel fits. Each was a scipy trust-exact start followed by 3 Newton-polish solves, 13,800 solves in total.
   - `post_export_review.json` reported only 4,392 inner and 69 final refits. It omitted 114 λ = 0 full-panel fits and a 25-fit single-context probe.
   - The coordinator's own reviewer brief instructed refits.
   - The counts come from the preserved transcript, the scripts and the stdout file. No per-fit log exists.
   - Details are in [DEVIATION_AND_COUNTS.md](DEVIATION_AND_COUNTS.md) and `reviewer_counts.json`.
2. **The frozen outputs are bound to their pre-review F1.** F0 and F1 hashes recorded before the review equal the current files. Every F1-bound inner, selection and final hash, coefficient and cutoff matches.
   - The 69 new exports recompute exactly from the F1 coefficients: maximum logit difference 3.6e-15, and the policy column matches exactly.
   - The 114 aliases equal the v9 `FREE_MI` hashes that the pinned v9 gen_3 index binds.
   - Seal gen_1: 15,493/15,493 payload hashes match.
   - **Limit:** no byte digest of the 69 new export files was recorded before the review. Their identity rests on recomputation from F1, file times earlier than the review, and the absence of any write path in the reviewer's scripts.
3. **The checker gaps are closed by the supplemental no-fit checker.** This covers:
   - the complete 183 × 24 F1 matrix;
   - selection fold losses, means, λ and tie set;
   - held-loss and tune-panel binding;
   - objectives and gradients at the stored coefficients;
   - NEW versus ALIAS classification;
   - direct authentication of the v9 registry and references;
   - regeneration of the membership digests.

   Eight synthetic corruption tests pass. The checker shares source readers with the producer, and this is disclosed.

## For Codex

- Decide whether the extra review fitting needs a sentence in the methods or disclosure. It is a verification-only deviation; no reviewer output feeds any export or selection.
- The R1 analysis inputs are unchanged: `regularized_head_v10/ANALYSIS_INPUTS.json`, sha `bc57c857…31936`.

## Files

- **Tracked, in this directory:**
  - `DEVIATION_AND_COUNTS.md`
  - `reviewer_counts.json`
  - `supplemental_verification.json`
  - `MANIFEST.json`
  - this file
- **Checker code:** `src/ecg_v10_receipt_correction/`
- **Tests:** `tests/test_v10_receipt_correction.py`
- **Local only, under `artifacts/regularized_head/v10_receipt_correction/`:**
  - `ACK.json`, `FREEZE_1.json`, `supplemental_check_1.json`;
  - `recovered/`: both reviewer transcripts, read-only copies, and the reviewer TMPDIR files.

## Commands

The tests are read-only:

```sh
PYTHONPATH=src .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_v10_receipt_correction.py
```

The real-data check is not read-only. `run check` writes the next `supplemental_check_N.json` under `artifacts/regularized_head/v10_receipt_correction/`, where N is the latest freeze generation, and it refuses to overwrite an existing file.

```sh
PYTHONPATH=src .venv/bin/python -m ecg_v10_receipt_correction.run check
```
