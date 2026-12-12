# v10 strengthening sprint: top-level return to Codex

**State: all three lanes are finite and complete for Codex. Interpretation has not started.** Claude executed and verified the sprint. Codex owns all outcome statistics, comparisons, intervals and interpretation. Nothing here reports or implies that ridge, the diagnostics or termwise reweighting improved performance.

## Separate states

| State | Record |
|---|---|
| **Delivery** | The v10 handoff was delivered to this Claude chat; see commit `4c928b0` and `docs/V10_HANDOFF_MANIFEST_2026-12-06.json`. |
| **Acknowledgment** | 2026-12-06 07:38:08Z, with the three exact hashes: bundle `389824759e84…49ae9`, config `fcc93e389aaa…c4644`, manifest `71ed5bebb47f…d52ff`. Deadline 16:38:08Z, cleanup reserve from 16:08:08Z. Record: `artifacts/regularized_head/v10/runtime_ack.json`. |
| **Execution** | 07:39Z–08:06Z. About 28 elapsed minutes of the nine-hour ceiling were used. |
| **Interpretation** | Pending with Codex. |

**Sprint index:** `artifacts/manuscript_strengthening/v10/SPRINT_INDEX.json`, sha256 `adcd44b248aef5290e64b876707faa85021e59e9a92a565fad84fc0423da0282`. It binds:
- the R1 `ACTIVE` seal;
- the D1/P1 and T1 lane receipts;
- the hash of every tracked v10 result file present when it was written.

This file was written after the index, so the index does not cover it.

**Workers:** at most three lanes ran at once (R1 coordinator, D1/P1, T1), each with one numerical thread. No paid compute was used, nothing was pushed, and the manuscript and the public release checkout were not edited.

## R1: nested ridge head, `EXECUTION_READY_FOR_CODEX`

Full detail is in [regularized_head_v10/CODEX_RETURN.md](../regularized_head_v10/CODEX_RETURN.md).

- **Seal:** gen_1 index `0f6c7629…f18ee`. `ANALYSIS_INPUTS` `bc57c857…31936`.
- **Freezes:** F0 `296f615e…44a390` (07:59:40Z) came before any optimization. F1 `dada1164…063081` (08:00:19Z) came before any evaluation-component read.
- **Contexts:** 183/183 accepted.
- **Inner identities:** 4,392/4,392 accepted. There were 0 failures and 0 second attempts.
- **Final heads:**
  - 69 new final fits, for contexts that selected λ > 0;
  - 114 contexts selected λ = 0. These reuse v9 `FREE_MI` after equality checks, and their exports are exact aliases.
- **Exports:** 183.
- **Access counters:** 0 parent fits, 0 parent inference, 0 ridge evaluation-label joins.
- **Verification:**
  - The independent checker passed with 0 findings, and all 8 corruption cases were detected.
  - A separate AI post-export review refit all 4,392 inner heads and 69 final heads with its own optimizer. Objectives agree within 6.1e-16, selection was reproduced in 183/183 contexts, and logits agree within 3.6e-15.
  - Disclosed limitations: thin training-tuning selection margins in some Diabetes contexts, receipt-only SMART-development clone ancestry, and checker gaps that the review covered.

## D1/P1: historical-v9 diagnostics and reproduction, `COMPLETE_VERIFIED_FOR_CODEX`

- **Receipts:**
  - lane receipt `artifacts/manuscript_strengthening/v10/diagnostics/LANE_RECEIPT.json`, `e398db57…a8df`;
  - D1 F0 `d6b79eec…7c00` (07:59:54Z). It was written after R1 F0, and its record-level calculations ran only after it.
  - package manifest `8032c693…4c0e`. 31 tracked files, with 0 hash mismatches on my re-check.
- **D1 tables:**

  | Table | Rows |
  |---|---|
  | `loss_context` | 183 |
  | `loss_repeat` | 27 |
  | `loss_family` | 9 |
  | `loss_by_class` | 72 |
  | `loss_concentration` | 144 |
  | `loss_half_minus_full` | 8 |
  | `component_distributions` | 3,294 |
  | `component_transfer` | 549 |
  | `probability_distributions` | 1,098 |
  | `confident_errors` | 732 |

  - Joins with historical-v9 outcomes happened only inside the frozen diagnostic exporter.
  - No new ridge output was read.
- **Reconciliation against the v9 tables:** maximum absolute error 9.6e-14, with integer counts exact.
- **Separate checker:** maximum discrepancy 1.07e-14. It shares source readers with the exporter, which is disclosed.
- **P1 reporting and provenance:**
  - 16 existing-result tables in `diagnostics/existing/`;
  - `CHRONOLOGY_AND_PROVENANCE.md`, `METHOD_DETAILS.md`, `REPRODUCING.md`;
  - the dependency lock and `SOURCE_MAP.csv`.
- **Clean-environment aggregate replay:** fresh venv, CPython 3.13.9, arm64. 15 tests passed, and all 16 tables are canonically equal.
  - Installation needed `--use-deprecated=legacy-certs` because of the sandbox TLS proxy.
  - This was an aggregate replay, not a clean-room study reproduction.
- **Privacy scan:** 0 findings across tracked files. On my own check, the markdown hits were only the word "label" in prose.
- **Open items:**
  - The calibration citation in `METHOD_DETAILS.md` is marked as needing bibliographic verification.
  - Two provisional Phase A staging generations remain private and are marked superseded.

## T1: termwise feasibility, `READY_FOR_CODEX_CONTRACT`

- **Timing:** 07:39:18Z–07:50:37Z, within the 90-minute limit.
- **Models:** 732/732 hash-match.
- **Profiles:** 5 of 5 training-only extraction profiles accepted. Maximum reconstruction error is 1.24e-14.
- **Synthetic starts:** 34 of the 100 allowed.
- **Counts:** 0 real termwise fits, 0 evaluation extraction, 0 evaluation label reads.
- **Disclosure:** the 33 SMART development parents are bound by the manifest only.
- **Files:** `docs/results/manuscript_strengthening_v10/termwise/` (`SHA256SUMS` verifies).
- **Open decisions:** nine decisions remain for Codex, listed in `termwise/FEASIBILITY.md` §6:
  - objective and path ratification;
  - numerical acceptance;
  - Arrhythmia half contexts where p > n;
  - exact counts and the fit ceiling;
  - evaluation-extraction authorization;
  - the analysis contract and comparator arms;
  - disclosures;
  - timeline fit.

## Decisions remaining for Codex

1. R1 saved-prediction comparisons, all statistics and interpretation. Use `regularized_head_v10/comparator_references.csv` and `ANALYSIS_INPUTS.json`.
2. How to treat the 114 λ = 0 aliases, which are identical by construction to v9 `FREE_MI`, and whether the thin Diabetes selection margins need a sensitivity note.
3. Interpretation of every D1 table. Component transfer compares different fitted systems and does not establish a mechanism.
4. Whether to keep the roughly 7.8 MB `diagnostics/existing/` tables in the tracked tree or to keep only a reduced subset. They are committed in full here.
5. The nine T1 contract decisions, including whether any termwise experiment fits the January 2027 timeline.
6. Verification of the citation in `METHOD_DETAILS.md`.

## Read-only checks

```sh
.venv/bin/python scripts/regularized_head_v10.py status --config configs/regularized_head_v10.json
PYTHONPATH=src .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_regularized_head_v10_solver.py tests/test_regularized_head_v10_pipeline.py tests/test_v10_diagnostics.py tests/test_v10_termwise.py
(cd docs/results/manuscript_strengthening_v10/termwise && shasum -a 256 -c SHA256SUMS)
```
