# v7 A2 bag-support recovery: return for Codex

**Status: `A2_EXECUTION_READY_FOR_CODEX`.** The one missing inner fit and its five dependent calibrators were fitted and verified. The combined tables now have every cell filled.

**Original strict v7 is still incomplete** (`original_strict_v7_incomplete = true`). Under its frozen rule it finished 404 of 405 fits. Its F0, A1, F2, partial receipt and failure record are untouched. All A2 files are separate.

**No outer work:** no outer labels were read, no outer metric was computed, and there was no final or external inference. Interpretation is Codex's.

## Timing

| Item | Value |
|---|---|
| Spec | `docs/CLAUDE_SMART_V7_BAG_SUPPORT_A2_2026-12-02.md`, SHA256 `0684e890…` (verified), commit `dfcdd65` |
| Acknowledged | 2026-12-03T01:23:57Z (90-minute ceiling: 02:53:57Z) |
| Original v7 inputs authenticated | F2 `3a485a1e…`, artifact index `458d5f15…`, F0 `10119cb1…` |
| A2 F0 freeze (before the fit) | `35af0e06…`, 01:34:29Z |
| The one fit | 01:34:30–01:34:32Z, 1.9 s |
| Sealed | about 01:41Z (roughly 17 minutes after acknowledgment) |
| Workers | 1, with 1 numerical thread |

## The amended rule (A2)

**What stays the same:** the fit rows, feature order, recipe, learner seed, all four bag seeds, and the 6-fold grouped, stratified split generator for each bag.

**What is new:** for each bag, the rule walks the generator's six folds in their original order. It takes the **first** fold where both the fitting part and the stopping part contain both outcome classes and share no exact-vector group. It looks only at class counts and group membership.

**If no fold qualifies:** the identity stays blocked. This did not happen for any of the 405 identities.

## The 404 already-accepted fits are unchanged

This was a read-only check; nothing was refit. For all 404:
- the original first fold qualifies in every bag;
- the amended bag tensor is byte-identical to the historical helper's tensor;
- the bag tensor digest, bag seeds, learner seed, fit-row digest and parameter digest all match the saved fit traces.

The check took 413 s. The separate checker repeated the bag check on its own and agreed.

## The repaired identity: `half/r2029/f0/h0/nest/c2/w1`

It has 715 fit rows with 33 events.

| Bag | Chosen fold | Why |
|---|---|---|
| 0 | **1** | Fold 0's stopping part had 0 of 120 rows as events. Fold 1 has 10 events in 119 rows. |
| 1, 2, 3 | 0 | The original first fold qualifies, so these bags are unchanged. |

**Bag 0's stopping rows changed completely:** 120 rows removed and 119 added, with no overlap. This is a changed split, not the original one.

The full six-candidate support counts per bag are in `amended_bag_support.json`. Per-row membership differences are kept locally only.

**Fit checks**
- **Rows and scoring:** it fit on its unchanged A_jk rows with the amended bags, and scored only its original W_jk rows.
- **Score reconstruction:** maximum error 1.4e-14.
- **α = 1 equality:** at α = 1, the derived probabilities match the model's own probabilities to within 1.1e-16.
- **Model shape:** 50 pairs, 4 bags.
- **Memory:** peak worker memory 244 MB.
- **Warnings:** one, InterpretML's standard "missing values detected" notice. The v7 fits show the same notice.

**Five new calibrators** for held fold c2:
- **Inputs:** each was fit on the complete D_j table. It combines the new fit's scores with the two v7 sibling fits (w0, w2), which were reused unchanged.
- **Results:** effective slopes 0.81–0.90. No orientation or degenerate flags, no warnings, and no clipping.
- **Not refit:** the c0 and c1 calibrators were reused from v7.

**The five filled losses (nested calibrated BCE on held fold c2, by α)**

| α | 0 | 0.25 | 0.5 | 0.75 | 1 |
|---|---|---|---|---|---|
| Loss | 0.12541 | 0.12549 | 0.12664 | 0.12862 | 0.13123 |

**New selector choices** for this context, under the unchanged rules:
- **NEST_CAL_MIN:** α = 0.5.
- **NEST_CAL_PAIRED:** α = 0.75.

**Freeze before linking predictions:** both choices were frozen first, in `artifacts/smart_nested_selection/v7_bag_support_a2/private/contexts/half/r2029/f0/h0/selector_freeze.json`, SHA256 `2a1588a8…`. That freeze records which v7 partial freeze it supersedes. Only after it was written were the two final-prediction links resolved.

## Combined exports

The combined exports are at the private A2 root, with portable copies here.

| File | Rows | What changed |
|---|---|---|
| `arm_references.csv` | 405, same schema as v7 | Only the 2 former BLOCKED rows: `NEST_CAL_MIN` → `RAW/alpha_0p5`, `NEST_CAL_PAIRED` → `RAW/alpha_0p75`. They point at the existing v6 prediction file, with its digests and cutoffs, and carry the A2 freeze hash. The other 403 rows are byte-identical, including their original freeze hashes. |
| `training_control_losses.csv` | 2,025, all finite | Only the 5 former BLOCKED cells (provenance `new_v7_a2_computation`). The other 2,020 rows are byte-identical. |
| `selectors.csv` | 270 | Only the 2 former BLOCKED records. The other 268 are byte-identical. |
| `profile_references.csv` | 225 | None; a byte-identical copy. |

The 90 control rows sit inside the arm table and are unchanged. No final prediction was created or copied, and no outer label was joined.

## Verification

- **Synthetic tests:** 5 passed. They cover:
  - a valid first fold giving a byte-identical tensor;
  - a deterministic first-valid choice after an invalid fold;
  - a hard block when all six folds are invalid;
  - four bags with ±1 signs;
  - the rule's inputs being only labels, groups and seeds.
- **Separate checker** (`scripts/check_smart_nested_selection_v7_a2.py`; it imports no v7 or A2 producer code). **PASS.**
  - It re-derived the bags for all 405 identities and matched them to the traces (404 use fold 0; the repaired one uses [1, 0, 0, 0]).
  - It checked the nesting and group exclusions for c2 and the complete D_j coverage.
  - The five calibrator inputs match, and the Platt gradient is at most 7.0e-10.
  - The five losses match.
  - Both selections match.
  - Both aliases match the v6 payload by digests, row order and cutoff.
  - Every unaffected row is identical: 403 arm, 2,020 loss, 268 selector and 225 profile rows.
- **Corruption fixture:** bag 0 swapped back to the invalid fold 0 (0 stopping events). It was rejected.
- **Ledger:** 1 EBM start and 5 sigmoid starts, all accepted. No second attempts and no failures.

## Files

- **Portable** (`docs/results/smart_nested_selection_v7_a2/`):
  - **Returns and checks:** `CODEX_RETURN.md`, `verification.json`.
  - **Bag evidence:** `amended_bag_support.json`, `bag_compatibility_summary.json`.
  - **Fit results:** `repair_results.json`.
  - **Combined tables:** the three combined CSVs.
  - **Receipt:** `package_receipt.json`.
- **Private** (`artifacts/smart_nested_selection/v7_bag_support_a2/`):
  - **Freezes and seals:** `freezes/F0.json`, `freezes/F2.json`, `ARTIFACT_INDEX.json`, `completion.json`.
  - **Combined tables:** the four combined CSVs.
  - **Bag and ledger evidence:** `intake/bag_compatibility.json` and the ledger.
  - **Fit and context:** the inner fit and the repaired context directory.

## Not done, by design

- **No search or refits:** no new search, no refit of the 404 fits or the c0/c1 calibrators, and no change to v7 or v6 files.
- **No outer work:** no outer metrics.
- **Not touched:** Codex's `src/ecg_smart_nested_analysis_v7/` and analysis configs.
- **Not published:** no manuscript and no push.
