# CODEX_RETURN: SMART repair development comparison v2 (smart_repair_dev_v2)

**Terminal category: `DEVELOPMENT_READY_FOR_CODEX`.**
- All 120 frozen development cells are complete.
- The runner's built-in verification passed, and so did the standalone `verify`.
- The prepared independent checker returned PASS.

This category records evidence availability, not scientific success. All values are exploratory development evidence on data that already informed the repair design. Clinical meaning, contribution and next-step decisions belong to ChatGPT/Codex.

No external outcomes were loaded. No external model was scored. The 27 v1 exports and all v1 artifacts are unchanged. The BI-1 external-preview caveat remains.

## Identities

| Item | Value |
|---|---|
| Config | `configs/smart_repair_dev_v2.json`, sha256 `158d6674e3a0…` |
| Runner | `scripts/smart_repair_dev_v2.py`, sha256 `00e1f6a0c295…` (unchanged since source commit `9656c32`) |
| Freeze | `freeze.json` identity digest `18d3b3df8067…5d07`, created 2026-11-27T06:38:03Z. The resume identity was recomputed before launch and matched exactly, including all 25 hashed files. |
| Runtime | interpret 0.7.8, scikit-learn 1.6.1, numpy 2.1.3, scipy 1.15.3, pandas 2.2.3, Python 3.13.9 (arm64) |
| Independent checker | `scripts/check_smart_repair_results.py`, sha256 `b3884af502f9…`. This was its first execution. |
| Extraction | `scripts/extract_smart_repair_summary.py` (new, read-only; never trains) |
| Output root (ignored) | `artifacts/smart_interactions_diagnosis/2026-11-27/repair_dev_v2/` |

## Ownership transfer and resume

**Codex session (interrupted):** started 06:38:03Z and ended 06:52:32Z, after 869 s charged. Codex stopped its coordinator (PID 16576) and its children (16612–16616) after the user corrected execution ownership. At transfer, 111 of 120 cells were complete. Three REG_FAST cells (r2029 f2–f4) had partial attempts with 12 of 16 fits each, and 3 screening contexts had partial attempts.

**Claude pre-launch checks:**
- No matching process was alive (process table checked outside the sandbox).
- The OS advisory lock was free.
- The identity matched the freeze.
- Partial attempts had no failure receipts. They are an interruption, not a numerical failure.

**Claude session:** one coordinator with 4 workers, started 06:57:38Z and ended 07:00:15Z (156 s). It used the runner's existing recovery path:
- The three interrupted cells completed in `attempt_002`, within the two-attempt limit.
- The three partial screening contexts completed in `attempt_002`.
- The 111 completed cells and 198 completed screening contexts were reused after their identity and hash checks.
- Nothing was deleted, and attempt numbering was not reset.

**Cumulative active time charged:** 0.285 h of the 8 h cap. The five-minute pause between transfer and resume is not charged. Aggregation and verification run after the session clock closes.

## Fitting work, including repeated work

| Quantity | Value |
|---|---|
| Clean-run ceiling | 1,920 base + 2,730 screening = 4,650 |
| Fits used by completed results | 1,920 base (120 × 16) + 2,730 screening (210 × 13) |
| Fit start events | 4,704 (0 duplicate fit ids) |
| Completed fit events | 4,701: 1,956 base + 2,745 screening |
| Failed fit events | 0 |
| Started but never completed | 3 screening fits, killed at the interruption |
| Repeated work caused by the interruption | 36 completed base fits in 3 abandoned cell attempts, plus 15 completed screening fits in 3 abandoned screening attempts (51 completed fits not used by any result), plus the 3 unfinished starts |
| Failure receipts | 0 |
| Native bag instances completed | 11,829 (REG uses 4 internal bags per fit) |
| Completed fits by session | Codex: 1,812 base + 2,589 screening. Claude: 144 base + 156 screening. |

**Timing.** Summed per-fit seconds over completed fits:

| Fit type | Seconds |
|---|---|
| Base | 996.6 |
| Screening | 913.4 |

For fits used by completed results, base-fit seconds split by family as follows:

| Family | Base seconds | Screening seconds |
|---|---|---|
| REG | 811.6 | 815.2 |
| SHORT | 152.9 | 88.6 |

Per-fit timers start after REG bag construction and exclude it. The FAST measurement, dataset loading and I/O are also outside per-fit timers. Summed fit seconds are therefore not end-to-end training cost. Coordinator wall time was 1,025 s across both sessions.

## Verification

| Check | Result |
|---|---|
| Runner `verify` (standalone rerun) | `complete: true`, 0 errors. 1,920 base and 2,730 screening fit records. Max prediction error 0.0; max metric error 0.0. Row/label traces matched for every nested fit, as did selected-pair reconstruction, candidate selection, calibrator refit (<1e-12) and subsample membership. |
| Independent checker | PASS. 120 new cells and 90 frozen v1 baseline evaluations (6 arms × 15) recomputed from saved models. Raw and calibrated predictions reproduced exactly. All five metrics matched within 1e-10, as did training metrics. Fold, repeat and overall tables and both contrast tables matched within 1e-16. All 25 frozen sources and 180 previously hashed v1 files were unchanged. |
| Exit codes | run 0, verify 0, checker 0 |

## Development results (calibrated; mean of folds, then mean of the 3 repeats)

| Arm | pAUC | pAUC 2027/2028/2029 | AP | AUROC | BCE | Brier | raw BCE |
|---|---|---|---|---|---|---|---|
| V1_F_HGB_NATIVE | 0.79122 | 0.78714 / 0.79316 / 0.79337 | 0.57198 | 0.89715 | 0.12610 | 0.03213 | 0.13077 |
| V1_C_HGB_NATIVE | 0.76915 | 0.77452 / 0.76409 / 0.76885 | 0.51208 | 0.89426 | 0.13247 | 0.03447 | 0.13328 |
| REG_FAST | 0.76240 | 0.75858 / 0.77033 / 0.75830 | 0.49450 | 0.88686 | 0.13546 | 0.03515 | 0.13526 |
| REG_FREQ | 0.76226 | 0.75667 / 0.76850 / 0.76162 | 0.49320 | 0.88480 | 0.13572 | 0.03520 | 0.13572 |
| REG_MEAN | 0.76062 | 0.75352 / 0.76720 / 0.76114 | 0.48873 | 0.88415 | 0.13632 | 0.03538 | 0.13637 |
| SHORT_FAST | 0.75089 | 0.74350 / 0.75559 / 0.75358 | 0.46473 | 0.87804 | 0.14046 | 0.03666 | 0.14082 |
| SHORT_FREQ | 0.74985 | 0.74273 / 0.75335 / 0.75347 | 0.46787 | 0.87769 | 0.14056 | 0.03666 | 0.14073 |
| REG_NONE | 0.74879 | 0.74585 / 0.75875 / 0.74178 | 0.46450 | 0.88095 | 0.13958 | 0.03657 | 0.13953 |
| SHORT_MEAN | 0.74832 | 0.73931 / 0.75504 / 0.75063 | 0.46520 | 0.87729 | 0.14069 | 0.03668 | 0.14101 |
| SHORT_NONE | 0.73817 | 0.72944 / 0.74810 / 0.73698 | 0.44601 | 0.87543 | 0.14308 | 0.03764 | 0.14315 |
| V1_C_FAST10 | 0.71462 | 0.70742 / 0.72077 / 0.71566 | 0.39461 | 0.82665 | 0.16178 | 0.04068 | 0.22371 |
| V1_C_MEAN10 | 0.71273 | 0.69712 / 0.72022 / 0.72084 | 0.39608 | 0.82563 | 0.16223 | 0.04072 | 0.22133 |
| V1_C_EBM0 | 0.70974 | 0.70084 / 0.71636 / 0.71203 | 0.40389 | 0.83849 | 0.15739 | 0.04009 | 0.18034 |
| V1_C_FREQ10 | 0.70688 | 0.69749 / 0.70876 / 0.71441 | 0.38457 | 0.82144 | 0.16356 | 0.04107 | 0.23385 |

**Prescribed contrasts.** Each row is A − B. "A higher" counts the repeats where A's pAUC exceeded B's. For BCE, a negative value favors A.

| A | B | ΔpAUC | repeats 2027/2028/2029 | A higher | ΔAP | ΔBCE |
|---|---|---|---|---|---|---|
| REG_FREQ | REG_FAST | -0.00014 | -0.00191 / -0.00183 / +0.00332 | 1/3 | -0.00130 | +0.00026 |
| REG_FREQ | REG_MEAN | +0.00164 | +0.00315 / +0.00130 / +0.00048 | 3/3 | +0.00447 | -0.00059 |
| REG_FREQ | REG_NONE | +0.01347 | +0.01082 / +0.00975 / +0.01984 | 3/3 | +0.02870 | -0.00386 |
| SHORT_FREQ | SHORT_FAST | -0.00104 | -0.00077 / -0.00224 / -0.00011 | 0/3 | +0.00314 | +0.00011 |
| SHORT_FREQ | SHORT_MEAN | +0.00153 | +0.00342 / -0.00169 / +0.00284 | 2/3 | +0.00267 | -0.00013 |
| SHORT_FREQ | SHORT_NONE | +0.01168 | +0.01329 / +0.00525 / +0.01649 | 3/3 | +0.02187 | -0.00251 |
| REG_NONE | V1_C_EBM0 | +0.03905 | +0.04500 / +0.04239 / +0.02975 | 3/3 | +0.06062 | -0.01781 |
| REG_NONE | V1_C_HGB_NATIVE | -0.02036 | -0.02867 / -0.00534 / -0.02708 | 0/3 | -0.04758 | +0.00711 |
| REG_NONE | V1_F_HGB_NATIVE | -0.04243 | -0.04129 / -0.03441 / -0.05159 | 0/3 | -0.10747 | +0.01348 |
| REG_FAST | V1_C_FAST10 | +0.04779 | +0.05116 / +0.04956 / +0.04264 | 3/3 | +0.09989 | -0.02633 |
| REG_FAST | V1_C_HGB_NATIVE | -0.00675 | -0.01593 / +0.00623 / -0.01056 | 1/3 | -0.01758 | +0.00299 |
| REG_FAST | V1_F_HGB_NATIVE | -0.02882 | -0.02856 / -0.02284 / -0.03507 | 0/3 | -0.07748 | +0.00936 |
| REG_FREQ | V1_C_FREQ10 | +0.05538 | +0.05918 / +0.05974 / +0.04721 | 3/3 | +0.10863 | -0.02784 |
| REG_FREQ | V1_C_HGB_NATIVE | -0.00689 | -0.01785 / +0.00441 / -0.00724 | 1/3 | -0.01888 | +0.00325 |
| REG_FREQ | V1_F_HGB_NATIVE | -0.02896 | -0.03047 / -0.02466 / -0.03175 | 0/3 | -0.07878 | +0.00962 |
| REG_MEAN | V1_C_MEAN10 | +0.04789 | +0.05640 / +0.04698 / +0.04029 | 3/3 | +0.09265 | -0.02591 |
| REG_MEAN | V1_C_HGB_NATIVE | -0.00854 | -0.02100 / +0.00311 / -0.00772 | 1/3 | -0.02335 | +0.00385 |
| REG_MEAN | V1_F_HGB_NATIVE | -0.03061 | -0.03362 / -0.02596 / -0.03223 | 0/3 | -0.08325 | +0.01021 |
| SHORT_NONE | V1_C_EBM0 | +0.02843 | +0.02860 / +0.03174 / +0.02496 | 3/3 | +0.04212 | -0.01431 |
| SHORT_NONE | V1_C_HGB_NATIVE | -0.03098 | -0.04507 / -0.01600 / -0.03187 | 0/3 | -0.06607 | +0.01061 |
| SHORT_NONE | V1_F_HGB_NATIVE | -0.05305 | -0.05770 / -0.04507 / -0.05638 | 0/3 | -0.12597 | +0.01697 |
| SHORT_FAST | V1_C_FAST10 | +0.03627 | +0.03608 / +0.03482 / +0.03792 | 3/3 | +0.07012 | -0.02133 |
| SHORT_FAST | V1_C_HGB_NATIVE | -0.01827 | -0.03102 / -0.00850 / -0.01528 | 0/3 | -0.04735 | +0.00799 |
| SHORT_FAST | V1_F_HGB_NATIVE | -0.04033 | -0.04364 / -0.03757 / -0.03979 | 0/3 | -0.10725 | +0.01435 |
| SHORT_FREQ | V1_C_FREQ10 | +0.04297 | +0.04524 / +0.04459 / +0.03907 | 3/3 | +0.08330 | -0.02300 |
| SHORT_FREQ | V1_C_HGB_NATIVE | -0.01930 | -0.03179 / -0.01074 / -0.01538 | 0/3 | -0.04421 | +0.00809 |
| SHORT_FREQ | V1_F_HGB_NATIVE | -0.04137 | -0.04441 / -0.03981 / -0.03989 | 0/3 | -0.10411 | +0.01446 |
| SHORT_MEAN | V1_C_MEAN10 | +0.03560 | +0.04219 / +0.03482 / +0.02979 | 3/3 | +0.06912 | -0.02154 |
| SHORT_MEAN | V1_C_HGB_NATIVE | -0.02083 | -0.03520 / -0.00906 / -0.01823 | 0/3 | -0.04688 | +0.00822 |
| SHORT_MEAN | V1_F_HGB_NATIVE | -0.04290 | -0.04783 / -0.03813 / -0.04274 | 0/3 | -0.10677 | +0.01459 |

Mechanical summary, without interpretation:

- **Matched selectors.** Within each repaired family, Frequency10 is below FAST10 on mean pAUC: REG by 0.00014 (1 of 3 repeats higher) and SHORT by 0.00104 (0 of 3). It is above MeanRank10 by 0.0016 (REG 3/3, SHORT 2/3).
- **Additive comparison.** All interaction arms exceed their family's additive arm in all 3 repeats.
- **Against v1.** Every repaired arm exceeds its v1 counterpart in all 3 repeats.
- **Against compact HGB.** No repaired arm exceeds it on mean pAUC; the closest are REG_FAST (−0.0068) and REG_FREQ (−0.0069). Only repeat 2028 favors REG_FAST, REG_FREQ and REG_MEAN.
- **Against full HGB.** No repaired arm exceeds it in any repeat.

Raw values and every metric and view are in `tables/overall_contrasts.csv` and `tables/repeat_contrasts.csv`. Contrasts are point differences over overlapping repeats and folds. No uncertainty inference was performed.

## Candidate selection (inner folds, fixed v1 rule; `extraction/candidate_selection_counts.csv`)

| Arm | Selected (cells of 15) |
|---|---|
| SHORT_FAST, SHORT_FREQ, SHORT_MEAN | 100 rounds: 15 (interior of the 25/100/250/500 grid) |
| SHORT_NONE | 100 rounds: 12; 250 rounds: 3 |
| REG_NONE | bins64/λ0: 2; bins64/λ1: 3; bins128/λ0: 2; bins128/λ1: 8 |
| REG_FAST | 1 / 5 / 3 / 6 |
| REG_FREQ | 1 / 5 / 3 / 6 |
| REG_MEAN | 1 / 6 / 3 / 5 |

## Stopping (`extraction/stopping_counts.csv`)

- **Semantics.** In interpret 0.7.8, `best_iteration_` is the number of progress steps executed (term updates; `_boost.py`). It is not rounds, and not the accepted best step. The stage cap is `max_rounds × n_terms`. Equivalent rounds are steps ÷ terms.
- **REG** (cap 5,000 rounds):
  - Every bag-stage instance stopped early. That is 0 cap hits across 3,840 main-stage and 2,880 pair-stage instances (inner, calibration and final fits).
  - Mean equivalent rounds were about 263–316 for the main stage and 213–245 for pairs. The range was 175–1,301, the maximum being 26% of the cap.
  - Smoothing rounds (75) precede early-stopping checks.
- **SHORT** has no early stopping by design. Every fit ran its full budget, so final models ran 100 rounds, or 250 in 3 SHORT_NONE cells.

## Overfitting, calibration and policy (`extraction/arm_diagnostics.csv`)

| Arm | train raw pAUC | outer raw pAUC | train raw BCE | outer raw BCE | sigmoid slope mean (min–max) | outer sens / spec | train p<1e-4 fraction |
|---|---|---|---|---|---|---|---|
| REG_NONE | 0.838 | 0.749 | 0.111 | 0.140 | 1.03 (0.93–1.13) | 0.671 / 0.902 | 0.0008 |
| REG_FAST | 0.873 | 0.762 | 0.097 | 0.135 | 0.94 (0.85–1.05) | 0.683 / 0.902 | 0.0017 |
| REG_FREQ | 0.868 | 0.762 | 0.098 | 0.136 | 0.95 (0.88–1.07) | 0.682 / 0.901 | 0.0017 |
| REG_MEAN | 0.869 | 0.761 | 0.097 | 0.136 | 0.95 (0.87–1.06) | 0.682 / 0.903 | 0.0019 |
| SHORT_NONE | 0.874 | 0.738 | 0.099 | 0.143 | 0.86 (0.70–0.97) | 0.673 / 0.896 | 0.0032 |
| SHORT_FAST | 0.912 | 0.751 | 0.082 | 0.141 | 0.77 (0.72–0.82) | 0.681 / 0.893 | 0.0026 |
| SHORT_FREQ | 0.911 | 0.750 | 0.083 | 0.141 | 0.77 (0.71–0.81) | 0.688 / 0.895 | 0.0019 |
| SHORT_MEAN | 0.911 | 0.748 | 0.083 | 0.141 | 0.78 (0.72–0.83) | 0.689 / 0.894 | 0.0020 |

- **v1 reference** (from the diagnosis): V1 FREQ10 had training pAUC of about 0.9995 against 0.7069 outer, and v1 EBM slopes were 0.07–0.41.
- **Flags:** no calibration orientation or degenerate flags were raised in the 120 cells.

## Degeneration checks

| Check | Result |
|---|---|
| All-zero full FAST rankings | 0 of 210 contexts (REG 0/105, SHORT 0/105); every full ranking has 300 of 300 nonzero strengths |
| All-zero subsample rankings | 0 of 2,520 (REG 0/1,260, SHORT 0/1,260) |
| Zero-pair final models | 0 of 90 interaction models; every interaction model has 10 of 10 nonzero pair terms |
| Term structure | 25 mains plus the requested pairs in every model |

The v1 zero-ranking and zero-term degeneracy did not recur in v2's contexts. Note that v2 did not rerun v1's half-sample contexts.

## Limits

- Results are exploratory development evidence. The same development data informed the repair design, so there is no independent validation. Folds and repeats overlap, so no significance inference is possible.
- REG pair selection uses the entire permitted fitting subset, including the eventual internal bag-validation rows. The bag-validation scores are an optimization heuristic only; outer and inner evaluation rows stay excluded.
- REG is a combined regularization package, not a single-factor causal test. SHORT and REG change several settings relative to v1, so the comparison with v1 reflects a changed tuning budget and recipe, not the selector alone.
- Exact-vector grouping does not establish patient independence. The outcome is used as released.
- Patient-level rows, predictions, models and caches stay local under the ignored artifact root. Only aggregate tables are copied to `docs/results/smart_repair_dev_v2/`.

## Files

**Tracked aggregate copy:** `docs/results/smart_repair_dev_v2/`, containing:
- tables: `overall_metrics.csv`, `repeat_metrics.csv`, `fold_metrics.csv`, `overall_contrasts.csv`, `repeat_contrasts.csv`;
- `extraction/*`;
- `verification.json`, `completion.json` and `independent_check_verification.json`.

**Local (ignored):** `artifacts/smart_interactions_diagnosis/2026-11-27/repair_dev_v2/`, containing:
- `cells/` and `screening/`;
- `fit_events.jsonl` and `run_state.json`;
- `logs/claude_resume_run_1.log`, `logs/claude_verify.log` and `logs/claude_independent_check.log`.

The independent checker's outputs are in `artifacts/smart_interactions_diagnosis/2026-11-27/independent_check/`.

**Commands executed:**

```
.venv/bin/python scripts/smart_repair_dev_v2.py status
.venv/bin/python scripts/smart_repair_dev_v2.py run --workers 4
.venv/bin/python scripts/smart_repair_dev_v2.py verify
.venv/bin/python scripts/check_smart_repair_results.py
.venv/bin/python scripts/extract_smart_repair_summary.py
```
