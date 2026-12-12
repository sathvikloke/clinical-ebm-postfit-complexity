# CODEX_RETURN: SMART sparse ECG interaction campaign (smart_interactions_v1)

**Terminal execution category: `EXECUTION_READY_FOR_CODEX`.** All mandatory development cells, diagnostics, final models and external exports exist and passed verification (`verification.json`, 16/16 checks). This category describes **evidence availability, not scientific success.** Final external statistics, uncertainty, interpretation and the contribution decision belong to Codex.

## Identities

| Item | Value |
|---|---|
| Master | sha256 `b151bfc2…2e8b`, 20,746 words |
| Config | `configs/smart_interactions_v1.json` |
| Analysis spec | `configs/smart_interactions_analysis_v1.json`; hashes in `intake/pre_execution_receipt.json` and `external/freeze_receipt.json` |
| HEAD at intake | `f809a9d`; status-only delivery commit by another worker on top of `b91be3b` |
| Derivation | `f0f0ee99…0e91`: 4,026 rows, 210 events, 4,023 exact full74 groups |
| Runtime | interpret-core 0.7.8, scikit-learn 1.6.1, numpy 2.1.3, scipy 1.15.3, pandas 2.2.3, Python 3.13.9; key `95b020f2…`; `sklearn/calibration.py` source hashed |
| Freeze receipt | `external/freeze_receipt.json`, sha256 `2111b10b…7901`; written before external predictors were read |
| External opening receipt | `external/external_opening_receipt.json` |

## Counts (expected = completed)

| Item | Completed |
|---|---|
| Development cells | **354** (E1 135, E2 60, E3 150, E4 9) |
| Screening contexts | **246** |
| Final full-derivation models | **27** |
| External prediction exports | **27**; 3,287 rows each, no outcome column |
| Robustness scoring cells | **240** |
| Profiling calls | **2,700** timed + **540** warm-up |
| Half-sample records | **45** Jaccard records; **150** agreement records (75 per probability version) |

**Executed training fits:** 4,188 base fits and 3,198 screening fits, 7,386 in total. These equal the ceilings because every request needed a distinct physical fit. Screening reuse took the form of 2,208 verified cache lookups by cells, which are lookups, not fits. There were **0 retries and 0 failures**. See `fit_ledger.json`.

**Active execution:** about 0.7 h (coordinator-recorded 0.643 h for the graph stages, plus foreground intake, analysis, export and verification). The 96 h cap was not approached.

**Processes:** no owned process remains active.

**Patient-level data:** all row-level artifacts, models and caches are local under this ignored root.

## Development results (mechanical point values; calibrated; fold → repeat mean → mean of 3 repeats)

### Primary arms (`tables/aggregate_metrics.csv`)

| Arm | pAUC | AP | AUROC | BCE | Brier |
|---|---|---|---|---|---|
| F_HGB_NATIVE | 0.79122 | 0.57198 | 0.89715 | 0.12610 | 0.03213 |
| C_HGB_NATIVE | 0.76915 | 0.51208 | 0.89426 | 0.13247 | 0.03447 |
| C_FAST10 | 0.71462 | 0.39461 | 0.82665 | 0.16178 | 0.04068 |
| C_MEAN10 | 0.71273 | 0.39608 | 0.82563 | 0.16223 | 0.04072 |
| C_EBM0 | 0.70974 | 0.40389 | 0.83849 | 0.15739 | 0.04009 |
| **C_FREQ10** | **0.70688** | 0.38457 | 0.82144 | 0.16356 | 0.04107 |
| C_RAND10_A / B / C | 0.70237 / 0.70155 / 0.69894 | 0.374 / 0.376 / 0.372 | — | — | — |

Raw and calibrated pAUC coincide because calibration is monotone. Raw BCE is much worse for every EBM arm, at 0.18–0.33 (see the calibration section).

### Prescribed contrasts (C_FREQ10 minus comparator; pAUC calibrated; `tables/contrasts.csv`)

| Comparator | Overall difference | Repeat values (2027 / 2028 / 2029) |
|---|---|---|
| C_FAST10 | −0.00774 | −0.00994 / −0.01201 / −0.00125 |
| C_MEAN10 | −0.00584 | +0.00037 / −0.01147 / −0.00644 |
| Random mean (mean of 3 separate control metrics) | +0.00593 | −0.00655 / +0.00600 / +0.01833 |
| C_EBM0 | −0.00286 | −0.00336 / −0.00760 / +0.00238 |
| C_HGB_NATIVE | −0.06227 | −0.07703 / −0.05534 / −0.05445 |
| F_HGB_NATIVE | −0.08434 | −0.08966 / −0.08441 / −0.07896 |

AP, AUROC, BCE and Brier contrasts, with their direction conventions, are in the same table.

### Gap ratio

The defined denominator (C_HGB_NATIVE − C_EBM0 pAUC) is 0.0594. The fractions are C_FREQ10 −0.048, C_FAST10 +0.082 and C_MEAN10 +0.050 (`tables/gap_ratio.json`).

### Complexity (E2; pAUC calibrated; `tables/complexity_curve.csv`, `complexity_aggregate.csv`)

| Budget | FAST | FREQ |
|---|---|---|
| 0 pairs (C_EBM0) | 0.70974 | 0.70974 |
| 5 pairs | 0.71482 | 0.71238 |
| 10 pairs | 0.71462 | 0.70688 |
| 20 pairs | 0.69378 | 0.69999 |

The term-count check holds for every EBM: 25 main terms plus the requested pairs.

### Half-sample reproducibility (E3; `tables/half_*.csv`)

**Pair-set Jaccard between halves:**

| Selector | Mean | Range |
|---|---|---|
| FAST10 | 0.082 | 0–0.333 |
| FREQ10 | 0.029 | 0–0.111 |
| MEAN10 | 0.065 | 0–0.176 |

**Calibrated prediction agreement between halves:**

| Arm | Mean absolute disagreement | Spearman |
|---|---|---|
| C_HGB_NATIVE | 0.0379 | 0.606 |
| All four EBM arms | 0.0452 | 0.367 (identical across arms) |

Half-sample event support is 71–95 per half.

**Important.** In every E3 interaction model, all pair-term scores are exactly zero (90 of 90 models; `tables/pair_term_degeneracy_models.csv`). The four EBM half-models therefore predict identically. FAST rankings in the half contexts were frequently all-zero: 76 of 120 full rankings and 1,168 of 1,440 subsample rankings (`tables/selector_degeneracy_contexts.csv`). Where that happened, pair selection fell to the deterministic canonical tie order. So the E3 Jaccard values partly measure tie-breaking, not learned pair agreement.

### Training adequacy (E4; 16,000 rounds; `tables/training_adequacy.csv`)

Calibrated pAUC change relative to each parent (mean, with range):

| Arm | Mean change | Range |
|---|---|---|
| C_EBM0 | −0.038 | −0.064 to −0.019 |
| C_FAST10 | −0.017 | −0.043 to +0.011 |
| C_FREQ10 | −0.017 | −0.029 to +0.002 |

Raw BCE rose by about 0.52–0.60. Two of the six adequacy interaction models also have all-zero pair terms.

### Calibration and policy (`tables/calibration_parameters.csv`, `policy_thresholds.csv`, `confusion_counts.csv`)

- **Effective sigmoid slopes:** EBM arms 0.07–0.41; HGB arms 0.51–1.08.
- **Flags:** no orientation flags and no degenerate flags.
- **Frozen-policy outer specificity (E1 mean):** 0.84–0.90 against the 0.90 training target.
- **Sensitivity (E1 mean):** 0.63–0.76.

### Hyperparameter selection (`tables/candidate_selection.csv`, `pair_choices.csv`)

EBM arms almost always selected the smallest candidate, 1,000 rounds with 2 leaves, which sits on the grid boundary:

| Arm | Smallest candidate selected |
|---|---|
| C_EBM0 | 15 of 15 cells |
| C_FAST10 | 14 of 15 cells |
| C_FREQ10 | 13 of 15 cells |
| C_MEAN10 | 14 of 15 cells |

### Synthetic measurement unavailability (E5; mean calibrated pAUC; `tables/measurement_unavailability*.csv`)

| Arm | Clean | No ST80 | No T amplitude | No Age/HR/QRSd |
|---|---|---|---|---|
| C_EBM0 | 0.710 | 0.512 | 0.544 | 0.530 |
| C_FAST10 | 0.715 | 0.510 | 0.545 | 0.529 |
| C_FREQ10 | 0.707 | 0.511 | 0.544 | 0.527 |
| C_HGB_NATIVE | 0.769 | 0.563 | 0.757 | 0.684 |

These are severe synthetic masks. They are not device or electrode evidence.

### Costs (E6; `tables/latency.csv`, `latency_samples.csv`, `model_sizes.csv`, `training_costs.csv`, `screening_costs.csv`)

**Median latency per call** (one thread; this laptop under a load average of about 6–7 from other projects; boundary: numeric input to calibrated risk):

| Arm | Batch 1 | Batch 128 |
|---|---|---|
| C_EBM0 | 0.10–0.11 ms | 0.12 ms |
| Ten-pair EBMs | 0.13–0.15 ms | 0.15–0.17 ms |
| HGB | 0.51–0.52 ms | 0.72–1.00 ms |

**Inference bytes:**

| Arm | Bytes |
|---|---|
| C_EBM0 | 19,762–20,108 |
| Ten-pair EBMs | 43,882–60,919 |
| C_HGB | 69,071–146,720 |
| F_HGB | 119,640–201,219 |

## Recipe-level finding (descriptive; no recipe change made)

The frozen EBM recipe fits the training rows far more tightly than held-out rows on this low-prevalence data. In the two inspected repeat-2027 fold-0 E1 models, training-row BCE was 0.047 (C_EBM0) and 0.022 (C_FAST10), against 0.16–0.23 raw on outer rows across EBM arms. The separate missing-value bins, which hold the 4 all-missing negative rows, reach main-effect scores of about −29.5. Many training probabilities fall below 1e-4.

With the 3-leaf, 1,000-round reference model, FAST's split-weight floor yields all-zero strengths in the smaller half-sample contexts. With longer-trained final learners, the pair terms receive zero updates.

The outer, final and primary contexts were unaffected: 0 all-zero rankings and 0 zero-pair models in E1, E2 and E7. The implementation passes the specified parameters, which are recorded in the receipt. Per the master, no remedy that would change the recipe was attempted. Whether this limits the interpretability of E3 and E4 is Codex's call.

## Exposure and limits

- **BI-1 caveat retained:** an earlier header range request had an unlogged response size, and a notebook preview exposed about five external rows, with outcome visibility unknown. The external source is not described as wholly unseen.
- **Claude did not:** load external outcomes or compute external metrics, intervals or subgroups.
- **Grouping:** exact-vector grouping does not establish patient independence.
- **Dependence:** repeats and folds overlap; the halves are disjoint only within an outer partition.
- **Historical references:** the historical C_GAM, C_HGB and F_HGB OOF predictions are verified, unchanged context only.
- **Unverified features:** 45 full-feature meanings remain unverified.

## Next Codex entry point

Run the external analysis per `configs/smart_interactions_analysis_v1.json`. Inputs:
- Prediction exports: `external/private/predictions/<ARM>__r<REPEAT>.parquet`.
- Model and threshold inventory: `external/export_inventory.json` and `external/freeze_receipt.json`.
- Overlap flags (private): `external/private/overlap_flags.parquet`.

## Commands (tested)

```
.venv/bin/python scripts/smart_interactions.py status
.venv/bin/python scripts/smart_interactions.py verify
```
