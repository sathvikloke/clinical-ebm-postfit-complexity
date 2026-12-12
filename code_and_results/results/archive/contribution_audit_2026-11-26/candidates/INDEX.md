# Candidate dossier index and feasibility comparison

**Read this as feasibility evidence, not a scientific ranking.** Codex selects. Every candidate below rests on development evidence from SMART derivation data that has already been used heavily. None has been tested.

| ID | Question (short) | Type | Status | Closest precedent | Novelty | Card |
|---|---|---|---|---|---|---|
| C1 | Which calibration map works with about 170 events, and does it transport? | Methodological finding / adaptation | Candidate | P0191, P0192, P0035, P0012 | Unresolved (known methods; regime-specific) | `C1_probability_quality.md` |
| C2 | Which missing-input strategy degrades least when measurements are unavailable? | Robustness finding | Candidate | P0193, P0194, P0195, P0135, P0221 | Weak | `C2_missing_measurements.md` |
| C3 | Which measurement groups explain the full-vs-compact gap? | Methodological finding (budget) | Candidate, heavily overlapped | P0002, P0001, P0181, P0090 | Weak (source group's own prior work) | `C3_measurement_budget.md` |
| C4 | How much of the additive-vs-boosting gap do a few interactions close? | Measured trade-off / adaptation | Candidate | P0088, P0089, P0196, P0254, P0212 | Unresolved | `C4_transparency_cost.md` |
| C5 | Does TabPFN beat tuned boosting at small label budgets? | Benchmark / label efficiency | Candidate, with an external dependency | P0262, P0218, P0209, P0221 | Weak | `C5_small_data_foundation_baseline.md` |
| C6 | Does abstention improve decided-case accuracy? | Application | **Narrowed by precedent** | P0006, P0057, P0045 | Weak | `C6_selective_prediction.md` |

## Comparison for the three candidates with the most complete documented input feasibility (C4, C1, C2)

| Fact | C4 transparency cost | C1 calibration | C2 unavailable measurements |
|---|---|---|---|
| Data present | Yes: SMART derivation (local) | Yes | Yes |
| Endpoint verified | Released OMI label (chart adjudication per source) | Same | Same |
| Necessary measurement | Present | Present | Natural missingness present but narrow (PR 476 rows; 26 events in any-missing rows). Lead unavailability must be **simulated** |
| Local diagnostic support | Gap 0.033 pAUC on compact inputs (C_GAM 0.736 vs C_HGB 0.769) and 0.054 vs F_HGB. GAM–HGB missed-positive Jaccard 0.56–0.62 (D2) | F_HGB over-predicts (mean 0.0589 vs rate 0.0522); discrepancy ≤ 0.016 (D2) | D3 block reliance; D1 missingness support |
| Observed magnitudes (descriptive only) | Point estimates: gap 0.033 pAUC (compact) and 0.054 (C_GAM vs F_HGB). Descriptive fold-level pAUC SD 0.018–0.026; this is **not** the sampling uncertainty of a paired contrast, and inferential precision is unestablished | D2 discrepancies ≤ 0.016; fold BCE SD 0.012 (descriptive). Inferential precision unestablished | Unknown; correlated substitution possible (D3: T-amp and other-morphology permutation changes ≤ 0.026, a fitted-model property) |
| Compute | Forecast < 2 h on 4 CPU workers; EBM needs a profile | < 30 min | < 2 h |
| Comparator | Tuned HGB (exists as frozen v1 cells) | Sigmoid HGB (exists); Beta / Venn-Abers need implementation | Native HGB (P0193 rank 1) |
| New dependency | `interpret` (optional; sklearn alternative exists) | Optional (`betacal`, `venn-abers`) | None |
| Independent validation | Limited: one external release, two pooled sites, no identifiers | Limited, but prevalence shift (6.4% vs 5.2%) suits the question | Development-only unless Codex permits external predictor reads |
| Main risk | EBM ≈ HGB already (the gap could be a GAM-fitting artifact) | All calibrators equivalent | Synthetic masks; the native-HGB answer is already known |
| Experiment card | `../experiment_cards/EXP1_transparency_cost.md` | `../experiment_cards/EXP2_calibration_few_events.md` | `../experiment_cards/EXP3_measurement_unavailability.md` |

## Why C3, C5 and C6 have no experiment cards

- **C3:** its novelty against P0002 (same programme, same feature family) is unresolved and likely weak.
- **C5:** it depends on downloading pretrained weights, and the licence is unverified.
- **C6:** it is narrowed by P0006.

These candidates remain available to Codex.

## Searches for prior existence of each idea (`../literature/novelty_searches.json`)

Europe PMC and arXiv were searched per candidate using combined intervention, endpoint and synonym terms. No result in the top 10 matched an exact candidate on OMI vendor features. Closest results:
- **C5:** a TabPFN study on ECG-derived features for atrial fibrillation.
- **C2:** waveform-level imperfect-ECG foundation models.
- **C6:** per-class conformal risk control for multi-label ECG.

"No exact match found" in a bounded search is **not** evidence that an idea is new.
