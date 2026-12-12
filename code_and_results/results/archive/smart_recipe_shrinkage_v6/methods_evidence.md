# SMART v6 methods evidence (factual packet, not manuscript prose)

## Executable method
- **Data:** `SMART_Derivation_dataset.csv` (SHA256 `f0f0ee99…`), 4,026 records, 210 `Outcome_Occlusion_MI` events and 74 ordered full predictors (age plus 73 released ECG measurements). Exact full-vector groups number 4,023; these are leakage precautions, not verified patients or sites.
- **Partitions:** original outer repeats 2027–2029 × folds 0–4. Full parents train on the outer training set. Half parents use the v4 complementary halves of that same set, and every parent is evaluated on its unchanged outer fold. Each parent keeps its original three calibration folds.
- **Fixed recipe:** native EBM, interactions=50, max_interaction_bins=16, max_bins=128, reg_lambda=1. It inherits the v3 REG constructor via `ecg_smart_validation_v4.final.build`/`fit_on_rows`: max_rounds 5000, early stopping 100, learning rate 0.015, max_leaves 2, min_samples_leaf 20, smoothing 75/75, greedy_ratio 10, missing separate, 4 explicit group-safe bags, n_jobs 1. The seed salt is `smart_repair_dev_v2` (learner/bag purposes). Every effective parameter is frozen in F0.
- **RAW profile:** z_alpha = z_base + (alpha−1)·Σ(original pair contributions, native bin mapping), with alpha in {0, 0.25, 0.5, 0.75, 1}. The probability is expit(z_alpha). Alpha 1 is the shared GLOBAL profile.
- **Calibration:** the v5 sigmoid on clipped logit (clip 1e-15, pinned sklearn 1.6.1 prior smoothing and optimizer). Each profile gets three meta-fold sigmoids, fitted on two calibration-OOF folds and scored on the held fold, plus one final sigmoid on all OOF rows. The OOF rows come only from calibration clones scored on their own held rows.
- **Policy:** the lowest candidate cutoff (unique calibrated training-OOF scores plus nextafter(max)) with training specificity ≥ 0.90; a case is positive iff p ≥ cutoff.
- **Selectors:** both use training controls only.
  - RAW_ADAPT: minimum mean meta-fold BCE; the smallest alpha within 1e-12.
  - RAW_1SE_BASELINE: a_best is the RAW_ADAPT choice and s = std(three a_best fold losses, ddof=1)/√3. It picks the largest alpha with mean ≤ m_best + s + 1e-12.
  - The 1-SE allowance is a heuristic, not inference. Larger alpha means less departure from the fitted model, not a simpler EBM.

## What each fitted operation could see
- **Calibration clone:** only its calibration-fold training rows. Its bin weights total exactly its fitting-row count (sentinel).
- **Parent:** only its outer training rows (the full set or one half).
- **Sigmoids, selectors and cutoffs:** only parent-training OOF rows. Outer rows were scored only after an immutable per-context scoring freeze.
- **Prior exposure:** all derivation outcomes were inspected in earlier campaigns, and the selector was motivated by v5 results. v6 is exploratory development, not confirmation.

## Reuse versus new work
| Unit | New | Reused |
|---|---:|---:|
| Full parents | 12 | 3 (v3 r2028/f0, f3, f4; signature-matched) |
| Full calibration clones | 39 | 6 (v5 r2028/f0, f3) |
| Half parents / clones | 0 | 30 / 90 (v4 parents, v5 clones) |
| RAW profiles | 65 | 160 |
| Sigmoid identities | 260 | 640 |
| Controls (ADD_F, HGB4_F) | 0 | 90 |

The r2028/f4 clones reproduce the v3 same-recipe calibration OOF exactly (0.0). The 12 new parents and their 36 clones have no historical same-recipe source; there, native predict_proba is checked against intercept + terms reconstruction instead.

## Comparator matching
GLOBAL, RAW_ZERO, RAW_ADAPT and RAW_1SE_BASELINE share one fixed-recipe parent per context. ADD_F and HGB4_F are historical controls with their own tuning: full ADD_F has v3 inner selection, full HGB4_F is v1 four-candidate HGB, and the half controls are v4 fixed recipes. They are competitive references, not matched-recipe training-size controls.

## Limitations to carry
- The meta-fold BCE is a training control, not nested validation.
- Outer folds overlap across repeats, and both halves share outer rows.
- Exact-vector groups are not patients.
- Feature units and semantics remain partly unresolved.
- No independent compatible public cohort is verified (Lane B).
- Latency was measured on a shared machine.

## Reproduction
From the repository root, with `.venv` (Python 3.13.9, numpy 2.1.3, scipy 1.15.3, pandas 2.2.3, sklearn 1.6.1, interpret 0.7.8) and `PYTHONPATH=src`:

```
python scripts/smart_recipe_shrinkage_v6.py intake|tests|freeze|run --workers 4|verify|package --step <s>
python scripts/check_smart_recipe_shrinkage_v6.py science|package|corruption
```

The coordinator needs process-pool access, so it ran outside the sandbox.

## Contributions
Codex specified the study, and the user directed the schedule. Claude implemented and executed v6 and produced its exports and verification. Codex owns statistics, interpretation and contribution decisions. No mentor or other person performed computation.
