# Method fact cards (source extraction records, not Methods prose)

Each card is a factual extraction with its source and locator; scientific interpretation is owned by Codex. Structured companion: `facts.csv` (includes source SHA256).

## F01 · dataset

4,026 released SMART derivation records with 210 OMI events (label Outcome_Occlusion_MI) and 74 ordered predictors: age plus 73 released ECG measurements; not raw waveforms or home-device recordings.

- Source: `docs/results/smart_recipe_shrinkage_v6/methods_evidence.md` — ## Executable method / **Data:**
- Evidence type: sealed execution packet; scope: SMART derivation release only
- Remaining gap: Feature units and some semantics unresolved (SMART_V6_VALIDATION_ELIGIBILITY memo, Existing evidence).

## F02 · grouping

4,023 exact original full-predictor-vector groups are a leakage precaution; they are not verified patient or site identifiers.

- Source: `docs/results/SMART_RECIPE_SHRINKAGE_V6_CODEX_ANALYSIS_2026-11-30.md` — ## Completed work and numerical scope, paragraph 3
- Evidence type: Codex report; scope: all lanes
- Remaining gap: Patient/site clustering unidentifiable in the release.

## F03 · target_definition

The released OMI outcome follows the SMART source study definition (TIMI 0-1 culprit, plus a specified TIMI-2/severe-stenosis/troponin branch per the eligibility memo); the source publication is the authority for exact branches.

- Source: `docs/research/SMART_V6_VALIDATION_ELIGIBILITY_2026-11-29.md` — ## Existing evidence and eligibility rule (cites https://pmc.ncbi.nlm.nih.gov/articles/PMC10353937/)
- Evidence type: secondary summary of source paper; scope: SMART derivation
- Remaining gap: Exact branch wording to be confirmed against the source paper methods (literature lane L2 / P0001).

## F04 · partitions

Original outer repeats 2027-2029 x folds 0-4; full parents use the outer training set, half parents use the v4 complementary halves of it; all evaluated on the unchanged outer fold; original three calibration folds per parent.

- Source: `docs/results/smart_recipe_shrinkage_v6/methods_evidence.md` — ## Executable method / **Partitions:**
- Evidence type: sealed execution packet; scope: full and half lanes
- Remaining gap: Outer folds overlap across repeats; halves share outer rows.

## F05 · parent_recipe

Fixed native EBM recipe interactions=50, max_interaction_bins=16, max_bins=128, reg_lambda=1 with inherited REG settings (max_rounds 5000, early stopping 100, learning rate 0.015, max_leaves 2, min_samples_leaf 20, smoothing 75/75, greedy_ratio 10, missing separate, 4 group-safe bags, seed salt smart_repair_dev_v2).

- Source: `docs/results/smart_recipe_shrinkage_v6/methods_evidence.md` — ## Executable method / **Fixed recipe:**
- Evidence type: sealed execution packet; scope: all 45 parents (12 new, 33 reused signature-matched)
- Remaining gap: Full and half fits differ in subsets, seeds, bags.

## F06 · calibration_cloning

Calibration OOF scores come only from three calibration clones per parent, each fit on its calibration-fold training rows and scored on its held rows; never from the parent on its own training rows.

- Source: `docs/results/smart_recipe_shrinkage_v6/methods_evidence.md` — ## Executable method / **Calibration:**; ## What each fitted operation could see
- Evidence type: sealed execution packet; scope: all parents
- Remaining gap: none recorded

## F07 · sigmoid_calibration

Sigmoid on clipped logit (clip 1e-15), pinned sklearn 1.6.1 prior smoothing and optimizer; three meta-fold sigmoids plus one final sigmoid per profile; no positive-slope constraint.

- Source: `docs/results/smart_recipe_shrinkage_v6/methods_evidence.md` — ## Executable method / **Calibration:**
- Evidence type: sealed execution packet; scope: 225 profiles (260 new + 640 reused fits)
- Remaining gap: none recorded

## F08 · alpha_profile

RAW profile z_alpha = z_base + (alpha-1) * sum of the fitted model's original pair contributions under its native bin mapping, alpha in {0,0.25,0.5,0.75,1}; alpha 0 removes pair terms from the fitted model (it is not a refit additive EBM); alpha 1 is GLOBAL.

- Source: `docs/results/smart_recipe_shrinkage_v6/methods_evidence.md` — ## Executable method / **RAW profile:**
- Evidence type: sealed execution packet; scope: all contexts
- Remaining gap: Positive alpha retains selected interaction identities; no physiological independence implied.

## F09 · selector_RAW_ADAPT

RAW_ADAPT: minimum mean of three held-meta-fold BCEs; smallest alpha within 1e-12 of the minimum.

- Source: `src/ecg_smart_recipe_v6/selectors.py` — module docstring + select()
- Evidence type: verified code text; scope: 45 selector records
- Remaining gap: none recorded

## F10 · selector_RAW_1SE_BASELINE

RAW_1SE_BASELINE: largest alpha whose mean meta-fold BCE <= m_best + std(three a_best fold losses, ddof=1)/sqrt(3) + 1e-12. Larger alpha means less departure from the fitted model, not fewer terms; the allowance is a training heuristic, not an inferential statement.

- Source: `src/ecg_smart_recipe_v6/selectors.py` — select(): s_best, threshold, eligible, a_cons
- Evidence type: verified code text; scope: 45 selector records
- Remaining gap: none recorded

## F11 · selector_outcome

RAW_1SE_BASELINE selected alpha 1 in 15/15 full and 29/30 half contexts; the one half exception selected alpha 0.5.

- Source: `docs/results/SMART_RECIPE_SHRINKAGE_V6_CODEX_ANALYSIS_2026-11-30.md` — ## Primary result, paragraph 1-2
- Evidence type: Codex report; scope: selected_alpha.csv
- Remaining gap: none recorded

## F12 · policy

Lowest candidate cutoff among unique calibrated training-OOF scores plus nextafter(max) with training specificity >= 0.90; positive iff p >= cutoff; no outer-label threshold selection.

- Source: `docs/results/smart_recipe_shrinkage_v6/methods_evidence.md` — ## Executable method / **Policy:**
- Evidence type: sealed execution packet; scope: all profiles
- Remaining gap: Achieved evaluation sensitivities/specificities differ by arm.

## F13 · comparators

ADD_F and HGB4_F are reused historical controls with their own tuning (full ADD_F v3 inner selection; full HGB4_F v1 four-candidate HGB; half controls v4 fixed recipes); competitive references, not matched-recipe or equal-budget controls.

- Source: `docs/results/smart_recipe_shrinkage_v6/methods_evidence.md` — ## Comparator matching
- Evidence type: sealed execution packet; scope: 90 control cells
- Remaining gap: none recorded

## F14 · aggregation

Metric per original outer fold; half family averages the two half-model metric values within fold; then equal fold and equal repeat means; predictions never pooled or ensembled.

- Source: `docs/results/SMART_RECIPE_SHRINKAGE_V6_CODEX_ANALYSIS_2026-11-30.md` — ## Completed work and numerical scope, paragraph 3
- Evidence type: Codex report; scope: all contrasts
- Remaining gap: none recorded

## F15 · uncertainty

Pointwise 2.5th-97.5th percentile fixed-prediction global group-reweighting bands (10,000 shared draws); descriptive, specified after point outcomes were known; do not propagate training, selection, overlap, adaptive-development or patient/site clustering variation; not population confidence intervals.

- Source: `docs/results/SMART_RECIPE_SHRINKAGE_V6_CODEX_ANALYSIS_2026-11-30.md` — ## Completed work and numerical scope, paragraph 4
- Evidence type: Codex report; scope: all bands
- Remaining gap: none recorded

## F16 · exposure_history

All derivation outcomes were inspected in earlier campaigns; the selector was motivated after v5 results; SMART external v4 outcomes were opened by Codex; v6 is exploratory development.

- Source: `docs/results/smart_recipe_shrinkage_v6/methods_evidence.md` — ## What each fitted operation could see / **Prior exposure:**
- Evidence type: sealed execution packet; scope: study-wide
- Remaining gap: none recorded

## F17 · computation

51 new EBM fits (12 parents + 39 clones; 204 internal bags) and 260 sigmoid fits, all first-attempt; EBM fit wall sum 141 s; active execution 0.015 h; peak worker RSS 358 MB.

- Source: `docs/results/smart_recipe_shrinkage_v6/fit_counts.json` — keys ebm.*, sigmoid.* (+ runtime.json fit_counts, active_wall_seconds, peak_worker_maxrss_bytes)
- Evidence type: sealed aggregate JSON; scope: v6 execution
- Remaining gap: Sigmoid CPU time not measured per call.

## F18 · latency

On a synthetic 128x74 fixture: native GLOBAL ~0.44 ms vs RAW wrapper ~1.32 ms (shared machine); no efficiency advantage.

- Source: `docs/results/smart_recipe_shrinkage_v6/runtime.json` — key latency
- Evidence type: sealed aggregate JSON; scope: descriptive
- Remaining gap: Shared-machine timing.

## F19 · provenance_discrepancy

The execution return names launch HEAD b7e6506 while sealed intake records 2ef3d13; effective executed source hashes authenticate; preserved, not rewritten.

- Source: `docs/results/SMART_RECIPE_SHRINKAGE_V6_CODEX_ANALYSIS_2026-11-30.md` — ## Verification and provenance, final paragraph
- Evidence type: Codex report; scope: v6 return
- Remaining gap: none recorded

## F20 · verification_scope

Independent numerical review reproduced all 4,950 metrics and bands to <=6.43e-16; this is arithmetic verification on the same data, not independent cohort validation.

- Source: `docs/results/SMART_RECIPE_SHRINKAGE_V6_CODEX_ANALYSIS_2026-11-30.md` — ## Verification and provenance, last bullet
- Evidence type: Codex report; scope: analysis package
- Remaining gap: none recorded
