# Supplemental diagnostic figures: factual captions (interpretation is Codex's)

**Renderer and inputs**
- The renderer is `scripts/smart_conference_diagnostics/render.py`. It uses presentation code only and imports no model, analysis or diagnosis pipeline.
- Sources are the authenticated CSVs in `docs/results/smart_conference_failure_diagnosis_2026-12-01/`. Each SHA256 and byte count is checked against that package's `package_receipt.json` (status `DIAGNOSIS_COMPLETE`). The renderer stops on a missing, duplicate or unexpected key.

**Outputs**
- Every plotted value, its row key, the original value and the display value are in `source_map.json` and `plot_inputs.csv`.
- The only display transform is ×10³ on BCE quantities, plus a vertical strip offset in Figure B, panel b.

## Figure A: `figA_fixed_alpha_bce.{png,svg}`

The figure shows evaluation BCE at fixed interaction-attenuation factor α minus BCE at α = 1, using lane means of the saved v6 fixed-α profiles. The left panel is raw (uncalibrated) profiles; the right is profile-specific calibrated profiles. The y-axis is shared, and below 0 means lower BCE than α = 1. All five α values {0, 0.25, 0.5, 0.75, 1} are drawn for both full and half training.

**Source.** `fixed_alpha_summary.csv`, metric `bce`, column `delta`. Averaging follows the approved specification: half contexts within fold, then folds within repeat, then repeats within lane.

**What is not drawn**
- These are post-result descriptive means over already-inspected profiles, not estimates for a newly selected method.
- There are no error bars, because the source table has no uncertainty bands.
- No α is marked as a winner.

| lane | view | α=0 | α=0.25 | α=0.5 | α=0.75 | α=1 (reference) |
|---|---|---|---|---|---|---|
| full | raw | +0.006240 | +0.001797 | −0.000729 | −0.001337 | 0 (BCE 0.129699) |
| full | calibrated | +0.000568 | −0.001506 | −0.002004 | −0.001378 | 0 (BCE 0.126942) |
| half | raw | +0.009836 | +0.005175 | +0.001948 | +0.000204 | 0 (BCE 0.135191) |
| half | calibrated | +0.005040 | +0.002058 | +0.000337 | −0.000260 | 0 (BCE 0.132775) |

Values are copied from the source and rounded to 6 decimals here; the full precision is in `source_map.json`. Signs match the stored `delta`.

## Figure B: `figB_conservative_allowance.{png,svg}`

**Panel a** covers all 45 contexts (15 full, 30 half):
- **x:** the training gap, `global_training_gap` = mean training-control BCE at α = 1 minus the best profile's mean.
- **y:** the conservative rule's allowance, `s_best`.
- **Markers:** filled for a positive gap and hollow for a zero gap, where the training-best profile is α = 1.
- **Dashed line:** allowance = gap. A point on or above it is a context where α = 1 is within the allowance, so `RAW_1SE_BASELINE` keeps α = 1.
- **Labelled context:** the only context below the line, `half/r2029/f3/h0` (gap 0.003251, allowance 0.001240; the selector chose α = 0.5).

**Panel b** shows the stored `allowance_to_positive_gap` for contexts with a strictly positive gap: 10 of 15 full and 17 of 30 half. It uses a log scale.
- **Medians:** black bars mark the stored lane medians from `conservative_summary.csv`, 8.04 for full and 9.02 for half. The renderer checks them against the contexts table but does not recompute them for plotting.
- **Zero-gap contexts:** the 5 full and 13 half contexts with zero gap have no finite ratio. They are omitted from panel b rather than drawn as large finite values.
- **Ratio below 1:** the one value below 1 (0.38) is the ineligible context.

**Definition.** `s_best` is the standard deviation (ddof 1) divided by √3 of the training-best profile's three absolute meta-fold BCE values (`src/ecg_smart_recipe_v6/selectors.py`). It is not computed from paired candidate-minus-(α = 1) differences.

**Counts** (`conservative_summary.csv`): α = 1 is eligible in 15/15 full and 29/30 half contexts. The median gap is 0.000514 for full and 0.000341 for half; the median allowance is 0.008551 for full and 0.009736 for half. Contexts share training rows and are not independent.
