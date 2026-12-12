# Figure style amendment — December 6, 2026

Recorded UTC: 2026-12-06T06:31:43.539778+00:00

This presentation-only amendment updates the five v9 figures after the user requested cleaner publication graphics. The prior `VISUAL_INSPECTION.md` is preserved byte-for-byte as the review of the earlier image hashes. This amendment records the replacement images, not a new scientific analysis.

## Changes

- The figures use a white background, black and gray text, one muted blue accent, thin rules and no shaded cards or development-panel backgrounds.
- The compact operation figure shows the fixed parent components branching to two alternative calibration heads and then fixed evaluation. It retains the exact parameterizations, coefficient restriction, inherited α, signed fitting, common smoothed targets, unpenalized fitting, parent-OOF/head-in-sample distinction and prior outcome exposure.
- The compact comparison uses a common complete linear scale in both panels. Filled circles and open squares distinguish full and half training; upper/lower position remains explicit. All 18 point estimates have aligned Δ (%) labels to three decimals, including −0.112% for SMART geographic and +15.415% for Arrhythmia half training. Labels are rounded for display only. Every saved interval endpoint is retained.
- A plain rule and visible exploratory qualification distinguish SMART development. The five blocks are not pooled or described as five independent OMI validations. Pointwise conditional-range and prior-exposure qualifications remain visible.
- The compact figures retain 7.15 × 2.5 inch and 7.15 × 3.0 inch native dimensions. All nominal text is at least 8 pt; PDF and SVG remain vector exports.

## Visual inspection

All five final PNGs were opened with the local image-view tool by the figure-authoring agent. The coordinating agent separately reviewed and accepted both compact figures. A legend/axis-label overlap in the first comparison render was corrected and the replacement re-inspected. No clipped text, truncated uncertainty bars or unresolved overlap was observed in the final renders. Equations, legends and comparator labels were reviewed at their specified native publication sizes. This is a visual/export check, separate from the earlier numerical and methods reviews.

| Final image | Pixels at 240 dpi | Native inches | Minimum nominal text | SHA-256 |
|---|---:|---:|---:|---|
| 01_calibration_operation.png | 3264 × 1704 | 13.6 × 7.1 | 9.2 pt | `7b5a618173bd6146b71e1b551759539492abffa3598493c1feb03f8f808f5c93` |
| 02_full_training_comparisons.png | 3264 × 2976 | 13.6 × 12.4 | 8.4 pt | `41f9906108f91bdf0a7b4db6c2ca15512225ce4ff8e70f96359df373a1cae790` |
| 03_full_half_comparisons.png | 3264 × 2832 | 13.6 × 11.8 | 8.4 pt | `3452e697b7705e7957adc84473584b72dcbaf02d09c44f4a546c276bf0249ad1` |
| 04_print_operation.png | 1716 × 600 | 7.15 × 2.5 | 8 pt | `8b37f8840232fe8dbd65410a043352880b0a95a0093e75ad25e3d4210f596012` |
| 05_print_comparison.png | 1716 × 720 | 7.15 × 3 | 8 pt | `623a9beee5c0c2d287c7ebd41cf37010c1cb131c908cfdeceaed460cf2aa5a69` |

## Value preservation

The plotting command completed with exit code 0. The regenerated `plot_audit.json` reports pass for 23 full-training rows, 24 full/half/paired rows and 18 compact-comparison rows: 65 selected rows and 2,137 exact source-field comparisons. The relative-mean ratio and paired half-minus-full checks retain their original tolerances. All input records and hashes match the prior figure receipt. No model fitting, inference, outcome join or statistical draw was performed.

All three statistical plotted-row CSV files are byte-identical to their pre-style versions. The method-definition CSV files change only to reflect revised wording and positions; the full operation figure retains all ten algebraic coefficient-line endpoints.

| Unchanged statistical export | SHA-256 |
|---|---|
| 02_full_training_comparisons_plotted_rows.csv | `2d141deb0e203af3c0bfab829572bf262583c04ae30708956c0fe294f9ea5c81` |
| 03_full_half_comparisons_plotted_rows.csv | `14d3cae6079e969b8ef4add06bb033908cc225556a1a73f029d3a591b47c4fa9` |
| 05_print_comparison_plotted_rows.csv | `007589fe9deb37339cfd76f29f323125efffde5fd41af71999e153636c8c1814` |

Prior visual-inspection SHA-256: `5572c21a0288c570fba8339d7cfd310e11d2e238a61e6cefb4bbffe5f95b878d`.
Final plotting-script SHA-256: `e149eacd538add09c577a43a82aca90ffc7b00b269af47891c8936aa4f06b905`.

The plotting script’s docstrings and explanatory code comments were removed under the user’s standing preference. CLI description text remains ordinary data; plot behavior and final image bytes are unchanged by that cleanup. The refreshed `figure_receipt.json` binds the script, inputs, all PNG/PDF/SVG exports, row audits and this amendment.
