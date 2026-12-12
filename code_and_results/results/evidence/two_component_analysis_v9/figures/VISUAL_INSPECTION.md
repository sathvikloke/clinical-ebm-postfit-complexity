# Visual inspection of v9 figures

Inspected UTC: 2026-12-06T06:02:15.881987+00:00

All five PNGs were inspected with the local image-view tool by the figure-authoring Codex agent. The three large figures were inspected again after their layout corrections. This is a visual and export check; the separate numerical analysis review remains distinct.

## Observed layout checks

- Equations, component definitions and signed-coefficient labels are legible. The full operation figure separates its coefficient-plane caption from the x-axis label.
- All five full-training blocks appear. Primary and historical-control markers are distinct. SMART development has its own labeled, shaded panel.
- Full/half markers and the paired half-minus-full panels have consistent directions. The geographic block is absent from the half-training figure because it has no half-training condition.
- Both compact figures fit the requested 7.15-inch width. Their nominal text sizes are at least 8 pt at native dimensions. Matplotlib text bounds are inside all five figure canvases.
- The compact comparison contains all five block rows, with no geographic half-training marker. Both panel scales include every saved interval endpoint. Marker shape and color both distinguish training amounts.
- Text overlap in the original large operation figure and forest-plot key, and overly long paired-panel axis text, were corrected before this record. No displayed statistical values or source tables changed.

## Exact inspected image files

| Image | Pixel dimensions at 240 dpi | SHA-256 |
|---|---:|---|
| 01_calibration_operation.png | 3264 × 1704 | `e53e7d4bfbd06f2772aa0891d9c800b70ad0198631c94f901e8b4cb403ca7a4d` |
| 02_full_training_comparisons.png | 3264 × 2976 | `4d9a62763bdffe28941719a908a155727b255c1fd0b0083f9918cb3c76239f29` |
| 03_full_half_comparisons.png | 3264 × 2832 | `df6985a4cba23c07ba1a1f702c0707845b33b61ed915c3289a48fb97c9b72f91` |
| 04_print_operation.png | 1716 × 600 | `b4bad6611b1980871ebba74f0e6c9ae96d294351ba0b48865f33b1710092b8cd` |
| 05_print_comparison.png | 1716 × 720 | `807189f8264b253c07abb8c6351bf4943fcf067d2a8115ae7002d6bf2503797d` |

## Export checks

All input, output and plotting-script hashes in figure_receipt.json were rechecked after the final render. The plotted CSV audit passed for 23 full-training rows, 24 full/half/paired rows and 18 compact comparison rows. All source fields in those exported rows round-trip exactly. The full/half effect arithmetic and relative-mean ratios are also checked by the plotting script.

The compact versions were visually inspected again after changing their panel titles to “Selected scalar vs parent” and “Free head vs selected scalar”, and after rewriting the OOF footer as complete sentences. All text remains inside the canvas and legible at the specified native text sizes.
