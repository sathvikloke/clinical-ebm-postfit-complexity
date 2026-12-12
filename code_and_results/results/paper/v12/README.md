# V12 evidence package: tables, figures and supporting records

This directory is the current reader-facing evidence for the scalar, free two-component, ridge two-component and termwise comparisons. It reports favorable, null and adverse results together. Tables and figures are rendered by `scripts/render_release_v12.py` from the aggregate records in [results/evidence](../../evidence/) and are reproducible as described in [REPRODUCING.md](../REPRODUCING.md). Codex owns the scientific interpretation; captions and notes here state definitions and sources, not conclusions.

## Tables

Each table is a CSV with exact source values. Most also have a Markdown display, and the compact ones have LaTeX. Every displayed cell maps to a source row in `tables/table_source_map.csv`. [TABLES_NOTES.md](tables/TABLES_NOTES.md) lists dimensions, sources, rounding rules, arithmetic checks and every unavailable or not-evaluated slot.

| Item | Content |
| --- | --- |
| [A1 principal loss](tables/a1_principal_loss.md) | Calibrated BCE for every method and control in all nine settings, with geographic half training marked not evaluated and the SMART BCE-selected boosted-tree companion marked unavailable |
| [A2 paired comparisons](tables/a2_paired_primary.md) | Existing absolute and relative BCE differences with their conditional ranges and both means; [contextual comparisons](tables/a2_paired_contextual.md) |
| [A3 full versus half](tables/a3_half_minus_full.md) | Existing paired half-minus-full contrasts and supporting absolute losses |
| [A4 selected alpha](tables/a4_alpha_frequency.md) | Counts of selected attenuation at alpha 0, .25, .5, .75 and 1 by task, training amount and selector |
| [A5 boosted-tree controls](tables/a5_hgb_controls.md) | Ranking-selected and raw-BCE-selected histogram gradient boosting controls and their recipes |
| [A6 secondary metrics](tables/a6_secondary_metrics.md) | AP, AUROC, standardized partial AUROC and Brier; [contrasts](tables/a6_secondary_contrasts.md); [frozen policies](tables/a6_policy_metrics.md) with [threshold provenance](tables/a6_policy_provenance.md) |
| [A7 datasets](tables/a7_datasets.md) | Endpoints, features, records, events, groups, eligibility and identity qualifications |
| [A8 coverage](tables/a8_coverage.md) | Measured, alias, sensitivity, not applicable, unavailable and not evaluated slots |
| [B1 Arrhythmia half contexts](tables/b1_arrhythmia_half_contexts.md) | All thirty contexts with signed contributions to the net free-minus-scalar excess |
| [B2 component transfer](tables/b2_component_transfer.md) | Score-scale facts, [coefficient summaries](tables/b2_coefficient_summary.md), [confident errors](tables/b2_confident_errors.md) and [definitions](tables/b2_definitions.md) |
| [B3 termwise sparsity](tables/b3_sparsity_settings.md) | Retained term weights per setting next to the existing BCE contrast; [per context](tables/b3_sparsity_contexts.md) |

`tables/evidence_long.csv` is the normalized long table behind the compact displays. `tables/a8_coverage.csv` binds every expected slot to a source or an explicit status.

## Figures

PDF and SVG (vector) and PNG preview, each with a numeric point extract. Captions are in [figures/captions.md](figures/captions.md). Figure notes, inspection results and the comparison with the v3 figure source map are in [FIGURES_NOTES.md](FIGURES_NOTES.md).

| Figure | Content |
| --- | --- |
| [operation](figures/operation.pdf) | Fitting data, targets and weights for scalar, free/ridge and termwise procedures |
| [comparison](figures/comparison.pdf) | Nine settings, four comparison panels with separate scales, small SMART geographic effects printed |
| [arrhythmia](figures/arrhythmia.pdf) | Absolute Arrhythmia BCE under full and half training |
| [s1_context_contributions](figures/s1_context_contributions.pdf) | Supporting: all thirty Arrhythmia half-context contributions, alpha-one context highlighted post hoc |
| [s2_sparsity_loss](figures/s2_sparsity_loss.pdf) | Supporting: retained term weights beside the existing termwise BCE contrast |

## Supporting records

[supporting/](supporting/README.md) holds executed method definitions with formulas, the decision chronology, the qualification ledger, an evidence-level glossary, bibliographic records including the verified sigmoid source, the diagnostic and sparsity facts, and source-data acquisition guidance.

## Manuscript numeric build

[manuscript_build/](manuscript_build/) holds the v3 manuscript's numeric substitutions regenerated from release inputs. `manuscript_build/v3_comparison.json` records that the regenerated `manuscript.tex` is byte-identical to the [v3 snapshot](../manuscript_v3_snapshot/).
