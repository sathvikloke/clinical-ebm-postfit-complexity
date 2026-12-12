# Results index

Start with [paper/v12](paper/v12/README.md), the current evidence for the scalar, free two-component, ridge two-component and termwise comparisons across four tasks (five evaluation blocks, nine full or half training settings). These are exploratory retrospective comparisons of calibrated model choices. They are not independent clinical validations, and the outcomes were examined during development.

| Need | Where |
| --- | --- |
| Principal and paired results | [A1 principal loss](paper/v12/tables/a1_principal_loss.md), [A2 paired comparisons](paper/v12/tables/a2_paired_primary.md), [comparison figure](paper/v12/figures/comparison.pdf) |
| Full versus half training | [A3](paper/v12/tables/a3_half_minus_full.md), [Arrhythmia figure](paper/v12/figures/arrhythmia.pdf) |
| Selected attenuation | [A4](paper/v12/tables/a4_alpha_frequency.md) |
| Boosted-tree controls | [A5](paper/v12/tables/a5_hgb_controls.md) |
| Secondary metrics and frozen policies | [A6](paper/v12/tables/a6_secondary_metrics.md) |
| Datasets and identity qualifications | [A7](paper/v12/tables/a7_datasets.md), [data acquisition](paper/v12/supporting/DATA_ACQUISITION.md) |
| Coverage of every expected slot | [A8](paper/v12/tables/a8_coverage.md) |
| Arrhythmia alpha-one diagnostic | [B1](paper/v12/tables/b1_arrhythmia_half_contexts.md), [S1 figure](paper/v12/figures/s1_context_contributions.pdf), [diagnostic notes](paper/v12/supporting/DIAGNOSTICS.md) |
| Termwise sparsity alongside loss | [B3](paper/v12/tables/b3_sparsity_settings.md), [S2 figure](paper/v12/figures/s2_sparsity_loss.pdf) |
| Methods, formulas and chronology | [METHODS.md](paper/v12/supporting/METHODS.md), [CHRONOLOGY.md](paper/v12/supporting/CHRONOLOGY.md) |
| Qualifications and evidence levels | [QUALIFICATIONS.md](paper/v12/supporting/QUALIFICATIONS.md), [GLOSSARY.md](paper/v12/supporting/GLOSSARY.md) |
| Reproduction | [REPRODUCING.md](paper/REPRODUCING.md) |
| Working manuscript (v3) | [manuscript_v3_snapshot](paper/manuscript_v3_snapshot/) |

## Evidence records

[evidence/](evidence/README.md) holds the completed v9, v10 and v11 execution returns, Codex analyses, independent numerical reviews and aggregate diagnostics. [archive/](archive/) holds earlier work (v4 to v8, the Diabetes calibration sensitivity and legacy ACS experiments), including unfavorable and null results, incomplete runs, amendments and superseded interpretations. [historical_reproduction/](historical_reproduction/README.md) holds cleaned copies of four archived scripts. [provenance/](provenance/) records how every file in this release relates to its research source. [research_scope.md](research_scope.md) is the December 5 scope record.

Row-level patient data, predictions and checkpoints are not part of this repository. Fold and repeat summaries are not additional independent cohorts. Retained failures and deviations, including the Diabetes original numerical-gate failure and its sensitivity, are described in [QUALIFICATIONS.md](paper/v12/supporting/QUALIFICATIONS.md).
