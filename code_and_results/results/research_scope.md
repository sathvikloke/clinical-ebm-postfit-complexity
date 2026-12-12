# Scientific scope and contribution

> Scope record as of December 5, 2026, before the v9 free, v10 ridge and v11 termwise comparisons. The current evidence entry point is [results/README.md](README.md); executed definitions for all four families are in [paper/v12/supporting/METHODS.md](paper/v12/supporting/METHODS.md).

The contribution is a controlled empirical characterization of post-fit interaction attenuation in calibrated clinical prediction. It distinguishes three questions: does an edit improve its fitted interaction parent, does it compete with separately fitted alternatives, and does a more elaborate selection procedure add predictive benefit? The answers differ. That measured distinction is useful to researchers deciding how much model complexity to retain; it is not a validated rule for choosing attenuation on a new dataset.

## Intervention and evaluation

For an Explainable Boosting Machine (EBM), let `M(x)` contain its intercept and stored main effects, and `I(x)` its summed pair contributions. The experiment evaluates `M(x) + alpha I(x)` for `alpha ∈ {0, .25, .5, .75, 1}`, with a separate sigmoid calibration for each profile. Alpha 1 is GLOBAL, the calibrated parent. Alpha 0 removes that parent's pairs; it is not a separately fitted additive EBM. Calibration rescales the final contribution of the stored main effects. Raw pair tables can contain lower-order content, so attenuation does not isolate biologically pure interactions.

Nested selection excludes each held selection fold from upstream score fitting and internal calibration. Final profiles and calibrators are subsequently shared across selectors; changing the selected alpha does not refit them. The legacy construction excludes held labels directly from calibration but can include them in upstream score producers. Nesting removes that ancestry while also reducing inner training size from approximately 2/3 to 4/9. Outer evaluation remained excluded. Equal predictive performance therefore does not justify abandoning separation or isolate a causal effect of label ancestry. See the [methods diagram](paper/presentation_v8_2026-12-05/figures/method_diagram.svg), [method notes](paper/presentation_v8_2026-12-05/figures/method_diagram_notes.md) and [v7 analysis](archive/smart_nested_analysis_v7/CODEX_ANALYSIS.md).

## Findings

The following full-training results use relative calibrated BCE differences, candidate minus comparator; negative favors the candidate. Brackets are the saved 95% descriptive fixed-prediction group-reweighting ranges. They condition on fitted models, partitions, selection and development history, and are not population confidence intervals, equivalence tests or multiplicity-controlled discoveries.

| Task and frozen candidate | Difference versus GLOBAL | Essential qualification |
| --- | --- | --- |
| SMART geographic; nested minimum | −1.213% [−2.167, −0.298] | Exactly equal to legacy minimum in all three repeats. Differences versus additive (−0.659%) and HGB4 (−0.815%) have ranges spanning zero. |
| Arrhythmia; nested paired allowance | −4.481% [−7.776, −1.258] | Versus legacy paired: −0.081%, range spanning zero. Versus separately fitted additive: +1.616% in full training; +3.087% [+1.090, +5.208] in half training. |
| CTG; nested paired allowance | Exactly 0 | Alpha 1 in all 15 full contexts. BCE is 14.251% higher than the tested HGB controls [6.853, 22.185]. |
| Diabetes; nested paired allowance | Exactly 0 | Alpha 1 in all 15 full contexts. Advantages over additive/HGB belong equally to GLOBAL. Original numerical gate failed; A2 sensitivity was stable. |

SMART absolute BCE is 0.156909 versus GLOBAL 0.158836. Arrhythmia is 0.411724 versus GLOBAL 0.431038 and additive 0.405175. The two frozen candidate definitions must remain distinct; there was no single retrospectively uniform winning procedure. Exact zeros reflect identical selected profiles, not statistical equivalence. The [principal table](paper/presentation_v8_2026-12-05/tables/principal_results.md), [complete v8 analysis](archive/public_selection_analysis_v8/CODEX_ANALYSIS.md) and [source comparisons](archive/public_selection_analysis_v8/tables/relative_bce.csv) retain all named controls and uncertainty.

SMART development, separate from geographic evaluation, improves by 0.996% with full training but worsens by 0.543% with half training versus GLOBAL. Arrhythmia improves at both amounts. Thus the reduced-data reversal is task/procedure dependent, not a universal sample-size law. SMART half-training includes the disclosed support-aware bag amendment. [Training-amount figure and notes](paper/presentation_v8_2026-12-05/figures/results_overview_notes.md).

## Closest prior work

[Greenwell, Dahlmann and Dhoble (2023 preprint)](https://arxiv.org/html/2311.07452v1) already study nonnegative LASSO reweighting of EBM terms, including pairs. Their classification example discloses test reuse and recommends an optional separate final holdout. Our scalar pair-only grid, calibration and controlled selectors differ, but their method was not evaluated here: neither invention of EBM editing nor superiority over term-specific reweighting is established.

[Lengerich et al. (AISTATS 2020)](https://proceedings.mlr.press/v108/lengerich20a/lengerich20a.pdf) establish decomposition ambiguity and purification. Our earlier RAW/PURE comparison found no consistent purification advantage. [GAMI-Net](https://arxiv.org/html/2003.07132v2) and [GAM Changer](https://arxiv.org/html/2206.15465v1) already address interaction pruning/fine-tuning and editing fitted functions. The present intervention is narrower and its contribution empirical.

[Van Calster et al. (2020)](https://doi.org/10.1177/0962280220921415) and [Riley et al. (2021)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8026952/) document uncertainty in estimated shrinkage. [Cawley and Talbot (2010)](https://jmlr.org/papers/volume11/cawley10a/cawley10a.pdf) establish selection overfitting and the need for appropriate separation. We supply EBM-specific comparisons, not new principles of shrinkage or validation. The SMART clinical setting and feature programme originate with [Al-Zaiti et al. (2023)](https://doi.org/10.1038/s41591-023-02396-3). This focused comparison does not establish exact literature priority.

## Limits and practical use

SMART geographic evaluation contains 3,287 released records/209 OMI events and previously examined outcomes; it is retrospective re-evaluation, not fresh confirmation. SMART development has 4,026 records/210 events. CTG (2,126/471), Arrhythmia (430/185) and Diabetes (20,000/1,832) have different endpoints and are method replications, not independent OMI cohorts. SMART, CTG and Arrhythmia record identities are not verified unique people. Diabetes uses one eligible, numeric-ID-selected encounter per distinct patient ID; this selection is not documented chronology. Repeats do not multiply sample size. See the [dataset table](paper/presentation_v8_2026-12-05/tables/dataset_table.md) and [inventory](archive/public_selection_analysis_v8/dataset_inventory.json).

The original Diabetes numerical failure remains recorded. A2 changed overall BCE by at most 8.594e−12, with unchanged rankings and policy decisions; it also disclosed 38 preliminary real solves before the producer freeze. This sensitivity does not erase the original failure. [A2 analysis](archive/public_selection_v8_diabetes_a2_analysis/CODEX_ANALYSIS.md).

HGB controls searched four recipes. HGB4_BCE selects raw, not final calibrated, BCE and was not evaluated for SMART. Earlier HGB24 improved pAUC over HGB4 by 0.004157 full and 0.003599 compact; this [existing secondary evidence](archive/SMART_VALIDATION_V4_ANALYSIS_2026-11-29.md) prevents treating HGB4 as the strongest possible alternative.

The usable result is evidence that improvement over a calibrated parent can coexist with an unresolved selector advantage and a better separately fitted simpler model. Lower BCE alone establishes neither calibration at every risk level nor safer triage, clinician-readable explanations or patient benefit. No downstream treatment outcomes were measured. Algorithmic novelty is modest; the study does not predict which new task will benefit. Stronger superiority or clinical claims would require corresponding comparators and independent evidence.

Earlier unsuccessful branches remain in the [archive](README.md). The complete historical contribution assessment is preserved at commit `e2b1ad19427d51d6e4b9e5a220d7613ccbad3c64`, path `docs/paper/CONTRIBUTION_ASSESSMENT_2026-12-05.md`. This release summary selects a scientific scope; it is not a manuscript or acceptance claim.
