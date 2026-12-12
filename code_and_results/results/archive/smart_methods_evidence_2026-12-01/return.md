# Return: SMART methods contribution evidence sprint

**Status: factual evidence packet complete and ready for Codex interpretation.**
- v6 analysis and interpretation were already complete before this sprint: `4bf4fb4` and `95ec240`, both ancestors of the observed HEAD `557aeb3`. The sprint was acknowledged at `7cb666b`, 06:05:21Z.
- Active time was about 23 minutes of the 4-hour cap (06:05:21Z to 06:27:52Z).
- Prohibited work: none. New fits 0, inference 0, outcome reads 0, statistical analyses 0, bootstrap draws 0, participant downloads 0, emails 0, push 0.

## Source work (lane L2, about 20 min of the 2 h allocation)

| Measure | Count |
|---|---|
| Unique works or work families screened (ceiling 24) | 24 (L01–L24; L07 is interpret 0.7.8 source code) |
| Deep extraction records (ceiling 12) | 12: 10 newly retrieved full texts (L01–L05, L08–L11, L20), 1 code inspection (L07), 1 reused full text re-verified (L16) |
| Newly downloaded full texts | 13 (L06 targeted check only, L12 not extracted, L22 abstract only) |
| Reused with targeted verification | 4 (L14, L15, L16, L18) |
| Reused historical only, not re-read | 2 (L17, L19) |
| Abstract only / metadata only / blocked | 1 / 3 / 1 (L21 ESL, bot-check page, not bypassed) |
| Comparison matrix | 18 rows (17 works plus CURRENT_V6_EXPLORATORY) × 14 dimensions; no blank cells; every entry has a locator |
| Separate-reader claim check | 8 items, all verified; 2 wording or locator corrections (`literature/claim_checks.json`); same model family, not independent human review |

The historical 207-extraction audit was reused as provenance and is not counted here.

## Methods and presentation artifacts (lane L3, about 5 min)
- **Fact cards:** 20 (`methods/facts.csv`, `methods/method_fact_cards.md`). Each has a source path, locator and SHA256.
- **Matrices:** comparator matrix of 12 rows (6 arms × 2 families), data lineage of 7 resources, and 8 claim mappings.
- **Figures:** 3 (SVG + PNG), drawn from approved aggregates only, with every visual inspected.
- **Table:** complete calibrated results, 12 rows × 5 metrics (60 cells).
- **Source maps:** 98 displayed values mapped to exact approved rows (`figures/source_map.json`, `tables/source_map.json`).
- **Tools:** new utilities `scripts/smart_methods_evidence/render.py` and `build_methods.py`, both executed with exit code 0. Renderer guard tests on synthetic fixtures passed 8/8.
- **Input preservation:** confirmed before and after rendering.

## Closest overlap records (reading guide, not a novelty claim)
1. **Nearest method prior art: L01, Greenwell et al. 2023 (arXiv 2311.07452).**
   - Overlap: post-fit, no-refit reweighting of fitted EBM terms, pairs included, via `scale()`.
   - Difference: term-specific nonnegative LASSO, sparsity objective, lambda chosen on test data (acknowledged by the authors as leakage), no recalibration and no training-size control.
   - Its CoIL example shows slightly worse deviance and AUROC after reweighting.
2. **Nearest statistical evidence: L10 (Van Calster et al. 2020) and L11 (Riley et al. 2021).**
   - Overlap: data-estimated shrinkage is unreliable in small samples. In L10, estimated and optimal shrinkage are typically negatively correlated, which points the same way as the v6 half-training reversal.
   - Difference: main-effect logistic regression and calibration slope. Uniform shrinkage leaves the c-statistic unchanged, whereas v6's pair-only scaling changes ranking.
3. **Nearest clinical prior art: L16, Al-Zaiti et al. 2023.**
   - Overlap: same derivation population (4,026 patients; 5.2% OMI) and endpoint.
   - Difference: a calibrated random forest evaluated on discrimination. No proper-scoring-rule result was located in the main text; Extended Data was not inspected.

Also relevant:
- **L03 (GAMI-Net):** validation-tolerance pruning of interactions, followed by a refit.
- **L02 (Lengerich 2020):** conjectures, without testing, that regularizing interactions could help, and shows that RAW pair tables carry lower-order mass.

## Most consequential unresolved question
Is the matched-recipe half-training reversal an instance of the small-sample shrinkage unreliability already documented in L10 and L11?
- The per-context inputs for that comparison already exist in `docs/results/smart_recipe_shrinkage_v6/selected_alpha.csv`: training means and selected alphas, plus outer calibrated BCE per alpha and the descriptive outer-best alpha.
- Any summary statistic over them is a Codex-owned analysis and is not computed here.
- The complete contrary evidence is in `literature/contradictions.md` (Y1–Y7 and the retained contrary list) and the matrix.

## Other unresolved facts
See `gaps_and_proposals.md`, items G1–G7:
- **G1:** the origin of the one-SE rule is unverified (ESL blocked).
- **G2:** L16's Extended Data was not inspected.
- **G3:** the OMI branch wording comes from a secondary summary.
- **G4:** only preprint versions were read for four works.
- **G5:** no EBM term-stability study was found, from a single search.
- **G6 and G7:** the SMART identifier and unit gaps, and the absence of a verified independent cohort.

## Proposals (unexecuted)
One card: **A**, a term-specific post-fit reweighting comparator. It needs new inference and LASSO/sigmoid fits plus explicit Codex authorization, and its LASSO runtime is unprofiled. The literature lane's other input became an existing-artifact pointer rather than a card.

## Decisions reserved for Codex
- Whether, after L01, any contribution statement must be restricted to the conjunction of the following:
  - a global pair factor;
  - a training-only selector that prefers the baseline, with recalibration;
  - a recipe-matched full/half comparison;
  - rare-event BCE on ECG-feature OMI data.
- Whether to frame the reversal through L10 and L11.
- Whether a term-specific comparator (Card A) is required.
- All novelty, publication and clinical judgments.

## Paths
- **Packet:** `docs/results/smart_methods_evidence_2026-12-01/`. Its receipt is `package_receipt.json`.
- **Local cache (git-ignored):** `artifacts/smart_methods_evidence/2026-12-01/`.
- **Commit:** recorded in the final chat message after commit (local only, not pushed).
