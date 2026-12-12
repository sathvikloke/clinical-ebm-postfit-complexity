# Literature lane (L2) return: SMART methods contribution evidence

**Status: complete within bounds.** Lane L2 was run by a single Claude agent instance working under the coordinator. It reports facts only. It makes no novelty verdict, no publication judgment and no clinical claim.

## Factual completion

| Item | Value |
|---|---|
| Start / end (wall clock, UTC) | 2026-12-01 06:05:57 to 06:25 (final validation) |
| Active elapsed time | about 19 minutes of wall-clock time, against a 2-hour ceiling |
| Unique works in the ledger (screened at any depth) | 24, against a 24 ceiling (L01–L24; one is a software artifact, L07) |
| Deep extractions in `extractions.jsonl` | 12, against a 12 ceiling |
| Newly retrieved full texts | 13 files in the git-ignored cache. Of these, 10 were newly deep-extracted (L01, L02, L03, L04, L05, L08, L09, L10, L11, L20). L06 got a targeted check only. L12 was not extracted. For L22 only the abstract was read. |
| New source-code inspection | 1 (L07, interpret 0.7.8; implementation semantics only) |
| Reused with targeted verification | 4: L14 (P0191), L15 (P0192), L16 (P0001; counted among the 12 deep extractions), L18 (P0101) |
| Reused historical only, no new check | 2: L17 (P0002), L19 (P0088); reading_state FULLTEXT_EXTRACTED reflects the historical audit, and there are no new extraction rows |
| Abstract only | 1 (L22) |
| Metadata or citation only (DISCOVERED) | 3 (L13, L23, L24) |
| ACCESS_BLOCKED | 1 (L21, ESL; the author site served a bot-check page, which was not bypassed) |
| Matrix rows | 18: 17 sources plus CURRENT_V6_EXPLORATORY. 14 dimensions with locator columns; no blank cells. |
| Prohibited work | None. Zero fits, zero inference, zero outcome reads, zero statistical analyses, zero emails. No patient data was touched. Historical audit files were read only. |

The 207-extraction figure from the 2026-11-26 audit is a provenance fact about that earlier lane. It is not counted here.

## Families covered

- **F1, interaction attenuation/pruning/editing:** L01, L02, L03, L04, L05, L07 (plus L06, L22 and L23 at lower depth).
- **F2, stability:** L08, L09 (and L02 on term interpretation).
- **F3, small-sample shrinkage and calibration:** L10, L11, L14, L15 (L12 retrieved; L13 metadata only).
- **F4, OMI/SMART clinical:** L16, L17, L18 (L19 is an adjacent clinical EBM; L24 discovered only).
- **F5, evaluation guidance (context only):** L20. L21 is blocked.

## Closest works (reading guide, not a recommendation)

1. **L01, Greenwell et al. 2023 (arXiv preprint): nearest method prior art.**
   - Overlap: post-fit, no-refit reweighting of fitted EBM terms, pairs included, through interpret `scale()`.
   - Difference: term-specific nonnegative LASSO with lambda chosen on the test set and a sparsity objective, versus v6's single global pair factor, training-only selector with recalibration, and matched full/half control.
2. **L10 and L11, Van Calster et al. 2020 and Riley et al. 2021: nearest statistical evidence on data-estimated shrinkage failing in small samples.**
   - Overlap: same direction as the v6 half-training reversal. L10 reports a negative correlation between estimated and optimal shrinkage.
   - Difference: main-effect logistic regression, calibration slope rather than BCE, and global shrinkage that leaves ranking unchanged.
3. **L16, Al-Zaiti et al. 2023: nearest clinical prior art.**
   - Overlap: same derivation population (4,026; 5.2% OMI), same features and endpoint.
   - Difference: calibrated random forest; discrimination-focused; no proper-scoring-rule result located.
4. L03 (GAMI-Net) prunes fitted interactions by a validation tolerance rule and then refits. L02 (Lengerich 2020) puts forward, without testing, the idea that regularizing interactions may improve accuracy, and shows that RAW pair tables hold lower-order mass.

Details are in `closest_work_notes.md`.

## Evidence relevant to the contribution question

- **A sourced overlap.** Post-fit, no-refit attenuation or reweighting of EBM interaction terms is not new as an operation (L01; also L04 for manual editing). What remains specific to v6 is the conjunction of four things:
  - a single global pair factor;
  - a training-only selector with one-SE baseline preference and per-profile recalibration;
  - a recipe-matched full/half training comparison;
  - rare-event BCE evaluation on ECG-feature OMI data.
  Whether that conjunction is a contribution is Codex's call.
- **Known small-sample unreliability.** The adverse half-training result resembles a phenomenon already documented for regression shrinkage (L10, L11). The v6 result could be an instance of it. That has not been tested here.
- **Implementation fact.** Under pinned interpret 0.7.8 defaults, pair tables are mean-centred but not purified (`purify_result` False). No project override was found. The project already compared PURE and RAW attenuation in v5.
- **Search coverage.** Two targeted searches found no study of EBM interaction-term stability under resampling, and none of EBM applied to ECG features for OMI. These are single searches, not proof of absence.

## Unresolved access and gaps

- **L21, ESL Sec 7.10 (one-SE rule).** The author site served an automated bot check; it was not bypassed and no second route was tried. The primary origin of the one-SE rule (often attributed to Breiman et al. 1984) is **not verified**.
- **L10.** The publisher (SAGE) and CORE routes failed with 403. The Leiden repository publisher's version succeeded on the second alternative route.
- **Published versions not opened.**
  - Biometrical Journal version of L09.
  - Pattern Recognition version of L03.
  - KDD 2022 full paper in the L04 family.
  - JASA version of L20.
  In each case only the preprint or arXiv version was read.
- **Supplements and Extended Data not inspected:** L16 (Extended Data, including any calibration figure), L10, L11.
- **L13** (calibration hierarchy) is metadata only. **L23** (Friedman & Popescu ISLE, the origin of post-hoc LASSO reweighting) was not retrieved.
- **No re-screen.** P0210 (constrained GA2M) and P0212 (concurvity) from the historical audit were not re-screened. They remain in the historical registry only.

## Decisions reserved for Codex

- Whether any contribution statement must be restricted, given L01.
- Whether to frame the half-training reversal as an instance of L10/L11.
- Whether a term-specific comparator is expected.
- Whether either proposal input becomes a card.
- All novelty, publication and clinical judgments.

## Proposal inputs

`proposal_inputs.md` holds two unexecuted inputs for the coordinator:

1. A zero-fit comparison of the selected alpha with the outcome-optimal alpha from saved predictions. This is the L10 Sec 3.3 analogue and would be a statistical analysis owned by Codex.
2. A Greenwell-style term-specific reweighting comparator. This would need new LASSO and sigmoid fits and explicit authorization.

## Five most consequential claims for the separate-reader check

The coordinator should check these against the cached texts in `artifacts/smart_methods_evidence/2026-12-01/literature/text/`, or against the historical fulltext for L16.

1. **L01 (arXiv 2311.07452 v1).**
   - Algorithm 1, steps 2–5: post-processing multiplies each fitted EBM term, pairwise interactions included, by its LASSO coefficient without refitting the EBM.
   - Algorithm 1, step 4: lambda is chosen on the test set; the Sec 3.2 footnote acknowledges this as leakage.
   - Sec 2: the nonnegative LASSO is recommended.
2. **L01, Sec 3.2 (CoIL example).** The reduced model has deviance 0.420 vs 0.414, AUROC 0.728 vs 0.755, and 134 vs 131 policy owners in the top 800 (reduced vs original).
3. **L10 (SMMR 2020, Leiden publisher version).**
   - Abstract and Sec 3.3: estimated and optimal shrinkage were typically negatively correlated, with Firth's correction the exception.
   - Abstract and Sec 3.2: shrinkage improved calibration slope on average but often increased between-sample variability.
   - Sec 3.1: uniform shrinkage has the same c-statistic as maximum likelihood by design.
4. **L02 (arXiv 1911.04974 v3).**
   - Sec 6.3, last paragraph: the authors state that purification does not change the overall model and that regularizing interaction effects could improve predictive accuracy. This is a belief, not an experiment.
   - Sec 7.3: ongoing post-hoc regularization work is described only as preliminary.
5. **L16 (PMC10353937; historical fulltext P0001.txt).**
   - Results: the derivation cohort is 4,026 patients with 5.2% OMI.
   - The random forest was the selected model.
   - Methods: "We calibrated our classifiers".
   - The token "Brier" occurs zero times in the stored text.

Optional sixth check: L07, `interpret/develop.py` (`purify_result` False) and `interpret/glassbox/_ebm/_utils.py` `process_bag_terms`.

The `claim_checks.json` file is intentionally not written by this lane; the coordinator performs the separate-reader check.

## Files written

All of the following were written by this lane only.

**Tracked**, in `docs/results/smart_methods_evidence_2026-12-01/literature/`:
- `search_scope.json`
- `papers.csv`
- `extractions.jsonl`
- `closest_work_matrix.csv`
- `closest_work_notes.md`
- `contradictions.md`
- `proposal_inputs.md`
- `LITERATURE_RETURN.md`

**Local, git-ignored**, in `artifacts/smart_methods_evidence/2026-12-01/literature/`:
- `pdf/`: 13 retrieved files
- `text/`: working extracts
- `retrieval_manifest.json`: URL, retrieval date, SHA256 and bytes per file, plus the failed routes

Nothing was committed.
