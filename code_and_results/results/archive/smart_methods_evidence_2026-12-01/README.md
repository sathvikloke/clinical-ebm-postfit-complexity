# SMART methods contribution evidence packet (2026-12-01)

This is a factual evidence packet for Codex's contribution decision. It is not a manuscript, a novelty verdict or new analysis. v6 numerical analysis and interpretation were already complete before this sprint (`4bf4fb4`, `95ec240`).

## Scope and provenance
- **Checkout:** canonical repo, branch `codex/omi-results-analysis`.
  - Acknowledged HEAD `7cb666b`; observed later HEAD `557aeb3`, a delivery-record documentation commit that left the consumed inputs unchanged.
  - Commits `36bb27d`, `4bf4fb4` and `95ec240` are ancestors.
- **Master:** SHA256 `6b151d68…8c1f`, 10,018 words.
- **Analysis freeze:** `8da540f8…25ba1`, verified.
- **Inputs:** Codex-approved aggregates under `docs/results/smart_recipe_analysis_v6/tables/`, the Codex report and numerical review, and the sealed v6 execution packet. All are hash-authenticated (`verification/input_lineage.json`).
- **No new work of these kinds:** fits, inference, outcome reads, statistical analyses, bootstrap draws, threshold or alpha selection, or downloads of participant records. There were also no emails and no push.
- **Literature:** public primary sources read through legitimate routes. Full texts are cached only in the git-ignored `artifacts/smart_methods_evidence/2026-12-01/literature/`.

## Reading order
1. `return.md`: status, counts and navigation.
2. `literature/closest_work_notes.md` and `literature/closest_work_matrix.csv`: nearest prior art, with locators.
3. `literature/contradictions.md`: tensions and retained contrary evidence.
4. `tables/calibrated_results.md` and the three figures in `figures/`, with `captions.md`.
5. `methods/` contains `method_fact_cards.md` (with `facts.csv`), `comparator_matrix.csv`, `data_lineage.csv` and `claims_to_sources.csv`.
6. `gaps_and_proposals.md`: seven unresolved facts and one unexecuted card.
7. `coverage.csv`, `verification.json`, `literature/claim_checks.json` and `package_receipt.json`.

## Limitations
- **Data:** a single previously inspected development cohort (exploratory). The 4,023 exact-vector groups are not patients. Feature units remain unresolved. No compatible independent public cohort has been verified.
- **Bands:** all bands are pointwise 2.5th–97.5th percentile fixed-prediction group-reweighting bands, not population confidence intervals.
- **Literature counts:** these are ceilings-bounded coverage aids, not a claim of comprehensiveness. Single searches do not prove absence.

## Correction log
- **Claim-check refinements** (`literature/claim_checks.json`):
  - L01's nonnegative LASSO is a suggestion ("seems intuitive").
  - L10's equal c-statistic statement is in its Results, not Sec 3.1. `contradictions.md` Y3 still cites "Sec 3.1"; the corrected locator is in `claim_checks.json`.
- **Reading states:** L17 and L19 show `FULLTEXT_EXTRACTED` from the historical 2026-11-26 audit (`reading_mode=REUSED_HISTORICAL_ONLY`). They were not re-read in this sprint.
- **Figures:** rendered three times. Runs 2 and 3 were layout-only fixes after visual inspection; the numeric selections were unchanged (`verification/render_receipt.json`).
- **Whitespace normalization:** CSV line endings were converted from CRLF to LF, and trailing whitespace was stripped from the SVG, Markdown and JSON files, so the committed bytes match the receipt hashes. Numeric content is unchanged.
- **Timestamp correction (after commit cb56f9e):** three hand-entered times were later than the real clock: the claim-check time, the receipt `created_utc` and the return's elapsed time. They are now set from actual times (sprint 06:05:21Z to 06:27:52Z). Commit cb56f9e is preserved.
