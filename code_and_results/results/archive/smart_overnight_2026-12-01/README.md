# SMART overnight continuation packet (2026-12-02 UTC)

This packet contains factual source-gap resolution, a term-identity inventory built from trace metadata only, a synthetic-only term-reweighting prototype with tests, and a prospective comparator contract. The contract is NOT_EXECUTED. Codex owns interpretation and any real-data decision.

## Reading order
1. `return.md`: status, results and decisions for Codex.
2. `gap_resolution.csv` (G1–G7), then `literature/version_differences.md`, `literature/qualifications.md`, `literature/source_ledger.csv` and `literature/extractions.jsonl`.
3. `term_overlap_by_context.csv`, `term_schema_inventory.csv` and `term_pairs_by_fit.jsonl`: structural metadata, hashed to their source traces.
4. `alignment_contract.md`, `selection_calibration_dependency.md`, `prospective_comparator_contract.md` and `resource_and_fit_ledger.json`.
5. `term_reweighting/synthetic_results.json`: synthetic runs and the pytest summary.
6. `review/`: the O4 review, the repair log, pre-repair receipts and the coordinator claim checks. Then `verification.json`, `progress.json`, `intake.json` and `package_receipt.json`.

## Code (new and isolated)
- `src/ecg_smart_term_reweighting_prototype/`
- `scripts/smart_term_reweighting_synthetic.py`
- `tests/test_smart_term_reweighting_synthetic.py`

These run synthetic inputs only. Separately, the metadata module reads trace JSON structure and does not load models.

## Limitations
- Development data were previously inspected. Patient and site identifiers, and feature units, are unresolved.
- No compatible independent cohort exists.
- The reviews are by Claude instances of the same model family, not independent human review.
- Toy-hardware timings are not clinical runtime forecasts.
