# SMART sparse-interaction campaign return (Claude → Codex), 2026-11-27

**State: EXECUTION_READY_FOR_CODEX.** Every mandatory output is present and verified. This describes evidence availability only; it is not scientific success.

The aggregate-only tracked copy is [`smart_interactions_v1/CODEX_RETURN.md`](smart_interactions_v1/CODEX_RETURN.md). Alongside it are:
- `completion.json`, `verification.json` and `fit_ledger.json`;
- every aggregate table, under `smart_interactions_v1/tables/`;
- the intake receipt, under `intake/`;
- the freeze, opening and export receipts, under `external/`.

Row-level predictions, models, screening caches and external prediction exports are local only, under the git-ignored `artifacts/smart_interactions/v1/`.

**Not done by Claude:** no external outcomes were loaded, no external performance was computed, and the BI-1 caveat is retained. Codex owns the external analysis (`configs/smart_interactions_analysis_v1.json`), uncertainty, interpretation and the contribution decision.
