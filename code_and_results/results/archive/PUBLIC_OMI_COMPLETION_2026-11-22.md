# Completed OMI analysis: November 22 revalidation and delivery

The real numerical analysis is complete. **The proposed M_FULL method does not beat the frozen C_AUX_STEMI comparator.** Its standardized partial-AUROC difference is −0.0158998, paired 95% interval [−0.0284330, −0.0035187], in 3,404 representative patients with 219 OMI events. Every seed difference is negative. The full [result and contribution decision](PUBLIC_OMI_ANALYSIS_V1.md) retains the adverse primary answer, the supported E2 interaction and all conflicting evidence. No manuscript has been drafted.

The original calculation completed November 18. This continuation read the full execution handoff, reused its completed valid numerical evidence, independently rechecked the results and closed concrete completion/reporting gaps. It did not retrain, rerun inference, change thresholds, select models, regenerate resampling draws or claim a new unseen evaluation. All 117 fits and 81 frozen exports remain intact. The existing analysis layer is `src/ecg_public_analysis/`; the training CLI still has no final-analysis verb.

## Completed evidence

| Scientific question | Required evidence now available | Contribution decision |
|---|---|---|
| E1 competitiveness | All 12 selected methods × three seeds; frozen primary comparison and descriptive controls | Superiority over B* contradicted; improvement over BCE not demonstrated |
| E2 component attribution | Four fixed-setting arms × three seeds; all five paired contrasts with K=5 intervals | Positive interaction and one conditional component effect; no resulting whole-method superiority |
| E3 assignment dependence | Separate REAL and two shuffle arms × three seeds; all three contrasts with K=3 intervals | Real-assignment advantage not demonstrated |
| E4 timing and repeated records | Fixed full/6-hour/24-hour representatives and separate patient-cluster all-record analysis | Main adverse direction persists; these are overlapping internal analyses |
| E5 training budget | 18 reduced-budget exports plus nine reused full-budget exports; four K=4 contrasts | No demonstrated data-efficiency benefit |
| E6 input/effective scale | Six 500 Hz exports plus six reused 250 Hz exports; resolution interaction and native contrast | No demonstrated resolution rescue |
| E7 provenance and delivery | Immutable input identities, actual first join, full point/contrast matrix and aggregate evidence index | Numerically evaluable; scientific support remains distinct from completion |

All 396 required contrast rows have 10,000 accepted paired draws. There are 18 defined populations, of which 17 qualify for intervals; Paced=1 has only two events and remains descriptive. Four separate supplementary rows retain their descriptive/exploratory status. All results are retained, irrespective of direction. [Exact scientific coverage](../../artifacts/public_omi_analysis/v1/delivery/2026-11-22/scientific_coverage.csv).

## Fresh verification and repaired gaps

The independent November 22 check used original prediction exports and labels for all 81 representative-population cells, without importing the project's metric implementation. All 405 comparisons across pAUC, AUROC, AP, Brier and BCE matched within 1.95×10⁻¹⁶. Separately encoded contrast algebra reconstructed all 3,960,000 stored contrast values exactly; all ordinary and adjusted quantiles agreed within 10⁻¹². It verified 172 original input hashes, 11 derived input hashes and 2,190 cell-block hashes. [Independent numerical receipt](../../artifacts/public_omi_analysis/v1/rechecks/2026-11-22/independent_evidence.json).

That check reused the saved per-cell bootstrap metric blocks; it did not independently recompute every weighted metric in every draw. The earlier [focused review](OMI_ANALYSIS_REVIEW.md) also reconstructed selected original patient draws and compared explicit-row sklearn calculations. Neither review is a fresh training replication or clinical validation.

A separate retained verifier now reproduces the eight cost/support outputs from 238 checked source identities: 4,083 numerical checks passed, including the fit-hour total, optimizer updates, parameter counts, support fractions, training budgets and shuffle summaries. [Cost receipt](../../artifacts/public_omi_analysis/v1/rechecks/2026-11-22/cost_evidence.json). The original ad-hoc cost generation command was not retained; this new command is an independent reproduction, not a claim to recover that historical command.

The repeated-bootstrap command previously rejected valid completed artifacts after a verifier-only source amendment. The repair requires explicit reviewed compatibility, unchanged numerical code and saved-output fingerprints, matching original inputs and a complete historical execution. Partial-run source checks stay strict. Repeat verification now checks retained table hashes and preserves the historical completion receipts. The code amendment is recorded after outcome exposure; the numerical function bodies were compared structurally with the committed implementation and found unchanged apart from the initial completed-reuse guard. The real `bootstrap` and `verify` commands both exited successfully, and the complete original numerical-output digest was unchanged afterward.

**122 targeted analysis tests pass.** The new tests cover compatible completed reuse, changed numerical source/configuration/input/output rejection, partial-run rejection, missing execution provenance and preservation of completed interpretation. This is implementation validation, not a claim that the hypothesis succeeded.

The dated delivery directory adds enriched metric/contrast/policy/subgroup/claim schemas, E1–E7 coverage and a row-addressed index. Primary and budget figures now show all seeds and saved uncertainty as applicable. These are separate derived displays; the original tables and figures remain preserved. [Delivery manifest](../../artifacts/public_omi_analysis/v1/delivery/2026-11-22/manifest.json), [evidence index](../../artifacts/public_omi_analysis/v1/delivery/2026-11-22/evidence_index.json), [claims](../../artifacts/public_omi_analysis/v1/delivery/2026-11-22/claims.csv), [clinical relevance](PUBLIC_OMI_CLINICAL_RELEVANCE.md).

## Reproduce and resume

Run from the existing checkout with its local frozen artifacts:

```sh
PYTHONPATH=src .venv/bin/python -m ecg_public_analysis --config configs/public_omi_analysis_v1.json bootstrap
PYTHONPATH=src .venv/bin/python -m ecg_public_analysis --config configs/public_omi_analysis_v1.json verify
.venv/bin/python scripts/verify_public_omi_cost.py
.venv/bin/python scripts/public_omi_analysis_delivery.py
```

The first command explicitly reports verified completed reuse; it does not launch another bootstrap campaign. The delivery script copies saved numerical scalars and checks preservation of the original tables and figures. It does not join outcomes or perform new inferential calculations. Historical events, the original statistical freeze and first join remain authoritative. Current state is in `artifacts/public_omi_analysis/v1/run_state.json`; the current detailed completion addendum is [delivery/2026-11-22/completion.json](../../artifacts/public_omi_analysis/v1/delivery/2026-11-22/completion.json). Original `completion.json` and `numerical_completion.json` are preserved as dated historical receipts, not rewritten as if generated today.

The statistical freeze occurred at **2026-11-18 23:45:13.907405 UTC**, and the first final outcome join at **23:45:29.246080 UTC**. November 22 work uses America/Chicago's local date; late-evening receipts are November 23 UTC. Subsequent ideas remain exploratory with respect to this exposed evaluation set. Patient-level data, predictions, arrays, checkpoints and keys remain local and Git-ignored. GitHub alone cannot reproduce the numerical results without those local inputs.

## Final decision and finite next action

The current evidence does not support a positive M_FULL BIBM contribution. A useful controlled interaction and reproducible negative comparison remain, but the auxiliary baseline's positive difference over BCE is not a novel method claim. The [focused literature review](PUBLIC_OMI_NOVELTY_CHECK_2026-11-18.md) covers 12 papers at recorded depths and identifies close conditional-contrastive prior art; the earlier requested 200-paper full review remains unfinished. No independent clinical cohort, prospective outcome benefit or home-device evaluation is established.

The precise next computation is already specified in [CLAUDE_NEXT_COMPUTATION.md](../CLAUDE_NEXT_COMPUTATION.md): **three AUX_PLUS_PAIR development fits**, reusing the three original auxiliary baseline fits, with fixed settings, all seeds retained, no tuning expansion and no new locked evaluation. It tests whether the pair objective contributes incremental value when added to the stronger training strategy. Neither the wrapper nor those follow-up fits has been launched in this checkout. Claude owns that bounded computation; Codex retains interpretation. Even a favorable development result would need further justification before a positive scientific claim.

There are no unresolved required numerical comparisons in this analysis sprint. IEEE BIBM remains primary; manuscript work and the conditional journal extension remain deferred.
