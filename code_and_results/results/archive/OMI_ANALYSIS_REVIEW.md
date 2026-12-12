# Focused OMI analysis implementation review

Date: 2026-11-18. Reviewer: a separate Codex child agent, supplied the analysis specification and code, without the coordinator's outcome narrative. This is a focused numerical/interface review, not an independent biological validation or a complete audit of the training program.

## Review status

**Focused review completed; all five identified implementation findings resolved in the reviewed scope.** No locked outcome table or held-out metric was read during the initial review. After the coordinator froze the plan and recorded the first outcome join, this reviewer independently recomputed the selected results below from the original prediction exports and labels. Final bootstrap population coverage and provenance were subsequently checked. The review does not imply that the complete training program or every result cell has been independently audited.

## Materials examined

- The analysis contract in `docs/superpowers/plans/2026-11-18-codex-results-analysis.md`.
- `configs/public_omi_analysis_v1.json`.
- `src/ecg_public_analysis/io.py`, `metrics.py`, `resampling.py`, and `contrasts.py`.
- `tests/test_omi_analysis_metrics.py` and `tests/test_omi_analysis_resampling.py`.
- Frozen cell identities and validation-only B* selection metadata.

## Executed checks

1. Both new metric/resampling test files: **63 tests passed**.
2. Separate synthetic fuzz comparison: 150 randomly generated binary/tied-score datasets, eight nonnegative integer weight vectors each, and ten scalar metrics produced **12,000 batch/reference comparisons**. Maximum absolute difference was **2.220446049250313e-15**. Undefined metrics agreed as missing values. The reference implementation uses scikit-learn for ROC/AP and separately computed point summaries.
3. Every one of the **24 contrast definitions** mapped to exactly one frozen cell for every required arm and each of seeds 2027–2029. Constant synthetic per-cell scores produced zero for all contrasts.
4. **14 hand-specified nonzero contrast values** verified primary comparison, all five factorial signs, all three assignment comparisons, four budget contrasts and the resolution interaction. Seed-specific offsets were included and correctly canceled within paired contrasts.
5. Artificial keyed-join checks verified row-order invariance and preservation of leading-zero record identifiers. Patient mismatch, representative mismatch, dataset mismatch, duplicate keys, and incomplete keysets were rejected.
6. Artificial scope checks confirmed that primary filtering excludes validation rows and nonrepresentative repeated records.

These checks used artificial outcomes only. They verify selected numerical behavior and declared contrast construction; they do not establish that an observed clinical claim is supported.

## Findings

| ID | Type and scope | Evidence | Consequence and resolution |
|---|---|---|---|
| R01 | Minor input guard gap — resolved in inspected source | The initially reviewed `io.intake` checked equality of frozen and selected B* artifacts, but only checked that the configured B* name existed among exported methods. | Coordinator added an explicit check that `freeze['bstar']['bstar'] == config['bstar'] == 'C_AUX_STEMI'`; verified by source inspection. Actual metadata already agreed, so no numerical result needed correction. |

No demonstrated metric-formula, seed-aggregation, arm-mapping, or contrast-sign defect was found in the initial review. This statement is limited to the inspected implementation and checks above. The bootstrap runner's pairing, accepted-replicate accounting, output fingerprints, and final reports still require review once implemented.

## Additional pre-outcome CLI review

The initial `__main__.py` implementation was reviewed before any outcome access by this reviewer. Shared full-population bootstrap draws, subgroup filtering, all-record patient clustering, fixed capacity vectors, contrast signs, and within-seed metric aggregation were consistent with the intended estimands. Concrete issues were sent immediately to the coordinator:

| ID | Type and scope | Evidence | Required resolution / status |
|---|---|---|---|
| R02 | Reporting hierarchy defect | The original bootstrap table retained `multiplicity_family=primary` for secondary metrics and secondary populations sharing the primary contrast name. | Only representative-population pAUC is primary. Coordinator's source changes demoting secondary populations and non-pAUC metrics were observed; no result values were inspected. |
| R03 | Resume/provenance guard gap — repaired and verified | The initial bootstrap identity bound `locked.npz`, but not `labels.parquet`, `populations.npz`, or `policies.npz`, which determine subgroup membership and fixed policy evaluations. | Final code checks all metric-stage output hashes before reuse and includes all 11 derived inputs in the bootstrap identity. All 11 current files were independently rehashed and matched. |
| R04 | Configuration consistency gap — repaired and verified | The initial `weights()` helper called resampling functions without passing the configured seed. Current defaults equal the frozen configuration, so this did not change the intended draws. | Both representative and cluster resamplers now receive the configured seed explicitly. Verified in final source. |
| R05 | Completion-check defect — repaired and verified | `verify_stage` could accept a complete primary-population table after an interrupted bootstrap while timing, all-record, and eligible subgroup calculations remained unfinished. | Amendments 0001 and 0002 add full population coverage and explicit binding of the final manifest to bootstrap identity, frozen plan/config, derived inputs, and a matching completed bootstrap event. Verified final source and the actual completed manifest. Both amendments were recorded after outcome access as completion-verifier changes; no new estimation was performed by this reviewer. |

These findings concern the initial implementation and must not be represented as defects in final reported numbers without checking the repairs and actual execution. No final outcome or model-comparison result was opened during this CLI review.

## Focused real-data verification after the recorded outcome join

The frozen analysis-plan digest is `d8a85219998261ca2391a09a01afa7829ff02aa094d2194388970bb87f67a014`. The coordinator's first outcome join is recorded at **2026-11-18 23:45:29.246080 UTC**. Code amendment `0001.json`, recorded after point estimates, documents a completion-check repair; it preserves the original plan and does not change the estimators, cohorts, thresholds, contrasts, or resampling plan. This reviewer was given permission to open real outcomes only after that join. No private patient or record identifier is reproduced here.

The independent calculation read the original `export/labels/locked_labels.parquet` and prediction Parquets, selected locked representative records, joined on both record and patient key with one-to-one validation, and sorted record keys. It did not use the derived `locked.npz` to recompute the point estimates and did not call the analysis package's metric or contrast helpers.

The resulting cohort contains **3,404 distinct patients and records: 219 OMI events and 3,185 nonevents**. Direct scikit-learn standardized pAUC (`max_fpr=0.10`, raw logits) reproduced these values:

| Seed | M_FULL | C_AUX_STEMI | Within-seed difference |
|---|---:|---:|---:|
| 2027 | 0.697142902416360 | 0.703360463479940 | −0.006217561063580 |
| 2028 | 0.698950069740058 | 0.719726834774729 | −0.020776765034670 |
| 2029 | 0.703628331705374 | 0.724333413693801 | −0.020705081988427 |

The mean paired difference is **−0.01589980269555924**. All six per-seed values and the mean matched the saved point tables within `1e-14`. This is a difference of within-seed metrics, not an ensemble metric.

An independent calculation for all four E2 cells in each seed reproduced the interaction `F11 − F10 − F01 + F00`: **0.020776765034670, 0.019486470202301, 0.032204551722525**, with mean **0.02415592898649843**. All 12 underlying per-cell pAUC values and the interaction matched the saved tables within `1e-14`. This verification establishes the arithmetic; it does not convert an interaction into superiority over the frozen comparator.

For M_FULL seed 2027, the frozen validation cutoff is **−1.5741039514541626**, with a positive decision only for a strictly greater logit. Direct held-out confusion counts are **TP 127, FP 282, TN 2,903, FN 92**: sensitivity **0.5799086757990868**, specificity **0.9114599686028257**. All four counts matched the per-seed table exactly.

### Bootstrap reconstruction

This reviewer independently initialized `Generator(PCG64(SeedSequence(20261118)))`, used the canonical representative record ordering, and reconstructed the first five draws by sampling 219 positive patient indices followed by 3,185 negative patient indices, with replacement. Direct scikit-learn pAUC on the explicitly repeated rows was compared with the saved first block for M_FULL and C_AUX_STEMI across all three seeds: **30 comparisons**, maximum absolute difference **1.1102230246251565e-16**. No new inference or full bootstrap run was started.

For the completed primary population, all **60** block files contributing to those six cells and 10,000 draws were independently hashed; their hashes, bootstrap identity, and candidate ranges matched their checkpoint metadata. Subtracting the matched per-seed block arrays and then averaging the three differences reproduced the stored primary 10,000-value contrast distribution **exactly**. Candidate IDs were precisely `0..9999`. Independently applying linear percentile quantiles reproduced the saved 95% interval **[−0.02843301741231493, −0.003518694372541271]** within `1e-14`.

The interval conditions on the fitted models and the declared bootstrap scheme. The arithmetic check does not add external validation, clinical utility evidence, or uncertainty over training-set sampling. Secondary-population bootstrap completion and the final manifest were still in progress when this section was first written.

### Completed manifest and final guards

After the bootstrap finished, the reviewer checked all **18** population entries against the population table. **17** were eligible for intervals and had their declared primary-comparator and BCE-comparator uncertainty grid; **one** (`Paced=1`) was explicitly descriptive only because it was too sparse. There are **396** saved contrast rows, including all **24** declared representative-population pAUC contrasts. Every defined contrast has **10,000** valid replicates; the largest reported rejection count is **zero**. Only representative-population `PRIMARY_M_MINUS_BSTAR` pAUC retains the `primary` multiplicity-family label.

The final manifest's identity exactly matches `bootstrap/identity.json` after removing the latter's digest field. Its derived-input dictionary matches all 11 metric-stage output fingerprints, its plan digest matches the original frozen plan, and the configured plan contents agree. The source in the completed bootstrap event equals the source recorded in the bootstrap identity. The two amendment records form an unbroken chain from the original frozen source to the current completion-verifier source; current source files and all 11 derived input files rehash correctly. Amendment 0002 changes completion checks after numerical outputs were available, and does not pretend to be a pre-outcome scientific choice.

The final completion file records **81** point-estimate cells, **24** declared primary-family pAUC contrasts, **396** contrast rows, and **10,000** primary replicates. These checks establish the declared numerical package's completion and the selected independently recomputed calculations. They do not establish a successful primary hypothesis, external validity, a new generic contrastive-learning principle, or clinical deployment benefit.
