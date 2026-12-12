# SMART v6: completed numerical analysis and contribution decision

Codex completed the saved-prediction analysis of Claude's v6 package. The conservative selector has **exactly zero primary full-training effect**, because it selects the unchanged model in every full-training context. Ordinary RAW shrinkage has a small favorable full-training development comparison against both GLOBAL and HGB4, but the descriptive uncertainty ranges include no improvement. Its adverse half-training BCE result persists under the matched fitting recipe.

**Decision:** close v6 as complete with mixed exploratory evidence. Retire a superiority claim for RAW_1SE_BASELINE. Preserve RAW_ADAPT as a small positive development result and the matched-recipe reversal as a methodological finding. Do not launch another selector search or describe these results as an independently validated improvement. A comparative methods paper remains a possible direction; distinct contribution and submission readiness are not established merely by completing this experiment.

## Completed work and numerical scope

Claude execution commit: `36bb27d`. It completed 51 new EBM identities, 260 new sigmoid identities, 225 profiles, 270 logical arm cells, 45 selector records and 90 reused controls, with no recorded fit failures. The new experiment reused all half-training fits and filled only the missing full fixed-recipe identities. Its evidence was sealed about 15 minutes after acknowledgment. That is an observed execution turnaround, not an estimate for writing or future research.

Codex analysis code commit: `4bf4fb4`; freeze SHA256 `8da540f8bd99fee54e143d16cbd6d9259eea8a0b820635e1e2af33dd11225ba1`. The analysis completed in 70.935 seconds using saved arrays only: no model fitting, loading, inference, or external data access. It produced 10,000 shared group reweightings, 200 metric-contrast bands, 100 policy-contrast bands, 120 absolute-arm bands, 20 paired training-amount interaction bands and 360 repeat points. All source models, partitions, selected settings, profiles and cutoffs remain unchanged.

The sample is 4,026 released derivation records with 210 OMI events and 4,023 exact predictor-vector groups. These are not verified patient or site identifiers. Each original outer fold is evaluated separately, the two half-model metric values are averaged within fold, and folds and repeats are equally weighted. Predictions are never averaged into an ensemble. The groups receive one global multiplicity draw shared across arms, repeats and halves.

Every range below is a **pointwise 2.5th–97.5th percentile fixed-prediction group-reweighting band, not a population confidence interval**. The procedure does not propagate training variation, selection variation, overlapping training dependencies, earlier adaptive development, or unidentified patient/site clustering. It provides no multiplicity-controlled significance, clinical acceptability or independent validation claim. All reported point results were already known when this remaining descriptive analysis was specified.

## Primary result: conservative selection mostly returns the baseline

RAW_1SE_BASELINE selects alpha 1 in 15/15 full contexts and 29/30 half contexts. The full predictions, calibrated scores, policies and cutoffs are exactly identical to GLOBAL. Its primary calibrated BCE difference is **0**, and its relative reduction and every reweighting draw are also exactly 0. This is an actual alias identity, not a rounded nonsignificant difference.

The one half exception selects alpha 0.5. The overall half BCE difference versus GLOBAL is −0.0000251, with descriptive band [−0.0001181,+0.0000684]. Relative reduction is 0.0189%. This isolated small change does not establish a useful general improvement. High agreement of its selected alpha between halves mostly reflects choosing alpha 1 in both halves. It should not be presented as discovery of more reproducible physiological interactions.

The frozen one-SE rule was implemented as specified. It favors less deviation from the original model; it does not select fewer interaction terms or prove a model is simpler. The result does not justify modifying its allowance or tie rule after seeing these outcomes.

## Positive secondary result: ordinary RAW shrinkage on full training

The following are calibrated, equal-fold then equal-repeat means under the fixed recipe. Lower BCE/Brier and higher AP/AUROC/pAUC are favorable.

| Metric | RAW_ADAPT | GLOBAL | HGB4_F |
|---|---:|---:|---:|
| BCE | 0.126024| 0.126942| 0.126102|
| Brier | 0.032120| 0.032335| 0.032131|
| AP | 0.574510| 0.569229| 0.571978|
| AUROC | 0.899961| 0.898285| 0.897154|
| Standardized pAUC, FPR≤0.10 | 0.797893| 0.795974| 0.791223|

RAW_ADAPT has favorable full-training point means on all five metrics against both comparators. Its BCE reduction versus GLOBAL is 0.723%, with relative descriptive band [−0.153%,+1.604%]. The BCE difference is −0.000918 [−0.002034,+0.000191]. The AP and pAUC differences versus GLOBAL are +0.005281 [−0.000774,+0.010846] and +0.001919 [−0.001100,+0.005143]. Full-training BCE improves in two repeats and is slightly worse in the third.

Against HGB4, the improvements are smaller for probability loss: BCE −0.0000779 [−0.004169,+0.004019], AP +0.002532 [−0.019958,+0.025731], and pAUC +0.006670 [−0.004783,+0.018279]. AUROC and Brier also have favorable point differences but bands crossing zero. These are positive exploratory measurements worth retaining, not a robust-superiority result. The primary candidate was the conservative rule; RAW_ADAPT remains the prespecified secondary comparison rather than a replacement primary chosen after outcomes.

## Reduced training: the reversal survives recipe matching

With half training, RAW_ADAPT minus GLOBAL calibrated BCE is **+0.001499**, band [+0.000673,+0.002322], corresponding to a 1.129% loss increase. All three repeat BCE differences are adverse. Its half AP and pAUC changes versus GLOBAL are −0.002882 and −0.001287, although their descriptive bands include zero. AUROC rises slightly; that does not negate worse probability quality.

The paired half-minus-full difference of RAW_ADAPT's BCE effect against GLOBAL is **+0.002417**, band [+0.001181,+0.003661]. This supports the descriptive finding that the favorable full-training effect reverses in the tested reduced-training setting even when the listed fitting recipe is matched. The old regularization mismatch is therefore not a sufficient explanation for the reversal.

Full and half fits still have different training subsets, effective seeds and realized bags. This comparison does not isolate a causal population effect of sample size or establish a universal threshold for using shrinkage. Both lanes also reuse inspected development data.

Competitive results remain mixed: half RAW_ADAPT exceeds HGB4 on pAUC by +0.013190, band [+0.003427,+0.022998], while its BCE is +0.000220 worse in the point mean with a range crossing zero. HGB controls carry their historical tuning; they are not themselves matched-recipe training-size controls. Do not discard favorable discrimination or unfavorable probability loss to make a single winner.

## Practical and clinical meaning

The defensible research question is whether attenuation of learned interactions improves rare-event OMI probability estimates consistently, and what trade-offs appear when the training data are reduced. The useful finding is that small full-training gains can coexist with worse reduced-training probability loss, while a conservative selection rule avoids most changes largely by falling back to the original model. That helps researchers distinguish predictive ranking, probability accuracy and apparent selection stability.

The source task uses released ECG measurements and its OMI outcome definition. It is not a consumer-device or at-home ECG study. Thresholds were selected from training controls; their achieved evaluation sensitivities and specificities differ. Therefore lower flagged fractions cannot be called fewer unnecessary referrals without additional missed OMI. No improvement in clinical decisions, patient outcomes, access, safety or deployment readiness was measured.

Rank agreement and probability/decision agreement are distinct. Ordinary RAW shrinkage increases half-pair calibrated rank correlation, but also increases mean probability discrepancy and reduces policy agreement. The conservative selector largely reproduces GLOBAL. Neither observation establishes explanation validity. Feature units and some semantics remain unresolved, limiting physiological interpretation. The measured RAW wrapper is slower than native scoring, so there is no demonstrated efficiency advantage.

No additional compatible independent public cohort was verified in the bounded eligibility review. ACS-ECG offers relevant OMI labels but needs a validated measurement bridge and has already been used in this project. SMART-related representations have overlap concerns; other promising cohorts have access or endpoint incompatibilities. Previously opened SMART external outcomes cannot become fresh confirmation after subsequent tuning. This is a concrete validation limitation, not evidence that all future public validation is impossible.

## Claim ledger and next decision

| Claim | Decision |
|---|---|
| The conservative selector improves the primary full-training result | Contradicted for this completed matrix: exact identity with GLOBAL. |
| Ordinary shrinkage has a positive full-training development signal | Supported as small favorable point estimates, with substantial descriptive uncertainty. |
| Ordinary shrinkage robustly outperforms HGB4 | Not established; all five full-training difference bands include zero and half-training trade-offs remain. |
| The earlier half-training deterioration was solely a recipe mismatch | Incompatible with the matched-recipe result; deterioration remains. |
| Greater rank or alpha agreement proves better explanations/clinical decisions | Unsupported; the measured stability quantities behave differently. |
| This is an independently validated clinical improvement or a novel generic algorithm | Not established. |
| The numerical results reproduce within the checked saved-array scope | Supported by the checks below; not independent empirical replication. |

Close v6 without another automatic training campaign. Retain ordinary shrinkage and the complete controlled comparison for a focused methods/contribution assessment. The strongest current story is **data-regime sensitivity and competing quality criteria in interaction shrinkage for ECG-derived OMI prediction**, with a small positive development result alongside its boundary conditions. Generic shrinkage, calibration and one-SE selection must not be claimed as inventions. The remaining publication decision should establish whether this application and controlled evidence add enough beyond prior work; software verification counts do not answer that question.

The January 15 revised-draft target remains a planning constraint. This result does not justify waiting until December 7 to interpret it, and the interpretation is now complete. No new model assignment or manuscript drafting is automatically launched by this report.

## Verification and provenance

- Independent source integrity: 3,976 checks passed, including 774 sealed indexed payloads, effective source hashes, closure linkage, exact workload counts and reused predictions.
- Synthetic analysis checks: 46 tests passed before freeze; independent code review caught and corrected a source-column mapping before real analysis.
- Saved point reconstruction: 4,950 arm/profile metric values matched independent sklearn calculations to 1.11e−16.
- Independent selection/alias checks: 45 selectors, 675 training-fold loss values, 180 native and 90 historical aliases, 225 profile cutoffs. All 15 full primary aliases were checked at array/policy/cutoff level.
- Policies: 1,980 count checks, 2,475 rate checks and 495 cutoff checks. Stability: 315 checks across 45 contexts. Aggregate comparison reconstruction: 580 checks, maximum error 2.92e−16.
- Original point plus three shared draws: 1,440 metric and 720 policy quantities independently reproduced; maximum discrepancy 3.33e−16.
- Fresh-context independent numerical review: PASS, zero failures. A separately written read-only parser reconstructed all 4,950 original metrics, 495 policy cells, the complete RNG checksum, five designated shared draws, and all band/repeat tables. Maximum discrepancy was 6.43e-16. Full primary arrays, policies, cutoffs and all 10,000 draw outputs are exactly equal. The reviewer did not import the project analysis loader, arithmetic engine, producer checker, or model functions. This is independent arithmetic verification, not an independent clinical cohort.

Claude's return names launch HEAD `b7e6506`, while its sealed intake records `2ef3d13`. This is a reporting/provenance discrepancy. Effective executed source hashes authenticate; no prediction alteration was demonstrated. Preserve the original return and this correction rather than rewriting historical evidence. The checker-only dropped-row repair and earlier synthetic fixture corrections also remain disclosed in the execution return.

Private arrays: `artifacts/smart_recipe_analysis/v6/`. Portable aggregates: `docs/results/smart_recipe_analysis_v6/`. The numerical completion record's interpretation-pending status is an immutable earlier stage; a separate interpretation record accompanies this completed decision.
