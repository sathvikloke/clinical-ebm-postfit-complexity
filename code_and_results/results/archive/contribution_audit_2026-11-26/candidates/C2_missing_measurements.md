# C2: Robustness to unavailable ECG measurements at prediction time

**Status:** candidate, provisional. **Type:** robustness question, likely a reproducible methodological finding. No new method is proposed by default.

**One-sentence question.** When some vendor ECG measurements are unavailable at prediction time (PR interval, a lead's ST/T values, or global vector measures), which missing-input strategy degrades least for OMI prediction? Is that the strategy that looks best on the naturally missing rows?

## Practical problem
Automated ECG measurement sometimes fails: an unmeasurable PR interval, or a noisy lead. A model trained on complete measurements may then behave unpredictably.

## Limitation in the strongest relevant work
- **P0001** (Discussion): reports 0.34% mean missingness, handled with simple imputation. No robustness study.
- **General clinical tabular benchmarks leave the question open for low-prevalence ECG features:**
  - P0193 (§2.3.1): native missing-value handling in gradient boosting (MIA) was the best non-bagged strategy across 13 health tasks, with average rank 4.3.
  - P0194 (§4.1, Table 4): mean imputation plus indicators is a safe default.
  - P0195 (§5.1): indicators harm under outcome-dependent missingness (MNAR-Y).
- **P0135** (RELAY; Abstract, Discussion): zero-filling absent leads loses 12–35 AUROC points on waveforms.
- **P0221** (Table 3, §5.2): TabPFN v2 is vulnerable to decremental features.

## Local evidence (D1, D6 row 1)
- Natural missingness is concentrated:
  - PR is missing in 476 of 4,026 rows (11.8%; the PR-only pattern has 445 rows and 18 events);
  - fpTaxis in 64 rows, rmsVar in 52, and every other column in ≤17.
- The compact 25 inputs are complete except 10 Age-only rows and 4 all-missing rows.
- 583 rows (26 events) miss at least one full input.
- **Natural support is therefore narrow.** Any lead- or block-unavailability question needs simulated masks, which are synthetic and must be labelled as such.

## Intervention, mechanism, comparison
Prespecified test-time masking scenarios are applied only to outer-evaluation rows:
- PR absent;
- each lead's st80+tamp absent, one lead at a time;
- the 40-column global block absent.

Models trained once are compared under each scenario:
- native-missing HGB (MIA);
- median+indicator GAM/LR;
- median imputation;
- iterative imputation + indicators;
- a train-time random-masking ("feature dropout") variant of HGB.

The hypothesized mechanism is that training-time exposure to missingness (native or simulated) avoids the default-path artifacts that occur when a measurement is never missing in training.

## Closest prior work and residual difference
P0193, P0194, P0195, P0207, P0240 and P0021 on missing data in clinical prediction; P0135 and P0133 on missing ECG inputs. The residual difference is vendor-derived 12-lead feature tables for OMI, with lead-structured masks. This is applying known strategies to a new structured-missingness setting. Novelty is narrow.

## Benefit and estimand
- **Primary:** degradation in pAUC (max_fpr 0.1) under each prespecified mask, relative to the same model unmasked. Fold-first, then averaged over repeats.
- **Secondary:** BCE degradation, plus behavior on the natural PR-missing stratum. That stratum has about 18 events, so it is descriptive only.

## Baselines and controls
- **Simplest credible baseline:** native-missing HGB (P0193 rank 1 without bagging).
- **Controls:**
  - the same base fits evaluated under every mask;
  - a no-mask reference;
  - a random-column mask matched to each structured mask's column count, to separate "which measurement" from "how many".
- **Equal tuning budgets** across strategies.

## Separation and coverage
SMART derivation development only, with existing 5×3 group-isolated folds. Masks are frozen before outcome computation. Whether natural external missingness is examined later is a Codex decision. It would require reading external predictors, which is outside this audit.

## Costs
One training run per strategy per cell. Masked evaluation is prediction-only.

## Observations that make it uninteresting
- Native-missing HGB is best, or tied, under every mask. That would be the expected P0193 result, i.e. no new information.
- Or degradation is negligible because correlated measurements substitute: D3 shows T-amplitude and other-morphology blocks change pAUC by at most 0.026.

## Strongest alternative explanation
Masked-scenario losses may reflect the synthetic mask mechanism (MCAR by construction) rather than real failure modes. P0195 shows that the mechanism determines which strategy wins.

## Conditional story
Developers deploying feature-based OMI models need to know how much accuracy they lose when a measurement is absent, and which simple strategy limits that loss. The likely deliverable is a reproducible robustness profile, not a new algorithm.

## Feasibility facts
| Item | Status |
|---|---|
| Data | Present |
| Endpoint | Verified |
| Natural missingness | Present but narrow (mainly PR) |
| Lead-level unavailability | Absent in data; synthetic only |
| Compute | Forecast small (HGB, GAM) |
| Comparators | sklearn |
| Independent validation | Limited |

**Flags:** endpoint is fine. Novelty is weak, and the realism of simulated missingness is unresolved.

## R05 closeout additions (2026-11-27)

**Four distinct questions, kept separate:**

1. **Natural missingness in this release.**
   - Observed. Compact-input missingness is sparse: 14 rows, of which 4 are all-missing.
   - Full-input missingness is mainly PR: 476 rows, with 445 PR-only rows holding 18 events.
2. **Artificial masking.**
   - These are simulated MCAR masks.
   - They establish model behaviour under that mechanism only. They do not establish a real acquisition-failure rate.
3. **Absent feature blocks.** For example, the 40-column remainder block, which is a released-column construct.
4. **Missing leads.** Lead-wise st80/tamp masks approximate unavailable leads. However, the release's other measurements are derived from all 12 leads, so a masked-lead model is not a true reduced-lead model. That bridge is missing, and device portability cannot be established.

**What would make a mask scientifically meaningful.** Documented evidence that the masked measurement actually fails in practice, such as reported failure modes of vendor PR measurement or lead-off events. No inspected source supplies that for this release, so this remains **unresolved**.

**Competing baseline.** Native-missing HGB (P0193 rank 1). The procedure must add more than ordinary missing-value handling, i.e. beat both H-native and H-median+ind.

**First decisive comparison.** H-drop vs H-median+ind, averaged over the prespecified structured masks.

**Controls.**
- Matched random-column masks.
- The no-mask S0 reference.

**Minimum result packet.**
- Per-arm, per-scenario degradation tables.
- Mask inventory.
- Natural-PR stratum support.

**Resource forecast.** Under 2 h, unverified.

**Branches.**
- **Favorable:** consistent gain for H-drop ≥ 0.01, with no S0 loss.
- **Null:** within noise.
- **Adverse:** H-drop loses on S0.
