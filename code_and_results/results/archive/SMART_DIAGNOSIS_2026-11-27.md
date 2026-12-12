# Sparse-interaction diagnosis and bounded repair comparison

Status: diagnosis completed; the separately versioned repair comparison is being implemented. No repaired-model improvement is claimed at this stage. This document will be extended with the actual repair results when available.

## Assessment

The negative v1 result is reproducible. No demonstrated data alignment, class-label, nesting, selected-pair, calibration, or metric error explains it. The main problem is an overly aggressive EBM training recipe, and there is a directly reproduced mechanism for the collapsed interactions in a smaller fitting context. Whether a repaired recipe beats either tree baseline remains an empirical question.

The earlier master prompt specified the problematic recipe. Claude followed those settings. Disabling internal row-split validation avoided one leakage risk, but removing early stopping, bagging, and smoothing while allowing only long training budgets created a poor comparison for this dataset. Group-respecting internal validation was feasible. Learning curves and effective interaction scores should have been checked before expanding that recipe into the large campaign.

This is a focused audit of the implementation, completed development artifacts, training behavior, and proposed repairs. It is not a manuscript audit, an independent clinical validation, or a venue-readiness assessment. Final external outcomes remain unopened during this diagnostic work.

## Evidence and checks

| Evidence | Work actually performed | Scope and limit |
|---|---|---|
| v1 data/split/model artifacts | Separate read-only reviewer rescored all354 development models on their original prescribed evaluation rows | Raw predictions matched exactly; five metrics matched within2.22e-16 |
| Original full74 vectors and saved partitions | Recomputed exact-vector groups; checked3756 development fit row/label digests | No detected alignment/group/nesting violation; absent patient IDs still limit independence claims |
| Screening caches | Checked246 contexts,2952 subsamples, and selected-pair reconstruction | No mismatched permitted rows, group violations, or selector mismatch found |
| Sixty E1 saved models | Recomputed training and outer predictions, losses, discrimination, probability saturation, missing-bin scores and calibration behavior |15 models each for additive, FAST10,FREQ10,compactHGB; no new fits |
| Mechanism interventions |22 training-only fits on full and half training contexts | One-factor reference changes and fixed-pair round comparisons; no outer evaluation used for these probes |
| Known failed screening context | Six training-only fits; exact reproduction plus floor and separate-stage interventions | Demonstrates mechanism in the selected pre-existing failure, not every possible context |
| InterpretML0.7.8 | Inspected installed implementation and tagged native sources | Version-specific findings; no assumption that current development source matches the installed wheel |

Raw models, rows and predictions stay under ignored artifact roots. The scripts are `scripts/diagnose_smart_saved_models.py`, `scripts/diagnose_smart_mechanism.py`, and `scripts/diagnose_smart_zero_rank.py`. Receipts, full-precision aggregate diagnostics, source hashes and runtime details are in `artifacts/smart_interactions_diagnosis/2026-11-27/`.

## Findings

### D01 — Substantial overfitting under the specified recipe

Type: demonstrated training/generalization pattern; major for the claim that the evaluated EBM family is a strong comparator. Confidence: high from all15 saved models per arm.

| Arm | Mean training BCE | Mean outer raw BCE | Mean training pAUC | Mean outer pAUC |
|---|---:|---:|---:|---:|
| Additive EBM |0.04629|0.18034|0.98078|0.70974|
| Ordinary FAST10 |0.01899|0.22371|0.99975|0.71462|
| Frequency10 |0.01879|0.23385|0.99951|0.70688|
| Compact HGB |0.06881|0.13328|0.94872|0.76915|

Every inspected EBM model has worse outer than training BCE. Frequency10 fits training labels almost perfectly yet generalizes materially worse than the same-measurement HGB comparator. Its mean sigmoid slope is0.279, indicating strong shrinkage of raw logits, versus0.939 for HGB. Calibration cannot repair a ranking deficit through a monotone map.

The smallest original tuning candidate,1000rounds/two leaves, was selected15/15 times for additive EBM,14/15 for FAST10, and13/15 for Frequency10. The tested grid did not include substantially shorter training. The separate16000-round diagnostic worsened outer discrimination on average and substantially increased raw BCE. These observations support an overtraining diagnosis, but do not by themselves identify the best replacement settings.

Resolution: test shorter training and an explicitly group-safe regularized recipe using the same outer and inner partitions, with matched selector controls. Retain v1 results unchanged. A better new recipe would establish a training-recipe improvement, not retrospectively validate v1.

### D02 — Saturated main effects can eliminate legal interaction splits

Type: demonstrated algorithmic mechanism in a pre-existing failing context; major for the intended half-sample interaction-reproducibility claim. Confidence: high for the reproduced context, bounded for extrapolation.

InterpretML trains the main-effect stage before the interaction stage. FAST's two-dimensional split requires all four quadrants to satisfy sample-count and Hessian floors. The frozen Hessian floor was1e-4. In the lexicographically first previously recorded all-zero context, refitting the1000-round reference reproduced all300 zero strengths exactly.

| Controlled reference | Total training Hessian | Nonzero FAST pairs at original floor | Nonzero learned pair terms with separate4000-round pair stage |
|---|---:|---:|---:|
|1000-round mains |0.00030251|0|0|
|100-round mains |15.67182|300|10|
|4000-round mains |0.00020110|0|0|

With total Hessian below4×1e-4, four disjoint quadrants cannot each meet the required floor. Holding the1000-round reference fixed and reducing only the Hessian floor to1e-8 restored300 nonzero strengths, but they were tiny: maximum approximately3.95e-8. Reducing only minimum leaf support from20 to4 did not restore any. Shortening main-effect training restored both substantial ranking signal and learned pair terms under the original floor. This distinguishes saturation from an insufficient sample-count floor in this context.

This is not an endorsement of lowering the Hessian floor in the production recipe. A numerically nonzero score on nearly exhausted residuals can simply rank noise. The proposed repair instead addresses training saturation. Separate-stage probes used the documented initial-score composition and checked numerical score reconstruction; they were not promoted to a new evaluated model family.

All90 original E3 interaction models had zero-valued pair terms, and their prediction outputs collapsed to the additive model. Their selected-name overlaps partly reflect deterministic tie-breaking. These artifacts cannot support a learned-interaction stability advantage. E1,E2 andE7 have nonzero terms and are not invalidated by this specific collapse.

Version-specific source references: [native interaction partitioning](https://github.com/interpretml/interpret/blob/v0.7.8/shared/libebm/PartitionMultiDimensionalStraight.cpp), [binary log-loss objective](https://github.com/interpretml/interpret/blob/v0.7.8/shared/libebm/compute/objectives/LogLossBinaryObjective.hpp), and [documented separate interaction fitting](https://interpret.ml/docs/python/examples/custom-interactions.html).

### D03 — Several plausible alternative explanations are insufficient

Type: ruled-out or bounded explanations, supported by targeted checks.

The full HGB uses49 additional measurements and exceeds compact HGB by about0.02207 pAUC. However, compact HGB already exceeds Frequency10 by0.06227 on the same25 measurements. Extra inputs cannot explain the main compact-model gap.

Rare missing rows also do not explain most of the evaluation gap. Among outer rows with all25 compact measurements present, Frequency10 raw BCE is about0.23246 and pAUC0.70630; compact HGB is about0.13284 and0.76900. Separate missing bins do receive large scores, reaching absolute29.61, and may influence training, but a claim that a few missing evaluation rows caused the entire deficit is contradicted by this sensitivity check.

The two-leaf setting does not disable bivariate interactions in this library version. Native multidimensional updates can split both dimensions; changing two to three leaves mainly changes the main-effect fitting in this recipe. Increasing leaf count is therefore not a justified correction for supposedly absent pair capacity. [Tagged update implementation](https://github.com/interpretml/interpret/blob/v0.7.8/shared/libebm/GenerateTermUpdate.cpp).

The frequency selector itself still lacks evidence of benefit over ordinary selection. In v1 it trails FAST10 in all three repeat means. A shared weak learner could obscure a useful selector, but it could also be that frequency aggregation discards informative sample-specific effects or adds variance. The new comparison retains mean-rank aggregation so resampling effects cannot be mistaken for a frequency-specific contribution.

### D04 — Verification weaknesses must not be reused for a changed recipe

Type: demonstrated validation/resume weaknesses; moderate for completed v1 because independent artifact checks found no corresponding data error, major for careless in-place reuse.

The original verifier counted planned screening IDs rather than independently proving every context completed. Its prediction checks included length and uniqueness but did not require equality to the prescribed evaluation row IDs. The coordinator could skip tasks marked complete without fully reconciling the current scientific identity. Structural term checks established that pair terms existed, not that they carried nonzero scores.

The actual v1 artifacts passed stricter independent row, membership, selected-pair and prediction checks. These verifier weaknesses therefore do not establish that v1 data were wrong. They do require a new immutable output root and explicit identity checks before modifying the recipe. The new runner must bind config, code, data, runtime, groups and splits; refuse mismatched resume; validate exact evaluation IDs; and report rank/term degeneracy separately from structural completeness.

## Bounded repair comparison

`configs/smart_repair_dev_v2.json` freezes two candidate training families before any new outer scores:

1. SHORT: tune25/100/250/500 rounds with two-leaf mains; use a100-round reference ranker; retain the remaining v1 settings.
2. REG: group-respecting internal validation, four bags, early stopping, smoothing, and a small bin-count/L2 grid. This is a combined standard-regularization candidate, not a single-factor causal test.

Each family includes additive EBM, ordinary FAST10, Frequency10 and same-resample MeanRank10. All eight arms use the original fivefold/three-repeat outer design, original inner/calibration partitions, and the same explicit calibration formula. That gives120 development cells,1920 final-learner fitting calls and at most2730 screening fits. Existing compact/full HGB predictions are reused only after exact identity and evaluation-row checks.

REG's explicit bag masks hold out approximately one sixth of the current fitting rows, with original duplicate groups kept together. Pair selection uses the entire permitted fitting partition, including those eventual internal bag-validation rows. Those bag scores are an optimization heuristic and are not independent evaluation of the whole selection procedure; the separate outer evaluation remains excluded. Four bags also make4650 estimator fitting calls more expensive than4650 single-bag fits. Internal bag counts and actual time will be reported separately.

No external predictors, labels or v1 exports are changed. Every new result will be exploratory because the development data have already informed recipe revisions. A higher development score is useful evidence for selecting a future frozen test, but is not independent confirmation, clinical benefit, or proof of novelty. No manuscript drafting is assigned.

## Coverage and limits

Data/class alignment, exact grouping, split nesting, calibration construction, prediction reproduction, metric arithmetic, selector reconstruction, training adequacy, pair degeneracy, and comparator-input differences were checked. No material implementation mismatch was found in those executed v1 paths. The zero-rank mechanism was experimentally reproduced in a deliberately chosen existing failure, not exhaustively refitted across every failed context.

True patient/site independence cannot be reconstructed from unavailable identifiers. The source outcome is used as released rather than independently clinically adjudicated. The BI-1 external-preview caveat remains unchanged. External performance, uncertainty, clinical deployment, novelty of any eventual repaired procedure, and manuscript readiness have not been established by this diagnostic work.
