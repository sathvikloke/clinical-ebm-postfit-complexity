# SMART v4: completed external analysis and contribution decision

Analysis owner: Codex. Local date: November 29, 2026; analysis timestamps use UTC November 30. This is an evidence and interpretation report, not a manuscript. All model implementation, training, scoring and mechanistic execution were completed by Claude before this analysis. Codex evaluated the frozen prediction exports without model loading, fitting, scoring, recalibration or threshold changes.

## Decision

The primary superiority claim is **inconclusive**. The adaptive full-input native EBM has standardized external pAUC **0.761128**, versus **0.759514** for the frozen historical HGB4_F comparator: mean paired difference **+0.001614**, with a 95% paired cluster bootstrap interval **[-0.010781, +0.014155]**. All 10,000 draws were defined. This is a small favorable point estimate; it is not evidence of a reliable improvement, equivalence or noninferiority. Only repeat 2027 favors the candidate on this metric; repeat-specific differences are +0.008113, -0.002307 and -0.000962.

The completed work supports a bounded application-methods evaluation: models with main and pairwise terms achieve numerically close discrimination, but added interactions have no established external advantage, selected pairs are unstable, and threshold transport changes the sensitivity/false-positive trade-off. It does not establish a new generic algorithm, improved clinical outcomes, clinically acceptable performance preservation, or stable physiological explanations.

The finite v4 evidence matrix is complete. No further model search on this opened external release is recommended. Manuscript drafting remains deferred. Venue choice should follow this evidence and the eventual contribution scope.

## Why this question matters

The source study concerns OMI detection in patients presenting with chest pain after excluding confirmed prehospital STEMI and other specified conditions. Its external release pools two geographic cohorts from the same programme. The clinical motivation is identifying coronary occlusion that is not already recognized by the conventional STEMI presentation. The released 74-column input combines machine-stamped age and ECG measurements; this project is not an at-home-device study. [Original SMART study, Nature Medicine 2023](https://www.nature.com/articles/s41591-023-02396-3).

Our computational question is whether restricting a predictor to main effects and a limited set of pairwise terms gives useful external discrimination and inspectable structure, and whether the selected structure is reproducible. Clinicians and developers would need to distinguish a good risk score from a trustworthy explanation and a transferable operating threshold. The completed results directly examine those distinctions. They cannot show that using this model improves treatment timing or outcomes.

## Frozen design and numerical integrity

- Source execution: `580478a`; Codex analysis code before outcome opening: `a18f2cd`.
- Source F2 SHA256: `b6cb00ff32d832d43fd4823040e79b9503b5ad79a0e1c64f30766e4a790ce445`.
- Analysis contract SHA256: `f1137b15014072572802cae2877cdb7e245d7cf04d75da773b216b1feff58719`.
- Analysis freeze SHA256: `e22b41d944218ae2e49a5a885e086cd14b4075d9a84f6a69f39ace37315b3fec`.
- The exclusive outcome-opening receipt was written at **2026-11-30 00:09:53.887584 UTC**, before parsing the outcome column. Prior BI-1 preview uncertainty and v1 external-predictor access remain disclosed; this is not a wholly untouched-source claim.
- All 24 exports retain their original row order, models, calibration and cutoff decisions. Intake authenticated 917 indexed artifacts and the source/export hash chain. The A1 checker review is recorded separately; no old coordinator was rerun.
- There are **3,287 released records, 209 OMI events and 3,078 nonevents**. No exact full-feature cross-derivation overlaps or within-external duplicate vectors were found. True patient/site identifiers are unavailable; unique predictor vectors do not prove patient independence.
- The estimand is the arithmetic mean of the three matched fitted-repeat metric differences, never an ensemble or a best-repeat result. Repeats are not three independent clinical samples.
- 10,000 shared stratified whole-cluster bootstrap draws, seed 2026112901, positive/negative/mixed strata, first-appearance cluster ordering, percentile linear quantiles. Intervals condition on these fitted procedures and this released cohort. They exclude development-selection and full training-process uncertainty.
- All 51 synthetic tests passed. All 816 numerical point/bootstrap reference checks passed; maximum absolute discrepancy from sklearn was **5.28e-16**. Undefined draws are retained rather than replaced.
- Output coverage: 1,680 per-repeat metric rows, 560 mean metric rows, 3,080 contrast rows, 1,120 policy rows, 240 reliability-bin rows and nine population-support rows. Identical masks have explicit aliases. Patient-level arrays remain local and ignored by Git.

## Complete model comparison

All numbers below average separately evaluated fitted repeats. Higher pAUC/AP/AUROC is favorable; lower BCE/Brier is favorable. pAUC is McClish-standardized over FPR at most 0.10; it is not sensitivity at one threshold.

| Model | pAUC | AP | AUROC | BCE | Brier |
|---|---:|---:|---:|---:|---:|
| NAT_F_ADAPT | 0.761128 | 0.495912 | 0.897631 | 0.158561 | 0.043668 |
| HGB4_F | 0.759514 | 0.494719 | 0.898283 | 0.158198 | 0.043776 |
| HGB24_F | 0.763671 | 0.499948 | 0.896666 | 0.158029 | 0.043352 |
| ADD_F | 0.759922 | 0.497410 | 0.898072 | 0.157949 | 0.043357 |
| NAT_F_K10_B16 | 0.761526 | 0.503736 | 0.897694 | 0.156452 | 0.042853 |
| NAT_C_ADAPT | 0.747696 | 0.470279 | 0.876525 | 0.162650 | 0.043854 |
| HGB4_C | 0.753391 | 0.479036 | 0.875552 | 0.164199 | 0.044424 |
| HGB24_C | 0.756990 | 0.482994 | 0.877382 | 0.163315 | 0.044212 |

F denotes all 74 released fields; C denotes the frozen 25-field compact input. Both include measurements from all twelve ECG leads. HGB4 and HGB24 distinguish the four-candidate historical and expanded 24-candidate development searches. ADD_F has main effects only. NAT_F_ADAPT selects native EBM settings using development data; NAT_F_K10_B16 is the frozen ten-pair/sixteen-bin secondary. It was not selected using these external outcomes.

The adaptive primary is numerically below HGB24_F in pAUC and AP. Against ADD_F, its pAUC difference is only +0.001206; AP, AUROC, BCE and Brier are all slightly unfavorable. The fixed ten-pair secondary has favorable point estimates on pAUC, AP, BCE and Brier versus HGB4_F, but every one of those paired intervals includes zero. It must not replace the original primary after outcome inspection.

| Candidate minus comparator | pAUC difference | 95% interval |
|---|---:|---:|
| NAT_F_ADAPT minus HGB4_F | +0.001614 | [-0.010781, +0.014155] |
| NAT_F_ADAPT minus HGB24_F | -0.002542 | [-0.015183, +0.009857] |
| NAT_F_ADAPT minus ADD_F | +0.001206 | [-0.008849, +0.011215] |
| NAT_F_K10_B16 minus HGB4_F | +0.002012 | [-0.010599, +0.014776] |
| NAT_F_K10_B16 minus ADD_F | +0.001604 | [-0.007793, +0.011045] |
| NAT_F_ADAPT minus NAT_F_K10_B16 | -0.000398 | [-0.006622, +0.005772] |
| NAT_F_ADAPT minus NAT_C_ADAPT | +0.013432 | [-0.004815, +0.031574] |
| NAT_C_ADAPT minus HGB4_C | -0.005694 | [-0.016852, +0.006020] |
| NAT_C_ADAPT minus HGB24_C | -0.009294 | [-0.019847, +0.001338] |
| HGB24_F minus HGB4_F | +0.004157 | [+0.000325, +0.008018] |
| HGB24_C minus HGB4_C | +0.003599 | [+0.000333, +0.007080] |

Only the first row is the predeclared primary hypothesis. All other intervals are descriptive and unadjusted for multiplicity. Expanded HGB searches show positive pAUC intervals against their historical controls in both input sets; this is a secondary observation, not a new primary success. Adaptive full versus compact AUROC has a descriptive difference +0.021106 [0.002783, 0.039761], while its pAUC interval crosses zero. Adaptive versus fixed ten-pair Brier is worse by +0.000815 [0.000123, 0.001556]. These observations cannot be selectively substituted for the principal result.

All raw and calibrated outcomes, all five metrics, all fitted repeats, and every predeclared contrast are retained in the linked aggregate tables. The evidence figure shows all eleven calibrated pAUC comparisons with their intervals.

## Frozen operating thresholds and clinical trade-offs

Every cutoff was chosen in training out-of-fold predictions to target 90% specificity. No external threshold was selected. Achieved external specificity differs substantially; comparisons below are at each model's own frozen cutoff, not a matched external specificity.

| Model | Sensitivity | Specificity | PPV | NPV | Flagged |
|---|---:|---:|---:|---:|---:|
| NAT_F_ADAPT | 74.16% | 89.34% | 32.17% | 98.07% | 14.69% |
| HGB4_F | 77.67% | 85.55% | 27.07% | 98.26% | 18.47% |
| HGB24_F | 78.47% | 84.37% | 25.52% | 98.30% | 19.62% |
| ADD_F | 71.61% | 91.04% | 35.19% | 97.93% | 12.94% |
| NAT_F_K10_B16 | 72.41% | 90.12% | 33.31% | 97.97% | 13.85% |
| NAT_C_ADAPT | 72.73% | 87.03% | 27.62% | 97.92% | 16.77% |
| HGB4_C | 74.00% | 86.52% | 27.15% | 98.00% | 17.33% |
| HGB24_C | 74.64% | 86.28% | 26.98% | 98.04% | 17.59% |

Compared with HGB4_F, NAT_F_ADAPT flags about 3.77 percentage points fewer records but has about 3.51 percentage points lower sensitivity. Across the three fitted models this corresponds to an average of 124 fewer flags and 7.33 more missed OMI cases in the same 3,287-record sample; these are averages across alternative fitted models, not additional patients or a deployed ensemble. The candidate misses 51, 58 and 53 of 209 OMI events; HGB4_F misses 50, 46 and 44. These trade-offs do not establish clinical net benefit, safety, reduced care needs or superiority at a matched workload.

ADD_F reaches about 91.0% specificity with 71.6% sensitivity. Its numerically competitive discrimination and greater half-sample prediction stability weaken the case that explicit interactions are necessary in this release. Clinical acceptability would require a separately justified operating criterion; it cannot be inferred from high NPV in a low-prevalence sample.

## Support, subgroups and sensitivity checks

The released age field below 65 has 2,075 records/140 events; at least 65 has 1,212/69. Full-input complete cases contain 2,639/186; records missing at least one full-input field contain 648/23. The missing-feature subgroup meets the frozen minimum of 20 events but its uncertainty is wide. There are no missing-age records and no missing compact-input records; their empty subgroup metrics are undefined, not zero.

Primary pAUC differences by subgroup are -0.000071 [-0.014083, 0.014346] below age 65, +0.003450 [-0.020644, 0.028277] at least 65, -0.002051 [-0.015434, 0.011134] for full complete cases, and +0.004516 [-0.038350, 0.046781] for full missing cases. These are descriptive; they do not establish subgroup superiority or fairness. Excluding exact derivation overlaps changes no rows, so the sensitivity result is explicitly identical to the primary rather than an independent replication.

## Structure, cost and source limitations

The fixed-recipe complementary-half study finds mean native k10/k50 selected-pair Jaccard of **0.0070/0.0263** and calibrated-prediction Spearman correlation **0.622/0.632**, compared with **0.723** for the main-effects ADD_F control. These overlapping development partitions provide descriptive stability evidence, not fifteen independent datasets, and they do not directly estimate stability of every final adaptive setting. The pair recipes were all nonempty; this is not an all-zero-selector artifact.

The adaptive final models have 74 main terms plus 10/50/50 pair terms. Their serialized payloads are approximately 0.50/1.36/3.52 MB, compared with HGB4_F 0.12/0.12/0.20 MB; packaging differs. Warm calibrated single-record inference medians are 312/423/415 microseconds versus 525/528/500 microseconds in this one-machine benchmark. Feature extraction, loading and clinical-system overhead are excluded, and the machine had background load. Smaller storage or general deployment efficiency is not demonstrated.

GA2M, FAST and native EBM pair selection are existing algorithms. This work does not invent them. The frozen fitted terms are unpurified; their allocation between main and interaction effects is not a unique physiological decomposition. In the feature audit, 29 columns are partly documented, four conflicting and 41 unresolved; no released-column units are verified. This prevents a validated waveform-to-feature reimplementation, voltage-threshold interpretation, vendor-independence claim or a claim of clinically validated explanations. Source review: `smart_validation_v4/tables/source_evidence/SOURCE_EVIDENCE.md` and its twelve-source ledger.

Two reporting defects in historical documentation remain disclosed without altering frozen evidence: the blanket statement that all v4 interaction bins are 16 applies only to fixed/stability recipes; the final adaptive r2029 uses 32. A historical nearest-neighbor literature pointer to P0254 refers to an unrelated FAST segmentation paper, so it cannot support interaction-selection novelty. The relevant GA2M/FAST primary sources are separately identified in the new source-evidence ledger.

## Contribution assessment and next boundary

**Supported:** a reproducible application-methods evaluation that separates ranking, probability quality, operating-threshold transport, model structure, and stability on an important clinical prediction task; numerically close external discrimination with explicit uncertainty; low pair-selection reproducibility under the specified half-sample perturbation; measured local runtime/storage trade-offs.

**Not established:** reliable predictive superiority, noninferiority/equivalence, unique new methodology, dependable physiological interactions, prospective clinical benefit or readiness for clinical use. The small favorable primary point estimate is retained and recognized, but it cannot carry a strong improvement claim.

My assessment is that there is a coherent, modest evaluation story: **Does an inspectable additive-interaction representation offer a demonstrable benefit for OMI risk prediction, and how reproducible are the structures it exposes?** The answer in this release is numerically close ranking with uncertain incremental benefit and unstable selected pairs. This is more defensible as a rigorous application/evaluation methods contribution than as an improved diagnostic algorithm. Its distinctness from prior work still requires careful comparison; a completed experiment package alone does not ensure publication.

No additional v4 model fits, threshold changes, selector searches or external rescoring are justified by these results. To make a stronger new predictive claim, a future study needs an independently specified intervention and a genuinely independent compatible evaluation cohort or new prospective holdout. The already opened release cannot become fresh confirmation after retuning. A new study must document its exploratory status and reuse, and preserve the present results. No such training assignment is silently launched here. Independent numerical review is complete; no further computation is required to close this specified evidence matrix. It does not require another large Claude computation prompt.

The user requested earlier venues. Verified logistical alternatives include EMBC (January 24, 2027), CHIL (February 3), AIME (abstract January 31/paper February 7) and Computing in Cardiology (abstract April 15); an ICLR workshop remains conditional on an actual accepted workshop CFP. See `../research/ECG_VENUE_OPTIONS_2026-11-29.md`. These dates did not change the analysis or conclusion. BIBM is no longer the sole planning assumption, and a journal target must not drive further experiments.

## Evidence pointers

- [Primary result](smart_validation_analysis_v4/primary_result.json)
- [Every contrast](smart_validation_analysis_v4/tables/contrasts.csv)
- [Model means](smart_validation_analysis_v4/tables/metrics_mean.csv)
- [Per-repeat results](smart_validation_analysis_v4/tables/metrics_per_repeat.csv)
- [Frozen policies](smart_validation_analysis_v4/tables/policies.csv)
- [Population support](smart_validation_analysis_v4/tables/support.csv)
- [Calibration bins](smart_validation_analysis_v4/tables/reliability.csv)
- [Numerical reference checks](smart_validation_analysis_v4/verification/reference_checks.json)
- [Pre-outcome intake and A1 review](SMART_V4_ANALYSIS_INTAKE_REVIEW_2026-11-29.md)
- [All pAUC comparisons figure](smart_validation_analysis_v4/figures/external_pauc_comparisons.png)

[Independent numerical review](SMART_V4_ANALYSIS_NUMERICAL_REVIEW_2026-11-29.md): PASS, 22,072 checks, zero discrepancies. It recomputed all 6,440 reported interval rows, all point metrics and policy arithmetic, regenerated all 10,000 weight draws, and checked five additional draws against sklearn for the six primary fitted models across all five unique supported populations. It did not independently recompute every bootstrap metric from individual predictions. This report does not certify that every possible scientific bias has been excluded.

A separate read-only interpretation review found no material overclaim or numerical inconsistency, checked 113 displayed table values against aggregate CSVs, and verified threshold trade-off arithmetic and the stability qualifications. This was distinct from the numerical reviewer; it did not repeat the outcome-row analysis.
