# Independent methods review of the v9 saved-prediction analysis

**Verdict: PASS for the frozen analysis methods and inspected provenance; no unresolved material methods defect found.** This is not a claim of predictive success, clinical validity, a completed numerical audit, or publication readiness. At this methods sign-off, Diabetes outcome statistics were still running; its source-key and grouping checks were complete.

Reviewed implementation: commit `2afd0ab`. Analysis freeze SHA256: `b4fb2775c7ba2048db115b66fb2df2e31cfb08c40feaef7bb117cbe6652330ef`. The governing specification is `docs/superpowers/plans/2026-12-05-codex-two-component-analysis-v9.md`, with `configs/two_component_analysis_v9.json` and section 12 of the producer master.

## Scope and independence

This review was performed by a separate Codex worker without reading the root agent's new outcome narrative, manuscript, or outcome metric tables. The worker had previously supplied interface-reuse advice and challenged the proposed analysis contract before its freeze. Independence therefore means a separate implementation/provenance assessment, not an independently conceived study, a blinded human review, or independence from the historical scientific context.

The reviewer inspected source code, frozen configurations and metadata; independently joined reference metadata; hashed files; read only row-key/group/membership columns from the evaluation sources; and checked frozen training-fit summaries. No evaluation label values or prediction-probability values were needed for these structural checks. Byte hashing of label and prediction files is distinguished from semantic outcome access. No fitting, inference, source mutation, selector change, or new outcome analysis was performed. The separate numerical reviewer supplies the direct outcome calculations and saved-draw reconstruction.

The successful independent structural/provenance/training-summary audit commands all returned exit code 0. Numerical tolerances stated below apply to the particular comparison described, not to an unperformed end-to-end numerical audit. Previously recorded prefreeze test success was inspected, not represented as this reviewer's own test execution.

## Complete comparison registry

| Block | Contexts | Arms per context | Logical cells | Defined contrast pairs |
|---|---:|---:|---:|---:|
| SMART geographic transport | 3 | 39 | 117 | 45 |
| CTG | 45 | 40 | 1,800 | 49 |
| Arrhythmia | 45 | 40 | 1,800 | 49 |
| Diabetes | 45 | 55 | 2,475 | 64 |
| SMART development | 45 | 39 | 1,755 | 45 |
| Total | 183 | — | 7,947 | 252 |

Arm names, pair definitions and contrast identifiers are unique within each block; all named comparators exist. Every applicable training amount receives the same predeclared contrast registry. All five fixed alphas appear in each required comparison family: FREE versus exact; exact versus clipped; and clipped versus historical. The original selected scalar reference and unattenuated exact reference are both primary BCE comparisons. All 15 historical v7 development contrast pairs, including `HIST_NEST_CAL_MIN` versus `HIST_LEGACY_CAL_MIN`, are retained. Diabetes original and A2 references remain separate.

Logical cells include aliases and repeated evaluations. They are not 7,947 independently fitted heads, independent hypotheses, or additional patients. There are 2,013 new heads. All source dispositions are `ACCEPTED`; the loader rejects an incomplete profile rather than silently substituting GLOBAL or constructing an unqualified partial aggregate.

Two prefreeze findings were resolved before `2afd0ab`: omission of the original v7 primary/secondary reproduction contrasts, and reporting interval bounds below the configured valid-draw threshold. Neither required an outcome-dependent revision.

## Estimand, metrics and reweighting

The implementation follows the specified hierarchy. Full training averages five outer-fold metrics equally, then three fixed repeats equally. Half training first averages the two complementary half-model metrics in each fold, then folds and repeats. Geographic transport computes one complete-cohort metric per fitted repeat and averages those three metrics. Policy rates use the same hierarchy. Neither cross-fold probability pooling nor prediction ensembling is introduced.

Absolute contrasts subtract the paired overall means. Relative BCE is `100 * (mean_candidate - mean_reference) / mean_reference`, with the same mean-then-ratio operation within each resampling draw. The half-minus-full comparisons subtract paired contrast draws, including the difference between relative-BCE effects. Comparing separate ranges is not substituted for the specified interaction contrast.

One unstratified multinomial draw samples the globally sorted group universe with replacement. Every original row inherits its group's multiplicity. That same vector is reused across methods, folds, halves, views, policies and repeats within a block. The seed is 20261205, fixed before outcome joining. Each block regenerates its own stream using this seed; no independent-stream claim, cross-block covariance calculation, or pooled endpoint inference is made. The checksum covers the complete little-endian int32 row-weight stream. The v4 outcome-stratified bootstrap helper is not used.

Ranking uses the original probabilities and exact ties. BCE alone clips probabilities to `[1e-15, 1-1e-15]`; Brier uses the original probabilities. Partial AUROC uses the historical sklearn/McClish standardization through FPR 0.10. The duplicated internal raw/calibrated fields are an adapter for the existing engine; only one scientific probability view is reported. Stable eta BCE uses `logaddexp(0, (1-2*y)*eta)` and the same hierarchy, as a separate sensitivity for the eleven new profiles. It does not replace the historical probability-based primary endpoint.

Undefined metrics propagate through ordinary means. Invalid draws are counted and not replaced. A descriptive range requires a finite point and at least 9,900 finite draws; otherwise its bounds are unavailable. Available bounds are the pointwise 2.5th and 97.5th percentiles with linear interpolation. These ranges condition on fixed models, training data, folds, choices and prior development history. They do not capture model refitting, model-selection uncertainty, all consequences of reuse of exposed outcomes, or multiplicity-controlled population inference.

## Independent source alignment and grouping checks

The following checks were implemented directly with pandas/NumPy and filesystem metadata rather than by calling the production intake or statistical engine.

| Block | Cohort records | Supplied groups | New profile key universes checked |
|---|---:|---:|---:|
| SMART geographic transport | 3,287 | 3,287 | 33 |
| CTG | 2,126 | 2,112 | 495 |
| Arrhythmia | 430 | 430 | 495 |
| Diabetes | 20,000 | 20,000 | 495 |
| SMART development | 4,026 | 4,023 | 495 |

All 2,013 new profile files have exactly the intended unique row-key universe and already match the expected order. Public cohort and label-key universes agree. Every public context preserves train/evaluation group disjointness: 45 checks per public dataset. Each repeat's five full evaluation partitions cover its cohort exactly once; both half-model evaluations equal the corresponding full evaluation partition. SMART development additionally passes 15 outer train/evaluation group-disjointness checks and 45 historical label-key-universe checks. These checks did not read label values.

The SMART transport group map preserves released row ordinals. Its frozen overlap flags report no within-external exact-vector duplicates and no exact-vector overlap with the derivation cohort. This does not establish patient identity or the absence of other dependence. Exact-vector grouping is not a substitute for verified patient/site linkage. Diabetes retains its existing one-eligible-encounter-per-patient rule based on numeric encounter ID, not a chronological first-encounter claim.

All 5,736 consumed files in the analysis freeze were independently rehashed: 195,593,036 bytes, zero mismatches. All 16 frozen analysis code files also match. Separately, 2,232 historical reference records were compared with their original v8/v7/A2 tables for prediction path, hash, cutoff, profile and selector-freeze identity; every record matches. All 3,192 inherited exact/clipped choice mappings match their frozen alpha. The A2 choice aliases are deliberately collapsed only after confirming the same original choice; its historical predictions remain distinct.

## Producer freeze and export-repair lineage

The gen_3 manifest, ACTIVE record, artifact index and completion hashes agree. F0, F1, HEAD_INDEX and the producer verification receipt match the hashes bound by that package. These lineage objects are transitively authenticated by the frozen manifest/index even where they are not individually listed among the 5,736 directly consumed analysis sources.

The post-F1 patch is retained as `freezes/EXPORT_PATCH_1.json` and matches the sealed index. Its recorded defect is an event-logging `kind` argument collision before model loading. Direct filesystem checks found 138 retained, empty first-attempt directories and 138 matching failure receipts, all reporting `TypeError: Env.event() got multiple values for argument 'kind'`; 138 second-attempt directories have scoring receipts. Four reload receipts report identical results, and 45 development-cache receipts remain present. Thus 276 scientific-attempt directories must not be reported as 276 completed parent inference passes or new model fits.

The patch records the event keyword correction and export-code authentication while preserving F1, head coefficients, cutoffs and solver code. Current source inspection is consistent with the failure occurring before `joblib.load` and component inference. The producer verification receipt reports checks of all 2,013 exported heads and probability/policy relations. This methods review checked that receipt's identity and scope; it did not rerun producer inference or independently certify every model transformation. The producer verifier itself discloses shared source readers, the prescribed cutoff helper and scipy expit/logit, so it is not a wholly separate end-to-end implementation.

## Training consistency and coefficient interpretation

Independent differences computed from the frozen fit summary confirm that FREE's smoothed training objective is no greater than each of the 915 matched exact scalar objectives. The largest FREE-minus-exact difference is `-5.48994941174108e-09`; the smallest is `-0.08840494090824441`; there are zero violations at absolute tolerance `1e-12`. This is a consistency check of saved training-objective summaries, not an independent refit, recalculation of every objective from training rows, or held-out performance result.

All 2,013 recorded heads are accepted. The maximum saved summed-gradient infinity norm is `9.930076254764758e-09`; maximum mean-objective Newton decrement squared is `4.8801772229697255e-20`. The recorded standardized-design condition numbers are finite. These optimizer diagnostics do not establish stability under new samples or model specification changes.

FREE main-component coefficients are positive in all 183 contexts. Its interaction coefficient is negative in 9/15 Arrhythmia full contexts, 21/30 Arrhythmia half contexts, and 1/30 SMART development half contexts; the other contexts have positive interaction coefficients. No scalar slope is negative. These are descriptive coefficient facts, not constraints imposed by the procedure. Arrhythmia half interaction coefficients range from `-2.688828514115666` to `10.673173367762296`, despite standardized-design condition numbers between approximately 1.445 and 2.337. A small design condition number does not prove that a fitted coefficient is stable or causally interpretable. No effective-alpha ratio or post hoc subgroup rule is warranted.

## Challenge to possible conclusions

The strongest defensible positive conclusion, if supported by the outcome tables, is that allowing one additional component coefficient improves the specified saved-parent recalibration comparison on the named block and training amount. An improvement only against GLOBAL establishes a parent-calibration comparison, not superiority to the selected scalar procedure. Separately trained additive and HGB alternatives remain a separate competitiveness question. BCE and Brier improvements alone do not isolate calibration quality from discrimination or establish clinical benefit.

The strongest negative conclusion is that extra flexibility has no established predictive advantage in the evaluated contrast, or performs worse where supported. A range containing zero is not evidence of equivalence; an adverse result is not a universal proof that component recalibration is ineffective. Full/half differences are conditional behavior of this design, not a universal learning curve or a causal sample-size theorem.

Exact-versus-clipped and clipped-versus-historical controls address representation and numerical procedure. Their outcome differences are not a causal decomposition. Strict favorable-repeat signs at floating-point precision must not be promoted to substantive wins; retain their magnitude and numerical-control context. Repeats, alphas and aliases do not provide independent replication counts.

The policy cutoff targets at least 90% specificity on the same OOF rows used to fit the head. Evaluation specificity is not guaranteed, and separately favorable sensitivity, specificity, PPV or NPV does not by itself establish clinical net benefit. PPV/NPV remain prevalence-dependent. The study provides neither prospective workflow validation nor a clinical deployment threshold.

All evaluation outcomes have prior exposure. SMART geographic and development analyses are distinct evidence blocks, not fresh confirmatory tests. CTG, Arrhythmia and Diabetes have different endpoints and cannot be counted as additional OMI validations. Original Diabetes numerical-gate failure, A2 execution qualifications, the v7 A2 half-context recovery, historical HGB24 evidence, and the distinction between HGB raw-BCE tuning and calibrated BCE must remain visible in interpretation. No exact novelty or publication-acceptance claim follows from numerical or methodological correctness.

## Disposition

No material methods repair or source change is requested. Numerical completion, independent outcome arithmetic, final interpretation and plotted-value checks remain separately required. This report supports the frozen conditional estimand and its authenticated inputs; it does not pre-approve any result direction or manuscript claim.
