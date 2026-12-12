# Independent numerical review of v9

All five blocks completed the checks described below with exit code 0. Every one of the 7,947 logical cells, 2,013 new-profile logit sensitivities and 36 primary table rows was checked. No material numerical discrepancy was found within this coverage. This finding concerns the recorded numerical operations; it is not a blanket scientific or clinical validation.

The review was performed in a separate Codex agent context without the root agent's narrative interpretation. The reviewer wrote `scripts/verify_two_component_analysis_v9.py` and did not import the production loader, metric engine, aggregation, contrast or reporting functions. This is a separate implementation and agent context, not independent human review or independent clinical replication. sklearn remains a shared dependency for AUROC, standardized partial AUROC and AP; BCE, Brier and operating-policy arithmetic were implemented directly.

The original analysis freeze SHA256 is `b4fb2775c7ba2048db115b66fb2df2e31cfb08c40feaef7bb117cbe6652330ef`. The reviewer checked the exact config against the freeze, rehashed the frozen analysis implementation and required each block's linked `OUTCOME_OPENING.json` and completion receipt before reading its outcome arrays. The verifier does no fitting or model inference and writes only review records.

## Raw-source and central-estimate checks

Source mappings were rebuilt from the frozen prediction-reference and alias CSVs, historical alpha grids and SMART-development profile keys. Every configured context/arm identity must occur exactly once; inherited alpha choices and the Diabetes A2 alias equivalence are checked explicitly. Each consumed label, prediction, group, membership and reference file is independently rehashed against the analysis freeze.

Joins use explicit one-to-one row-key merges with complete key-universe equality. Public evaluation membership is rebuilt from frozen membership tables, SMART development from its outer-fold splits, and SMART geographic validation from the release CSV's documented row ordinal. The verifier checks cohort coverage, train/evaluation group separation, repeated label consistency and identical evaluation membership for full and complementary-half models. It does not accept equal array lengths as evidence of alignment.

All five metric values and five policy rates are recomputed for every cell. Ranking uses the original probabilities; BCE alone clips at `[1e-15, 1-1e-15]`; Brier uses original probabilities. Confusion counts, policy/cutoff equality, probability boundary counts and the eleven new profiles' stable-logit BCE sensitivity are checked. Full estimates are equal fold means; half estimates first average the two half-model metrics within each fold. These reconstructed values are compared with every saved repeat-level point array, then the three repeats are averaged equally.

## Saved-draw and uncertainty checks

The complete 10,000-draw row-weight stream is independently regenerated using sorted groups, the frozen seed and `np.add.at` multiplicity counting. Its SHA256 must match the saved stream digest in every block. This validates all weight bytes; it does not independently recompute all metric values at all 10,000 draws.

For the union of primary arms, raw metrics and policies are independently replayed at zero-based draws **17, 999 and 9999**, in every context and training amount: 1,647 logical cell/draw checks, each with all five metrics and five policies. This adds checks beyond the production engine's first three weighted draws. All 116,100,000 saved metric/policy draw entries are inspected for nonfinite values and used in the requested summary reconstructions. For every arm, metric and policy, the 10,000 saved values reconstruct repeat summaries, equal-repeat means and registered absolute contrasts. Relative BCE uses the ratio after averaging. Paired half-minus-full tables cover the five performance metrics and relative BCE; policy rates have separate full/half summaries and contrasts, not policy-rate half-minus-full rows. All primary rows, both scales and all available training amounts are explicitly required. Linear 2.5th/97.5th percentiles, the 9,900-valid-draw threshold, exact invalid-draw indices and reported direction annotations are checked.

Tolerance is absolute `1e-10`, including percent-unit quantities. Undefined-value patterns must match exactly; infinities fail verification. Missing values are never replaced or averaged away.

## Completed coverage

| Block | Raw cells | New-profile eta cells | Primary rows | Registered contrasts | Later weighted cell/draw checks | Largest absolute difference | Exit code |
|---|---:|---:|---:|---:|---:|---:|---:|
| SMART geographic | 117 | 33 | 4 | 45 | 27 | 4.44e-16 | 0 |
| CTG | 1,800 | 495 | 8 | 49 | 405 | 3.55e-15 | 0 |
| Arrhythmia | 1,800 | 495 | 8 | 49 | 405 | 3.55e-15 | 0 |
| Diabetes | 2,475 | 495 | 8 | 64 | 405 | 1.78e-15 | 0 |
| SMART development | 1,755 | 495 | 8 | 45 | 405 | 4.44e-16 | 0 |

All rows above were checked without a discrepancy exceeding tolerance. There are no nonfinite metric draw values in any block. Arrhythmia has exactly three nonfinite saved policy values: half-training `HIST_HGB4`, repeat 2029, PPV at zero-based draws 2483, 7511 and 9987. The reviewer additionally regenerated and replayed those exact draws from raw arrays: fold 0 / half 0 has weighted TP=0 and FP=0, so PPV is correctly undefined. The NaNs propagate to its overall PPV summary and four paired PPV contrasts. Each affected range retains 9,997 valid draws and exact invalid indices. There are no other nonfinite policy draws in any block.

The 13 collected analysis tables were independently compared cell by cell with concatenations of the verified block tables; their tracked exports match the collected files byte for byte. This covers 39,735 cell-metric rows, 7,947 cell-policy rows, 11,610 repeat summaries, 2,295 metric contrasts, 2,295 policy contrasts, 459 relative-BCE contrasts and 1,242 half-minus-full rows, as well as the complete primary and sensitivity tables. Identifier and metadata values were included in the collection comparison.

## Additional aggregate-table checks

Independent raw-source reconstruction matched every dataset inventory count. From the authenticated fit summary, the review checked all 8,418 raw/standardized coefficient entries, 414 coefficient-summary groups including positive/zero/negative counts, and 2,673 conditioning statistics. The largest discrepancy in these summaries was `7.11e-15`, below `1e-10`.

All 435 historical metric reproduction rows agree exactly with the historical aggregate points and with the current, independently verified block summaries. All 915 training-objective comparison rows were independently reconstructed from the frozen `mean_objective` fields; their maximum table error was `1.00e-16`. This last check validates the table's source mapping and subtraction only: the reviewer did not re-evaluate objectives on training arrays or run optimization.

## Retained verifier correction

The first SMART-geographic verifier attempt exited 1 while checking exact favorable-repeat signs from independently recalculated point values. Its central numerical checks were within tolerance, but floating-point changes at roughly machine precision can change the sign of an almost-zero difference. The verifier was corrected to reconstruct sign annotations from the saved point values **after** independently verifying those point values. The initial failure JSON and stdout are retained as `second_pass_smart_transport.verifier_attempt01.*`, together with exact, hash-verified source snapshots for both verifier versions. The correction changed only the independent verifier; no production code, scientific input or analysis result changed, and no analysis-freeze amendment was required. Exact-float direction annotations on tiny secondary contrasts should not be interpreted as substantive improvement; the numerical verification tolerance is not an equivalence margin.

## Evidence and limits

Machine-readable evidence is local under `artifacts/two_component_analysis/v9/verification/second_pass_*.json`, with stdout and an observed-exit-code command ledger in `second_pass_commands.json`. Each block receipt records the verifier SHA256, exact coverage, source-file count, category-specific maximum error, output hashes and checks performed. The final core verifier SHA256 is `3e7935d7deca848dab5469ef0633a2d4c1aa44d0161de5c95dffdd6d2ea74346`. The targeted undefined-policy replay is `second_pass_missing_draws.json`; aggregate extensions are `second_pass_package.json`, `second_pass_training_objective.json` and `second_pass_collected_tables.json`. All five completed core commands and all three aggregate-extension commands returned exit code 0. The retained initial verifier attempt returned exit code 1 as described above.

The source/method reviewer separately checks the post-F1 export repair, gen_3 lineage and broader artifact-index authentication; this numerical review does not claim to independently repeat that entire audit. Its checked arithmetic does not establish clinical validity, confirmatory statistical coverage, literature novelty or benefit to patients. It conditions on the saved models, choices and observed data. The reported numerical coverage is complete; independent recomputation of every weighted metric at every draw, new fits, model inference and clinical validation were outside this review.
