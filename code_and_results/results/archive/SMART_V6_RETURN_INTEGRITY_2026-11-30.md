# SMART v6 return — independent package integrity evidence

**Package-integrity result: PASS. Reporting result: one provenance wording defect.** This Codex check found no missing or changed indexed payload and no mismatch in the prescribed counts. It does not make a scientific contribution decision.

The check ran on November 30, 2026 in America/Chicago; its machine timestamp is `2026-12-01T05:39:27.108224+00:00`. Scope followed the repository's active v6 assignment and the parent's read-only instruction. No models were deserialized, trained, or invoked; no legacy verification or producer package routine was imported or run. Only saved bytes and JSON/CSV/Parquet records were read. The two new outputs are this report and the separately authorized machine receipt.

## Deterministic evidence and closure

The machine receipt is `artifacts/smart_recipe_analysis/v6/verification/source_integrity_independent.json`, SHA-256 `b5fac5a2574229f7679d616a6450773d3d9f9b3a9bbef3c02f6932396c4a9353`. It records **3,976 mechanical assertions, 0 failures, command exit code 0**, actual and expected hashes, per-check outcomes, independently counted totals, and the process snapshot. This is rank-2 deterministic evidence about rank-1 frozen artifacts, not a repetition of the producer's prose. The assertion count includes related checks and should not be read as a count of independent scientific validation experiments.

| Bound artifact | Recomputed SHA-256 |
|---|---|
| ARTIFACT_INDEX.json | `b83dd26cbe1ab8e0e5b291fecb9c25694e6d7e30af6bfd7dae739116186e8353` |
| freezes/F0.json | `188f4799abd40025e32be802c5645ca91d560dceca83da218ebffc1daaa0ccb8` |
| freezes/F0_AMENDMENT_A1.json | `90cadf695f32cfffd196d3203cbf0b2fd4fb09926afedaf6b8231b833a740910` |
| freezes/F2.json | `37ae657661dafefd4e25aa90c4994612dc77e5db55f8f844b21d779df40f1469` |
| completion.json | `1789f4aed57b45e331b99e60535144ecb5f5304f17aaa8ccaf48b1a54769d8e6` |
| CODEX_RETURN.md | `e0aef7eb3d972ef86752aa488658c119493b87680307c60809ba654ff99b6c48` |

All **774 index entries** have unique paths, exist, and match both recorded SHA-256 and byte length; indexed bytes total **81,393,408**. Eleven additional files are exactly covered by the index's named exclusions. No unexplained extra payload was found. These exclusions implement the acyclic packaging scheme and include the index itself, F2, completion, return, post-closure receipts, run state and locks.

Eight directly checked closure links bind F2 to the index, F0 and A1, A1 to F0, and completion to F2, the private return, and both post-closure receipts. The final-packaging receipt binds the actual F2 and completion bytes. All 11 tracked receipt copies and 17 corresponding aggregate/lane-B copies match the private package; the tracked execution return matches `CODEX_RETURN.md`.

The effective source check matches **32 source files**, applying only the recorded A1 checker amendment. The original checker hash in F0 agrees with A1's `from`, and the current checker agrees with its `to` and the post-closure checker receipts. All **6 configuration hashes, 6 data/master hashes, 6 intake hashes, 25 library-file hashes**, and the synthetic-test receipt hash match. The immutable config and master hashes are respectively `571784e17b68e5de3de19e459be9ca9d99a27de59a00c47e331c5d35c8cc3a70` and `55cdc1ee1ae3e851fd56e16b9487d58f77fc8fdacb8659012b4ef1be7c69ffb9`.

The v5 F2 hash matches v6's recorded dependency and binds its own artifact index. An earlier command in this check also hashed all **1,705 historical files** in the sealed preservation baseline with zero mismatches. Its overall exit status was 1 because of verifier path assumptions described below; the individual preservation hash comparisons all passed. That history-wide scan was not repeated after the parent requested a narrower remaining scope.

## Counts independently recovered

Expected identity sets were constructed from the frozen config's repeat/fold/half grid and explicit reuse lists. Observed sets came from fit-event records, saved completion receipts, context freezes, prediction payloads and aggregate-table keys. The expected graph and completion counts were then compared with those independently reconstructed sets.

| Unit | Expected | Directly observed |
|---|---:|---:|
| New EBM identities / starts / completions | 51 / 51 / 51 | 51 / 51 / 51 |
| New parents / calibration clones | 12 / 39 | 12 / 39 |
| EBM internal bag instances | 204 | 204 |
| New sigmoid identities / starts / completions | 260 / 260 / 260 | 260 / 260 / 260 |
| New meta / final sigmoid identities | 195 / 65 | 195 / 65 |
| Accepted tasks | 96 | 96 |
| Contexts, full + half | 45, 15 + 30 | 45, 15 + 30 |
| Profiles, new + reused | 225, 65 + 160 | 225, 65 + 160 |
| Reused sigmoid records | 640 | 640 |
| Logical arm cells | 270 | 270 |
| Selector records | 45 | 45 |
| Reused control cells | 90 | 90 |

The event file contains **622 records**, exactly one start and one completion for each of 311 permitted fit identities. Event UUIDs are unique; every attempt pairs a start and completion for the same identity. There are no failed or unknown event kinds and no unexpected fit identities in this saved ledger. All 51 EBM completion receipts are accepted, link to completed EBM attempts, and authenticate their saved model/trace/check payload bytes without model loading.

All 45 contexts contain exactly the five required RAW/common profile keys, four declared arm aliases, four sigmoid roles per profile, and aligned row keys. Saved predictions have no duplicate `(profile_key, row_index)` keys and contain finite probabilities within [0, 1]. They contain **181,170 profile-row occurrences** and the matching label payloads contain **36,234 context-row occurrences**; these repeated occurrences are not unique participants. Every profile covers the corresponding context's saved row set, and each context's row count matches its source manifest. Freeze modification time precedes or equals prediction modification time in all 45 contexts; this is an observed file-time ordering, not proof of the producer's data-access history.

The 32 reused contexts' selected five-profile prediction arrays equal the corresponding sealed v5 arrays exactly after key sorting. The saved profile metrics provide 2,250 keyed rows; arm metrics provide 2,700 unique keyed rows for the 270 cells. All 45 selector-table choices agree with their saved scoring freezes. This check did not independently recompute selector mathematics or performance metrics.

The control inventory contains exactly ADD_F and HGB4_F for every context. All 90 prediction and result hashes match. Seventy-five controls have matching completion hashes. The other 15 full-lane HGB controls explicitly use `v3 bridge V1_F_HGB_NATIVE + v1 state task` receipts; the referenced bridge and state files exist and are among the separately authenticated historical artifacts. Their null `completion_path` fields are part of the recorded schema, not missing v6 completion receipts.

## Reporting defect and scope limits

**D1 — launch commit wording differs from the sealed intake.** The execution return calls `b7e6506` the launch HEAD. The hash-bound intake records `2ef3d13722107cf28c2b50185d0a887172ba8377`. Repository history places `2ef3d13` after `b7e6506`; the intake also records the untracked new v6 implementation at launch. The actual effective source hashes pass, so this is a provenance reporting defect, not evidence of an artifact-integrity failure. Use the sealed intake and frozen source hashes for subsequent provenance, and preserve the original return unchanged.

The producer's 314-check result, historical independent checker's 1,297-check result, and nine post-closure corruption cases remain authenticated receipts. This task does not claim to have rerun those routines or independently reproduced model fitting, metrics, clipping, calibration stationarity, or corruption detection. Hash equality verifies the preserved bytes against the recorded freezes; it cannot establish the truth of all producer statements, especially external-data non-access. These distinctions do not transfer final statistical or clinical interpretation to this report.

The local process snapshot returned exit code 0: no recorded coordinator/worker PID remains live, no v6 training command was observed, and both recorded coordinator sessions ended with `complete`. No process was terminated. This is a point-in-time observation.

## Verification corrections retained

The first hash command (`cb8c07`, exit 1) looked only inside the local venv for three sklearn library files and used a basename lookup for `completion.json`, which found 52 candidates. The actual interpreter resolves sklearn through `/opt/anaconda3`; all three resolved files match the frozen hashes. Explicit receipt paths resolve the completion ambiguity. A subsequent counter command (`6b45eb`, exit 1) stopped on the 15 intentionally null inherited-control completion paths. The final checker uses their explicit bridge schema. These were defects in this checker's initial assumptions; they are preserved in the machine receipt and were not reclassified as producer failures. The corrected final command (`806ddc`) completed with exit code 0.
