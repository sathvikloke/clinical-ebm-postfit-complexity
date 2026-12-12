# Literature reconciliation (R03)

Recomputed mechanically by `src/ecg_contribution_audit/literature.py` at 2026-11-27T02:51:30.185580Z. Source: `merge_summary.json`.

## Denominators (distinct; do not conflate)

### Search pool and screening

| Quantity | Count | Notes |
|---|---|---|
| Discovered pool | 1,414 | 549 from round one; 695 new citation-chained candidates from round two; 170 new from round three |
| Screened (title/abstract) | 600 | the cap: R1 222 + R1b 18 + R2 200 + R3 160 |
| Seed papers | 10 | added without screening |

### Registry and eligibility

| Quantity | Count | Notes |
|---|---|---|
| Registry rows (works assigned a paper ID) | 270 | |
| Eligibility | {'PRIMARY_ELIGIBLE': 261, 'SUPPORT_REGISTRY': 9} | after full-text reclassification |
| Duplicate versions | 1 | P0010 is the same work as P0182 (DOI 10.1016/j.jelectrocard.2026.154453), counted once as P0182 |

### Reading states and counted extractions

| Quantity | Count | Notes |
|---|---|---|
| Reading states | {'ABSTRACT_ONLY': 50, 'DISCOVERED': 7, 'FULLTEXT_EXTRACTED': 139, 'FULLTEXT_EXTRACTION_CHECKED': 70, 'FULLTEXT_RETRIEVED_NOT_EXTRACTED': 4} | see state groups below |
| **Counted primary full-text extractions** | **207** | rule below |
| Counted papers with second-reader claim checks | 68 | |

The reading states group as follows:
- 209 records were full-text extracted (139 FULLTEXT_EXTRACTED plus 70 FULLTEXT_EXTRACTION_CHECKED).
- Of those 209, 2 are support-registry papers that were checked (P0039, P0110), and 207 are primary eligible.
- 4 records are FULLTEXT_RETRIEVED_NOT_EXTRACTED: support papers only partly read.
- 57 records (50 ABSTRACT_ONLY plus 7 DISCOVERED) were not counted because of access blocks or missing abstracts.

The counting rule: an unduplicated PRIMARY_ELIGIBLE paper in FULLTEXT_EXTRACTED or FULLTEXT_EXTRACTION_CHECKED, with non-empty question, methods, results and author-limitations fields, each with a pointer.

### Detailed cards

| Quantity | Count | Notes |
|---|---|---|
| Detailed cards | 50 | 48 attached to counted papers; 2 to support-registry papers (P0039, P0110) |

**The original 200-paper criterion is met numerically (207), under the unchanged definition.** It is not a claim that 207 independent studies validate any method. Many works share cohorts; see the contradiction log entries X10–X12.

## Depth and relevance flags

**Counted papers by screening priority:** {'seed': 9, '1': 31, '2': 63, '3': 104}. A screening priority of 3 means marginal but eligible relevance: often a cross-domain method that maps to a candidate problem, rather than OMI-specific work. These papers are kept, not discarded, and their relevance field gives the reason.

**Counted papers without an explicit author-stated limitations section: 16.** These are P0015, P0085, P0095, P0096, P0140, P0167, P0177, P0179, P0182, P0208, P0216, P0219, P0220, P0222, P0233, P0238. Each records "none stated" or the nearest author caveat, with a pointer to the Discussion or Conclusion that was inspected. Limitations were not invented. Reviewer-inferred limitations are kept in a separate field.

**Counted papers by family:** {'F1_omi_acs_ecg': 37, 'F2_representation_feature_selection': 17, 'F5_label_efficiency_pretraining': 47, 'F3_calibration_selective': 28, 'F6_auxiliary_privileged_label_noise': 12, 'F4_missing_corrupted': 25, 'F7_interpretable_additive': 21, 'F8_evaluation_transport_datasets': 20}

**Counted papers by round:** {'seed': 9, '1': 58, '2': 58, '3': 74, '1b': 8}

## Second-reader checks

The checks were run by separate agent instances of the same model family. This is not an independent expert panel.

| Item | Value |
|---|---|
| Targets | all 50 detailed-card records except P0106, plus a deterministic sample of 20 counted non-card papers (`checks/sample20.json`; sha256-ordered) |
| Check records | 70 (K1 26, K2 23, K3 21) |
| Records that are support registry | 2 (P0039, P0110) |
| Checked counted papers | 68 |
| Record-level verdicts | {'CHECK_PASS': 46, 'CHECK_PASS_WITH_CORRECTIONS': 24}; no CHECK_FAIL |

**P0106** is among the closest-40 shortlist from round two. It was never retrieved: ScienceDirect returned 403 and there is no Europe PMC record. Its state is DISCOVERED and it has no card and no check record. It is not counted. No check record exists for an unavailable paper.

**Claim-level detail** (a record-level PASS does not erase these). Of 681 claims checked:

| Verdict | Count |
|---|---|
| CONFIRMED | 629 |
| CORRECTED | 29 |
| OVERSTATED | 11 |
| POINTER_WRONG | 9 |
| NOT_CHECKABLE_LOCALLY | 2 (P0001 code-derived notebook claims) |
| NOT_FOUND | 1 |

All 52 non-confirmed claims are listed, with their downstream file usage, in `checks/claim_level_nonconfirmed.json`. Corrections that affect a downstream statement are in `../verification/CORRECTION_LEDGER.md`. The other corrections are recorded only in the check files: the merged extraction text is not rewritten, and the check file is authoritative where they differ.

## Systematic error repair (absence claims)

The checkers found that absence statements ("not reported", "not stated" and similar) were unreliable. A bounded repair checked every such claim in the counted extractions against the stored full text (`checks/R1_absence_repair.jsonl`, `checks/R2_absence_repair.jsonl`). Of 158 claims, 130 were ABSENCE_CONFIRMED, 27 were ABSENCE_WRONG (the information was present) and 1 was READER_SCOPE.

**Reading rule for Codex:** treat any absence statement in `extractions.jsonl` as superseded by the repair file for that `paper_id` and `field_path`. "Not located in the inspected sections" never means the paper did not consider it.

**Substantive repairs that change a downstream fact:**
- P0004 uses the ECG-SMART-NET test set from the same programme's development data (contradiction log X12).
- P0192's evaluated models were untuned (C1 updated).
- P0099 counts are at contact level.
- P0032 LightGBM tuning is described.
- P0027 tuning is described.

## Fetch index

`fulltext/index.jsonl` holds 25 junk lines from reader quoting mistakes; each has `ok:false` and a malformed paper_id. They are retained in the raw file. The cleaned copy is `fulltext/index_clean.jsonl`. Full texts total 15,713,992 bytes, are stored locally and are git-ignored.

## Not done and why

- 50 ABSTRACT_ONLY papers and 7 DISCOVERED papers failed every legitimate route: publisher 403, closed access, or Europe PMC errors. Three routes were tried per paper at most, with no User-Agent spoofing. Priority-1 blocked papers: P0014, P0025, P0106. P0010 was resolved through its duplicate P0182.
- Supplements were rarely opened (`supplement_access` mostly `none`).
- Figure images were mostly not inspected.
