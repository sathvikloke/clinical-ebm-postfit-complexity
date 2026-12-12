# Return: SMART overnight continuation (source gaps, term-identity metadata, synthetic comparator prototype)

**Status: finite work complete, early.**
- **Window:** acknowledged 2026-12-02T04:11:06Z (2026-12-01 22:11:06 America/Chicago) against an absolute deadline of 2026-12-02T13:11:06Z (07:11:06 Chicago).
- **Packaging:** finished at about 04:33Z, roughly 22 minutes of elapsed time. The remaining window is unused by design, and no busywork was added.
- **Boundaries:** clinical fits 0, clinical inference calls 0, clinical outcome reads 0, new statistical analyses 0, model pickles loaded 0. No push, emails, accounts or bypassed site challenges.
- **Reuse:** the first packet (`cb56f9e`, `d68908e`) was reused unchanged and its receipt still authenticates. Concurrent commit `a5ff946` (a delivery record) was observed and is benign.

## Source gaps (lane O1; about 18 min; screening 9 of 12 allowed, deep extraction 6 of 6)

| Gap | Result |
|---|---|
| G1 | PARTIAL. Verified secondary description (ISL Sec 6.1.3, p. 214). ESL was bot-blocked again and not bypassed; the CART 1984 origin was not retrieved, so the origin is unresolved. RAW_1SE_BASELINE adapts the rule toward the unedited model. |
| G2 | RESOLVED for the inspected official package (Extended Data Figs 1–8 and the Reporting Summary; there are no supplementary tables). No Brier score, log loss, calibration slope/intercept or reliability plot is reported. Calibration appears only as a procedure. |
| G3 | RESOLVED. Branch A is TIMI 0–1 culprit occlusion. Branch B is TIMI 2 with severe (>70%) narrowing and peak fourth-generation troponin of 5–10 ng/ml. Type 2 MI and pre-existing subacute occlusion are negative. Labels came from two blinded reviewers, kappa 0.771, with a 30-day records review. Wording differs between the Methods, the Reporting Summary and the registry, and those differences are recorded. |
| G4 | PARTIAL. L02 is unchanged (post-hoc passage now in Sec 7.2). L04 (KDD 2022) and L09 (published) are materially changed. L01 exists only as arXiv v1. L03 and L20 were blocked by publisher challenges. |
| G5 | Bounded absence. Within the inspected citation sets, no work measures resampling stability of EBM/GA2M pair terms. Related work that limits novelty is retained: iRF bootstrap-stable interactions, bootstrap inclusion fractions, Fang 2026 on EBM main-effect inference, and prediction-instability work. |
| G6 | PARTIAL. There is no data dictionary, units file or license. The extraction pipeline, missingness and imputation statements, record-linkage approach, registry and enrolment window (2013–2022) are established. The units, whether the release is pre- or post-imputation, and repeat-patient status are unresolved. The derivation release is Pittsburgh-only. |
| G7 | Unchanged. No official release was found and the registry IPD statement is "No". |

The first-packet statements that need qualification (Q1–Q11) are in `literature/qualifications.md`. The first packet itself was left unmodified.

## Structural facts (trace metadata only)
- **Scope:** 180 fit traces (45 parents and 135 clones). Every trace has 50 native pairs, and every `feature_digest` matches the authenticated predictor list.
- **Overlap:** the parent and all three clones share a median of **2** (full) and **1** (half) pairs, with a union of about 150.
- **Parent-only pairs:** a median of 17 (full) and 20 (half) parent pairs appear in no clone.
- **Consequence:** native positions are not term identities, and existing `z_base`/`I_raw` arrays cannot supply per-term columns.

## Code that runs on synthetic inputs only
- **Package:** `src/ecg_smart_term_reweighting_prototype/` (metadata, adapter, optimizer), `scripts/smart_term_reweighting_synthetic.py` and `tests/test_smart_term_reweighting_synthetic.py`.
- **Tests:** 39 pass (exit 0). They cover objective and KKT conditions, finite-difference gradients, zero and large λ, constant and collinear columns, extreme offsets, initialization, row and column permutation, invalid inputs, one-class data, the iteration cap, an exact LP separability flag, the training-only transform with zero-scale enforcement, canonical dictionary validation, the structural-absence versus extraction-failure distinction, and a toy demonstration of the positional-alignment defect.
- **Synthetic runs:** 16, all converged with KKT ≤ 1e-7. The single objective gap against the reference (ρ=0.999, λ=0, −4.1e-5) is a reference-solver shortfall: it reports success with KKT 2e-3.
- **Not shown:** none of this establishes a clinical method or validates behavior on real ECGs.

## Review and repairs
- **Code and contract review:** a separate Claude instance (same model family, not independent human review) found 3 defects and 14 concerns. All 3 defects were repaired in one cycle, along with the main concerns.
- **Failed first fix:** the first separation heuristic failed its own regression test and was replaced by an LP check. The failure and the pre-repair receipts are preserved (`review/repair_log.md`).
- **Claim checks:** 10 coordinator checks against primary passages (`review/coordinator_claim_checks.json`) found 8 verified and 2 needing a wording or scope refinement. O1 separately self-checked 15 claims.

## Prospective comparator (NOT_EXECUTED)
`prospective_comparator_contract.md`, `alignment_contract.md`, `selection_calibration_dependency.md` and `resource_and_fit_ledger.json` cover the following:
- canonical identities;
- whole-system out-of-fold calibration;
- internal cross-fitting for head features;
- a row-exposure table;
- reuse that is allowed and reuse that is rejected.

Under design L-a, the proposed counts for 45 contexts are 405 new base EBM fits, 13 extraction calls per context (585 in total), 180 head path fits and 45 sigmoids. Option L-b, nested λ selection, adds another 1,620 EBM fits. The real-data runtime is unprofiled.

## Decisions for Codex
1. **Whether any term-head experiment is worth running at all,** given the following:
   - pair sets barely overlap across cross-fits;
   - L01 and L04 already document post-fit EBM term editing;
   - the bounded G2 finding (no proper-scoring results in the SMART package) is the main gap in the source evidence.
2. **If it runs, the design choices:**
   - the dictionary (D1, D2 or D3);
   - the default for unobserved pairs (pull toward 0, pull toward 1, or restrict to observed pairs);
   - λ placement (L-a with a value, or L-b);
   - head scope (pairs only, or mains included);
   - whether to accept the transfer limitation.
3. **How the half-training reversal relates to small-sample shrinkage unreliability (L10/L11).** The inputs already exist in `docs/results/smart_recipe_shrinkage_v6/selected_alpha.csv`; any summary of them is Codex's analysis.

Paths: the packet is `docs/results/smart_overnight_2026-12-01/` and its receipt is `package_receipt.json`. The local caches (git-ignored) are in `artifacts/smart_overnight/2026-12-01/`. The commit is given in the final chat message (local only).
