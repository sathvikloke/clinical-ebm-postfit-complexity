# Prospective comparator contract — TERM_HEAD versus GLOBAL and scalar RAW shrinkage

**Status: NOT_EXECUTED.** This is a proposal for Codex to accept, amend or reject. No real-data fit, inference, outcome read or analysis has been performed under it. It supersedes the underspecified first-packet Card A, which is preserved unchanged at `docs/results/smart_methods_evidence_2026-12-01/experiment_proposals/CARD_A_term_specific_reweighting.md`.

## What Card A left underspecified, and how this contract addresses it

| Card A gap | Resolution here |
|---|---|
| Clone pair identities differ (native position ≠ same pair) | Canonical sorted-tuple coordinates; structural-absence masks; the dictionary choice is explicit (`alignment_contract.md`) |
| Per-term arrays are not cached (only z_base and I_raw sums) | A new, separately authorized extraction is required; the counts are listed below |
| Head and calibrator nesting | Whole-system out-of-fold logits for the calibrator; internal cross-fitting for head features (`selection_calibration_dependency.md`) |
| L1 direction for unobserved pairs | Made an explicit decision (0-pull removes unobserved pairs; 1-pull keeps them) |

## Question
Under the same outer contexts, does a term-specific nonnegative reweighting head over a fitted EBM's pair contributions give a calibrated-BCE pattern across full and half training that differs from scalar RAW shrinkage and GLOBAL? The comparison is descriptive and exploratory on already-inspected development data.

## Design (per outer context: 15 full and 30 half, with the same frozen partitions)
1. **Final base.** B_T is the existing fixed-recipe parent: reuse the v6 full parents (12 new and 3 v3) and the v4 half parents unchanged. No refit.
2. **Final-head features.** Use the existing 3 calibration clones of T as a 3-fold internal cross-fit (their fitting rows are T \ Cc). Extract canonical per-pair contributions on each clone's held rows Cc, which gives OOF term columns for all of T. Offset o = z_base − I_raw of the same clone, with the mains and intercept fixed at weight 1.
3. **Final head H_T.** The nonnegative L1 logistic head on (o, X_T). The lambda placement is one of:
   - L-a: one prespecified lambda (no selection), which is valid and cheapest;
   - L-b: a fixed grid selected by an additional nested layer (cost listed separately).
4. **Calibration systems.** For each original calibration fold Cc (c = 0, 1, 2):
   - B_{T\Cc} is the existing clone c (reuse).
   - Create 3 new internal folds I'_k of T \ Cc: group-safe, stratified with training labels only, seed purpose `term_head_internal`.
   - Fit 3 new base EBMs on (T \ Cc) \ I'_k with the fixed recipe and extract canonical pair columns on I'_k.
   - Fit head H_{T\Cc} on those OOF columns.
   - Score Cc with B_{T\Cc} + H_{T\Cc} to obtain whole-system OOF logits on Cc.
5. **Calibrator.** One sigmoid, using the v6 family (clip 1e-15), fitted on the whole-system OOF logits of all of T.
6. **Cutoff.** The v6 rule (training specificity ≥ 0.90, positive iff p ≥ cutoff) applied to the calibrated whole-system OOF.
7. **Evaluation.** Score E once with B_T + H_T + the frozen sigmoid and cutoff, using the same metrics, views and aggregation as v6.
8. **Controls.** Unchanged GLOBAL, scalar RAW_ADAPT, RAW_ZERO, ADD_F and HGB4_F, using their existing saved predictions. Their real-data re-execution is not assigned here.

## Decisions reserved for Codex before any execution
- **Dictionary:** D1, D2 or D3.
- **Unobserved-pair default:** pull toward 0, pull toward 1, or restrict to observed pairs.
- **Lambda placement:** L-a (and its value) or L-b.
- **Head scope:** pairs only (mains fixed) or mains included.
- **Clone reuse in step 2:** using the existing calibration clones as internal cross-fit bases means the internal folds equal the calibration folds. This is allowed, because the final head never sees E and the final calibrator uses step 4's systems. Codex may instead require independent internal folds.
- **Transfer limitation:** head weights learned on clone and internal-base functions are applied to B_T's functions for the same canonical key. This remains even with canonical names.

## Fixed (prototype) versus open (scientific) parameters

| Parameter | Prototype (synthetic) | Real-data status |
|---|---|---|
| Objective | `mean(logaddexp(0,b+o+Xw)-y(b+o+Xw)) + lambda*sum(w)`, w ≥ 0, b free | penalty direction open |
| Solver tolerance | KKT ≤ 1e-7, max_iter 5000 = nonconverged | adopt as is |
| Column transform | training mean and RMS; zero-scale flagged; never refit on E | adopt; centering interacts with the offset and is open |
| One-class layers | `UnsupportedProblem` | must not occur with the original folds (verify before fit) |
| Lambda = 0 | separable-layer LP pre-check returns nonconverged | real-data heads must use lambda > 0 |

## Proposed counts (PROPOSED, design L-a; per context × 45 contexts)
See `resource_and_fit_ledger.json`. Real-data runtime cannot be forecast from the synthetic timings. One profiling run on one context is required first.

## Stopping rule and branch outcomes
- **Stopping rule:** one prespecified configuration, one pass over all 45 contexts, no re-gridding or dictionary change after outcomes.
- **Branch outcomes are descriptive only.** TERM_HEAD differs from scalar RAW_ADAPT in several ways at once: per-term weights, calibrator construction (whole-system OOF), dictionary and penalty direction. A different pattern therefore cannot by itself isolate the global-factor restriction. No numerical threshold for "different" is set here, and Codex interprets (repair cycle 1; previous wording overclaimed).
- **Same full/half reversal as RAW_ADAPT:** compatible with, but not proof of, a reversal generic to post-fit reweighting under training-only selection.
- **Null:** the mechanism stays unresolved.
- **Invalid:** any E row used in any upstream fit, selection, dictionary or cutoff; extraction failures imputed as zero; or one-class layers.

Exploratory status applies throughout: inspected development data, overlapping folds, and patient/site identifiers unavailable.
