# Lane O4 targeted review: term-reweighting prototype and dependency contract

**Reviewer:** a separate Claude instance from the same model family (Opus 5.5). It is not an independent human review, and it shares the coordinator's training and likely blind spots.
**Written:** 2026-12-01T22:21-06:00, observed clock.
**Mode:** read-only. This file is the only one written. No existing file was edited. `scripts/smart_term_reweighting_synthetic.py` was not re-run, because it would overwrite `synthetic_results.json`.
**Data boundary:** no model pickle or joblib file was loaded, and no parquet or npz was read. No real-data fit or inference was run. Under `artifacts/`, the only reads were trace-JSON structure: top-level key names, the type of `pairs`, the shared `feature_digest`, and `n`/`input` (already exported in the inventory). Every numeric reproduction below uses generated toy data or the already exported overlap CSV and JSONL files.

**Scope:** `src/ecg_smart_term_reweighting_prototype/{metadata,optimizer,adapter}.py`, `tests/test_smart_term_reweighting_synthetic.py`, `scripts/smart_term_reweighting_synthetic.py`, `term_reweighting/synthetic_results.json`, `alignment_contract.md`, `selection_calibration_dependency.md`, `prospective_comparator_contract.md`, `resource_and_fit_ledger.json`, `term_schema_inventory.csv` and `term_overlap_by_context.csv`. The specification is the Lane O4 and supplemental-lane text in `docs/superpowers/plans/2026-12-01-claude-smart-overnight-nine-hour-supplement.md`.

**Test run (observed):** `PYTHONPATH=src .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_smart_term_reweighting_synthetic.py` gave `28 passed in 0.37s`, exit 0.

## Summary

| Class | Count |
|---|---|
| DEFECT | 3 |
| CONCERN | 14 |
| OK | listed per section |

---

## DEFECTs

### D1. The canonical dictionary is not validated, so the documented rejection rule is false for the adapter
- **Location:** `src/ecg_smart_term_reweighting_prototype/adapter.py:28-30`. Related: `metadata.py:47`.
- **Contract claim contradicted:** `alignment_contract.md:16` says that "duplicate unordered tuples, higher-order terms and inconsistent dictionaries are all rejected". `to_canonical` checks the `dictionary` argument only for exact-tuple duplicates.
- **Reproduction (toy):**
  - `to_canonical([(0,1)], {(0,1): ones}, [(0,1),(1,0)], 4, 3)` is accepted and returns mask `[True, False]`. The two entries are a duplicate unordered pair, and the unsorted `(1,0)` silently becomes a structural-zero column.
  - `to_canonical([(0,1)], ..., [(0,1),(2,2),(0,99),(1,0,2)], 4, 3)` is accepted. A self-pair, an out-of-range index and a triple each become an all-zero "structurally absent" column.
- **Related coercion:** `metadata.canonical_pairs` coerces positions with `int()`. `canonical_pairs([(1.7, 2.2)], 4)` returns `[(1, 2)]`, and `[('1','3')]` returns `[(1, 3)]`. A non-integer position is an unknown predictor position and should be rejected, not truncated.
- **Why it matters:** a malformed dictionary turns invalid identities into silent structural zeros. That is the exact confusion the absence-versus-failure rule is meant to prevent.
- **Minimal fix (not implemented):** pass the dictionary through `canonical_pairs` and require every entry to equal its sorted form. Reject positions that are not integral, for example by checking `isinstance(x, (int, np.integer))` and excluding `bool`.

### D2. The ledger double-counts term-extraction inference
- **Location:** `resource_and_fit_ledger.json`, the fields `per_context.term_extraction_inference_calls` (16), `total_45_contexts.term_extraction_inference_calls` (720) and `derivation.term_extraction_inference_calls`.
- **Reasoning:**
  - Contract step 2 extracts clone c's per-pair columns on its held rows Cc for the final-head features.
  - Contract step 4 scores Cc with B_{T\Cc} + H_{T\Cc}, where B_{T\Cc} is the same clone c. That needs the identical (model, rows) extraction.
  - The derivation adds both: 3 clones on Cc, plus "per c: ... + clone c on Cc", plus the parent on E.
  - Unique calls per context are 3 (clones on Cc) + 9 (internal bases on I'_k) + 1 (B_T on E) = **13**, or **585** in total, not 16 and 720.
  - Canonicalizing into a different dictionary under D2 changes only the column mapping, not the inference.
- **Fix:** report 13/585 unique calls, or label 16/720 explicitly as an upper bound that counts reuse twice.
- **Other ledger arithmetic, re-derived and OK:** 9×45=405, 4×45=180, 4×45=180, 1×45=45, 3×45=135; the L-b figure 3×3×4=36 per context and 1,620 in total.

### D3. A synthetic case label is factually wrong
- **Location:** `scripts/smart_term_reweighting_synthetic.py:42` and every `"case": "rare_events_~8pct"` row in `term_reweighting/synthetic_results.json`.
- **Reasoning:** the case uses the same generator and intercept (-2.5) as `baseline`; only the seed changes. The recorded events are 100/1000 = **10.0%**, while baseline is 104/1000 = 10.4%. It is neither about 8% nor a distinct rare-event regime.
- **Fix:** relabel it as a second baseline seed, or add a genuinely rarer intercept, and record the realized rate.

---

## CONCERNs

### Optimizer and nonconvergence (focus 2)

**C1. Separable data with lambda = 0 is reported as converged, although no finite optimum exists.** Toy reproduction: n=200, `x ~ N(0,1)`, `y = 1[x>0]`, X=[x]. `fit(X, y, None, 0.0)` returns `converged=True, termination=kkt_tolerance` after 1,226 iterations, with w = 1635.1. The KKT stopping rule as specified is satisfied, because the gradient vanishes as w grows without bound. However, the fit is not an optimum.
- The spec asks for an explicit disposition for one-class labels for this same reason, and only one-class is handled (`optimizer.py:58-59`).
- This matters for the proposal. Half-lane head layers have roughly 700 rows, and D1 or D2 dictionaries have about 130 to 2,701 columns, so quasi-separation at lambda = 0 is plausible.
- Recommendation: forbid lambda = 0 for real-data designs, or add a separation or large-weight flag and treat it as nonconverged.

**C2. The FISTA variant departs from the textbook algorithm in two ways.**
- It projects the extrapolated point onto w ≥ 0 (`optimizer.py:115`).
- It increases the step by 1.5× every iteration, up to 1e6 (`:122`).

Neither change matches standard FISTA convergence guarantees. Both are harmless here because termination is KKT-based, but the docstring should say "FISTA-like". Stress test on 40 toy seeds × 3 lambdas, with collinear and badly scaled columns and no transform: 4 of 120 runs hit `max_iter_nonconverged`, all at lambda = 0, and all were correctly reported as nonconverged. **This nonconvergence handling is OK.**

**C3. The reference comparison hides a reference failure.**
- In `synthetic_results.json`, `max_objective_gap_vs_reference = 4.1e-5` comes from `correlated_rho0.999, lambda=0`. There FISTA's objective is *lower*; the gap is -4.1e-5 and the logit gap is 0.076.
- Re-running that fixture on toy data: L-BFGS-B reports `success=True`, but its KKT residual is 2.0e-3, compared with FISTA's 3.6e-8. The reference stopped early.
- The script records neither `r["success"]` nor the reference's KKT value (`scripts/...:51-58`), so a reader would attribute the gap to the prototype.
- Recommendation: record both fields and report the sign of the gap.

**C4. `validate` accepts some inputs it should not and rejects others it should accept** (`optimizer.py:56`). It rejects `np.float32` and `np.int64` lambda values with a misleading message. It accepts `lam=True`. `w0` is not checked for shape or finiteness.

**OK in this area:**
- The objective matches the specification exactly (`smooth` plus `lam*sum(w)`).
- The proximal step `max(0, z - step*(g+lam))` is the correct prox of `lam*sum(w) + I{w≥0}`.
- The backtracking condition is the standard sufficient-decrease test on the smooth part, linearized at the extrapolated point.
- The restart test `(z - x_new)·(x_new - x_old) > 0` has the O'Donoghue–Candès gradient-restart sign.
- The KKT residual follows the specified definition exactly (intercept |g_b|; positive weights |g+λ|; zero weights max(0, -(g+λ))).
- An iteration cap is returned as `max_iter_nonconverged`, and step underflow is returned as nonconverged.
- The finite-difference test covers the smooth gradient.

### Transform, scaling, intercept and offset (focus 3)

**C5. The zero-scale flag is never enforced.** `fit_transform` flags constant columns but sets their scale to 1 and leaves them in place. With lambda = 0 and a warm start, a flagged column keeps an arbitrary weight. In a toy run with `w0=[0, 5]` the weight stayed at 5, and an evaluation row whose value differed from the training constant got a +35 logit contribution. Under the default `w0=0` and lambda > 0, the weight is 0.

**C6. The zero-scale tolerance is absolute (`rms <= 1e-12`).** A near-constant column at magnitude 1e6 with noise of 1e-9 gets scale 1.08e-9 and is not flagged. Any evaluation shift is then amplified by about 1e9. A relative tolerance would be safer.

**C7. Scaling changes what lambda and w mean, and the contracts only partly say so.**
- After division by the training RMS, w_j = 1 no longer reproduces the native parent's contribution; that requires w_j = scale_j. The L1 penalty is therefore lambda·scale_j per raw unit.
- `alignment_contract.md:36` proposes option (b), `lambda*sum(|w-1|)`. That option is only meaningful on unscaled columns or with a target of scale_j. The contract does not say this.
- Centering, by contrast, is benign: the free, unpenalized intercept absorbs it. The contract (`prospective_comparator_contract.md:48`) marks this as "open", which is acceptable but imprecise.

**C8. The transform's placement is missing from the exposure table.** `selection_calibration_dependency.md:30-41` does not say on which rows each head's transform is fitted. The correct rows are that head's OOF training layer. The table also does not note that the transform is then applied to columns from a different model's functions: B_T on E, or clone c on Cc. The spec requires preprocessing to have its own training-only placement.

**OK in this area:**
- The intercept is unpenalized.
- The offset enters additively and its weight is fixed at 1.
- `Transform.apply` uses the stored statistics and never refits (`test_transform_fitted_on_training_only`).
- The offset definition `o = z_base - I_raw` is correct. In v5, `profile_score` returns `z_base` exactly at alpha = 1, so `z_base` is the full native logit (`src/ecg_smart_attenuation_v5/components.py:207-213`).

### Term identity, metadata and absence (focuses 1, 4 and 7)

**C9. Predictor positions are called "authenticated" in prose, but the code never checks them.**
- `metadata.py` checks the manifest hash and the name count. It never compares each trace's `feature_digest` or `n_features_fitted` with the manifest, and it only range-checks indices against 74.
- I checked this outside the code. All 180 traces share one `feature_digest`, and it equals `ecg_smart_capacity_v3.science.digest({"input": "F", "names": full_predictors})`. Every trace has `n_features_fitted = 74`. **The positional mapping is therefore correct in fact**, but the code does not enforce it.
- Add the check; `feature_digest` is already listed in `STRUCTURAL` but is never compared.

**C10. The inventory does not preserve native term order.** `term_pairs_by_fit.jsonl` and the inventory store `sorted(pairs)` only (`metadata.py:113-114`). The spec asks to "keep native column positions separately". The adapter takes native pairs at call time, but the exported metadata no longer records each fit's native pair order or EBM term index.

**C11. Structurally absent parent pairs are zeroed under every dictionary, not only D3, and their weight is unidentified at lambda = 0.**
- Parent-only pairs, those selected by no clone, have a median of 17 (full) and 20 (half) out of 50. These pairs are all-zero in every head-training row, so they get w = 0 under the pull-toward-0 default whether the dictionary is D1, D2 or D3.
- `alignment_contract.md:31` frames the RAW_ZERO-like consequence only for D3.
- "Its fitted weight is therefore exactly 0" holds only for lambda > 0. At lambda = 0 the weight equals its initial value (C5).

**C12. The D2 definition is ambiguous, and one reading breaks evaluation.**
- `alignment_contract.md:27` gives D2 as "about 150 per context (observed)". That figure is `union_all_four`, which *includes* the final parent; `in_any_clone` alone has a median of 130/132.
- If the final-head D2 excludes B_T, then B_T's parent-only pairs fall outside the dictionary. Adapter rule 5 (`adapter.py:35-36`) then raises at E-scoring, and the same applies at Cc-scoring for clone c.
- The contract should state that the layer's own base model is included in D2.

**OK in this area:**
- `metadata.py` imports only `hashlib`, `json` and `pathlib`. It does not use joblib, pickle or EBM, and makes no predict or `eval_terms` call.
- It parses each trace JSON in memory but exports only `pairs`, the recipe `k`, and structural scalars (`seed`, `bag_seeds`, `n`, `n_features_fitted`, `n_pairs`, `nonzero_pairs`). It excludes `rows_digest`, `labels_digest` and `events`.
- The CSV columns confirm that no performance or label fields are exported.
- Overlap statistics recomputed from `term_pairs_by_fit.jsonl` match `term_overlap_by_context.csv` with zero mismatches over 45 contexts. The medians and ranges quoted in `alignment_contract.md:7-10` match.
- All 180 fits have 50 sorted, unique pairs. For every context, the sum of clone `n` divided by parent `n` is exactly 2.000, consistent with clones fitted on T\Cc of a 3-fold partition.
- Structural absence (zero plus mask False) and extraction failure (`ExtractionFailure`, never zero-imputed) are kept separate and tested.
- An orientation mismatch between native key and column key raises `ExtractionFailure`, which is conservative.
- The claim that v6 caches only sums holds. `components.py` computes `raw_pair_terms`, but no code path persists it, and v6 `pipeline.py:198` writes only `z_base`, `I_raw` and `p_native`.

### Exposure and dependency graph (focus 5)

**OK:**
- The description of v6 as executed matches `src/ecg_smart_recipe_v6/pipeline.py:307-333`. The meta-fold sigmoid j is fit on `cal_fold != j` and scored on `== j`, and the final sigmoid and cutoff use all OOF rows of T. The "not fully nested" note is correct, because clone c ≠ j trains on Cj.
- In the proposed design, no operation sees E.
- Each calibration system c uses only T\Cc labels: its base clone, its new internal folds stratified on T\Cc labels, its internal bases, its head, and its dictionary if that is built inside the layer.
- Whole-system OOF logits on Cc are therefore valid calibrator inputs.
- Reusing the existing clones as the final head's internal cross-fit is valid as stated. It leaks no Cc label into the calibrator's targets, although the stated justification ("final head never sees E") is incomplete.

**C13. The documents are inconsistent about lambda and internal bases.**
- The dependency table lists "Internal base B_{T\Ik}" and "Calibration-system base B_{T\Cc}" as distinct operations. The contract and ledger make them the same fits (I_k = Cc).
- The row "Final head H_T (and its lambda if selected) | T" also understates the problem. Selecting lambda by cross-validating over T's OOF features repeats the non-nested v6 meta-fold pattern; only L-b fixes that.
- The L-b cost lists only 36 extra EBM fits. It omits roughly 36 extra extraction calls and the head fits, which number grid size × 3 × 4.

### Claims versus evidence (focus 6)

**C14. Branch-outcome language over-reaches, and the comparison is confounded.**
- `prospective_comparator_contract.md:57` says a "clearly different pattern ... makes the global-factor restriction the operative distinction". TERM_HEAD differs from RAW_ADAPT in more than the global factor:
  - it uses a whole-system-OOF calibrator, whereas the controls use v6's meta-fold or final construction;
  - it uses a different dictionary;
  - it adds a head-transfer assumption.

  A difference could not be attributed to the global-factor restriction.
- "Clearly different" has no prespecified threshold.
- Minor: the package docstring in `__init__.py:1` is dated "2026-12-02", but the file timestamps and the observed clock are 2026-12-01. The spec stresses accurate timestamps.

**OK:**
- None of the reviewed files claims clinical benefit, validation on real ECGs, improvement or novelty.
- `synthetic_results.json` is labeled "SYNTHETIC ONLY - implementation properties, not clinical evidence".
- The contract is marked NOT_EXECUTED, and its counts are marked PROPOSED.
- `clinical_fits`, `clinical_inference_calls` and `clinical_outcome_reads` are all 0. That is consistent with the code inspected: the script only builds toy fixtures, and `metadata.py` reads only JSON.
- The pull-toward-zero penalty is stated explicitly as a prototype convention, not a frozen scientific choice.

### Test coverage notes (non-blocking)

The spec asks to "confirm equivalent reordered-column predictions with correspondingly reordered weights *and metadata*". The column-permutation test covers raw X only. It does not pass through the transform or the adapter's dictionary. There is no test for separation (C1), for dictionary validation (D1), or for near-constant columns (C6).
