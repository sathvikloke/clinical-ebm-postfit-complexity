# T1 source comparison: Greenwell-style termwise reweighting versus the proposed `TERMWISE_NNL1_LOCAL`

Primary source read on 2026-12-06: Greenwell, Dahlmann and Dhoble, arXiv:2311.07452v1 (HTML), Algorithm 1 and the binary CoIL 2000 example in Appendix A. Reading time was under ten minutes; no other literature was searched.

## What the source does

| Element | Source (Algorithm 1 / Appendix A) |
|---|---|
| Base model | A fitted EBM; Algorithm 1 recommends tuning it by cross-validation or a third sample. |
| Regression inputs | Per-term contributions of the fitted EBM (main effects and pairwise interactions), computed on the training rows; a matching test matrix is computed for the test rows. |
| Terms included | All `term_names_` of the EBM. The CoIL example reports 85 features plus 10 default interactions and an intercept. |
| Penalty | L1 (LASSO path). Appendix A uses R `glmnet(..., family = "binomial", lower.limits = 0, standardize = FALSE)` with default `alpha`, which is the pure LASSO. |
| Sign constraint | Nonnegative coefficients along the whole path (`lower.limits = 0`; Python counterpart `positive=True`). |
| Standardization | None (`standardize = FALSE`). |
| Intercept | Re-estimated by the penalized fit, or treated as an offset; the authors report little difference between the two. |
| Labels | Hard 0/1 response. |
| Loss normalization | glmnet's binomial objective is the mean negative log-likelihood plus `lambda * penalty`. |
| Path | glmnet's automatic lambda sequence. |
| Lambda selection | Appendix A picks the lambda with the lowest **test** deviance and reports on the same test set. The paper recognizes this as leakage and says an independent sample would be preferable. |
| Post-processing | Terms with zero weight are pruned. Surviving terms are rescaled by their weights. |

## Proposed comparator and its fidelity

| Element | `TERMWISE_NNL1_LOCAL` (v10 appendix) | Status |
|---|---|---|
| Inputs | Unmodified native per-term logit contributions (`eval_terms`) of the model's own fitting rows | Faithful |
| Terms | All native main and pair terms; intercept separate | Faithful |
| Penalty and sign | Nonnegative L1, no standardization, no grouping, ridge, anchoring or hierarchy | Faithful |
| Labels | Original binary y, equal record weights, float64 | Faithful |
| Intercept | One fresh unpenalized intercept, with no original-intercept offset | Faithful to one of the source's two options |
| Objective | `mean(logaddexp(0, b+Z beta) - y (b+Z beta)) + lambda * sum(beta)` | Same normalization as glmnet binomial, derived rather than copied from a library C parameter |
| Path | Fixed 33 ratios `tau_k = 10**(-k/8)`, k = 0..32, times a model-local `lambda_max = max(0, max_j mean(Z_j (y - pbar)))` | **Adaptation**: not glmnet's automatic sequence. Lambda zero is excluded. |
| Constant columns | Fixed at zero and absorbed by the intercept, with no tolerance-based filter | **Adaptation** (glmnet drops them implicitly) |
| Lambda selection | Clone-local: fit the path on clone Mj's own Dj contributions, score the same Mj on Vj, pool record-weighted held BCE, and break ties toward the largest tau within 1e-12. The selected **ratio index** is transferred to a separate path for the final parent. | **Adaptation**. It replaces the source's test-set selection and removes that leakage. |
| Final head | Refit at the selected ratio on the final parent's contributions over T, and keep it attached to that parent | Adaptation (follows from nesting) |
| Post-processing | None; no Platt or extra sigmoid | Faithful (the source adds no calibration layer) |
| Pruning | A zero weight is equivalent to pruning. No separate re-fit occurs after pruning. | Equivalent |

## Distinction from the earlier pair-only prototype

`src/ecg_smart_term_reweighting_prototype` (2026-12-02) reweighted **pair terms only**. It also mapped each fit's columns into a shared canonical pair dictionary across fits, filling structurally absent pairs with zero. That design cannot stand in for this comparator for two reasons:

- the source reweights all main and interaction terms;
- the source's weights belong to one fitted EBM and its own term functions.

`TERMWISE_NNL1_LOCAL` never concatenates or aligns columns across clones. The synthetic cross-clone schema-swap test enforces this.

## Differences from v9 and ridge heads (for Codex's contract)

The termwise head uses in-sample contributions from its parent. V9 and the ridge lane use aggregate OOF components from the parent. The termwise head also uses hard labels with no Platt smoothing, a nonnegative L1 penalty and many terms instead of two. Granularity, constraint, target convention, penalty and feature-generation regime therefore differ together. Any comparison is between complete procedures; it does not isolate the effect of term granularity.
