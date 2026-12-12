# Candidate experiment inputs from the literature lane (unexecuted)

These are inputs for the coordinator, who decides whether either becomes an experiment card. Neither has been executed. No fits, inference, outcome reads or analyses were done by this lane. Codex retains authorization. Zero cards remains an acceptable outcome. Both ideas would reuse development data that has already been inspected, so neither could provide independent confirmation.

## Input 1: estimated vs outcome-optimal alpha (a zero-fit diagnostic analogous to Van Calster et al. 2020)

- **Source observation.** L10 (Van Calster et al. 2020, Sec 3.3 and Abstract) found that data-estimated shrinkage factors were typically *negatively* correlated with the shrinkage that would have been optimal on validation data. They identify this as the reason shrinkage fails "when it was most needed". L11 (Riley et al. 2021, Abstract) reports the related instability of tuning parameters at small effective sample size.
- **Unresolved question for v6.** Is the half-training reversal accompanied by the same pattern? That is, in each half-training context, does the alpha chosen by training-only meta-fold BCE differ systematically from the alpha that minimizes outer-fold calibrated BCE, and is the agreement worse at half training than at full training?
- **Why existing evidence does not answer it.** The Codex v6 report gives the selected alphas (`selected_alpha.csv`) and arm-level contrasts, but no record from this lane shows a selected-vs-optimal comparison per context.
- **Single controlled operation.** For each existing context (15 full, 30 half) and each of the five saved alpha profiles, read the already saved calibrated outer-fold predictions. Record the outcome-optimal alpha and compare it with the saved training-selected alpha.
- **Work involved.** No new fits, no inference and no new data. This is a new outcome-based summary of saved predictions, so it is a statistical analysis owned by Codex. Runtime should be seconds; the v6 saved-array analysis took 70.9 s for a larger computation (Codex report).
- **Limits.** With 15 or 30 contexts, per-context optimal alphas on about 805 outer records with about 42 events each are noisy. Overlapping folds and repeats are not independent. The result would be descriptive only.
- **How outcomes would change the next decision.**
  - A strong full/half difference in selected-vs-optimal agreement would support framing the reversal as selector unreliability at small n, an instance of L10/L11.
  - A null result would leave the mechanism open.
  - If the optimal alpha were itself 1 at half training, the reversal would reflect the attenuation operation rather than the selector.
  - Invalid: any need to refit or rescore.
- **Stopping rule.** One pass over the saved arrays and one table. No follow-up selector search.

## Input 2: a term-specific post-fit reweighting comparator, the nearest prior-art operation (Greenwell et al. 2023)

- **Source observation.** L01 (Greenwell et al. 2023, Algorithm 1; Sec 2) reweights each fitted EBM term, pairs included, with nonnegative LASSO coefficients and no EBM refit, using interpret `scale()`. It is the nearest published operation to v6's global alpha.
- **Unresolved question.** Does v6's single global pair factor behave differently from the published term-specific post-fit reweighting under the same training-only selection discipline? In particular, does a term-specific method show the same full/half reversal in calibrated BCE?
- **Why existing evidence does not answer it.** L01 reports no training-size comparison, no probability-quality objective, no recalibration and no repeated splits. Its lambda was chosen on test data.
- **Single controlled operation.** For each existing parent EBM, fit a nonnegative L1-penalized logistic regression on the parent's per-term contributions. Pick lambda by the same training-only meta-fold BCE (and one-SE) machinery. Keep the v6 recalibration, cutoff rule and arms unchanged.
- **Work involved.** No parent EBM refits, but it requires loading models, computing term contributions and fitting new LASSO and sigmoid models. That is new fitting and selection, which Codex's v6 decision says not to launch automatically ("Do not launch another selector search"). It would need explicit authorization. Model and sigmoid counts can be estimated from the v6 accounting (45 parent contexts) but are not given here.
- **Risks.** It adds another adaptive comparison on inspected data. The objective differs from L01's (probability loss vs sparsity), so it would be a modified comparator rather than a faithful replication.
- **How outcomes would change the next decision.**
  - Similar results would suggest the reversal is generic to post-fit reweighting under training-only selection.
  - A clearly different pattern would make the global-factor restriction the operative distinction.
  - Invalid: any leakage of outer-fold data into lambda selection.
- **Stopping rule.** One fixed lambda grid, one pass, no tuning of the grid after seeing outcomes.
