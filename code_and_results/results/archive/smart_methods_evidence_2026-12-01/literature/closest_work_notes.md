# Closest prior work: factual comparison for Codex

Lane L2, 2026-12-01. This is a sourced comparison. It does not judge novelty, publishability or clinical usefulness. Source IDs refer to `papers.csv`; field-level locators are in `extractions.jsonl` and `closest_work_matrix.csv`.

**What the current experiment is** (from `docs/results/smart_recipe_shrinkage_v6/methods_evidence.md` and the Codex v6 report). A fitted EBM (interactions=50) is not refit. One global alpha in {0, 0.25, 0.5, 0.75, 1} multiplies the summed RAW pair contributions on the logit. Each alpha profile gets its own sigmoid recalibration. Alpha is chosen from training-only meta-fold BCE, either by the minimum (RAW_ADAPT) or by a one-SE rule toward alpha=1 (RAW_1SE_BASELINE). Full and half training use a matched recipe. The data are the released SMART derivation set: 4,026 records and 210 OMI events. The work is exploratory and the data had already been inspected.

## Nearest method prior art: L01, Greenwell, Dahlmann & Dhoble 2023 (arXiv 2311.07452, preprint)

- **Overlap.** After fitting, the EBM's main and pair term contributions are reweighted by data-estimated coefficients and the EBM is not refit (Algorithm 1, steps 2–5). The text says the procedure applies to pairwise interaction terms (Sec 2) and uses interpret's `scale()` editing method (Sec 3.1). A setting with coefficients below 1 on pair terms therefore attenuates those terms after fitting, which is the same kind of operation as v6.
- **Differences.** The coefficients are term-specific, nonnegative LASSO weights with an L1 penalty, so v6's single global factor on all pairs is not used. The aim is sparsity and scoring time (Abstract), not probability quality. Lambda is chosen on the test set, which the authors acknowledge is leakage (Algorithm 1 step 4; Sec 3.2 footnote); v6's selector uses training data only. There is no recalibration step, no reduced-training comparison, no repeated splits and no stability analysis (Sec 3). On the one binary example, the reduced model had slightly worse deviance (0.420 vs 0.414) and AUROC (0.728 vs 0.755) but a better top-800 hit count (134 vs 131) (Sec 3.2). That is a documented disagreement between metrics, but it is not a probability-versus-ranking reversal of the v6 kind.
- **Kind of difference.** Algorithmic (global vs term-specific coefficient; objective) and experimental-control (selection data, training-size control, recalibration). No theoretical result is involved on either side.
- **Unknown.** The event rate of the binary task was not located. No peer-reviewed version was located; arXiv lists v1 only. The paper notes that the method is "unlikely to provide much benefit" when the feature count is small (Sec 4). v6 has 74 predictors, which the paper does not classify.

## Pruning prior art with refit: L03, Yang, Zhang & Sudjianto (GAMI-Net; arXiv 2003.07132 v2, Pattern Recognition 2021)

- **Overlap.** Fitted pairwise interactions are removed using validation loss with a tolerance rule: keep the smallest set within (1+η) of the minimum validation loss, with η = 1% (Sec 2.3, 2.5). The model is compared against EBM (Sec 3.1).
- **Differences.** Pruning is all-or-none per term, not continuous attenuation. All retained terms are then fine-tuned jointly, which is a refit (Sec 2.3, "Fine Tuning"). The tolerance rule prefers *fewer* terms, while v6's one-SE rule prefers the *unchanged* model (alpha=1). Evaluation uses AUC and RMSE averaged over 10 repeats (Sec 3.1); a probability loss was not located. The data are not clinical.
- **Kind of difference.** Algorithmic (pruning plus refit vs attenuation without refit) and selection-rule direction.

## Identifiability prior art: L02, Lengerich et al. 2020 (AISTATS; arXiv 1911.04974 v3)

- **Overlap.** The paper shows that interaction tables in GA2M/EBM can carry main-effect mass. Purifying them changes the interpreted main effects without changing predictions (Abstract; Sec 6.3). The authors state a hypothesis that regularizing interaction effects could improve predictive accuracy (Sec 6.3). They also report ongoing work on post-hoc regularization of main effects (Sec 7.3). Neither is tested in the inspected text.
- **Consequence for v6, as a fact rather than a verdict.** RAW attenuation scales whatever lower-order mass sits inside the pair tables. Under the pinned interpret 0.7.8 defaults (L07), pair tables are centred on their weighted mean but not purified: `purify_result` defaults to False (`interpret/glassbox/_ebm/_utils.py` `process_bag_terms`; `interpret/develop.py`). No override was found in project `src/` or `scripts/`. The project already compared PURE and RAW attenuation in v5 (`docs/results/SMART_ATTENUATION_V5_CODEX_ANALYSIS_2026-11-29.md`).
- **Kind of difference.** v6 is an empirical test of something L02 leaves as a conjecture. L02 itself is a representation result, not an attenuation method.

## Nearest statistical evidence on data-estimated shrinkage in small samples: L10, Van Calster et al. 2020 (SMMR), and L11, Riley et al. 2021 (JCE)

- **Overlap.**
  - Both evaluate shrinkage factors estimated from development data. Both include uniform post-estimation shrinkage of a fitted model, which is a global scaling of the linear predictor with intercept re-estimation (L10 Sec 2.1.2–2.1.3; L11 Sec 2.1). Both vary development sample size under a fixed procedure (L10: EPV 3–50; L11: N = 100–1,000).
  - Both report that shrinkage helps on average but is unreliable in individual datasets, especially at small sample sizes. In L10 the estimated and optimal shrinkage were typically *negatively* correlated (L10 Abstract and Sec 3.3; L11 Abstract and Highlights).
  - L10 states that uniform shrinkage leaves the c-statistic unchanged by design (Sec 3.1), so it separates ranking from calibration.
- **Differences.**
  - Both use main-effect logistic regression, not boosted additive models with interactions.
  - Both use calibration slope as the primary probability measure; log-loss was not located in the inspected text.
  - L11 simulates a 0.5 outcome proportion, which is not rare.
  - Neither recalibrates after shrinking.
  - v6 shrinks only the pair contributions, so it *does* change ranking, unlike uniform shrinkage.
- **Kind of difference.** Model class and operation (application and algorithmic). The experimental control (matched procedure across sample sizes) is close in spirit.

## Nearest clinical prior art: L16, Al-Zaiti et al. 2023 (Nature Medicine; historical P0001, reused with targeted verification)

- **Overlap.**
  - Same task (OMI from prehospital ECG measurements), same programme and same derivation population. The release used by v6 has 4,026 records and 210 events. The paper reports 4,026 derivation patients with 5.2% OMI (Results, Sample characteristics), and 210/4,026 = 5.2%.
  - Same 73 Philips-derived features plus age (historical extraction, second-reader checked).
- **Differences.**
  - The model is a calibrated random forest chosen among 10 classifiers, not an EBM. No additive interaction terms exist.
  - Evaluation is discrimination-focused (AUROC 0.91 internal test).
  - "Brier" does not appear in the stored full text, and no proper-scoring-rule result was located. Extended Data figures were not inspected.
  - External validation cohorts exist, but patient overlap with other same-programme papers is unresolved (contradictions X11 and X12).
- **Kind of difference.** Application context is identical. The differences are the model class and the evaluation criteria.

Same-programme works L17 (Bouzid 2021, ACS endpoint, feature lineage) and L18 (ECG-SMART-NET, waveform CNN) share the cohort family. They are not independent clinical evidence.

## Also relevant, not in the closest six

- L09 (Riley & Collins 2023) defines four levels of prediction stability and the bootstrap instability index (Sec 2.2, 3.2). It separates prediction stability from model or term volatility, which is useful vocabulary for v6's half-pair agreement measures.
- L08 (Chang et al. 2021) shows that similarly accurate GAMs can learn different shapes. It covers main-effect GAMs only.
- L04 (GAM Changer) establishes post-hoc, no-refit manual editing of EBM terms as existing practice.
- L14 and L15 (reused) cover post-hoc calibration of boosted models and EBM.

## Questions for Codex

1. L01 already describes post-fit, no-refit, data-weighted rescaling of EBM pair terms, implemented through interpret `scale()`. Does any contribution statement about "post-fit attenuation of EBM interactions" need to be limited to (a) a single global pair factor, (b) a training-only selector with recalibration, and (c) a matched full/half training-size control?
2. L10 and L11 already report that data-estimated shrinkage is unreliable in small development samples. Should the v6 half-training reversal be positioned as an EBM-interaction instance of that known phenomenon rather than as a new phenomenon? The current Codex report frames it as data-regime sensitivity.
3. L02 conjectures that regularizing interactions could improve accuracy, without testing it. v6's full-training point gains and half-training losses bear on that conjecture under one cohort only. How much weight should a single-cohort, previously inspected development result carry against it?
4. A Greenwell-style term-specific reweighting is the nearest prior-art operation. Is it a comparator a reviewer would expect, or does the different objective (sparsity) make it non-comparable? (See `proposal_inputs.md`.)
5. Is the absence of a located probability-loss result in L16 and L18 enough to call proper-scoring evaluation under-reported in this programme? Extended Data and supplements were not inspected.
6. Does the one-SE rule origin need a primary citation? ESL (L21) was ACCESS_BLOCKED by a bot check, and Breiman et al. 1984 was not retrieved.
