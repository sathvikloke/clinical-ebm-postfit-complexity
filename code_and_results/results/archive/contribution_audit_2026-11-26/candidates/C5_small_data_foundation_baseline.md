# C5: Small-tabular foundation models vs tuned boosting for OMI, with fewer labels

**Status:** candidate, provisional. **Type:** label-efficiency comparison, i.e. benchmark or reproducible finding. It depends on an external pretrained model.

**One-sentence question.** On OMI vendor features with about 210 events, does an in-context tabular foundation model (TabPFN) match or beat tuned gradient boosting? Does any advantage grow when only 25–50% of training labels are available?

## Practical problem
New sites often have only a few hundred adjudicated OMI cases. A method that learns well from fewer labels would lower the cost of building a local model.

## Limitation in the strongest relevant work
- **P0262** (TabPFN, Nature 2025; Fig. 4): default TabPFN beats tuned baselines on datasets up to 10,000 rows. It reports no low-prevalence clinical or pAUC analysis and no glass-box baseline (card P0262).
- **Contrary evidence:**
  - P0218 (§6.1): tuned GBDTs dominate grouped and large data, and foundation models are competitive below 100k rows.
  - P0209 (Results): XGBoost led on one ICU database.
  - P0221 (Table 3): TabPFN v2 is vulnerable to decremental features.
  - P0031 and P0080: gains over XGBoost are modest or not significant.
- **ECG-specific negative evidence:**
  - P0141: low-data gains did not replicate.
  - P0138: pretraining helps only at about 1% of the data.

## Local evidence
No local run exists. SMART v1 does provide the tuned HGB comparators and their learning cost.

## Intervention and comparison
TabPFN (v2) on compact and full inputs, against tuned HGB and the spline GAM. Each is trained on stratified label-budget subsets (25%, 50% and 100% of each outer-training partition), group-safe, with fixed subset seeds. All are evaluated on the same outer folds.

## Closest prior work and residual difference
P0262, P0218, P0209, P0221, P0031 and P0080. The residual difference is a low-prevalence OMI endpoint, a pAUC-focused evaluation, and label-budget curves on clinical ECG measurements. This is a benchmark application, not a method.

## Benefit and estimand
- **Primary:** the pAUC difference between TabPFN and tuned HGB at each label budget, fold-first then averaged over repeats.
- **Secondary:** AP, BCE and calibration; inference cost (P0262 reports about 0.2 s per sample vs 0.0002 s for CatBoost at 10k rows).

## Costs and dependencies
- **Dependencies:** downloading the pretrained TabPFN weights and the `tabpfn` package (neither installed). Their licence terms must be verified before use: **unresolved**.
- **Compute:** CPU inference is feasible at 4k rows but slower than HGB. A GPU is optional.

## Observations that make it uninteresting
TabPFN is within noise of tuned HGB at every budget, which P0218 and P0209 make plausible. Or it is worse on pAUC despite better BCE.

## Strongest alternative explanation
Any advantage at small budgets may reflect better default regularization rather than pretraining. A strongly regularized HGB control at small budgets tests this.

## Feasibility facts
| Item | Status |
|---|---|
| Data | Present |
| Endpoint | Verified |
| Comparator | Requires an external model download and licence check |
| Compute | Forecast moderate on CPU |
| Independent validation | Limited |

**Flags:** novelty is weak (benchmark). A model dependency must be accepted by the user or Codex.
