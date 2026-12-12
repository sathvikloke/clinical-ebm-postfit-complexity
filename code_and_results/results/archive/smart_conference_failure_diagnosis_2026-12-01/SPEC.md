# Post-result failure diagnosis for the conference scope

Codex owns this analysis of existing aggregate tables. All v6 outcomes and the earlier selection-regret diagnostic were already inspected; the work is descriptive and exploratory. No clinical rows, model calls, fitting, new predictions or resampling are permitted.

Inputs: v6 `selected_alpha.csv`, `profile_metrics.csv`, and `arm_metrics.csv` under `docs/results/smart_recipe_shrinkage_v6/`.

Questions and fixed outputs before calculation:
1. Explain conservative-rule fallback by computing the training BCE gap between GLOBAL and the training-best profile, its stored one-SE allowance, the difference allowance-minus-gap, baseline eligibility, and allowance/gap where the gap is strictly positive. Summarize full and half counts and medians. Ties or zero gaps have undefined ratios, not infinity.
2. For every fixed alpha in {0,.25,.5,.75,1}, preserve all five raw and calibrated evaluation metrics in both full and half lanes. Compute within-context differences to alpha 1, then average half contexts within fold, folds within repeat and repeats within lane. Report all cells and repeats; do not select a best alpha for a new performance claim.
3. For existing RAW_ADAPT versus GLOBAL, compare raw and calibrated BCE differences using `arm_metrics.csv`; describe the change in the difference after profile-specific calibration. This is a diagnostic contrast, not a causal decomposition. Confirm the calibrated family differences match the previous saved analysis.
4. For each original fixed alpha, count favorable/adverse/tied BCE differences versus baseline within each lane and view (1e-12 tolerance). Contexts are dependent, not independent patients. No p-values, confidence intervals or population extrapolation.

These checks distinguish an exactly implemented conservative fallback, whether attenuation profiles themselves already worsen half-data loss, and whether the observed pattern appears before or after profile-specific calibration. They cannot establish that changing selection or calibration would improve a model or isolate the causal effect of sample size.
