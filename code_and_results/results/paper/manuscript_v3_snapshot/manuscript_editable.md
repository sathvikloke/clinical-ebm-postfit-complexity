# Evaluating Post-Fit Complexity in Clinical Explainable Boosting Machines

Mishka Hota¹, Sathvik Loke²³, Aarav Shah¹, Sagar Raut¹², and Adhrit Krishnamoorthy¹

¹ Neuqua Valley High School

² Somn Labs

³ Illinois Mathematics and Science Academy

Corresponding author: Sathvik Loke

# Abstract

Editing an interpretable prediction model can improve its probabilities without relearning its component functions, but the appropriate amount of post-fit flexibility remains a model-development choice. We compared scalar interaction attenuation, free and ridge-regularized two-component heads, and nonnegative penalized termwise reweighting in explainable boosting machines across four clinical prediction tasks. The exploratory retrospective evaluation combined geographic occlusion myocardial infarction data with repeated grouped evaluations of cardiotocography, arrhythmia and diabetes readmission. Scalar selection reduced full-training binary cross-entropy relative to its calibrated parent by 1.21% on SMART and 4.48% on Arrhythmia. Ridge added a 0.22% reduction relative to selected scalar on geographic SMART records, but remained 10.94% worse under half-training Arrhythmia. Termwise reweighting increased loss relative to selected scalar in all nine task/training settings. Additive and boosted-tree controls remained competitive, and greater selector nesting supplied no resolved full-training primary advantage. These findings distinguish parent-model improvement, competitiveness with other predictors and the incremental value of post-fit flexibility. They provide empirical guidance for evaluating model edits while retaining task-specific controls.

# Introduction

Interpretable clinical prediction models must balance the information captured by interactions against the stability of the resulting risk estimates. Explainable boosting machines (EBMs) expose fitted main effects and pairwise contributions, making it possible to edit their relative weights without relearning the functions \[1, 2\]. Such an edit is useful only if it improves the probabilities produced by the model and remains competitive with other predictors. Ranking performance alone does not establish probability quality \[3\].

Post-fit editing is established. Greenwell *et al.* studied nonnegative penalized reweighting of individual EBM terms \[4\], and GAM Changer supports human-directed editing of fitted functions \[5\]. Shrinkage and model selection can themselves be uncertain, especially with limited data \[6, 7, 8\]. These findings motivate comparing several levels of editing flexibility within the same clinical prediction problems.

We evaluate scalar interaction attenuation, free and regularized aggregate heads, and individual term weights on occlusion myocardial infarction (OMI) prediction from released ECG measurements and three additional clinical tasks. The contribution is a controlled empirical comparison that separates improvement over a fitted parent, competitiveness with separately trained predictors, and the value of additional selection or head flexibility. Shared final profiles isolate selector changes from final fitting, while full and complementary-half training reveal how the comparisons change with available data. The resulting evidence informs model development rather than prescribing one universally preferred edit.

# Methods

## Data and evaluation

SMART provides age and 73 released ECG measurements with an adjudicated OMI endpoint \[9\]. We analyzed its development and geographic releases separately. The other tasks are non-normal fetal state in cardiotocography (CTG), defined arrhythmia and readmission within 30 days \[10, 11, 12, 13\]. CTG excludes both label columns. Arrhythmia compares classes 2–15 with class 1 and excludes 22 unclassified records. Diabetes uses 47 discharge-record features. After excluding expired or hospice discharges, we selected the smallest numeric encounter identifier per patient, then sampled 20,000 patient IDs by a label-blind hash. Encounter ordering was not verified as chronological.

| Dataset           | Records | Events | Groups | Inputs |
|:------------------|--------:|-------:|-------:|-------:|
| SMART development |   4,026 |    210 |  4,023 |     74 |
| SMART geographic  |   3,287 |    209 |  3,287 |     74 |
| CTG               |   2,126 |    471 |  2,112 |     21 |
| Arrhythmia        |     430 |    185 |    430 |    279 |
| Diabetes          |  20,000 |  1,832 | 20,000 |     47 |

**Table I. Included Records and Evaluation Groups**

Events follow each task’s endpoint. Diabetes groups use patient IDs. Other groups link identical original predictor vectors, including missingness.

Development and public-task evaluations used three repeats of five stratified group folds. Each outer training set was also divided into complementary group-stratified halves, both evaluated on the unchanged outer fold. SMART geographic evaluation used three full-development fits. Repeated evaluations do not increase cohort size. All task outcomes had been examined in earlier project stages, so these are exploratory follow-up comparisons.

## Aggregate and termwise reweighting

Figure 1 summarizes the procedures and fitting inputs. Let $z=M+I$ be the native EBM logit, with $I$ summing stored pair terms and $M=z-I$ including the intercept. Scalar attenuation changes the score to $M+\alpha I$ for $\alpha\in\{0,0.25,0.50,0.75,1\}$, followed by sigmoid calibration. GLOBAL is the calibrated $\alpha=1$ parent. Removing pairs differs from separately fitting an additive EBM, and stored pairs can include lower-order components \[14\].

The exact scalar and free two-component heads are 

$$
\begin{aligned}
q_\alpha(x)&=\operatorname{expit}\{c_\alpha+t_\alpha[M(x)+\alpha I(x)]\},\\
q_{\mathrm{free}}(x)&=\operatorname{expit}\{b+\beta_M M(x)+\beta_I I(x)\}.
\end{aligned}
$$

 Both fit training-derived out-of-fold (OOF) components with Platt-smoothed targets $(n_1+1)/(n_1+2)$ for positives and $1/(n_0+2)$ for negatives, where $n_1,n_0$ are fitting class counts. Their slopes are unconstrained. The free head adds one fitted coefficient and contains the exact scalar profiles. Ridge uses the same form and minimizes mean smoothed logistic loss plus $\lambda(w_M^2+w_I^2)/2$ on standardized slopes, leaving the intercept unpenalized. Standardization and smoothing use fitting-subset statistics. The penalty grid is $\{0,10^{-5},10^{-4},10^{-3},10^{-2},0.1,1,10\}$. Three nested selection folds minimize mean held-fold BCE, with ties within $10^{-12}$ favoring the largest penalty. The chosen penalty is fitted on ordinary final OOF components. Zero-penalty selections reuse the free head exactly.

For native main and pair columns $Z$, the termwise comparator fits 

$$
\min_{b,\,\beta\geq0}\ \frac{1}{n}\sum_i\ell\{y_i,b+Z_i\beta\}+\lambda\sum_j\beta_j,
$$

 where $\ell$ is logistic loss. It uses hard labels, raw unstandardized terms and a fresh unpenalized intercept. Constant fitting columns receive zero weight. Each clone fits its own training contributions and a path $\lambda_k=10^{-k/8}\lambda_{\max}$ for $k=0,\ldots,32$, where $\lambda_{\max}=\max(0,\max_j Z_j^\top(y-\bar y)/n)$ over nonconstant columns is the zero-slope optimality bound. The pooled held-fold loss selects the ratio, with $10^{-12}$ ties favoring the smallest $k$. The final parent refits that ratio on its own training contributions. Only the ratio index transfers across models. This declared adaptation of termwise editing \[4\] differs from the aggregate heads in fitting ancestry, targets and constraints as well as granularity. No head receives a second calibration stage.

![Figure 1](assets/operation_print.png)

**Figure 1.** Post-fit procedures and their fitting inputs. Scalar attenuation restricts relative main/pair weighting, free and ridge heads estimate two weights, and termwise editing weights native functions individually. Fitting ancestry and targets differ across procedures. Here $\sigma$ is the logistic link and $f_j$ a native term contribution. All final comparisons share evaluation records within a context.

## Selection and separately fitted controls

Scalar selectors reused one final parent and five calibrated profiles. The earlier selector’s OOF learners could include a selection fold. Nested calibration excluded that fold from upstream learners, reducing their training size from approximately $2|T|/3$ to $4|T|/9$. Minimum-loss selection chose the smallest factor within $10^{-12}$ of minimum mean BCE. Paired allowance chose the largest factor whose excess loss was within its paired three-fold standard error plus $10^{-12}$. The specified primary used nested minimum on SMART and nested paired allowance on the other tasks.

Interaction EBMs used 50 pairs, 128 main bins, 16 pair bins, L2 coefficient 1, learning rate 0.015 and at most 5,000 rounds with patience 100. Additive EBMs were fitted separately. Public-task histogram gradient boosting (HGB) selected among four recipes crossing 7 or 15 leaves with L2 coefficients 1 or 10, using 200 iterations, learning rate 0.05 and minimum leaf size 20. Ranking-based and BCE-based selection optimized raw predictions before calibration. SMART reused its four-recipe ranking search, except development-half HGB used the existing fixed 15-leaf, L2=1 recipe. The post-fit extensions reused all parent fits and partitions.

## Metrics and numerical verification

The principal metric was natural-log BCE, clipping probabilities to $[10^{-15},1-10^{-15}]$. Relative differences were $100(\bar L_a-\bar L_b)/\bar L_b$, so negative values favor the first method. Metrics were averaged over complementary halves within fold, then folds and repeats equally. Geographic metrics were averaged across three fits. Predictions were not ensembled. Secondary metrics were AP, AUROC, standardized partial AUROC at false-positive rate at most 0.10, and Brier score.

Each extension fixed its analysis before new outcome joins. Free-head primary contrasts used selected exact scalar and the exact unattenuated profile. Ridge used free and selected scalar references, and termwise used ridge and selected scalar references. We retained all earlier comparisons. Each block used 10,000 unstratified group resamples with common multiplicities across methods and evaluations. Pointwise 2.5th–97.5th percentile ranges condition on saved models, partitions and choices, excluding retraining uncertainty. Independent arithmetic checks reproduced joins, metrics and summary tables. Native-logit BCE supplied a separate numerical sensitivity. Original failures and subsequent verification amendments remain in the execution record.

# Results

## Parent improvement and competing predictors

Scalar selection reduced full-training SMART geographic BCE from 0.158836 to 0.156909, a relative change of $-1.21\%$ (range $[-2.20,-0.29]\%$). Arrhythmia decreased from 0.431038 to 0.411724, corresponding to $-4.48\%$ (range $[-7.94,-1.20]\%$). Both changes favored attenuation in all three repeats. CTG and Diabetes retained $\alpha=1$ in every full-training context. Table II places these gains beside the other predictors.

**Table II. Full-Training BCE Across Post-Fit Procedures and Separately Trained Models**

| Evaluation | GLOBAL | Scalar | Free | Ridge | Termwise | Additive | HGB |
|---|---:|---:|---:|---:|---:|---:|---:|
| SMART geographic | 0.158836 | 0.156909 | 0.156734 | 0.156558 | 0.161723 | 0.157949 | 0.158198 |
| CTG | 0.120842 | 0.120842 | 0.121464 | 0.121876 | 0.128437 | 0.133468 | 0.105769 |
| Arrhythmia | 0.431038 | 0.411724 | 0.416439 | 0.414030 | 0.511210 | 0.405175 | 0.415453 |
| Diabetes | 0.294433 | 0.294433 | 0.294365 | 0.294390 | 0.297280 | 0.296036 | 0.299685 |
| SMART development | 0.126942 | 0.125678 | 0.125578 | 0.126025 | 0.135398 | 0.127852 | 0.126102 |

Lower BCE is favorable. Scalar denotes selected exact-score calibration. HGB denotes the ranking-selected control. SMART rows concern one clinical task. Original Diabetes outputs retain their numerical-gate qualification, with separate same-objective sensitivity results. Conditional paired comparisons appear in Fig. 2 and complete aggregate tables.

Arrhythmia’s additive model had lower mean loss than selected scalar, CTG favored HGB, and Diabetes favored its unattenuated interaction model over the tested additive and HGB controls. Editing gains therefore did not determine the choice among separately fitted predictors. Additional selector nesting supplied no resolved advantage in the full-training primary comparisons. SMART development-half was an exception to a uniform no-gain interpretation: nested minimum improved over the earlier selector by 0.58%, while remaining 0.54% worse than GLOBAL.

## Additional flexibility and regularization

The free head reduced geographic SMART BCE by 0.11% relative to selected exact scalar. Ridge extended that reduction to $-0.22\%$ (range $[-0.33,-0.11]\%$), with mean loss 0.156558 versus 0.156909. Ridge also improved Brier score by 0.000064, while AP and AUROC ranges included zero. The geographic benefit was a small probability-quality improvement.

On Arrhythmia half training, free-head BCE was 0.610080, compared with 0.528596 for selected scalar. Ridge lowered the free-head loss to 0.586431, a 3.88% reduction, but remained $+10.94\%$ (range $[+5.89,+16.37]\%$) relative to selected scalar. Its full-training scalar comparison was $+0.56\%$ (range $[-1.80,+3.10]\%$). Fig. 2 shows the complete training-amount pattern, while Fig. 3 separates improvement over the higher-loss free head from competitiveness with the scalar and additive controls.

![Figure 2](assets/comparison_print.png)

**Figure 2.** Distinct model-choice comparisons under full and complementary-half training. Panel (a) uses historical selected scalar versus GLOBAL. Panels (b)–(d) compare free, ridge and termwise heads with selected exact scalar. Negative relative BCE favors the first procedure. Bars are pointwise 95% group-reweighting ranges conditional on saved fits and choices. F and H denote full and half training. Panel scales differ. SMART geographic has only full training. Diabetes retains the original numerical-gate qualification, with its sensitivity controls reported separately.

Historical diagnostics localized much of the free head’s Arrhythmia half-training excess loss to one context. Its interaction-score standard deviation was 20.19 times larger on final-parent evaluation inputs than on OOF fitting inputs. Ridge reduced that context’s BCE from 2.419482 to 1.800990, while selected scalar remained at 0.511355. The score-scale change coincided with concentrated confident errors, but its causal role was not isolated.

## Termwise editing and numerical controls

Termwise BCE exceeded selected scalar in all nine settings, with relative differences from 0.97% to 24.16%. All nine corresponding pointwise ranges favored scalar. Its full-training changes were $+3.07\%$ (range $[+0.39,+5.99]\%$) on SMART geographic and $+24.16\%$ (range $[+13.38,+37.39]\%$) on Arrhythmia. All AP, AUROC, partial-AUROC and Brier point estimates also favored scalar and ridge. Termwise BCE also exceeded ridge in all nine settings, with eight ranges favoring ridge and the Arrhythmia half-training range including zero. In contextual comparisons, termwise improved full CTG loss over additive by 3.77% and full Diabetes loss over ranking-selected HGB by 0.80%. Those gains did not displace the stronger EBM references.

![Figure 3](assets/arrhythmia_print.png)

**Figure 3.** Absolute Arrhythmia BCE across training amounts. Ridge improves on the free head under half training, while scalar and additive remain better. Termwise is also worse than scalar. Bars show marginal conditional ranges. Comparisons use paired differences rather than interval overlap.

The completed termwise comparison covered all 183 contexts. Its original reference-solver failures were resolved by an independent solver check with unchanged primary heads and exports. Selected path indices ranged from 1 to 20, away from either grid endpoint. Native-logit and probability BCE differed by at most $5.81\times10^{-12}$ across the included method/setting means. Earlier exact-versus-clipped and solver controls were likewise negligible. Thus, the observed performance differences were not explained by clipping or a demonstrated optimization defect.

# Discussion

The study demonstrates useful scalar parent-model gains while showing why they must be distinguished from broader model choice. Adding ridge regularization produced a small geographic OMI improvement and reduced a severe free-head loss, yet left the simpler Arrhythmia scalar model preferable. Individual term editing did not improve the primary references under this protocol. Together, these comparisons show what progressively different post-fit procedures added to the same evaluation, including where their favorable comparisons stopped.

This evidence complements established termwise editing and shrinkage work \[4, 6, 7\]. The computational contribution is the controlled comparison of parent edits, alternative predictors and selection procedures using shared final profiles, numerical controls and matched training amounts. For researchers developing interpretable risk predictors, it provides a concrete basis for evaluating the benefit of an edit after calibration and against separately fitted models. These comparisons do not isolate parameter count or penalization as causes.

## Limitations and future work

Prior outcome exposure makes the extensions exploratory. The four tasks are not four independent OMI validations, and resampling excludes rebuilding the training process. Outside Diabetes, groups are not verified patient identities. HGB searches were bounded and optimized raw metrics. Earlier SMART work found higher partial AUROC with a larger search. Original Diabetes convergence failures, SMART ancestry gaps and verification deviations remain disclosed in the execution record. A same-objective Diabetes sensitivity changed mean BCE by at most $8.594\times10^{-12}$ without changing rankings or decisions. New independent data would test transferability, while a matched-ancestry head comparison could distinguish mechanisms. Probability-loss gains do not establish treatment benefit or deployment readiness.

# Conclusion

Scalar attenuation improved calibrated parent loss on SMART and Arrhythmia, while ridge supplied a small further SMART gain. More flexible editing did not consistently improve the selected scalar procedure, and separate model classes remained competitive. The findings make parent improvement, alternative-model choice and incremental post-fit flexibility distinct parts of an empirical evaluation.

# Acknowledgments

We acknowledge the investigators who released the source datasets. OpenAI Codex assisted with literature synthesis, statistical analysis and interpretation, figure-generation code, and text in the abstract and Sections I–V of this working draft. Anthropic Claude assisted with scientific implementation and experiment execution. Human authors will rewrite, verify and approve the final manuscript. AI tools are not authors.

# References

1.  Y. Lou, R. Caruana, J. Gehrke, and G. Hooker, “Accurate intelligible models with pairwise interactions,” in *Proc. ACM SIGKDD*, 2013, pp. 623–631, doi: 10.1145/2487575.2487579.

2.  H. Nori, S. Jenkins, P. Koch, and R. Caruana, “InterpretML: A unified framework for machine learning interpretability,” *arXiv:1909.09223*, 2019.

3.  B. Van Calster, D. J. McLernon, M. van Smeden, L. Wynants, and E. W. Steyerberg, “Calibration: The Achilles heel of predictive analytics,” *BMC Med.*, vol. 17, Art. no. 230, 2019, doi: 10.1186/s12916-019-1466-7.

4.  B. M. Greenwell, A. Dahlmann, and S. Dhoble, “Explainable boosting machines with sparsity: Maintaining explainability in high-dimensional settings,” *arXiv:2311.07452*, 2023.

5.  Z. J. Wang *et al.*, “Interpretability, then what? Editing machine learning models to reflect human knowledge and values,” in *Proc. ACM SIGKDD*, 2022, pp. 4132–4142, doi: 10.1145/3534678.3539074.

6.  B. Van Calster, M. van Smeden, B. De Cock, and E. W. Steyerberg, “Regression shrinkage methods for clinical prediction models do not guarantee improved performance: Simulation study,” *Stat. Methods Med. Res.*, vol. 29, no. 11, pp. 3166–3178, 2020, doi: 10.1177/0962280220921415.

7.  R. D. Riley *et al.*, “Penalization and shrinkage methods produced unreliable clinical prediction models especially when sample size was small,” *J. Clin. Epidemiol.*, vol. 132, pp. 88–96, 2021, doi: 10.1016/j.jclinepi.2020.12.005.

8.  G. C. Cawley and N. L. C. Talbot, “On over-fitting in model selection and subsequent selection bias in performance evaluation,” *J. Mach. Learn. Res.*, vol. 11, pp. 2079–2107, 2010.

9.  S. S. Al-Zaiti *et al.*, “Machine learning for ECG diagnosis and risk stratification of occlusion myocardial infarction,” *Nat. Med.*, vol. 29, pp. 1804–1813, 2023, doi: 10.1038/s41591-023-02396-3.

10. D. Campos and J. Bernardes, “Cardiotocography,” *UCI Machine Learning Repository*, 2000, doi: 10.24432/C51S4N.

11. H. Guvenir, B. Acar, H. Muderrisoglu, and R. Quinlan, “Arrhythmia,” *UCI Machine Learning Repository*, 1997, doi: 10.24432/C5BS32.

12. J. Clore, K. Cios, J. DeShazo, and B. Strack, “Diabetes 130-US hospitals for years 1999–2008,” *UCI Machine Learning Repository*, 2014, doi: 10.24432/C5230J.

13. B. Strack *et al.*, “Impact of HbA1c measurement on hospital readmission rates: Analysis of 70,000 clinical database patient records,” *BioMed Res. Int.*, vol. 2014, Art. no. 781670, 2014, doi: 10.1155/2014/781670.

14. B. Lengerich, S. Tan, C.-H. Chang, G. Hooker, and R. Caruana, “Purifying interaction effects with the functional ANOVA: An efficient algorithm for recovering identifiable additive models,” in *Proc. AISTATS*, PMLR, vol. 108, 2020, pp. 2402–2412.
