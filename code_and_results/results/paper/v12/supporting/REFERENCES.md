# Bibliographic records with provenance

**Status: manuscript insertion is pending Codex.** This record packages bibliographic information that already exists in project records. It is not a fresh literature review, and it does not change the manuscript. No DOI or publication metadata was added here unless an existing project record already contains it.

## A. The 14 entries of the working manuscript bibliography

Provenance: verbatim block extracted from the v2 draft's `manuscript.tex` (source SHA-256 `855e4b9a7cd6277016c03c3987fe15c6113fa1c845da36ddf76fa1a9ed298ef8`), which the v3 build reads. Release copy: [bibliography_v2_block.tex](../inputs/bibliography_v2_block.tex); extraction record: [bibliography_extraction.json](../../../provenance/v12/bibliography_extraction.json). The entries below are transcribed from that block with LaTeX markup removed; the `.tex` file remains the authoritative text.

| Key | Record |
|---|---|
| `lou2013` | Y. Lou, R. Caruana, J. Gehrke, and G. Hooker, "Accurate intelligible models with pairwise interactions," in Proc. ACM SIGKDD, 2013, pp. 623-631, doi: 10.1145/2487575.2487579. |
| `nori2019` | H. Nori, S. Jenkins, P. Koch, and R. Caruana, "InterpretML: A unified framework for machine learning interpretability," arXiv:1909.09223, 2019. |
| `vancalster2019` | B. Van Calster, D. J. McLernon, M. van Smeden, L. Wynants, and E. W. Steyerberg, "Calibration: The Achilles heel of predictive analytics," BMC Med., vol. 17, Art. no. 230, 2019, doi: 10.1186/s12916-019-1466-7. |
| `greenwell2023` | B. M. Greenwell, A. Dahlmann, and S. Dhoble, "Explainable boosting machines with sparsity: Maintaining explainability in high-dimensional settings," arXiv:2311.07452, 2023. |
| `wang2022` | Z. J. Wang et al., "Interpretability, then what? Editing machine learning models to reflect human knowledge and values," in Proc. ACM SIGKDD, 2022, pp. 4132-4142, doi: 10.1145/3534678.3539074. |
| `vancalster2020` | B. Van Calster, M. van Smeden, B. De Cock, and E. W. Steyerberg, "Regression shrinkage methods for clinical prediction models do not guarantee improved performance: Simulation study," Stat. Methods Med. Res., vol. 29, no. 11, pp. 3166-3178, 2020, doi: 10.1177/0962280220921415. |
| `riley2021` | R. D. Riley et al., "Penalization and shrinkage methods produced unreliable clinical prediction models especially when sample size was small," J. Clin. Epidemiol., vol. 132, pp. 88-96, 2021, doi: 10.1016/j.jclinepi.2020.12.005. |
| `cawley2010` | G. C. Cawley and N. L. C. Talbot, "On over-fitting in model selection and subsequent selection bias in performance evaluation," J. Mach. Learn. Res., vol. 11, pp. 2079-2107, 2010. |
| `smart2023` | S. S. Al-Zaiti et al., "Machine learning for ECG diagnosis and risk stratification of occlusion myocardial infarction," Nat. Med., vol. 29, pp. 1804-1813, 2023, doi: 10.1038/s41591-023-02396-3. |
| `ctg` | D. Campos and J. Bernardes, "Cardiotocography," UCI Machine Learning Repository, 2000, doi: 10.24432/C51S4N. |
| `arrhythmia` | H. Guvenir, B. Acar, H. Muderrisoglu, and R. Quinlan, "Arrhythmia," UCI Machine Learning Repository, 1997, doi: 10.24432/C5BS32. |
| `diabetes` | J. Clore, K. Cios, J. DeShazo, and B. Strack, "Diabetes 130-US hospitals for years 1999-2008," UCI Machine Learning Repository, 2014, doi: 10.24432/C5230J. |
| `strack2014` | B. Strack et al., "Impact of HbA1c measurement on hospital readmission rates: Analysis of 70,000 clinical database patient records," BioMed Res. Int., vol. 2014, Art. no. 781670, 2014, doi: 10.1155/2014/781670. |
| `lengerich2020` | B. Lengerich, S. Tan, C.-H. Chang, G. Hooker, and R. Caruana, "Purifying interaction effects with the functional ANOVA: An efficient algorithm for recovering identifiable additive models," in Proc. AISTATS, PMLR, vol. 108, 2020, pp. 2402-2412. |

Transcription notes: LaTeX `--` page and year ranges are shown as a single hyphen, `\emph{et al.}` as "et al.", and LaTeX quotation marks as straight quotes. No other text was changed.

## B. Verified sigmoid and smoothed-target source (to be added)

| Field | Value |
|---|---|
| Authors | H.-T. Lin, C.-J. Lin and R. C. Weng |
| Title | "A note on Platt's probabilistic outputs for support vector machines" |
| URL | https://www.csie.ntu.edu.tw/~cjlin/papers/plattprob.pdf |
| Locator | Page 1, equations (1)-(2): the sigmoid model and the smoothed targets `(N+ + 1)/(N+ + 2)` and `1/(N- + 2)` |
| Verified by | Codex, 2026-12-06 |
| Provenance | Reassessment response, primary-source check 2 (research `docs/paper/REASSESSMENT_RESPONSE_2026-12-06.md`, not bundled); [termwise decision record](../../../evidence/regularized_head_analysis_v10/TERMWISE_DECISION_AND_PRIOR_WORK.md), section "D1 calibration citation gap" |
| Supports | The sigmoid recalibration and class-count-smoothed targets used by the historical scalar calibration and extended by the free and ridge heads ([METHODS.md](METHODS.md) sections 2, 3 and 5). It does not establish the two-component extension or the ridge penalty, which are this study's specified procedures. |
| Journal metadata | An existing project record lists the published article as *Machine Learning* 68, 267-276 (2007), DOI 10.1007/s10994-007-5018-6 ([termwise decision record](../../../evidence/regularized_head_analysis_v10/TERMWISE_DECISION_AND_PRIOR_WORK.md)). That metadata was not re-checked in V12. |

This record replaces the earlier lane statement that no primary calibration source had been verified. The earlier statement is preserved unchanged in its original file ([v10 method details](../../../evidence/manuscript_strengthening_v10/diagnostics/METHOD_DETAILS.md), "Bibliographic note") because it was accurate for that lane.

## C. Additional record already present in project files

The [termwise decision record](../../../evidence/regularized_head_analysis_v10/TERMWISE_DECISION_AND_PRIOR_WORK.md) also records publisher metadata for the original sigmoid chapter and recommends citing it with Lin et al.:

J. C. Platt, "Probabilities for SV Machines," in *Advances in Large-Margin Classifiers*, MIT Press, 2000, chapter 5, DOI 10.7551/mitpress/1113.003.0008.

That record states that the publisher search record verified the chapter metadata but the full publisher text was not accessible, and that the older 1999 preprint (longer title) must not be merged with this chapter record. Whether to insert it is a Codex decision.

## D. Prior-work locators used in the supporting methods

- Greenwell, Dahlmann and Dhoble (`greenwell2023`): Algorithm 1, section 3.2 and Appendix A of arXiv 2311.07452 v1 (the arXiv record lists only v1, submitted November 13, 2023), as cited in the [termwise decision record](../../../evidence/regularized_head_analysis_v10/TERMWISE_DECISION_AND_PRIOR_WORK.md).

## Discrepancies for Codex

1. **Lin et al. URL.** The contract and the reassessment response give `https://www.csie.ntu.edu.tw/~cjlin/papers/plattprob.pdf`. The [termwise decision record](../../../evidence/regularized_head_analysis_v10/TERMWISE_DECISION_AND_PRIOR_WORK.md) links the author full text at `https://www.csie.ntu.edu.tw/~htlin/paper/doc/plattprob.pdf`. Both are recorded here; section B uses the contract's URL. Whether both host the same document was not checked in V12.
2. **Bibliography completeness.** Neither Lin et al. nor Platt appears in the 14-entry block. Their insertion, and the bibliography count, remain pending Codex.
