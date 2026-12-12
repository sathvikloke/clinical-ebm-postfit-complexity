# Version and identity map (Lane O1, G4)

Lane O1, 2026-12-02 UTC. Each row is one work family. A publisher version and its preprint are the same work, not two contributions. Only decision-relevant content was compared: equations, selection data, calibration, datasets, limitations and claims. Counts and results are never mixed across versions. Source IDs refer to `source_ledger.csv` (O-ids) and the first packet's `papers.csv` (L-ids).

| Family | Version read in first packet | Published or other version checked now | Access | Status |
|---|---|---|---|---|
| L01 Greenwell et al., EBMs with Sparsity | arXiv 2311.07452 v1 (2023-11-13) | No published version located: the arXiv abs page lists v1 only, with no journal ref or DOI. Crossref and OpenAlex title searches return no journal or proceedings record (O11). | n/a | UNCHANGED (single version) |
| L02 Lengerich et al., Purifying Interaction Effects | arXiv 1911.04974 v3 (2020-05-01, comment "AISTATS 2020") | PMLR v108 proceedings PDF, 10 pp. (O12) | Read | UNCHANGED for decision-relevant claims; locator differs |
| L03 Yang, Zhang & Sudjianto, GAMI-Net | arXiv 2003.07132 v2 (2021-06-02) | Pattern Recognition 120:108192, Dec 2021; Crossref record created 2021-07-20; Elsevier user license (O13) | ScienceDirect robot check (HTTP 403), not bypassed | INACCESSIBLE |
| L04 Wang et al., GAM Changer | arXiv 2112.03245 v1 (NeurIPS 2021 Research2Clinics workshop, 7 pp.) | KDD 2022 full paper "Interpretability, Then What?", pp. 4132-4142, DOI 10.1145/3534678.3539074; read as arXiv 2206.15465 v1 "Accepted at KDD 2022" (O14) | Read (accepted version); ACM DL typeset version (CC BY 4.0) not opened | MATERIALLY CHANGED (expanded); same operation |
| L09 Riley & Collins, Stability of clinical prediction models | arXiv 2211.01061 v1 (2022-11-02) | Biometrical Journal 65(8):2200302, published 2023-07-19 (Crossref issued date), PMC10952221, CC BY 4.0 (O15) | Read | MATERIALLY CHANGED (terminology and added displays); core framework unchanged |
| L20 Bates, Hastie & Tibshirani, Cross-validation | arXiv 2104.00673 v4 (2022-07-18) | JASA 119:1434-1445, DOI 10.1080/01621459.2023.2197686 (Crossref online 2023-05-15; no license recorded) (O16) | Taylor & Francis challenge page (HTTP 403), not bypassed | INACCESSIBLE |
| L16 Al-Zaiti et al., SMART (Nature Medicine 2023) | PMC text, historical cache P0001 | Publisher page, Extended Data Figs 1-8 and Reporting Summary (O01-O03) | Read | Same version; supplements newly inspected (see G2 and G3) |
| O17 Fang et al., Statistical Inference for EBMs | (new) | arXiv 2601.18857 v2 (2026-03-30, "Accepted to AISTATS 2026 (poster)"); proceedings version not opened | Read | n/a |
| O18 Lengerich, Xing & Caruana, Dropout as a Regularizer of Interaction Effects | (new) | arXiv 2007.00823 v2 (2021-10-17); OpenAlex lists AISTATS 2022; proceedings version not opened | Read | n/a |

## Details by family

### L02: PMLR versus arXiv v3 (UNCHANGED)
- **Interaction conjecture.** Identical in both versions. The authors infer from MIMIC-III purification results that tree-based models tend to estimate high-variance interaction effects, and that regularizing them could improve predictive accuracy. It is a belief, not an experiment. Location: PMLR Sec 6.3, PDF p. 7; arXiv Sec 6.3.
- **Post-hoc regularization passage.** The content is the same: ongoing work on simplifying main effects, with preliminary and modest test-accuracy gains in some cases. The section number differs: **PMLR Sec 7.2**, PDF p. 8, versus arXiv Sec 7.3. Cite with the version-specific locator.
- **Length.** PMLR has 10 pages and arXiv 21. The arXiv appendices were not compared.

### L04 family: KDD 2022 versus workshop demo (MATERIALLY CHANGED, same operation)
- **Operation.** Unchanged. Users manually edit fitted GAM/EBM shape functions without retraining: monotone projection by weighted isotonic regression over bins, interpolation, dragging and alignment. Pairwise interaction terms are shown as heatmaps (KDD Sec 3.1 and visualization appendix).
- **Selection and validation data.** New in KDD: the Metric Panel recomputes performance on user-supplied validation samples after each edit. These can be a subset of the training data or a separate validation set, with global, region and slice scopes (KDD Sec 3.2).
- **Evaluation.** New in KDD: two physician case studies (pneumonia and sepsis) in Sec 4 and a usability study with 7 data scientists in Sec 5. No systematic repeated-split predictive evaluation and no post-edit recalibration step was located.
- **Consequence for the first packet.** Post-hoc, no-retrain editing of EBM terms is now documented in a peer-reviewed full paper, not only a workshop demo. The two documents are one work family.

### L09: Biometrical Journal versus arXiv v1 (MATERIALLY CHANGED terminology)
- **Unchanged.** The four levels of prediction stability (mean, distribution, subgroup, individual) and the bootstrap re-development procedure.
- **Renamed.** The preprint abstract names an "instability index", the mean absolute difference between original and bootstrap predictions. The published version calls this the individual mean absolute prediction error (MAPE), adds an average MAPE and a MAPE instability plot (Sec 3.2.3-3.2.4), and keeps "instability index" only in a different sense, the classification instability index of Sec 5.4.
- **Added.** The published abstract adds classification and decision-curve instability plots (Sec 5.3-5.4). The procedure text suggests at least 200 bootstrap samples (Sec 3.2.1, Step 5).

### L01 (UNCHANGED, single version)
The first-packet statement "arXiv lists v1 only" was re-confirmed on 2026-12-02. The arXiv export API returned HTTP 403 once and was not retried; the abs page was used instead.

### L03 and L20 (INACCESSIBLE)
Both publisher sites served automated challenge or robot-check pages and were not bypassed. Each preprint read predates journal publication: L03 v2 is dated 2021-06-02, about seven weeks before the Crossref record was created; L20 v4 is dated 2022-07-18, about ten months before online publication. Whether the published equations, selection rules or claims differ is **unknown**.
