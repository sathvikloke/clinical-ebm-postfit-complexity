# SMART v4 source evidence: feature dictionary and targeted sources (2026-11-29)

## Scope
- Bounded evidence extraction for SMART validation v4. No model, training, scoring or patient-row access. No SMART derivation or external CSV rows were opened. Inputs were the D1 feature audit (names, order and compact flags only; no distribution columns copied), the 2026-11-26 literature inventory, the intake feature manifest, the repository's GitHub tree record, and public papers and documentation.
- `feature_dictionary.csv` has 74 rows in release order. `targeted_sources.csv` lists 12 sources (T01-T12).
- The rules applied: no meaning or unit was inferred from an abbreviation, a numeric range or general ECG knowledge. Released units are left `unknown` unless a source states the unit of the released column. Differing definitions are kept side by side.
- The manifest's derived terms (st80/tamp forward/reverse; formula in `artifacts/smart_reciprocal/v1/intake/feature_manifest.json`) are not released columns, so they are not dictionary rows. The formula itself is documented by the manifest; the physical units of its inputs remain unknown.

## Counts
- Status over 74 features: documented 0, partially_documented 29, conflicting 4, unresolved 41.
- Compact set (25): 24 partially_documented (Age, HR, 10 st80_*, 12 tamp_*) and 1 unresolved (QRSd).
- Sources by `inspected_portion`:
  - full_text 8: T01, T02, T05, T06, T07, T09, T10, T11.
  - documentation_page 3: T03 README; T04 vendor manual, with the relevant chapters read in full; T08 pinned package source and release page.
  - abstract_only 1: T12. Already in the 207 inventory: T01, T02, T03 (as P0001 code), T05, T12 (abstract-only there too).

## Key findings that change or limit the dictionary
- No feature has a verified unit. T04 (Philips DXL Physician's Guide, PH100B, Ed. 2, 2009) gives clinical-report units: ST 80ms, T AMP and R AMP in millivolts; durations and V.A.T. in ms; axes in degrees. No source says the released columns keep those units or scaling. T01 reports outlier capping, imputation and z-normalization before modelling, and the processing stage of the public release is undocumented. The local metadata audit records missing values in released columns, so the release is not the post-imputation model input. Its scaling still cannot be established from sources.
- The 554 research features (TCRT, TMD, PCA ratios, NDPV, Selvester size, concavity amplitudes, inflection axes) are not in T04. The SMART paper says extraction was run offline at Philips with an unstated algorithm version.
- VAT conflict: T02 defines it as Q onset to R peak. T04 defines it as QRS onset to the latest positive peak or latest substantial notch. The two can differ for notched QRS complexes.
- st80 leads: T02 says J+80 amplitudes were selected from all 12 leads, but the release has 10 st80 columns (no II or aVR). This is unexplained.
- The count is consistent: T01 reports 73 ECG features plus machine-stamped age, which matches the 74 released columns.
- PCA-ratio definitions in T05 and T12 (T-wave complexity, 2nd/1st eigenvalue) come from Mortara Holter processing, a different vendor. They are recorded as non-transferable.

## Method and prior-art points (no novelty verdict; Codex decides)
- T06 (Lou et al. 2013): GA2M fits main effects first. FAST then ranks all pairs on the residuals, and the top-K pairs are added.
- T08 (pinned interpret-core 0.7.8 source): integer `interactions` ranks pairs with FAST per outer bag and keeps the K pairs with the lowest mean rank. `max_interaction_bins` defaults to 64, and v4 freezes it at 16. `purify_result` and `purify_boosting` default to False, so fitted interaction terms are weighted-mean centered, not purified.
- T09 (Lengerich et al. 2020): interaction-term attributions are not identifiable without purification, and the result depends on the weighting distribution chosen.
- T10 (arXiv 2311.07452): LASSO term reweighting and pruning of fitted EBMs is existing prior art for term-reduced EBMs.
- T11 (Caruana et al. 2015): a clinical GA2M using 10 of 1,035 pairs.

## Unresolved list (41)
PR, QRSd, mfpQRSaxis, txzQRSaxis, QRSTangle, mQRSTangle, TCRTangle, Tamp, TrelAmp, fpTinfl1Axis, fpTinfl1Mag, PCA1, PCA2, PCA3, spatialTaxisDev, TMD, TMDpre, TMDpost, JTc, pctRNDPV, pctJNDPV, pctSTNDPV, pctTNDPV, QRS_PCAratio, J_PCAratio, STT_PCAratio, T_PCAratio, RNDPV, JNDPV, STNDPV, TNDPV, pcaTamp, Tasym, rmsMin, rmsVar, MIsz, latConcaveAmp, qdur_aVF, ramp_III, ramp_aVL, ramp_V4.
Conflicting (4): vat_II, vat_III, vat_V2, vat_V4. Units are unknown for all 74 features.

## How the search was bounded
- The 207-paper inventory was reused, not redone. Searches were targeted at:
  - the SMART paper and its supplement (Europe PMC full-text XML);
  - the Bouzid 2021 supplement;
  - the GitHub README at the pinned commit;
  - one web search for the Philips DXL manual;
  - one PubMed lookup (T12);
  - direct arXiv and author pages for T06, T07, T09, T10 and T11;
  - the installed interpret 0.7.8 source and its release page.
- The search stopped at 12 sources.
- Access notes:
  - pmc.ncbi.nlm.nih.gov showed a reCAPTCHA, which was not bypassed.
  - nature.com redirected to login.
  - The 2025 DXL guide edition exceeded the 10 MB fetch limit and was not read.
  - The PDFs fetched (DXL Ed. 2, Lou 2013, Nori 2019, Lengerich 2020, Greenwell 2023, Caruana 2015) were cached automatically by the fetch tool under the Claude tool-results directory. Their text was extracted in the session scratchpad. None was written into the repository.
- Inventory pointer inconsistency noticed: `literature/nearest_neighbors.csv` labels P0254 "EBM importance with correlated features", but `papers.csv` P0254 is "FAST: An Optimization Framework for Fast Additive Segmentation" (arXiv 2402.12630). That FAST is unrelated to Lou et al.'s FAST interaction detection. Not corrected here, because existing files were not modified.
