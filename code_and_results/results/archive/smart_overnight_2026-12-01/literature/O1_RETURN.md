# Lane O1 return: primary-source gap resolution

**Lane O1 started 2026-12-02T04:11:47Z** (`date -u`, 2026-12-01 22:11:47 America/Chicago) and **ended 2026-12-02T04:29:48Z** (`date -u`). Active time was about 18 minutes, within the 2.5-hour allowance. Retrieval timestamps come from local file modification times converted to UTC and are recorded in `artifacts/smart_overnight/2026-12-01/literature/retrieval_manifest.json`, which is git-ignored.

This is factual source work only. It contains no novelty verdict, no clinical claim and no manuscript prose. Codex owns interpretation.

## Gap status

| Gap | Status | One-line result |
|---|---|---|
| G1 | PARTIALLY_RESOLVED | ISL Sec 6.1.3, p. 214 gives a verified secondary description. The ESL author site was bot-blocked again and was not bypassed. The origin is UNRESOLVED. The project selector moves toward the unedited model, which adapts the textbook rule rather than applying it. |
| G2 | RESOLVED (scope-bounded) | The official package is Extended Data Figs 1-8 plus the Reporting Summary, with no supplementary tables or Source Data. None of it reports Brier score, log loss, calibration slope/intercept or a reliability plot. Calibration is stated only as a generic procedure. |
| G3 | RESOLVED | Primary Methods wording was extracted, covering both branches, the negative class, 30-day adjudication, the exclusions and the site split. It is corroborated by the Reporting Summary and the registry, with recorded wording differences ("severe" vs "significant"; assay generation stated only in Results; registry time frame). |
| G4 | PARTIALLY_RESOLVED | L01 has a single version. L02 is UNCHANGED, but its post-hoc passage is Sec 7.2 in PMLR. L04 (KDD) and L09 (published) are MATERIALLY CHANGED. L03 and L20 were ACCESS_BLOCKED by publisher challenges, which were not bypassed. |
| G5 | RESOLVED as bounded absence | Within the inspected citer sets and searches, no source measures EBM/GA2M pair-term resampling stability. Related work that limits novelty is preserved: iRF bootstrap-stable interactions, bootstrap inclusion fractions, EBM main-effect inference with bootstrap undercoverage, and prediction-level instability. |
| G6 | PARTIALLY_RESOLVED | No data dictionary, units file or license exists. Repository lineage, extraction pipeline, missingness and imputation statements, linkage method, registry and enrolment window are established. Units, pre- versus post-imputation state of the release, and repeat-patient status remain UNRESOLVED. |
| G7 | UNCHANGED | No concrete official release was found. The registry IPD statement is "No", and raw SMART binaries remain request-only. |

## Counts

- **New ledger entries:** 24 (O01-O24).
- **New unique primary work families screened:** 9, within the limit of 12. They are ISL (O09), Fang et al. 2026 (O17), Lengerich/Xing/Caruana (O18), iRF (O19), Royston & Sauerbrei (O20), Meta-ANOVA (O21), Rashomon sparse GAMs (O22), SIAN (O23) and Carriero et al. 2026 (O24).
- **Discovered but not retrieved:** 1 (CART 1984, O10).
- **The other entries are existing families,** covering new versions, supplements or registry records: L01, L02, L03, L04, L09, L16, L17, L20 and L21.
- **Deep full-text extractions:** 6, within the limit of 6. They are the SMART supplements (O01/O02), L02 PMLR (O12), L04 KDD (O14), L09 published version (O15), O17 and O18.
- **Targeted single-passage check (not deep):** ISL (O09).
- **Abstract-only screens:** 6 (O19-O24).
- **ACCESS_BLOCKED:** 3: ESL author site, ScienceDirect (L03) and Taylor & Francis (L20). None was bypassed and none was retried.
- **One-off HTTP 403s, not retried:** the arXiv export API.
- **Claim checks:** 15, all self-review by the extracting agent, so not independent. The results are 11 VERIFIED, 1 VERIFIED_WITH_WORDING_CORRECTION, 1 VERIFIED_WITH_SCOPE_LIMIT, 1 VERIFIED_ABSTRACT_ONLY and 1 CORRECTED.
- **Qualifications to first-packet statements:** 11 (Q1-Q11), plus 3 re-confirmations.

## Boundaries observed

- No SMART CSV, notebook or notebook output was opened. GitHub was read through repository metadata and the README only, given the historical BI-1 incident.
- No clinical rows were read and no units were derived from values.
- No patient-data download, no external scoring, no emails and no accounts.
- A generic user-agent was used.
- The first packet and its receipt were not modified.
- Copyrighted PDFs and texts stay only in the ignored cache.

## Files written

- `docs/results/smart_overnight_2026-12-01/gap_resolution.csv`
- `docs/results/smart_overnight_2026-12-01/literature/source_ledger.csv`
- `docs/results/smart_overnight_2026-12-01/literature/extractions.jsonl` (15 records)
- `docs/results/smart_overnight_2026-12-01/literature/version_differences.md`
- `docs/results/smart_overnight_2026-12-01/literature/qualifications.md`
- `docs/results/smart_overnight_2026-12-01/literature/claim_checks.json`
- `docs/results/smart_overnight_2026-12-01/literature/O1_RETURN.md`
- Local, ignored: `artifacts/smart_overnight/2026-12-01/literature/` (66 cached files plus `retrieval_manifest.json` with URL, bytes, SHA256 and mtime)

## Items relevant to Codex decisions (factual, not interpretive)

1. **L01 algorithm details.** L01 builds its LASSO features from term contributions on the **training** data and selects lambda on the test set (Algorithm 1, steps 2-4). Card A's proposed out-of-fold feature construction therefore departs from L01 by design.
2. **L04 is now peer-reviewed.** Post-hoc, no-retrain editing of EBM terms, including pair heatmaps and validation-sample metric feedback, is documented in a peer-reviewed KDD paper (L04 family).
3. **SMART calibration reporting.** The SMART article package reports no calibration-performance or proper-scoring result. That absence is bounded to the inspected items.
