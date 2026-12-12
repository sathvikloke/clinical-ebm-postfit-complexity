# Source graph: shared cohorts, repositories, derived versions, endpoints (2026-11-26, reader DATA1)

Counts below are source-reported unless marked "local". Evidence pointers are in `datasets.csv`.

## Relationships
- **ACS-ECG** (Figshare 29925314) -> one hospital (Chongqing First Affiliated). Raw 500 Hz waveforms. Endpoint: angiographic OMI (TIMI 0-1). Local receipts verify 17,960 labelled rows / 17,018 patients / 1,151 OMI rows. Test labels hidden by the publisher. No second cohort.
- **SMART** (Al-Zaiti, Nat Med 2023) -> two CSV releases on GitHub (`zeineb-bouzid/sharing-github-nature-medicine`), both Philips-DXL-derived features of one research programme. Derivation (Pittsburgh EMS + 3 UPMC hospitals; 4,026 / 210) and external (Orange County + Mecklenburg/Atrium, pooled; 3,287 / 209). Same endpoint definition and adjudication. Raw binaries exist but only by request to authors. The ECG-SMART-NET waveform cohort (10,393 ECGs / 7,397 patients, arXiv 2405.09567) likely overlaps these patients; not verified and not public.
- **Endpoint relation ACS-ECG vs SMART:** both say "OMI" and use TIMI 0-1 culprit occlusion, but SMART adds a TIMI-2 plus >70% stenosis plus troponin criterion, uses prehospital EMS patients with chart adjudication, and ACS-ECG uses angiography patients within 7 days with expert label review. Inputs differ (raw waveform vs Philips feature columns). There is **no bridge**: a SMART-trained feature model cannot be scored on ACS-ECG waveforms without a documented Philips-equivalent extraction, and no such tool is established here.
- **PhysioNet Challenge 2020/2021 bundle** (88,253 training recordings, 8 sources) contains CPSC2018 (6,877), CPSC-Extra (3,453), INCART (74), PTB (516), PTB-XL (21,837), Georgia (10,344), Chapman-Shaoxing (10,247), Ningbo (34,905). Each of these is a subset or copy of a standalone source, not an extra dataset. Chapman-Shaoxing (also on Figshare, 10,646 patients) and Ningbo are the two halves of the PhysioNet arrhythmia database.
- **PTB-XL+** is derived from PTB-XL v1.0.3 (features and fiducials from Glasgow, GE 12SL, ECGDeli). Same patients, same labels; not independent.
- **MIMIC-IV-ECG** links to MIMIC-IV (credentialed) by subject_id; same hospital. **HEEDB** includes MGH and Emory; Emory overlap with the Georgia Challenge data is unknown.
- **CODE-15%** is a 15% patient sample of CODE; the rest is not public.
- **UK Biobank** is separate (application only).
- **Local non-OMI extras** (HFrEF Zenodo, SHDB-AF) are unrelated endpoints (heart failure, AF/aortic stenosis).
- Folds, seeds, pooled-site copies and Challenge repackagings are not counted as separate datasets.

## How many datasets directly support OMI prediction with a verified reference standard
**Two independent sources, one waveform and one tabular:**
1. ACS-ECG (waveform, angiography label).
2. SMART (feature tables; derivation and external are two releases of one programme with two geographic populations and no identifiers to separate them).

Everything else lacks an OMI reference standard (MI codes, STEMI, SNOMED or AHA statements, ICD proxies) or has no accessible data. Unverified candidates: the PeerJ NSTEMI occluded-artery set (907 recordings, access unknown, NSTEMI-only), ECG-SMART-NET data (no public release found), and the OMI cohorts of the 2026 Nature Communications paper (reportedly not shareable; article page could not be read).

Consequence: any five-cohort OMI confirmation is not supportable from public data. Non-OMI datasets can serve only separate methodological tasks (pretraining, lead or measurement masking) under a task-specific endpoint and protocol.

## Caveats found
- ACS-ECG license conflict: Figshare API says CC0; the paper's front matter says CC BY-NC-ND 4.0. Resolve before redistribution or derived-product claims.
- ACS-ECG paper counts are internally inconsistent (STEMI/NSTEMI totals between text and Table 3; 19,995 vs 19,955). Local OMI 1,151 vs Table 3 train 726+420 = 1,146 is unreconciled.
- The SMART GitHub repo states no license.
- The SMART external CSV was not opened by this reader; external figures are from earlier local receipts and the paper.
