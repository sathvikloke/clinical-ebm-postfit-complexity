# Unresolved access and future-access appendix (reader DATA1, 2026-11-26)

Nothing here was downloaded, requested or accepted. PhysioNet items are outside the current lane even where the page says open access.

| Resource | Hosting | Current state | What would unlock it | Value for this project |
|---|---|---|---|---|
| SMART raw binaries | Authors (Pittsburgh) | Not public. Paper's Data availability: contact the corresponding author, approvals and an institutional DUA | User decision to email authors for non-commercial access (not done here) | Would give an equivalent-extraction bridge and waveform-level SMART. Not a new cohort |
| ECG-SMART-NET waveform data | Unknown | No public release found (abstract silent) | Read full text/IEEE TBME version; ask authors | Waveform angiographic OMI; likely overlaps SMART |
| Nature Communications 2026 OMI cohorts (SwedeHeart/SCAAR, CODE-II, InCor, Yokohama) | Unknown | Reportedly not shareable (search summary; article page blocked, unverified) | Read the paper's Data availability section | Would be the only extra angiographic OMI cohorts |
| PeerJ NSTEMI occluded-artery set (907 recordings) | Unknown | Page returned 403; availability and licence unverified | Open the article manually and check data links | Small, NSTEMI-only; endpoint is artery site, not necessarily TIMI 0-1 |
| PTB-XL, PTB-XL+ (CC BY 4.0) | PhysioNet, open | Open per page, not downloaded | None for access; needs an approved non-OMI endpoint protocol | Pretraining, lead and feature missingness methods on MI superclass |
| PhysioNet Challenge 2020/21 bundle: Georgia, Ningbo, CPSC, Chapman copy (CC BY 4.0, 12.6 GB) | PhysioNet, open | Open per page, not downloaded | Same | Pretraining only |
| MIMIC-IV-ECG (ODbL, 33.8 GB zip) | PhysioNet, open | Open per page; MIMIC-IV clinical linkage is credentialed (CITI + DUA); report text via BigQuery is consortium-only | Credentialing for any linked labels | Pretraining; weak-label OMI proxies are not a reference standard |
| HEEDB v5.0 | BDSP | Credentialed account, CITI training and DUA required | Account, training, DUA, then controlled-access download | Very large pretraining/proxy labels; no OMI standard |
| UK Biobank ECG (field 20205) | UK Biobank | Application and approval required | Approved application | Background only |
| CODE-15% (~48 GB), Chapman Figshare, SPH Figshare | Zenodo/Figshare, open | Open; non-PhysioNet but not needed for OMI; not downloaded | Size and role decision | Pretraining/robustness proxy only |

## Open verification items
1. ACS-ECG licence: CC0 (Figshare API) vs CC BY-NC-ND 4.0 (paper). Check the live landing page.
2. SMART repository licence: none stated; confirm redistribution rights before any derived release.
3. Reconcile ACS-ECG OMI counts (local 1,151 train vs paper 1,146).
4. Items marked "search summary" or "from memory" in `datasets.csv` (SMART DOI, Ningbo DOI, SPH license, Chapman license, HEEDB and UKB details, PeerJ, Nature Comms pages) were not read at primary source because the pages blocked fetch or were not opened.
5. Whether MIMIC-IV-ECG machine measurements come from a Philips algorithm (a possible bridge to SMART-style columns) is unverified.
