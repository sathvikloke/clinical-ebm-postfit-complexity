# Boundary incidents — contribution audit 2026-11-26

## BI-1: header read of the authors' GitHub copy of the SMART external CSV, and notebook preview rows

**What happened.** Literature reader E00 was asked to inspect the authors' pinned code for P0001: `zeineb-bouzid/sharing-github-nature-medicine`, commit `6fa548e`. On 2026-11-27 (UTC), E00 did the following:

1. **Header reads of both CSVs.** The reader issued an HTTP Range request for bytes 0–3000 of `data/External_validation_dataset.csv` at that commit on raw.githubusercontent.com, keeping only the first line (the header). It did the same for the derivation CSV.
   - The two header files are byte-identical: 626 bytes each, sha256 `fa5859c45f30cdbc53d823c3660be0bd0e3c26901c9248f01a35543eba63f5f3`. They hold the 75 column names already recorded in `configs/smart_reciprocal_v1.json`.
   - The HTTP status and the bytes actually transferred were not recorded. The reader estimates about 3 KB if the server honored the Range header.
   - The files are at `/tmp/claude-501/gh_p1/`, outside the repository.
2. **Notebook previews.** The reader read the authors' `main.ipynb`. Its stored cell outputs include `head()` previews of about 5 rows per cohort, external included, so a few published preview rows of external predictor values entered the reader's context as notebook output.
3. **Missingness statement.** The reader's statement that "missing values are present" comes from those stored previews and from the notebook's `fillna` code. It does not come from parsing either CSV.

**Exposure record, revised 2026-11-27 under continuation R02.** The earlier "What did not happen" and "Assessment" paragraphs are preserved verbatim in `versions/pre_R02/logs/BOUNDARY_INCIDENTS.md`.

| Layer | Observed fact | Unknown |
|---|---|---|
| Requested bytes | HTTP Range bytes 0–3000 of the external CSV at the pinned commit, from raw.githubusercontent.com | — |
| Bytes actually returned | — | Not logged. HTTP status and transferred size are unknown, and whether the server honoured the Range header is unknown. A requested range does not prove only that range was returned. |
| Saved material | Header line only, 626 bytes: `/tmp/claude-501/gh_p1/ext_header.txt`, sha256 `fa5859c4…f5f3`, byte-identical to the derivation header. The rest of the response went into a pipe to `head -1` and was not saved. | Whether any intermediate buffer retained more is unknown. |
| Parsed material | The reader counted the 75 header columns. No CSV rows were parsed, by the reader's report. | None stated beyond the reader's report. |
| Information exposed to the reader | The column names. The stored `head()` notebook outputs, about 5 rows per cohort including the external cohort, and the notebook's stored aggregate results (AUC 0.87 and risk-band counts, also published in the paper). | **Whether the preview rows displayed external outcome values is undetermined** from retained reports. The header begins with the outcome column, so they may have. This was not resolved by reopening the previews, per the continuation. |
| Project model predictions on external data | None. No SMART v1 model has produced predictions on the external release in this project. | — |
| Project-computed external performance | None computed. | — |

**Scope of evidence.**
- The diagnostics runner's allowlist and access log (`logs/access_log.jsonl`) cover only `scripts/contribution_audit.py`. They do not monitor literature readers or other processes.
- The byte hash of the local external CSV (`dc35bc71…071d`) shows source identity is unchanged. It does not show that semantic access never happened elsewhere.
- Readers' statements about what they did are self-reports.

**What this means for future validation is for Codex to assess.** This record does not claim the evaluation opportunity is unaffected.

**Corrective action.**
- Later reader prompts explicitly forbid downloading or reading any SMART or ACS-ECG data file from any source.
- Readers already running were sent the same boundary instruction.
- No further access occurred through the audit code.
