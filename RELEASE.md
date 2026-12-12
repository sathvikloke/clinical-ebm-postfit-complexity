# Code and aggregate-results release v12.0.0

Publication edition: December 11, 2026. Intended venue: IEEE EMBC 2027, Full Contributed Paper. This release is a research code and evidence package, not a clinical tool or an accepted conference paper.

Versioned release: <https://github.com/sathvikloke/clinical-ebm-postfit-complexity/releases/tag/v12.0.0>.

## Start here

- [Current results index](code_and_results/results/paper/v12/README.md)
- [Reproduction instructions](code_and_results/results/paper/REPRODUCING.md)
- [Supporting evidence index](code_and_results/results/paper/v12/supporting/README.md)
- [Source-data acquisition](code_and_results/results/paper/v12/supporting/DATA_ACQUISITION.md), with the updated licensing information below
- [License scope](LICENSING.md) and [citation metadata](CITATION.cff)

The repository's root README intentionally contains only the paper title and intended venue. This document provides the navigation and publication context.

## Preserved evidence

`code_and_results/` is the exact V12 snapshot from research release commit `4adb44c11bf3bea0d0ae3db525b3943e604b89fc`. Its 1,471 payload files and two manifest files are unchanged. The SHA-256 of `code_and_results/release_manifest_v12.json` is `b5f058dce525771653deb3a3fe6953af859a9de2cae4c6914c6430ce7e978e6a`.

This public repository starts with the prepared snapshot and does not include the private research repository's Git history. The outer publication manifest binds the snapshot and the new licensing, citation and release documents. It does not replace or regenerate the V12 scientific manifest.

Preserved documents describe the state at their original preparation dates. Their references to a local, unpublished release, unresolved project-code license, or a current v3 manuscript are historical. This publication edition supplies the current availability and licensing information. It does not revise any scientific estimate, failure record, model selection, uncertainty range or data partition.

## Reproduce the aggregate presentation

Run the following commands separately from the repository root. Python 3.11 is required for byte-for-byte numerical reproduction; the frozen package explains the floating-point difference with later Python versions.

```sh
cd code_and_results
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-render-lock.txt
env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 .venv/bin/python -I scripts/verify_release_v12.py --root . --manifest release_manifest_v12.json --output verification_v12
env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 .venv/bin/python -I scripts/render_release_v12.py --root . --manifest release_manifest_v12.json --output reproduced_v12
env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 .venv/bin/python -I scripts/verify_release_v12.py --root . --manifest release_manifest_v12.json --output verification_v12 --reproduced reproduced_v12
```

These commands authenticate and render committed aggregates. They do not retrain models, recompute patient-level outcome statistics or demonstrate an independent clinical validation. Historical training and analysis code is included for inspection. Its private artifacts and original environment requirements are described in the reproduction guide. Several historical tests call numerical solvers and are outside this aggregate-only reproduction procedure.

## Data terms and publication scope

Official source pages checked on December 11, 2026 identify these UCI datasets as CC BY 4.0:

| Source | Original provider | Dataset DOI |
| --- | --- | --- |
| Arrhythmia | <https://archive.ics.uci.edu/dataset/5/arrhythmia> | 10.24432/C5BS32 |
| Cardiotocography | <https://archive.ics.uci.edu/dataset/193/cardiotocography> | 10.24432/C51S4N |
| Diabetes 130-US Hospitals | <https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008> | 10.24432/C5230J |

The historical intake's null license fields remain intact and should not be read as the current providers' licensing statements. The [SMART source repository](https://github.com/zeineb-bouzid/sharing-github-nature-medicine) has no confirmed source-data redistribution license in the inspected materials. Its redistribution terms remain unresolved.

Patient-level datasets, identifiers, labels, predictions, embeddings and checkpoints are excluded from this release. The new MIT grant covers original project material as specified in `LICENSING.md`; it does not grant rights to source datasets or third-party components.

## Manuscript status

The historical v3 manuscript and its source archive are retained only because they are part of the authenticated reproduction fixtures. They are not the current manuscript, an author-approved final paper, or evidence of conference submission or acceptance. The later v4 working manuscript and its supplement are not published in this code release. Human-composed revision, verification and approval of the paper remain separate tasks.

Original assistance disclosures and authorship records are retained. This release does not assert new author approval or change the documented scope of assistance.
