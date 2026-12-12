# Reproducing the V12 evidence package

There are three levels of reproduction. Only the first is executable from this repository alone, and only the first was executed for this release.

| Level | What it reproduces | Needs | Status in V12 |
| --- | --- | --- | --- |
| 1. Aggregate presentation | Every V12 table, figure, numeric extract and the v3 manuscript's numerical substitutions, from the committed aggregate records | This repository, Python 3.11 exactly, [requirements-render-lock.txt](../../requirements-render-lock.txt) | Executed in a fresh directory with a new virtual environment; see [clean_environment_receipt.json](../provenance/v12/clean_environment_receipt.json) |
| 2. Outcome analysis | The Codex statistical analyses (paired group reweighting, contrasts, ranges) from saved predictions | Private saved predictions and labels, which are not distributed, plus the analysis code under `src/ecg_*_analysis_*` | Not executed. Owned by Codex. Source code and configurations are included for inspection |
| 3. Historical training | EBM, calibration, ridge and termwise fitting from the public source data | Source datasets (see [DATA_ACQUISITION.md](v12/supporting/DATA_ACQUISITION.md)), the recorded environments, the exact historical code and artifact hashes, and substantial computation | Not executed. The historical entry points are bound to exact code hashes and research-checkout paths. They are not a one-command pipeline |

## Level 1: aggregate presentation

From the repository root, run each command separately:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-render-lock.txt
env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 .venv/bin/python -I scripts/verify_release_v12.py --root . --manifest release_manifest_v12.json --output verification_v12
env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 .venv/bin/python -I scripts/render_release_v12.py --root . --manifest release_manifest_v12.json --output reproduced_v12
env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 .venv/bin/python -I scripts/verify_release_v12.py --root . --manifest release_manifest_v12.json --output verification_v12 --reproduced reproduced_v12
```

Use Python 3.11. The tested interpreter was Python 3.11.15, and the committed outputs were rendered with it. Python 3.12 changed how `sum()` adds floating-point numbers, so later versions can change the last digit of some check values in `figures/figures_receipt.json`, which the byte comparison would then report. The plotted values are not affected. The lock pins exact package versions. Wheel hashes for the tested platform are in [render_dependency_lock.json](../provenance/v12/render_dependency_lock.json).

**What the commands do.**

- `verify_release_v12.py` uses only the standard library. It checks the following:
  - every file listed in [release_manifest_v12.json](../../release_manifest_v12.json), by SHA-256 and byte length, and reports undeclared files;
  - the historical archive and its replaced scripts;
  - migration and cleaning provenance, and that the v3 snapshot matches its build receipt;
  - a privacy scan;
  - that maintained Python is free of comments and docstrings;
  - relative links in the current reader-facing documents;
  - required qualification phrases, and table schemas and keys.

  With `--reproduced`, it also compares freshly rendered outputs with the committed ones in [results/paper/v12](v12/):
  - CSV, Markdown, TeX and JSON outputs must be byte-identical;
  - PDF, SVG and PNG hashes are recorded only, because font subsetting and metadata can differ across machines. Their plotted values are compared through the CSV point extracts.
- `render_release_v12.py` loads the three renderer modules in `scripts/release_v12/` by file path. It accepts an input only when the manifest declares it and its hash matches. It runs them under an audit hook that:
  - blocks imports of the scientific packages and of scipy, scikit-learn, torch, interpret, pandas and pyarrow;
  - blocks pickle loading, subprocesses and network access;
  - fails on any read inside the repository that was not declared.

  It writes `render_receipt.json`, which includes the input-read ledger. The release's SHA-256 is recorded separately in `release_manifest_v12.sha256`, so the manifest does not hash itself.

Neither interface fits a model, calls an optimizer, runs inference, loads a model or checkpoint, reads evaluation rows, or resamples. The guard records what was imported and opened; it is not an operating-system sandbox.

## Level 2 and 3 source locations

| Family | Execution source | Analysis source | Configuration |
| --- | --- | --- | --- |
| v9 free two-component head | `src/ecg_two_component_v9`, `scripts/two_component_v9.py` | `src/ecg_two_component_analysis_v9`, `scripts/two_component_analysis_v9.py`, `scripts/verify_two_component_analysis_v9.py` | `configs/two_component_calibration_v9.json`, `configs/two_component_analysis_v9.json` |
| v10 ridge head and diagnostics | `src/ecg_regularized_head_v10`, `src/ecg_v10_diagnostics`, `src/ecg_v10_termwise` | `src/ecg_regularized_head_analysis_v10`, `scripts/regularized_head_analysis_v10.py`, `scripts/regularized_head_analysis_v10_eta_supplement.py` | `configs/regularized_head_v10.json`, `configs/regularized_head_analysis_v10.json`, `configs/v10_diagnostics.json` |
| v11 termwise head and R1 repair | `src/ecg_termwise_v11`, `src/ecg_termwise_v11_r1`, `scripts/termwise_v11.py`, `scripts/termwise_v11_r1.py` | `src/ecg_termwise_analysis_v11`, `scripts/termwise_analysis_v11.py` | `configs/termwise_v11.json`, `configs/termwise_v11_r1.json`, `configs/termwise_analysis_v11.json` |

These families depend on twelve earlier families already in `src/` (v3 to v8). Static import analysis found that the executed definitions of those families match the release copies apart from removed docstrings. The as-executed bytes of the v9 to v11 code are in commit `13da308` on the release branch. Comment and docstring removal afterwards is recorded in [code_transformations.json](../provenance/v12/code_transformations.json). Two execution configurations have the local checkout path replaced by a placeholder; see [migration_source.json](../provenance/v12/migration_source.json). The historical tests under `tests/` are included for provenance and were not run for this release. Several of them run numerical solvers.

`scripts/render_termwise_analysis_v11.py` and the v3 `build.py` and `render_figures.py` in [manuscript_v3_snapshot](manuscript_v3_snapshot/) are the original, non-portable renderers. They read private freeze files or a sibling research checkout. `scripts/release_v12/` contains the portable replacements used at level 1.

## Manuscript

[manuscript_v3_snapshot](manuscript_v3_snapshot/) is a byte-identical copy of the current assisted working draft (v3): PDF, LaTeX, self-contained source ZIP, source maps and build receipt. It is not submission-ready. Human rewriting, verification and approval are pending. Level 1 regenerates the draft's numeric substitutions into `reproduced_v12/manuscript_build/` and compares them with the snapshot. Compiling the LaTeX is a separate operation. The source ZIP contains `manuscript.tex`, `IEEEtran.cls` and the three figure PDFs.
