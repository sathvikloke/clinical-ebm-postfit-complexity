# Paper evidence presentation

Open [the complete presentation](index.html) for the four main items, captions and downloads.

| Item | Purpose | Editable/export formats |
| --- | --- | --- |
| [Dataset table](tables/dataset_table.md) | Five evaluation roles, endpoints, counts and designs | CSV, Markdown, LaTeX |
| [Methods diagram](figures/method_diagram.png) | Attenuation, nested selection, calibration and fixed evaluation | SVG, PDF, PNG |
| [Principal comparison table](tables/principal_results.md) | Four datasets, five reference roles; 19 measured comparisons and one NE | Exact long CSV, compact CSV, Markdown, LaTeX |
| [Results figure](figures/results_overview.png) | Twelve plotted points, existing uncertainty and full/half comparisons | SVG, PDF, PNG, exact CSV |

![Method diagram](figures/method_diagram.png)

![Results overview](figures/results_overview.png)

Supporting [secondary metrics](tables/secondary_metrics.md) cover AP, AUROC, partial AUROC and Brier without overcrowding the principal table. Read [complete captions](tables/captions.md) before reusing an individual artifact. LaTeX tables require booktabs; their source was checked but has not yet been compiled in a manuscript.

From the repository root, using Python 3.11 or newer:

```sh
python3 -m venv .venv-presentation
source .venv-presentation/bin/activate
python -m pip install -r requirements-presentation.txt
python scripts/build_paper_tables.py
python scripts/plot_paper_method.py
python scripts/plot_paper_results.py
python scripts/build_paper_overview.py
```

These commands consume aggregate records and render the presentation. They do not perform model fitting, inference, outcome evaluation or new uncertainty estimation. Rebuilds refresh the source/output hash receipts. The original numerical evidence remains unchanged.

## Historical experiment reproduction

The exact pre-consolidation source, original path layout, execution specifications and source-hash contracts are available in a separate historical checkout:

```sh
git worktree add --detach ../ecg-study-history e2b1ad19427d51d6e4b9e5a220d7613ccbad3c64
```

Start with `docs/paper/CONTRIBUTION_ASSESSMENT_2026-12-05.md` in that checkout. Experiment reproduction additionally requires the source datasets, local artifacts, recorded environments and computation. Historical execution instructions describe completed work and should not automatically restart it. Patient-level data, predictions and checkpoints are not included in this Git release.

SMART geographic evaluation is retrospective; SMART development is a separate exploratory setting. Other tasks are method replications, not independent OMI validation. Descriptive ranges condition on the saved models and development history. Diabetes retains its original numerical-gate failure; the converged A2 sensitivity was numerically stable.
