from pathlib import Path
import hashlib
import html
import json
import re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/paper"


def table(name):
    lines = (OUT / "tables" / name).read_text().splitlines()
    rows = [line.strip().strip("|").split("|") for line in lines if line.startswith("|")]
    if len(rows) < 3:
        raise ValueError(name)
    header = "".join(f"<th>{html.escape(x.strip())}</th>" for x in rows[0])
    body = "".join("<tr>" + "".join(f"<td>{html.escape(x.strip())}</td>" for x in row) + "</tr>" for row in rows[2:])
    return f'<div class="table-scroll"><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dataset = table("dataset_table.md")
    principal = table("principal_results.md")
    page = '''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Interaction attenuation — evidence presentation</title>
<style>
:root{color-scheme:light;--ink:#183343;--muted:#52616b;--line:#dce5e8;--accent:#137e86}
*{box-sizing:border-box}body{font:16px/1.55 system-ui,sans-serif;color:var(--ink);margin:0;background:#f4f7f8}
main{max-width:1180px;margin:auto;background:white;padding:48px 44px}h1{font-size:34px;line-height:1.15;max-width:900px;margin:8px 0 16px}
h2{font-size:22px;margin:40px 0 12px}p{max-width:1000px}a{color:#096b88;text-underline-offset:3px}.eyebrow{font-size:13px;font-weight:700;letter-spacing:.08em;color:var(--accent)}
.lede{font-size:18px}.note,figcaption{font-size:14px;color:var(--muted)}.authors{font-size:14px;color:var(--muted)}
.callout{padding:14px 18px;border-left:4px solid var(--accent);background:#f1f7f7}.table-scroll{overflow-x:auto}table{border-collapse:collapse;font-size:13px;line-height:1.4;width:100%}
th{text-align:left;background:#edf4f5;font-weight:650}th,td{padding:10px 9px;border-bottom:1px solid var(--line);vertical-align:top}td:first-child{font-weight:600;min-width:110px}
figure{margin:18px 0}figure img{width:100%;height:auto}figcaption{margin-top:10px}.downloads{font-size:14px}details{border:1px solid var(--line);padding:12px 16px;margin-top:20px}summary{cursor:pointer;font-weight:650}footer{border-top:1px solid var(--line);margin-top:40px;padding-top:18px;font-size:13px;color:var(--muted)}
@media(max-width:700px){main{padding:28px 18px}h1{font-size:28px}table{font-size:12px}}
@media print{body{background:white}main{max-width:none;padding:0}h2{break-after:avoid}figure,.table-scroll{break-inside:avoid}a{color:inherit}.downloads{display:none}details{display:none}}
</style></head><body><main>
<div class="eyebrow">RESEARCH EVIDENCE · DECEMBER 5, 2026</div>
<h1>Post-fit interaction attenuation in calibrated clinical prediction</h1>
<p class="lede">A compact presentation of the method, evaluation cohorts and complete principal comparisons. The study asks whether editing a fitted interaction model improves probability predictions, and whether the benefit survives simpler model and selector controls.</p>
<p class="authors">Mishka Hota · Sathvik Loke · Aarav Shah · Sagar Raut · Adhrit Krishnamoorthy<br>Independent researchers · Corresponding author: Sathvik Loke</p>
<p class="callout">Two tasks show lower prediction loss than the unedited interaction parent. The additional selector benefit remains unestablished, and separately fitted alternatives change the conclusion. These are retrospective empirical findings, not demonstrated clinical benefit.</p>
<h2>Table 1. Data and evaluation design</h2>
__DATASET__
<p class="note">N counts included rows once. SMART, CTG and Arrhythmia rows are not verified unique patients; exact-vector groups are the available duplicate-control unit. Diabetes uses one selected encounter per distinct patient ID, with a label-blind cap and numeric-ID selection rather than verified chronology. Repeats do not multiply sample size. The three other endpoints do not independently validate OMI.</p>
<p class="downloads"><a href="tables/dataset_table.csv">CSV</a> · <a href="tables/dataset_table.tex">LaTeX</a> · <a href="tables/dataset_table.md">Full notes</a></p>
<h2>Figure 1. Attenuation, selection and calibration</h2>
<figure><img src="figures/method_diagram.svg" alt="Two-lane diagram showing training-only attenuation and nested selection, then fixed final profiles and evaluation."><figcaption>The selected scalar edits the stored pair-term contribution. Each profile has its own sigmoid calibration. Nested selection excludes the held selection fold from upstream fitting; final prediction profiles are reused unchanged across selectors. SMART's frozen primary uses minimum loss; the other tasks use a paired allowance toward the unchanged model. Alpha zero is not a separately trained additive model.</figcaption></figure>
<p class="note">Legacy internal selection has indirect label ancestry; nesting also changes the inner model's training fraction. Similar predictive performance does not justify omitting statistical separation. SMART geographic outcomes were already examined before this reevaluation.</p>
<p class="downloads"><a href="figures/method_diagram.svg">SVG</a> · <a href="figures/method_diagram.pdf">PDF</a> · <a href="figures/method_diagram.png">PNG</a> · <a href="figures/method_diagram_notes.md">Detailed caption</a></p>
<h2>Table 2. Principal full-training comparisons</h2>
__PRINCIPAL__
<p class="note">Cells report relative calibrated BCE change and its saved 95% descriptive fixed-prediction reweighting range. Negative favors the candidate. These ranges are not population confidence intervals. NE means not evaluated. The candidate is nested minimum on SMART and nested paired allowance elsewhere. GLOBAL is the equally calibrated interaction parent; additive models are separately fitted. HGB selection uses ranking or raw BCE over four recipes, not final calibrated-loss optimization.</p>
<p class="note">* Diabetes retains the original failed numerical-gate designation. A converged A2 sensitivity changed no selections, rankings or decisions; the largest overall BCE change was 8.594 × 10⁻¹². This does not erase the original failure or the disclosed preliminary solves.</p>
<p class="downloads"><a href="tables/principal_results_long.csv">Exact values and source keys</a> · <a href="tables/principal_results.tex">LaTeX</a> · <a href="tables/principal_results.md">Markdown</a></p>
<h2>Figure 2. Improvement and training-size sensitivity</h2>
<figure><img src="figures/results_overview.svg" alt="Two forest plots show calibrated prediction-loss changes versus GLOBAL for four tasks and their available full-versus-half training comparisons."><figcaption>Panel A reports the frozen full-training primaries. Panel B uses SMART development results from v7 and full/half comparisons on the other three tasks from v8. SMART development and geographic evaluation are different settings. Lower loss lies to the left; zero and adverse results remain visible. Bars describe fixed-prediction group reweighting, not population confidence intervals.</figcaption></figure>
<p class="downloads"><a href="figures/results_overview.svg">SVG</a> · <a href="figures/results_overview.pdf">PDF</a> · <a href="figures/results_overview.png">PNG</a> · <a href="figures/results_overview_inputs.csv">Exact plotted data</a> · <a href="figures/results_overview_notes.md">Detailed caption</a></p>
<details><summary>Supporting metrics and reproducibility</summary><p>AP, AUROC, partial AUROC and Brier point estimates for every principal model and comparator are retained separately, keeping the main comparison readable.</p><p><a href="tables/secondary_metrics.md">Secondary metric table</a> · <a href="tables/secondary_metrics_long.csv">Exact secondary values</a> · <a href="tables/captions.md">Complete table captions</a> · <a href="tables/provenance.json">Table provenance</a></p><p>This presentation selects and formats existing aggregate results. It does not fit models, change thresholds, select a new method or recompute uncertainty.</p></details>
<footer>Prepared for the empirical methods study targeting IEEE EMBC Full Contributed Papers. This is an evidence presentation, not a completed manuscript or a clinical recommendation. Source results retain all null and adverse findings.</footer>
</main></body></html>'''
    page = page.replace("__DATASET__", dataset).replace("__PRINCIPAL__", principal)
    (OUT / "index.html").write_text(page)
    readme = '''# Paper evidence presentation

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
'''
    (OUT / "README.md").write_text(readme)
    inputs = ["tables/dataset_table.md", "tables/principal_results.md", "figures/method_diagram.svg", "figures/results_overview.svg"]
    receipt = {"scope": "presentation-only; existing aggregate results", "sources": {x: hashlib.sha256((OUT / x).read_bytes()).hexdigest() for x in inputs}, "outputs": {x: hashlib.sha256((OUT / x).read_bytes()).hexdigest() for x in ["index.html", "README.md"]}, "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (OUT / "presentation_manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")
    for ref in re.findall(r'(?:href|src)="([^"]+)"', page):
        if not (OUT / ref).is_file():
            raise FileNotFoundError(ref)
    print(json.dumps({"presentation": str(OUT / "index.html"), "sources": len(inputs), "local_links": "verified"}))


if __name__ == "__main__":
    main()
