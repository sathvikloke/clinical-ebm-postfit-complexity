from __future__ import annotations

import argparse
import csv
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "v8": Path("public_selection_analysis_v8/tables/relative_bce.csv"),
    "v7": Path("smart_nested_analysis_v7/relative_bce_bands.csv"),
}
COLORS = {"full": "#1D5674", "half": "#B45A29"}
MARKERS = {"full": "o", "half": "^"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def default_source_root():
    archive = ROOT / "results" / "archive"
    if (archive / SOURCES["v8"]).is_file():
        return archive
    current = ROOT / "results"
    if (current / SOURCES["v8"]).is_file():
        return current
    return ROOT / "docs/results"


def specifications():
    rows = []
    for index, (dataset, label) in enumerate([
        ("smart_transport", "SMART\ngeographic"),
        ("ctg", "CTG"),
        ("arrhythmia", "Arrhythmia"),
        ("diabetes", "Diabetes†"),
    ]):
        rows.append(("A", index, "v8", dataset, label, "full",
                     "NEST_CAL_MIN" if dataset == "smart_transport" else "NEST_CAL_PAIRED"))
    for index, (version, dataset, label) in enumerate([
        ("v7", "smart_development", "SMART\ndevelopment"),
        ("v8", "ctg", "CTG"),
        ("v8", "arrhythmia", "Arrhythmia"),
        ("v8", "diabetes", "Diabetes†"),
    ]):
        for family in ("full", "half"):
            rows.append(("B", index, version, dataset, label, family,
                         "NEST_CAL_MIN" if version == "v7" else "NEST_CAL_PAIRED"))
    return rows


def load_selected(source_root):
    tables = {}
    receipts = {}
    for version, suffix in SOURCES.items():
        path = source_root / suffix
        with path.open(newline="") as stream:
            tables[version] = list(csv.DictReader(stream))
        receipts[version] = {
            "path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
            "sha256": digest(path),
            "rows": len(tables[version]),
        }
    output = []
    for panel, order, version, dataset, label, family, candidate in specifications():
        key = {"family": family, "candidate": candidate, "comparator": "GLOBAL", "view": "calibrated"}
        if version == "v8":
            key["dataset"] = dataset
        else:
            key["metric"] = "relative_bce_difference"
        matches = [(index + 2, row) for index, row in enumerate(tables[version])
                   if all(row.get(k) == value for k, value in key.items())]
        if len(matches) != 1:
            raise ValueError(f"Expected one aggregate row for {version} {key}; found {len(matches)}")
        line, row = matches[0]
        expected_unit = "fraction" if version == "v7" else "percent_candidate_minus_comparator"
        if row["unit"] != expected_unit or row["band_status"] != "available":
            raise ValueError(f"Unexpected units or unavailable range: {version} {key}")
        if int(row["valid_draws"]) != 10000 or int(row["invalid_draws"]) != 0:
            raise ValueError(f"Unexpected saved draw coverage: {version} {key}")
        factor = Decimal(100) if version == "v7" else Decimal(1)
        values = {name: Decimal(row[name]) * factor for name in ("point", "band_lower", "band_upper")}
        if not all(math.isfinite(float(value)) for value in values.values()):
            raise ValueError(f"Nonfinite saved contrast: {version} {key}")
        if not values["band_lower"] <= values["point"] <= values["band_upper"]:
            raise ValueError(f"Saved range does not contain point: {version} {key}")
        status = row.get("evidence_status", row.get("procedure_scope", ""))
        if dataset == "diabetes" and status != "as_executed_numerical_gate_failed":
            raise ValueError("Diabetes original evidence status unexpectedly changed")
        output.append({
            "panel": panel, "display_order": order, "dataset": dataset,
            "label": label.replace("\n", " "), "version": version,
            "family": family, "candidate": candidate, "comparator": "GLOBAL",
            "view": "calibrated", "display_unit": "relative_percent_candidate_minus_comparator",
            **{f"{name}_percent": str(value) for name, value in values.items()},
            "source_unit": expected_unit, "unit_conversion_factor": str(factor),
            **{f"source_{name}": row[name] for name in ("point", "band_lower", "band_upper")},
            "source_file": receipts[version]["path"], "source_sha256": receipts[version]["sha256"],
            "source_csv_line": line, "source_key": json.dumps(key, sort_keys=True),
            "evidence_status": status, "valid_draws": row["valid_draws"],
            "invalid_draws": row["invalid_draws"],
        })
    if len(output) != 12 or len({(r["panel"], r["dataset"], r["family"]) for r in output}) != 12:
        raise ValueError("Figure must contain exactly twelve prescribed plotted rows")
    return output, receipts


def numeric_label(value):
    return "0.00" if float(value) == 0 else f"{float(value):+.2f}"


def render(rows, output):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "svg.hashsalt": "paper-results-v1",
    })
    fig = plt.figure(figsize=(7.2, 4.3), facecolor="white")
    axes = [fig.add_axes([.145, .28, .285, .49]), fig.add_axes([.635, .28, .285, .49])]
    fig.text(.035, .953, "Interaction attenuation: benefit and training-size sensitivity",
             fontsize=11.3, fontweight="bold", color="#172C3A", va="top")
    fig.text(.035, .892, "A  Geographic / public evaluation", fontsize=9.2, fontweight="bold")
    fig.text(.525, .892, "B  Full versus half training", fontsize=9.2, fontweight="bold")
    fig.text(.035, .845, "Frozen primary candidates · full training", fontsize=8, color="#46515A")
    fig.legend(handles=[Line2D([0], [0], color=COLORS[family], marker=MARKERS[family],
                               lw=1.3, markersize=4.5, label=family.title())
                        for family in ("full", "half")],
               loc="upper left", bbox_to_anchor=(.514, .868), frameon=False,
               ncol=2, fontsize=8, handlelength=1.5, columnspacing=1.4)
    for ax, panel in zip(axes, ("A", "B")):
        selected = [r for r in rows if r["panel"] == panel]
        ax.set_xlim(-8.5, 1.8)
        ax.set_ylim(-.55, 3.55)
        ax.axvline(0, color="#64717A", linewidth=.8, linestyle=(0, (3, 3)), zorder=1)
        ax.set_xticks([-8, -6, -4, -2, 0])
        ax.tick_params(axis="x", length=3, color="#919BA1", labelsize=8)
        ax.tick_params(axis="y", length=0, pad=7)
        ax.spines["bottom"].set_color("#AAB2B7")
        ax.grid(axis="x", color="#E8ECEE", linewidth=.5, zorder=0)
        labels = {}
        for row in selected:
            order = int(row["display_order"])
            family = row["family"]
            y = 3 - order + (0 if panel == "A" else (.15 if family == "full" else -.15))
            point, lower, upper = [float(row[f"{name}_percent"]) for name in ("point", "band_lower", "band_upper")]
            color = COLORS[family]
            ax.plot([lower, upper], [y, y], color=color, linewidth=1.4, solid_capstyle="round", zorder=2)
            if upper != lower:
                ax.plot([lower, upper], [y, y], marker="|", linestyle="none", color=color,
                        markersize=4.5, markeredgewidth=.9, zorder=2)
            ax.plot(point, y, marker=MARKERS[family], color=color, linestyle="none",
                    markersize=4.7, markeredgewidth=.5, zorder=3)
            ax.text(1.025, y, numeric_label(point), transform=ax.get_yaxis_transform(),
                    color=color, fontsize=7.6, va="center", ha="left", clip_on=False)
            label = row["label"]
            if row["dataset"].startswith("smart_"):
                label = label.replace("SMART ", "SMART\n")
            labels[3 - order] = label
        ax.set_yticks(sorted(labels, reverse=True))
        ax.set_yticklabels([labels[y] for y in sorted(labels, reverse=True)], fontsize=8.1)
        ax.text(1.025, 1.03, "%", transform=ax.transAxes, fontsize=7.5, color="#46515A")
    fig.text(.5, .195, "Relative calibrated BCE difference versus GLOBAL (%)",
             ha="center", fontsize=9, color="#263746")
    fig.text(.5, .150, "Negative favors attenuation; positive favors the unedited interaction model",
             ha="center", fontsize=7.8, color="#46515A")
    fig.text(.035, .095,
             "Bars: 95% descriptive fixed-prediction group-reweighting ranges; not population confidence intervals.",
             fontsize=7.0, color="#46515A")
    fig.text(.035, .058,
             "† Diabetes: original calibration gate failed; A2 results numerically stable. Points retain the original estimates.",
             fontsize=7.0, color="#46515A")
    fig.text(.035, .021,
             "SMART development is exploratory and separate from geographic re-evaluation. Panel A has no half-training SMART arm.",
             fontsize=7.0, color="#46515A")
    paths = []
    for extension in ("svg", "png", "pdf"):
        path = output / f"results_overview.{extension}"
        metadata = {"Creator": "", "CreationDate": None, "ModDate": None} if extension == "pdf" else ({"Creator": "", "Date": None} if extension == "svg" else {})
        fig.savefig(path, dpi=300, facecolor="white", metadata=metadata)
        if extension == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
        paths.append(path)
    plt.close(fig)
    return paths


def main():
    parser = argparse.ArgumentParser(description="Render fixed aggregate BCE contrasts; no fitting or resampling.")
    parser.add_argument("--source-root", type=Path, default=default_source_root())
    parser.add_argument("--output", type=Path, default=ROOT / "results/paper/figures")
    args = parser.parse_args()
    source_root = args.source_root.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows, sources = load_selected(source_root)
    data_path = output / "results_overview_inputs.csv"
    with data_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    paths = render(rows, output)
    notes = """# Results overview: caption and scope

**Figure 2. Interaction attenuation after calibration.** Points show the saved relative calibrated binary cross-entropy (BCE) difference, 100 × (candidate − GLOBAL) / GLOBAL. Negative values favor the candidate. Bars are the saved 95% descriptive fixed-prediction group-reweighting ranges from 10,000 draws, conditional on fitted models, partitions and the development history; they are not population confidence intervals, tests of equivalence, or multiplicity-controlled findings. Both panels use the same horizontal scale. Numeric labels retain small adverse changes that are visually close to zero; they are percentages, not percentage-point changes in clinical risk.

**Panel A:** the frozen full-training v8 primary is NEST_CAL_MIN for SMART geographic OMI and NEST_CAL_PAIRED for CTG, Arrhythmia and Diabetes. SMART uses 3,287 previously examined geographic records, not a newly untouched validation cohort. The other endpoints are method replications, not OMI validation. Exact zeros for CTG and Diabetes reflect selection of GLOBAL, not statistical equivalence between different predictions.

**Panel B:** NEST_CAL_MIN on SMART development v7 is shown separately from geographic v8 evaluation. The public tasks use the same NEST_CAL_PAIRED v8 candidate as Panel A. Full and complementary-half training share the prescribed evaluation rows within each task; saved metrics average halves within fold, then folds and repeats. SMART development uses three repeats of five folds; its half condition includes the disclosed v7 bag-support A2 recovery. There is no half-training SMART geographic result. The repeated public-task full points intentionally appear in both panels to anchor the training-size comparison. These are four separate within-task comparisons, not a cross-task causal sample-size trend.

**Diabetes qualification:** original v8 outputs failed the calibration numerical gate. The separate same-objective A2 sensitivity converged and left selected profiles, rankings and decisions unchanged, with maximum overall BCE change below 8.6 × 10⁻¹². This figure preserves the original estimates and original uncertainty ranges; it does not splice A2 point estimates into old ranges or erase the original failure and disclosed prefreeze solves.

The plotted candidate-versus-parent gains do not establish superiority over separately fitted additive or boosted-tree models; those essential controls appear in the principal results table. A lower BCE alone does not establish better calibration at every risk level, clinical utility or improved patient outcomes. The nested construction's information-separation purpose remains distinct from its measured predictive benefit.

The input CSV records each source row, its exact key, source hash, original numeric strings and any unit conversion. V7 fractions are converted to percent by multiplication by 100; v8 percentages are copied without conversion. There are 12 plotted rows drawn from 9 unique aggregate contrasts. No new statistical analysis, fitted model, inference or resampling is performed by this renderer.
"""
    notes_path = output / "results_overview_notes.md"
    notes_path.write_text(notes)
    outputs = paths + [data_path, notes_path]
    manifest = {
        "kind": "fixed_aggregate_figure", "figure": "results_overview",
        "script": str(Path(__file__).resolve().relative_to(ROOT)), "script_sha256": digest(__file__),
        "sources": sources, "plotted_rows": len(rows),
        "unique_aggregate_contrasts": len({(r["source_file"], r["source_key"]) for r in rows}),
        "unit_conversion": "V7 fraction × 100; v8 already percent",
        "new_fits": 0, "new_inference": 0, "new_resampling": 0,
        "selection": "Prespecified v8 full primaries versus GLOBAL; specified matched full/half comparisons, including separate exploratory SMART v7",
        "outputs": [{"path": str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p),
                     "sha256": digest(p), "bytes": p.stat().st_size} for p in outputs],
    }
    (output / "results_overview_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"plotted_rows": len(rows), "unique_contrasts": manifest["unique_aggregate_contrasts"],
                      "outputs": [str(p) for p in outputs]}, indent=2))


if __name__ == "__main__":
    main()
