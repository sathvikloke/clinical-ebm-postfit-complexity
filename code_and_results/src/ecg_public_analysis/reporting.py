






from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _display(value):
    if pd.isna(value):
        return "NA"
    if isinstance(value, (float, np.floating)):
        return f"{value:.6g}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(frame, columns):
    columns = [c for c in columns if c in frame.columns]
    if frame.empty:
        return "No applicable rows.\n"
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    lines.extend("| " + " | ".join(_display(row[c]) for c in columns) + " |"
                 for _, row in frame.iterrows())
    return "\n".join(lines) + "\n"


def _one_metric(frame, metric="pauc", population="representative"):

    rows = frame[(frame["metric"] == metric) & (frame["population"] == population)].copy()
    for arm, values in rows.groupby("arm", dropna=False):
        finite = values["value"].dropna().to_numpy(dtype=float)
        if len(finite) > 1 and not np.allclose(finite, finite[0], atol=1e-12, rtol=0):
            raise ValueError(f"Policy-specific {metric} differs for {arm}; cannot collapse plot rows")
    return rows.drop_duplicates("arm").sort_values("arm")


def report(config: dict, out: Path) -> dict:






    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out)
    tables = out / "tables"
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    points_path = tables / "per_seed_metrics.csv"
    contrasts_path = tables / "contrasts.csv"
    points = pd.read_csv(points_path, keep_default_na=False)
    contrasts = pd.read_csv(contrasts_path, keep_default_na=False)
    needed = {"arm", "seed", "population", "metric", "policy", "value", "family"}
    if not needed.issubset(points.columns):
        raise ValueError(f"Missing metric-table columns: {sorted(needed-set(points.columns))}")
    points["value"] = pd.to_numeric(points["value"], errors="coerce")
    required_contrasts = {"contrast_id", "population", "metric", "estimate", "ci_low", "ci_high"}
    if not required_contrasts.issubset(contrasts.columns):
        raise ValueError(f"Missing contrast columns: {sorted(required_contrasts-set(contrasts.columns))}")
    for name in ("estimate", "ci_low", "ci_high", "simultaneous_low", "simultaneous_high"):
        if name not in contrasts:
            contrasts[name] = np.nan
        contrasts[name] = pd.to_numeric(contrasts[name], errors="coerce")

    keys = ["arm", "population", "metric", "policy"]
    if points.duplicated(keys + ["seed"]).any():
        raise ValueError("Duplicate per-seed metric identities; refusing an inflated mean")
    mean_rows = []
    expected_seeds = set(config.get("seeds", [2027, 2028, 2029]))
    for key, block in points.groupby(keys, sort=True, dropna=False):
        if set(block["seed"]) != expected_seeds:
            raise ValueError(f"Incomplete or unexpected seed coverage for {key}")
        finite = block["value"].notna()
        row = dict(zip(keys, key))
        row.update(value=float(block.loc[finite, "value"].mean()) if finite.all() else np.nan,
                   seed_count=int(block["seed"].nunique()),
                   defined_seed_count=int(finite.sum()),
                   seeds=";".join(str(s) for s in sorted(block["seed"].unique())),
                   status="defined" if finite.all() else "undefined_in_one_or_more_seeds")
        for column in ("family", "method", "resolved_method", "n_records", "n_patients", "n_events", "n_nonevents", "sparse"):
            if column in block:
                vals = block[column].astype(str).unique()
                row[column] = vals[0] if len(vals) == 1 else ";".join(sorted(vals))
        mean_rows.append(row)
    means = pd.DataFrame(mean_rows)
    means_path = tables / "seed_mean_metrics.csv"
    means.to_csv(means_path, index=False)
    ranking = _one_metric(means)
    saved = [str(means_path.relative_to(out))]
    figure_sources = []
    primary = contrasts[(contrasts["population"] == "representative") &
                        (contrasts["metric"] == "pauc") &
                        (contrasts["contrast_id"] == "PRIMARY_M_MINUS_BSTAR")]
    rep = points[points["population"] == "representative"]
    denominator_note = "Mean of metrics from three frozen training seeds; one representative per patient."
    if not rep.empty and {"n_patients", "n_events"}.issubset(rep.columns):
        n_patients, n_events = rep["n_patients"].unique(), rep["n_events"].unique()
        if len(n_patients) != 1 or len(n_events) != 1:
            raise ValueError("Representative denominator differs across model/metric rows")
        denominator_note = f"N={n_patients[0]} patients; OMI-positive={n_events[0]}; three frozen training seeds."

    def save(fig, name, source):
        fig.text(.5, .008, denominator_note, ha="center", va="bottom", fontsize=8)
        fig.tight_layout(rect=(0, .04, 1, 1))
        for ext in ("pdf", "png"):
            path = figures / f"{name}.{ext}"
            fig.savefig(path, dpi=180, bbox_inches="tight")
            saved.append(str(path.relative_to(out)))
        plt.close(fig)
        source_path = figures / f"{name}.source.csv"
        source.to_csv(source_path, index=False)
        figure_sources.append(str(source_path.relative_to(out)))
        saved.append(str(source_path.relative_to(out)))

    def forest(frame, name, title):
        if frame.empty:
            return
        frame = frame.copy().reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(9, max(2.7, .50*len(frame)+1.4)))
        for i, row in frame.iterrows():
            if np.isfinite(row["simultaneous_low"]) and np.isfinite(row["simultaneous_high"]):
                ax.plot([row["simultaneous_low"], row["simultaneous_high"]], [i, i],
                        color="#b0b0b0", lw=5, solid_capstyle="butt",
                        label="Family-adjusted interval" if i == 0 else None)
            if np.isfinite(row["ci_low"]) and np.isfinite(row["ci_high"]):
                ax.plot([row["ci_low"], row["ci_high"]], [i, i], color="#1864ab", lw=2,
                        label="Descriptive 95% interval" if i == 0 else None)
            if np.isfinite(row["estimate"]):
                ax.scatter(row["estimate"], i, c="#12344d", s=32, zorder=4)
        ax.axvline(0, color="#666666", lw=1, ls="--")
        ax.set_yticks(np.arange(len(frame)), frame["contrast_id"])
        ax.invert_yaxis()
        ax.set_xlabel("Mean within-seed difference in standardized pAUC (FPR ≤ 0.10)")
        ax.set_title(title + "\nFixed representative patients; intervals conditional on frozen fits", fontsize=10)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels, fontsize=8, loc="best")
        save(fig, name, frame)

    forest(primary, "primary_effect", "M_FULL minus frozen C_AUX_STEMI")
    e1 = ranking[ranking["family"] == "E1"].copy().sort_values("arm")
    if not e1.empty:
        fig, ax = plt.subplots(figsize=(8.5, max(4, .38*len(e1)+1.5)))
        for i, (_, row) in enumerate(e1.iterrows()):
            seed_values = points[(points["arm"] == row["arm"]) & (points["population"] == "representative") &
                                 (points["metric"] == "pauc")].drop_duplicates("seed")
            ax.scatter(seed_values["value"], np.full(len(seed_values), i), c="#99adb9", s=19,
                       label="Individual seeds" if i == 0 else None)
            ax.scatter(row["value"], i, c="#1864ab", s=48, marker="D",
                       label="Mean of seed metrics" if i == 0 else None)
        ax.set_yticks(np.arange(len(e1)), e1["arm"].str.replace("E1/", "", regex=False))
        ax.invert_yaxis()
        ax.set_xlabel("Standardized pAUC (FPR ≤ 0.10)")
        ax.set_title("E1: selected complete procedures on the same representative cohort", fontsize=10)
        ax.legend(fontsize=8)
        save(fig, "e1_selected_methods", e1)
    for family in ("E2", "E3"):
        selected = contrasts[(contrasts["population"] == "representative") &
                             (contrasts["metric"] == "pauc") &
                             contrasts["contrast_id"].str.startswith(family + "_")]
        forest(selected, family.lower() + "_contrasts", family + ": declared controlled contrasts")

    lines = [("C_BCE", "C_BCE"), ("C_AUX_STEMI", "BSTAR"), ("M_FULL", "M_FULL")]
    budget_rows = []
    for full_name, reduced_name in lines:
        for fraction, arm in [(100, "E1/"+full_name), (50, "E5/50/"+reduced_name), (25, "E5/25/"+reduced_name)]:
            rows = ranking[ranking["arm"] == arm]
            if len(rows) == 1:
                budget_rows.append(dict(method=full_name, fraction=fraction,
                                        value=rows.iloc[0]["value"], arm=arm))
    if budget_rows:
        source = pd.DataFrame(budget_rows)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for method, group in source.groupby("method", sort=True):
            group = group.sort_values("fraction")
            ax.plot(group["fraction"], group["value"], marker="o", label=method)
        ax.set_xticks([25, 50, 100])
        ax.set_xlabel("Nominal training-patient budget (%)")
        ax.set_ylabel("Mean standardized pAUC (FPR ≤ 0.10)")
        ax.set_title("E5: fixed nested training subsets, shared evaluation cohort", fontsize=10)
        ax.legend(fontsize=8)
        save(fig, "e5_training_budgets", source)

    resolution_rows = []
    for full_name, native_name in [("C_AUX_STEMI", "BSTAR"), ("M_FULL", "M_FULL")]:
        for hz, arm in [(250, "E1/"+full_name), (500, "E6/"+native_name)]:
            rows = ranking[ranking["arm"] == arm]
            if len(rows) == 1:
                resolution_rows.append(dict(method=full_name, sampling_hz=hz,
                                            value=rows.iloc[0]["value"], arm=arm))
    if resolution_rows:
        source = pd.DataFrame(resolution_rows)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for method, group in source.groupby("method", sort=True):
            group = group.sort_values("sampling_hz")
            ax.plot(group["sampling_hz"], group["value"], marker="o", label=method)
        ax.set_xticks([250, 500])
        ax.set_xlabel("Sampling frequency (Hz); fixed sample-based kernels")
        ax.set_ylabel("Mean standardized pAUC (FPR ≤ 0.10)")
        ax.set_title("E6: input-resolution and effective-scale sensitivity", fontsize=10)
        ax.legend(fontsize=8)
        save(fig, "e6_input_resolution", source)

    representative_contrasts = contrasts[contrasts["population"] == "representative"]
    count_columns = [c for c in ("population", "n_records", "n_patients", "n_events", "n_nonevents", "sparse") if c in means]
    counts = means[count_columns].drop_duplicates().sort_values("population")
    parts = [
        "# Public OMI numerical analysis appendix\n",
        "This file renders saved aggregate statistics. Scientific interpretation and the contribution decision belong to the coordinator's result memo. Seed means are arithmetic means of separately calculated model metrics, not performance of an ensemble. Undefined values are NA.\n",
        "## Primary comparison\n",
        _table(primary, ["contrast_id", "population", "metric", "estimate", "ci_low", "ci_high", "valid_replicates", "status"]),
        "## Population accounting\n", _table(counts, count_columns),
        "## Representative-cohort arm scores, all families\n",
        _table(ranking, ["family", "arm", "value", "seed_count", "defined_seed_count", "n_patients", "n_events", "status"]),
        "## Representative-cohort contrasts\n",
        _table(representative_contrasts, ["contrast_id", "metric", "estimate", "ci_low", "ci_high", "simultaneous_low", "simultaneous_high", "multiplicity_family", "family_size", "valid_replicates", "rejected_replicates", "status"]),
        "## Timing, repeated-record and subgroup contrasts\n",
        _table(contrasts[contrasts["population"] != "representative"], ["contrast_id", "population", "metric", "estimate", "ci_low", "ci_high", "valid_replicates", "rejected_replicates", "status"]),
        "## Full-precision evidence\n",
        "- [Per-seed metrics](tables/per_seed_metrics.csv)\n- [Seed-mean metrics](tables/seed_mean_metrics.csv)\n- [Contrasts and intervals](tables/contrasts.csv)\n",
        "## Figure definitions\n",
        "Figures show the fixed representative cohort. Baseline, budget and resolution score plots show point estimates; their accompanying contrast intervals are in the tables. Forest plots distinguish descriptive 95% intervals from family-adjusted intervals. The primary interval is the prespecified primary comparison. Separate secondary families do not establish project-wide multiplicity control.\n",
        "The primary percentile interval is conditional on the three frozen fitted models and the observed class prevalence under stratified patient sampling. Repeated-record intervals instead use patient-cluster resampling. Capacity decisions are fixed original global allocations and are inherited by subgroups. Timing subsets and training budgets are not independent datasets.\n",
    ]
    parts.extend(f"- [{name}]({name})\n" for name in saved if name.endswith(".pdf"))
    path = out / "technical_summary.md"
    path.write_text("\n".join(parts))
    saved.append(str(path.relative_to(out)))
    result = {
        "status": "completed",
        "stage": "report",
        "scientific_interpretation": "reserved_to_coordinator",
        "analysis_version": config.get("analysis_version", "v1"),
        "input_tables": {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in (points_path, contrasts_path)},
        "seed_mean_rows": len(means),
        "figure_sources": figure_sources,
        "outputs": [{"path": name, "sha256": hashlib.sha256((out/name).read_bytes()).hexdigest()}
                    for name in saved],
    }
    (out/"report_manifest.json").write_text(json.dumps(result, indent=2)+"\n")
    return result
