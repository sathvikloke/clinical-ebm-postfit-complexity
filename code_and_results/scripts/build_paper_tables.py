import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_ROOT = (ROOT / "results" / "archive") if (ROOT / "results" / "archive").is_dir() else ROOT / "docs" / "results"
DEFAULT_OUTPUT = ROOT / "results" / "paper" / "tables"
CURRENT = "public_selection_analysis_v8"
DEVELOPMENT = "smart_nested_analysis_v7"
SENSITIVITY = "public_selection_v8_diabetes_a2_analysis"
DATASETS = (
    ("smart_transport", "SMART geographic", "NEST_CAL_MIN", "LEGACY_CAL_MIN", "ADD_F", "HGB4_F", None),
    ("ctg", "CTG", "NEST_CAL_PAIRED", "LEGACY_CAL_PAIRED", "ADD_FIXED", "HGB4", "HGB4_BCE"),
    ("arrhythmia", "Arrhythmia", "NEST_CAL_PAIRED", "LEGACY_CAL_PAIRED", "ADD_FIXED", "HGB4", "HGB4_BCE"),
    ("diabetes", "Diabetes", "NEST_CAL_PAIRED", "LEGACY_CAL_PAIRED", "ADD_FIXED", "HGB4", "HGB4_BCE"),
)
REFERENCES = ("GLOBAL", "Legacy selector", "Additive EBM", "HGB ranking", "HGB raw BCE")
METRICS = ("ap", "auroc", "pauc", "brier")
RANGE_NOTE = (
    "Brackets are existing 95% descriptive fixed-prediction group-reweighting ranges from "
    "10,000 shared draws per dataset. They condition on fitted models, partitions, selection "
    "and development history; they are not population confidence intervals, training-uncertainty "
    "intervals, equivalence tests or multiplicity-controlled discoveries. No new inference was performed."
)
PRINCIPAL_NOTE = (
    "Full-training, sigmoid-calibrated results. Candidate: nested minimum-loss selection for SMART; "
    "nested paired-allowance selection for CTG, Arrhythmia and Diabetes, as specified before this "
    "evaluation. Relative BCE change (%) = 100 x (candidate BCE - reference BCE) / reference BCE; "
    "negative favors the candidate. BCE is natural-log loss, not a clinical risk reduction. "
    "The matched legacy selector uses minimum-loss selection for SMART and paired allowance elsewhere. "
    "Legacy selection contains indirect internal label ancestry; nested selection removes it while "
    "also changing inner training size. Predictive identity does not justify omitting separation. "
    "Additive EBM is separately fitted; deleting the interaction parent's pairs is a different operation. "
    "HGB ranking selects among four recipes by partial AUROC; HGB raw BCE selects among the same "
    "recipes by raw BCE, not final calibrated loss. The latter was not evaluated in the SMART lane."
)
DIABETES_NOTE = (
    "Diabetes values retain the original as-executed numerical-gate-failed analysis. The separate "
    "A2 sensitivity converged and left selected profiles, ranking metrics and decisions unchanged; "
    "maximum overall BCE change was 8.594e-12. The original gate failure and A2's 38 real "
    "prefreeze solves remain disclosed; A2 does not retroactively make the original run compliant."
)
EXPOSURE_NOTE = (
    "SMART geographic outcomes had already been examined: this is retrospective geographic "
    "re-evaluation. Repeats reuse records and do not multiply sample size. CTG, Arrhythmia and "
    "Diabetes are distinct method-replication tasks, not independent OMI validations."
)
PRINCIPAL_SHORT = (
    "Candidate: nested minimum for SMART; nested paired allowance otherwise. Entries are relative "
    "BCE changes with 95% descriptive fixed-prediction reweighting ranges, not population confidence "
    "intervals. Negative favors the candidate; BCE uses natural logarithms. GLOBAL is the equally "
    "calibrated interaction parent; additive EBM is separately fitted. HGB references use ranking "
    "or raw-BCE selection over four recipes, not optimization of final calibrated loss. NE = not "
    "evaluated. SMART geographic evaluation is retrospective. * Diabetes: original numerical gate "
    "failed; converged A2 sensitivity changed no selections or decisions and changed overall BCE "
    "by at most 8.594e-12. See companion notes for full provenance and interpretation limits."
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, records, fields):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def index_rows(records, fields):
    indexed = {}
    for number, row in enumerate(records, start=2):
        key = tuple(row[field] for field in fields)
        if key in indexed:
            raise ValueError(f"Duplicate source key {key}")
        indexed[key] = (row, number)
    return indexed


def find_row(index, key, source, selections):
    if key not in index:
        raise ValueError(f"Missing source key {source}: {key}")
    row, line = index[key]
    for name in ("point", "band_lower", "band_upper"):
        if name in row and not math.isfinite(float(row[name])):
            raise ValueError(f"Nonfinite source field {source}: {key}: {name}")
    selections.append({"source": source, "csv_line": line, "key": list(key)})
    return row


def tex_escape(value):
    table = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "<": r"\textless{}", ">": r"\textgreater{}"}
    return "".join(table.get(char, char) for char in str(value))


def markdown_table(headers, rows):
    safe = lambda value: str(value).replace("|", r"\|").replace("\n", " ")
    lines = ["| " + " | ".join(map(safe, headers)) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(map(safe, row)) + " |" for row in rows)
    return "\n".join(lines) + "\n"


def signed(value):
    number = float(value)
    return "0.00" if number == 0 else f"{number:+.2f}"


def effect_cell(row, latex=False):
    if row["evaluation_status"] == "not_evaluated":
        return "NE"
    point = signed(row["relative_bce_percent"])
    interval = f"[{signed(row['band_lower'])}, {signed(row['band_upper'])}]"
    return r"\shortstack{" + point + r"\\{" + interval + "}}" if latex else f"{point} {interval}"


def build(source_root, output):
    source_root = source_root.resolve()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    paths = {
        "relative_bce": source_root / CURRENT / "tables" / "relative_bce.csv",
        "arm_metrics": source_root / CURRENT / "tables" / "arm_metrics.csv",
        "inventory": source_root / CURRENT / "dataset_inventory.json",
        "current_report": source_root / CURRENT / "CODEX_ANALYSIS.md",
        "development_report": source_root / DEVELOPMENT / "CODEX_ANALYSIS.md",
        "development_coverage": source_root / DEVELOPMENT / "summary_coverage.json",
        "a2_summary": source_root / SENSITIVITY / "summary.json",
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    original_hashes = {name: digest(path) for name, path in paths.items()}
    inventory = json.loads(paths["inventory"].read_text())
    development_text = paths["development_report"].read_text()
    match = re.search(r"([\d,]+) development records, ([\d,]+) OMI events and ([\d,]+) exact original predictor-vector groups", development_text)
    if not match:
        raise ValueError("SMART development counts not found in the recorded source")
    development_counts = [int(value.replace(",", "")) for value in match.groups()]
    a2 = json.loads(paths["a2_summary"].read_text())
    if not (a2["all_selected_profiles_unchanged"] and a2["policy_decision_changes"] == 0 and a2["max_arm_metric_change"]["bce"] < 1e-10):
        raise ValueError("Recorded A2 qualification no longer matches saved evidence")
    definitions = [
        ("smart_development", "SMART development", "Adjudicated occlusion myocardial infarction (OMI)", *development_counts,
         "Released records; exact original-vector groups, not verified unique patients",
         "3 repeats x 5 outer folds; full and complementary-half training (v7)",
         "Previously inspected development data; half lane includes the recorded bag-support A2 amendment", "development_report"),
        ("smart_transport", "SMART geographic", "Adjudicated OMI", None, None, None,
         "Released records; exact original-vector groups, not verified unique patients",
         "3 training repeats scored on the same geographic cohort (v8); no half-training lane",
         "Outcomes previously opened; retrospective geographic re-evaluation", "inventory"),
        ("ctg", "CTG", "Non-normal fetal monitoring class: NSP 2/3 versus 1", None, None, None,
         "Released records; exact original-vector groups, not verified unique patients",
         "3 repeats x 5 outer folds; full and complementary-half training (v8)",
         "Expert-classification endpoint; not independent OMI validation", "inventory"),
        ("arrhythmia", "Arrhythmia", "ECG classes 2-15 versus normal class 1; class 16 excluded", None, None, None,
         "Released records; exact original-vector groups, not verified unique patients",
         "3 repeats x 5 outer folds; full and complementary-half training (v8)",
         "Diagnostic-class endpoint; not independent OMI validation", "inventory"),
        ("diabetes", "Diabetes", "Recorded readmission <30 days versus NO/>30 days", None, None, None,
         "One selected eligible encounter per distinct patient ID",
         "3 repeats x 5 outer folds; full and complementary-half training (v8)",
         "Label-blind 20,000-patient cap; numeric encounter-ID choice is not verified chronology; original gate failed, A2 sensitivity stable", "inventory"),
    ]
    dataset_rows = []
    for dataset, name, endpoint, n, events, groups, unit, evaluation, qualification, source in definitions:
        if n is None:
            counts = inventory[dataset]
            n, events, groups = counts["rows"], counts["events"], counts["groups"]
        dataset_rows.append(dict(dataset=dataset, display_name=name, endpoint=endpoint, n=n, events=events, resampling_groups=groups, unit=unit, evaluation=evaluation, qualification=qualification, count_source=source))
    dataset_fields = list(dataset_rows[0])
    write_csv(output / "dataset_table.csv", dataset_rows, dataset_fields)
    dataset_display = [[r["display_name"], r["endpoint"], f"{r['n']:,}", f"{r['events']:,}", f"{r['resampling_groups']:,}", r["evaluation"]] for r in dataset_rows]
    dataset_caption = (
        "Table 1. Data and evaluation cohorts. N and events count unique included rows, not fold/seed appearances. "
        "SMART development and geographic cohorts have distinct roles. Exact-vector groups reduce duplicate "
        "leakage but do not establish patient identity. Diabetes uses distinct patient IDs connected with original-vector "
        "grouping; one numeric-ID-selected encounter per patient and a label-blind cap are retained. "
        "The table does not pool endpoints or assert four independent OMI validations. " + EXPOSURE_NOTE + " " + DIABETES_NOTE
    )
    (output / "dataset_table.md").write_text("# Dataset table\n\n" + markdown_table(["Dataset / role", "Positive endpoint", "N", "Events", "Groups", "Evaluation"], dataset_display) + "\n" + dataset_caption + "\n\n" + "\n".join(f"- **{r['display_name']}:** {r['unit']}. {r['qualification']}." for r in dataset_rows) + "\n")
    dataset_tex = [r"\begin{table*}[t]", r"\centering", r"\caption{" + tex_escape("Data and evaluation cohorts. Counts do not multiply across folds or repeats.") + "}", r"\label{tab:datasets}", r"\small", r"\begin{tabular}{p{2.0cm}p{4.0cm}rrrp{5.1cm}}", r"\toprule", r"Dataset / role & Positive endpoint & $N$ & Events & Groups & Evaluation \\", r"\midrule"]
    dataset_tex.extend(" & ".join(tex_escape(v) for v in row) + r" \\" for row in dataset_display)
    dataset_short = (
        "N and events count included rows, not repeated fold/seed appearances. SMART, CTG and Arrhythmia "
        "contain released records; exact-vector groups are not verified patient identities. Diabetes "
        "contains one eligible numeric-ID-selected encounter per patient (not verified chronology), "
        "with a label-blind cap. SMART development was previously inspected and geographic outcomes "
        "were already opened. The other tasks do not independently validate OMI. Diabetes's original "
        "numerical gate failed; converged A2 sensitivity left the conclusions unchanged."
    )
    dataset_tex += [r"\bottomrule", r"\end{tabular}", r"\par\vspace{2pt}\begin{minipage}{\textwidth}\footnotesize", tex_escape(dataset_short), r"\end{minipage}", r"\end{table*}"]
    (output / "dataset_table.tex").write_text("\n".join(dataset_tex) + "\n")
    relative_fields = ("dataset", "family", "candidate", "comparator", "view")
    metric_fields = ("dataset", "family", "arm", "view", "metric")
    relatives = index_rows(read_csv(paths["relative_bce"]), relative_fields)
    metrics = index_rows(read_csv(paths["arm_metrics"]), metric_fields)
    selections = []
    principal = []
    secondary = []
    for dataset, name, candidate, legacy, additive, hgb, hgb_bce in DATASETS:
        candidate_bce = find_row(metrics, (dataset, "full", candidate, "calibrated", "bce"), "arm_metrics", selections)
        for role, comparator in zip(REFERENCES, ("GLOBAL", legacy, additive, hgb, hgb_bce)):
            row = dict(dataset=dataset, display_name=name, family="full", view="calibrated", candidate=candidate, reference_role=role, comparator=comparator or "", candidate_bce=candidate_bce["point"], comparator_bce="", relative_bce_percent="", band_lower="", band_upper="", valid_draws="", band_status="not_evaluated", evaluation_status="not_evaluated", evidence_status=candidate_bce["evidence_status"], numerical_qualification="original gate failed; A2 sensitivity stable" if dataset == "diabetes" else "")
            if comparator:
                comparison = find_row(relatives, (dataset, "full", candidate, comparator, "calibrated"), "relative_bce", selections)
                reference_bce = find_row(metrics, (dataset, "full", comparator, "calibrated", "bce"), "arm_metrics", selections)
                row.update(comparator_bce=reference_bce["point"], relative_bce_percent=comparison["point"], band_lower=comparison["band_lower"], band_upper=comparison["band_upper"], valid_draws=comparison["valid_draws"], band_status=comparison["band_status"], evaluation_status="evaluated")
            principal.append(row)
        seen = set()
        for role, arm in zip(("Candidate", *REFERENCES), (candidate, "GLOBAL", legacy, additive, hgb, hgb_bce)):
            if arm is None or arm in seen:
                continue
            seen.add(arm)
            for metric in METRICS:
                saved = find_row(metrics, (dataset, "full", arm, "calibrated", metric), "arm_metrics", selections)
                secondary.append(dict(dataset=dataset, display_name=name, family="full", view="calibrated", role=role, arm=arm, metric=metric, point=saved["point"], band_lower=saved["band_lower"], band_upper=saved["band_upper"], band_status=saved["band_status"], evidence_status=saved["evidence_status"], numerical_qualification="original gate failed; A2 sensitivity stable" if dataset == "diabetes" else ""))
    if len(principal) != 20 or sum(r["evaluation_status"] == "evaluated" for r in principal) != 19 or len(secondary) != 92:
        raise ValueError("Unexpected presentation coverage")
    write_csv(output / "principal_results_long.csv", principal, list(principal[0]))
    write_csv(output / "secondary_metrics_long.csv", secondary, list(secondary[0]))
    display = []
    display_tex = []
    wide = []
    for dataset, name, candidate, *_ in DATASETS:
        rows = [row for row in principal if row["dataset"] == dataset]
        label = name + ("*" if dataset == "diabetes" else "")
        display.append([label, f"{float(rows[0]['candidate_bce']):.6f}", *[effect_cell(row) for row in rows]])
        display_tex.append([tex_escape(label), f"{float(rows[0]['candidate_bce']):.6f}", *[effect_cell(row, True) for row in rows]])
        wide_row = {"dataset": dataset, "display_name": name, "candidate": candidate, "candidate_bce": rows[0]["candidate_bce"]}
        wide_row.update({role: effect_cell(row) for role, row in zip(REFERENCES, rows)})
        wide.append(wide_row)
    write_csv(output / "principal_results_wide.csv", wide, list(wide[0]))
    principal_caption = "Table 2. Full-training probability-loss comparisons. " + PRINCIPAL_NOTE + " " + RANGE_NOTE + " NE = not evaluated. * " + DIABETES_NOTE + " " + EXPOSURE_NOTE
    (output / "principal_results.md").write_text("# Principal results\n\n" + markdown_table(["Dataset", "Candidate BCE", "vs GLOBAL (%)", "vs legacy (%)", "vs additive (%)", "vs HGB ranking (%)", "vs HGB raw BCE (%)"], display) + "\n" + PRINCIPAL_SHORT + "\n\nAbsolute candidate and reference BCE values and all unrounded stored contrasts are retained in `principal_results_long.csv`. Full notes are in `captions.md`.\n")
    principal_tex = [r"\begin{table*}[t]", r"\centering", r"\caption{Full-training calibrated BCE: candidate loss and relative change (\%) versus each reference. Negative changes favor the candidate.}", r"\label{tab:principal}", r"\small", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lrrrrrr}", r"\toprule", r"Dataset & Candidate BCE & GLOBAL & Legacy & Additive EBM & HGB ranking & HGB raw BCE \\", r"\midrule"]
    principal_tex.extend(" & ".join(row) + r" \\" for row in display_tex)
    principal_tex += [r"\bottomrule", r"\end{tabular}", r"\par\vspace{2pt}\begin{minipage}{\textwidth}\footnotesize", tex_escape(PRINCIPAL_SHORT), r"\end{minipage}", r"\end{table*}"]
    (output / "principal_results.tex").write_text("\n".join(principal_tex) + "\n")
    secondary_display = []
    for dataset, name, *_ in DATASETS:
        arms = list(dict.fromkeys((r["role"], r["arm"]) for r in secondary if r["dataset"] == dataset))
        for role, arm in arms:
            values = [next(r["point"] for r in secondary if r["dataset"] == dataset and r["arm"] == arm and r["metric"] == metric) for metric in METRICS]
            secondary_display.append([name + ("*" if dataset == "diabetes" else ""), role, *[f"{float(value):.4f}" for value in values]])
    secondary_caption = "Table S1. Secondary calibrated point metrics for the same full-training arms. Higher AP, AUROC and standardized partial AUROC (FPR <= 0.10) are favorable; lower Brier score is favorable. These are point summaries, not paired superiority tests. Saved descriptive ranges are available in secondary_metrics_long.csv. " + DIABETES_NOTE + " " + EXPOSURE_NOTE
    (output / "secondary_metrics.md").write_text("# Secondary metrics\n\n" + markdown_table(["Dataset", "Model / role", "AP", "AUROC", "pAUC", "Brier"], secondary_display) + "\n" + secondary_caption + "\n")
    secondary_tex = [r"\begin{table*}[t]", r"\centering", r"\caption{Secondary calibrated point metrics for full-training models.}", r"\label{tab:secondary}", r"\small", r"\begin{tabular}{llrrrr}", r"\toprule", r"Dataset & Model / role & AP & AUROC & pAUC & Brier \\", r"\midrule"]
    secondary_tex.extend(" & ".join(tex_escape(value) for value in row) + r" \\" for row in secondary_display)
    secondary_tex += [r"\bottomrule", r"\end{tabular}", r"\par\vspace{2pt}\begin{minipage}{\textwidth}\footnotesize", tex_escape(secondary_caption), r"\end{minipage}", r"\end{table*}"]
    (output / "secondary_metrics.tex").write_text("\n".join(secondary_tex) + "\n")
    (output / "captions.md").write_text("# Table captions and essential notes\n\n" + dataset_caption + "\n\n" + principal_caption + "\n\n" + secondary_caption + "\n\nThe compact main set is Tables 1-2. Table S1 and the long CSVs retain secondary outcomes and exact numerical precision without overloading the main paper. The displayed intervals are not re-estimated. Exact zero identities are retained; NE is never converted to zero. Prior wider HGB24 search results remain relevant context and are not replaced by a claim that the four-recipe HGB references exhaust competitive alternatives.\n")
    if original_hashes != {name: digest(path) for name, path in paths.items()}:
        raise ValueError("A source file changed while building the tables")
    outputs = sorted(path for path in output.iterdir() if path.is_file() and path.name != "provenance.json")
    relative_path = lambda path: str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    receipt = {
        "scope": "Formatting of saved aggregate results; no model work, outcome joins, resampling or new inferential analysis",
        "builder": {"path": relative_path(Path(__file__).resolve()), "sha256": digest(Path(__file__).resolve())},
        "sources": {name: {"path": relative_path(path), "sha256": original_hashes[name]} for name, path in paths.items()},
        "source_keys": {"relative_bce": list(relative_fields), "arm_metrics": list(metric_fields)},
        "selected_rows": selections,
        "coverage": {"dataset_rows": len(dataset_rows), "principal_slots": len(principal), "evaluated_comparisons": 19, "not_evaluated_slots": 1, "secondary_metric_rows": len(secondary), "secondary_arms": len(secondary_display)},
        "format": {"principal_BCE_decimals": 6, "relative_percent_decimals": 2, "secondary_point_decimals": 4},
        "uncertainty": RANGE_NOTE,
        "diabetes_qualification": DIABETES_NOTE,
        "outputs": [{"path": relative_path(path), "sha256": digest(path), "bytes": path.stat().st_size} for path in outputs],
    }
    (output / "provenance.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": relative_path(output), **receipt["coverage"], "files": len(outputs) + 1}, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    build(args.source_root, args.output)
