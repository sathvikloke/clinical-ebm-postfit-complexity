import csv
import difflib
import hashlib
import json
import re
from pathlib import Path

V9_REL = "results/evidence/two_component_analysis_v9/tables/relative_bce.csv"
V10_REL = "results/evidence/regularized_head_analysis_v10/tables/relative_bce.csv"
V10_CONTRASTS = "results/evidence/regularized_head_analysis_v10/tables/contrasts.csv"
V11_REL = "results/evidence/termwise_analysis_v11/tables/relative_bce.csv"
V11_ARM = "results/evidence/termwise_analysis_v11/tables/arm_summary.csv"
V11_RECEIPT = "results/evidence/termwise_analysis_v11/ANALYSIS_RECEIPT.json"
V9_REVIEW = "results/evidence/two_component_analysis_v9/INDEPENDENT_NUMERICAL_REVIEW.md"
V10_REVIEW = "results/evidence/regularized_head_analysis_v10/INDEPENDENT_NUMERICAL_REVIEW.md"
V11_REVIEW = "results/evidence/termwise_analysis_v11/INDEPENDENT_NUMERICAL_REVIEW.md"
V10_DIAGNOSTIC = "results/evidence/regularized_head_analysis_v10/DIAGNOSTIC_INTERPRETATION.md"
V11_ANALYSIS = "results/evidence/termwise_analysis_v11/CODEX_ANALYSIS.md"
CONFIG_RIDGE = "configs/regularized_head_v10.json"
CONFIG_TERMWISE = "configs/termwise_v11.json"
TEMPLATE = "results/paper/manuscript_v3_snapshot/manuscript.template.tex"
BIBLIOGRAPHY = "results/paper/v12/inputs/bibliography_v2_block.tex"
V3_TEX = "results/paper/manuscript_v3_snapshot/manuscript.tex"
V3_SOURCE_MAP = "results/paper/manuscript_v3_snapshot/SOURCE_MAP.json"
V3_FIGURE_MAP = "results/paper/manuscript_v3_snapshot/FIGURE_SOURCE_MAP.json"
V3_FIGURES = (
    "results/paper/manuscript_v3_snapshot/assets/operation_print.pdf",
    "results/paper/manuscript_v3_snapshot/assets/comparison_print.pdf",
    "results/paper/manuscript_v3_snapshot/assets/arrhythmia_print.pdf",
)

INPUTS = (
    V9_REL,
    V10_REL,
    V10_CONTRASTS,
    V11_REL,
    V11_ARM,
    V11_RECEIPT,
    V9_REVIEW,
    V10_REVIEW,
    V11_REVIEW,
    V10_DIAGNOSTIC,
    V11_ANALYSIS,
    CONFIG_RIDGE,
    CONFIG_TERMWISE,
    TEMPLATE,
    BIBLIOGRAPHY,
    V3_TEX,
    V3_SOURCE_MAP,
    V3_FIGURE_MAP,
) + V3_FIGURES

TABLES = {
    ("v9", "relative_bce"): V9_REL,
    ("v10", "relative_bce"): V10_REL,
    ("v10", "contrasts"): V10_CONTRASTS,
    ("v11", "relative_bce"): V11_REL,
    ("v11", "arm_summary"): V11_ARM,
}

V3_PATHS = {
    V9_REL: "docs/results/two_component_analysis_v9/tables/relative_bce.csv",
    V10_REL: "docs/results/regularized_head_analysis_v10/tables/relative_bce.csv",
    V10_CONTRASTS: "docs/results/regularized_head_analysis_v10/tables/contrasts.csv",
    V11_REL: "docs/results/termwise_analysis_v11/tables/relative_bce.csv",
    V11_ARM: "docs/results/termwise_analysis_v11/tables/arm_summary.csv",
    CONFIG_RIDGE: "configs/regularized_head_v10.json",
    CONFIG_TERMWISE: "configs/termwise_v11.json",
    V10_DIAGNOSTIC: "docs/results/regularized_head_analysis_v10/DIAGNOSTIC_INTERPRETATION.md",
    V11_ANALYSIS: "docs/results/termwise_analysis_v11/CODEX_ANALYSIS.md",
    V11_RECEIPT: "docs/results/termwise_analysis_v11/ANALYSIS_RECEIPT.json",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Row:
    def __init__(self, raw):
        self.raw = raw

    def __getattr__(self, name):
        raw = self.__dict__["raw"]
        if name not in raw:
            raise AttributeError(name)
        return float(raw[name])

    def __getitem__(self, name):
        return float(self.raw[name])


class Builder:
    def __init__(self, inputs):
        self.inputs = inputs
        self.cache = {}
        self.rows = {}
        self.uses = []

    def table(self, rel):
        if rel not in self.cache:
            with open(self.inputs[rel], newline="", encoding="utf-8") as handle:
                self.cache[rel] = list(csv.DictReader(handle))
        return self.cache[rel]

    def row(self, version, table, **criteria):
        rel = TABLES[(version, table)]
        found = [r for r in self.table(rel) if all(r[k] == v for k, v in criteria.items())]
        if len(found) != 1:
            raise ValueError((version, table, criteria, len(found)))
        identity = json.dumps([version, table, criteria], sort_keys=True)
        self.rows[identity] = {"path": rel, "sha256": sha(self.inputs[rel]), "row": dict(found[0])}
        return Row(found[0]), rel, criteria

    def relative(self, version, block, candidate, reference, family="full"):
        return self.row(version, "relative_bce", dataset=block, family=family, candidate=candidate, reference=reference)

    def mean(self, block, arm, family="full"):
        return self.row("v11", "arm_summary", dataset=block, family=family, arm=arm, metric="bce")


def band(item):
    return f"${item.point:+.2f}\\%$ (range $[{item.ci_lower:+.2f},{item.ci_upper:+.2f}]\\%$)"


def use(uses, placeholder, looked, columns, displayed, transformation):
    row, rel, criteria = looked
    for column in columns:
        uses.append(
            {
                "output": "manuscript_build/manuscript.tex",
                "item": placeholder,
                "source_path": rel,
                "source_key": json.dumps(criteria, sort_keys=True),
                "source_column": column,
                "source_value": row.raw[column],
                "displayed_value": displayed,
                "transformation": transformation,
            }
        )


def generate(inputs):
    receipt = json.loads(Path(inputs[V11_RECEIPT]).read_text(encoding="utf-8"))
    if receipt["status"] != "COMPLETE_INDEPENDENTLY_REVIEWED":
        raise RuntimeError("Complete independent review is required")
    for rel in (V9_REVIEW, V10_REVIEW, V11_REVIEW):
        if not Path(inputs[rel]).is_file():
            raise RuntimeError("Missing numerical review: " + rel)
    b = Builder(inputs)
    u = []
    sm = b.relative("v9", "smart_transport", "HIST_NEST_CAL_MIN", "HIST_GLOBAL")
    ar = b.relative("v9", "arrhythmia", "HIST_NEST_CAL_PAIRED", "HIST_GLOBAL")
    rf = b.relative("v10", "smart_transport", "RIDGE_MI_NESTED", "EXACT_NEST_CAL_MIN")
    ah = b.relative("v10", "arrhythmia", "RIDGE_MI_NESTED", "EXACT_NEST_CAL_PAIRED", "half")
    af = b.relative("v10", "arrhythmia", "RIDGE_MI_NESTED", "EXACT_NEST_CAL_PAIRED")
    fv = b.relative("v10", "arrhythmia", "RIDGE_MI_NESTED", "FREE_MI", "half")
    sf = b.relative("v9", "smart_transport", "FREE_MI", "EXACT_NEST_CAL_MIN")
    sh = b.relative("v9", "smart_development", "HIST_NEST_CAL_MIN", "HIST_LEGACY_CAL_MIN", "half")
    sg = b.relative("v9", "smart_development", "HIST_NEST_CAL_MIN", "HIST_GLOBAL", "half")
    bt = b.row("v10", "contrasts", dataset="smart_transport", family="full", candidate="RIDGE_MI_NESTED", reference="EXACT_NEST_CAL_MIN", metric="brier")
    tw = b.relative("v11", "smart_transport", "TERMWISE_NNL1_LOCAL", "EXACT_NEST_CAL_MIN")
    ta = b.relative("v11", "arrhythmia", "TERMWISE_NNL1_LOCAL", "EXACT_NEST_CAL_PAIRED")
    tc = b.relative("v11", "ctg", "TERMWISE_NNL1_LOCAL", "HIST_ADD_FIXED")
    td = b.relative("v11", "diabetes", "TERMWISE_NNL1_LOCAL", "HIST_HGB4")
    matrix = []
    for block in ("smart_transport", "smart_development", "ctg", "arrhythmia", "diabetes"):
        for family in (("full",) if block == "smart_transport" else ("full", "half")):
            reference = "EXACT_NEST_CAL_MIN" if block.startswith("smart") else "EXACT_NEST_CAL_PAIRED"
            matrix.append(b.relative("v11", block, "TERMWISE_NNL1_LOCAL", reference, family))
    if len(matrix) != 9 or not all(m[0].point > 0 and m[0].ci_lower > 0 for m in matrix):
        raise RuntimeError("Termwise headline does not match all nine primary rows")
    names = {
        "smart_transport": "SMART geographic",
        "ctg": "CTG",
        "arrhythmia": "Arrhythmia",
        "diabetes": "Diabetes",
        "smart_development": "SMART development",
    }
    table, table_values = [], []
    for block, label in names.items():
        smart = block.startswith("smart")
        arms = [
            "HIST_GLOBAL",
            "EXACT_NEST_CAL_MIN" if smart else "EXACT_NEST_CAL_PAIRED",
            "FREE_MI",
            "RIDGE_MI_NESTED",
            "TERMWISE_NNL1_LOCAL",
            "HIST_ADD_F" if smart else "HIST_ADD_FIXED",
            "HIST_HGB4_F" if smart else "HIST_HGB4",
        ]
        looked = [b.mean(block, arm) for arm in arms]
        values = [item[0].point for item in looked]
        table.append(label + " & " + " & ".join(f"{v:.6f}" for v in values) + r"\\")
        table_values.append([label, *values])
        for item, value in zip(looked, values):
            use(u, "RESULT_ROWS", item, ["point"], f"{value:.6f}", "principal table cell, 6 decimals")
    ahf = b.mean("arrhythmia", "FREE_MI", "half")
    ahs = b.mean("arrhythmia", "EXACT_NEST_CAL_PAIRED", "half")
    t_min = min(matrix, key=lambda m: m[0].point)
    t_max = max(matrix, key=lambda m: m[0].point)
    r = {
        "SMART_SCALAR_GAIN": f"{-sm[0].point:.2f}",
        "ARR_SCALAR_GAIN": f"{-ar[0].point:.2f}",
        "SMART_RIDGE_GAIN": f"{-rf[0].point:.2f}",
        "ARR_HALF_RIDGE_LOSS": f"{ah[0].point:.2f}",
        "SMART_GLOBAL": f"{sm[0].reference_mean:.6f}",
        "SMART_SELECTED": f"{sm[0].candidate_mean:.6f}",
        "ARR_GLOBAL": f"{ar[0].reference_mean:.6f}",
        "ARR_SELECTED": f"{ar[0].candidate_mean:.6f}",
        "SMART_SCALAR_RANGE": band(sm[0]),
        "ARR_SCALAR_RANGE": band(ar[0]),
        "RESULT_ROWS": "\n".join(table),
        "SMART_HALF_NEST_GAIN": f"{-sh[0].point:.2f}",
        "SMART_HALF_GLOBAL_LOSS": f"{sg[0].point:.2f}",
        "SMART_FREE_GAIN": f"{-sf[0].point:.2f}",
        "SMART_RIDGE_RANGE": band(rf[0]),
        "SMART_RIDGE_BCE": f"{rf[0].candidate_mean:.6f}",
        "SMART_RIDGE_BRIER": f"{-bt[0].point:.6f}",
        "ARR_HALF_FREE_BCE": f"{ahf[0].point:.6f}",
        "ARR_HALF_SCALAR_BCE": f"{ahs[0].point:.6f}",
        "ARR_HALF_RIDGE_BCE": f"{ah[0].candidate_mean:.6f}",
        "ARR_HALF_RIDGE_VS_FREE_GAIN": f"{-fv[0].point:.2f}",
        "ARR_HALF_RIDGE_RANGE": band(ah[0]),
        "ARR_FULL_RIDGE_RANGE": band(af[0]),
        "TERMWISE_MIN_LOSS": f"{t_min[0].point:.2f}",
        "TERMWISE_MAX_LOSS": f"{t_max[0].point:.2f}",
        "SMART_TERMWISE_RANGE": band(tw[0]),
        "ARR_TERMWISE_RANGE": band(ta[0]),
        "CTG_TERMWISE_ADD_GAIN": f"{-tc[0].point:.2f}",
        "DIAB_TERMWISE_HGB_GAIN": f"{-td[0].point:.2f}",
    }
    negated = "negated, 2 decimals"
    for name, looked, column, transformation in [
        ("SMART_SCALAR_GAIN", sm, "point", negated),
        ("ARR_SCALAR_GAIN", ar, "point", negated),
        ("SMART_RIDGE_GAIN", rf, "point", negated),
        ("ARR_HALF_RIDGE_LOSS", ah, "point", "2 decimals"),
        ("SMART_GLOBAL", sm, "reference_mean", "6 decimals"),
        ("SMART_SELECTED", sm, "candidate_mean", "6 decimals"),
        ("ARR_GLOBAL", ar, "reference_mean", "6 decimals"),
        ("ARR_SELECTED", ar, "candidate_mean", "6 decimals"),
        ("SMART_HALF_NEST_GAIN", sh, "point", negated),
        ("SMART_HALF_GLOBAL_LOSS", sg, "point", "2 decimals"),
        ("SMART_FREE_GAIN", sf, "point", negated),
        ("SMART_RIDGE_BCE", rf, "candidate_mean", "6 decimals"),
        ("SMART_RIDGE_BRIER", bt, "point", "negated, 6 decimals"),
        ("ARR_HALF_FREE_BCE", ahf, "point", "6 decimals"),
        ("ARR_HALF_SCALAR_BCE", ahs, "point", "6 decimals"),
        ("ARR_HALF_RIDGE_BCE", ah, "candidate_mean", "6 decimals"),
        ("ARR_HALF_RIDGE_VS_FREE_GAIN", fv, "point", negated),
        ("TERMWISE_MIN_LOSS", t_min, "point", "minimum point over nine primary termwise-vs-selected-scalar rows, 2 decimals"),
        ("TERMWISE_MAX_LOSS", t_max, "point", "maximum point over nine primary termwise-vs-selected-scalar rows, 2 decimals"),
        ("CTG_TERMWISE_ADD_GAIN", tc, "point", negated),
        ("DIAB_TERMWISE_HGB_GAIN", td, "point", negated),
    ]:
        use(u, name, looked, [column], r[name], transformation)
    for name, looked in [
        ("SMART_SCALAR_RANGE", sm),
        ("ARR_SCALAR_RANGE", ar),
        ("SMART_RIDGE_RANGE", rf),
        ("ARR_HALF_RIDGE_RANGE", ah),
        ("ARR_FULL_RIDGE_RANGE", af),
        ("SMART_TERMWISE_RANGE", tw),
        ("ARR_TERMWISE_RANGE", ta),
    ]:
        use(u, name, looked, ["point", "ci_lower", "ci_upper"], r[name], "signed 2-decimal point and range, LaTeX math")
    for item in matrix:
        use(u, "TERMWISE_PRIMARY_CHECK", item, ["point", "ci_lower"], "not displayed", "all nine primary points and lower range bounds must be positive")
    template = Path(inputs[TEMPLATE]).read_bytes().decode("utf-8").replace("\r\n", "\n")
    prior = Path(inputs[BIBLIOGRAPHY]).read_bytes().decode("utf-8").replace("\r\n", "\n")
    entries = {
        m.group(1): m.group(2).strip()
        for m in re.finditer(r"\\bibitem\{([^}]+)\}(.*?)(?=\\bibitem\{|\\end\{thebibliography\})", prior, re.S)
    }
    order = list(dict.fromkeys(k for m in re.finditer(r"\\cite\{([^}]+)\}", template) for k in m.group(1).split(",")))
    if not set(order).issubset(entries) or len(order) > 20:
        raise RuntimeError("Reference coverage or limit fails")
    r["BIBLIOGRAPHY"] = (
        r"\begin{thebibliography}{" + str(len(order)) + "}\n" + "\n".join(r"\bibitem{" + k + "} " + entries[k] for k in order) + "\n" + r"\end{thebibliography}"
    )
    for key in order:
        u.append(
            {
                "output": "manuscript_build/manuscript.tex",
                "item": "BIBLIOGRAPHY",
                "source_path": BIBLIOGRAPHY,
                "source_key": json.dumps({"bibitem": key}),
                "source_column": "bibitem",
                "source_value": entries[key],
                "displayed_value": entries[key],
                "transformation": "verbatim bibitem in first-citation order",
            }
        )
    output = template
    for key, value in r.items():
        output = output.replace("@@" + key + "@@", value)
    if "@@" in output or "\u2014" in output or ";" in output:
        raise RuntimeError("Unresolved placeholder or disallowed prose punctuation")
    for rel in V3_FIGURES:
        if not Path(inputs[rel]).is_file():
            raise RuntimeError("Missing figure " + rel)
    return output, r, table_values, b.rows, u, order


def compare(inputs, output, substitutions, table_values, rows):
    v3_tex = Path(inputs[V3_TEX]).read_bytes()
    mine = output.encode("utf-8")
    v3 = json.loads(Path(inputs[V3_SOURCE_MAP]).read_text(encoding="utf-8"))
    report = {
        "tex": {
            "v3_sha256": hashlib.sha256(v3_tex).hexdigest(),
            "regenerated_sha256": hashlib.sha256(mine).hexdigest(),
            "v3_source_map_manuscript_sha256": v3["manuscript_sha256"],
            "byte_identical": v3_tex == mine,
            "unified_diff": [] if v3_tex == mine else list(difflib.unified_diff(v3_tex.decode("utf-8").splitlines(), output.splitlines(), "v3", "regenerated", lineterm="", n=0)),
        }
    }
    sub_diffs = []
    for key in sorted(set(v3["substitutions"]) | set(substitutions)):
        a = v3["substitutions"].get(key)
        c = substitutions.get(key)
        if a != c:
            sub_diffs.append({"placeholder": key, "v3": a, "regenerated": c})
    report["substitutions"] = {"v3_count": len(v3["substitutions"]), "regenerated_count": len(substitutions), "identical": len(sub_diffs) == 0, "differences": sub_diffs}
    row_mismatch = []
    max_numeric = 0.0
    fields = 0
    for identity in sorted(set(v3["rows"]) | set(rows)):
        if identity not in v3["rows"] or identity not in rows:
            row_mismatch.append({"identity": identity, "problem": "row identity present on one side only"})
            continue
        old = v3["rows"][identity]
        new = rows[identity]
        if V3_PATHS.get(new["path"]) != old["path"]:
            row_mismatch.append({"identity": identity, "problem": "path mapping", "v3": old["path"], "release": new["path"]})
        if new["sha256"] != old["sha256"]:
            row_mismatch.append({"identity": identity, "problem": "source sha256", "v3": old["sha256"], "release": new["sha256"]})
        if set(old["row"]) != set(new["row"]):
            row_mismatch.append({"identity": identity, "problem": "column set"})
        for field, stored in old["row"].items():
            text = new["row"].get(field)
            fields += 1
            if isinstance(stored, bool):
                ok = text == ("True" if stored else "False")
            elif isinstance(stored, (int, float)):
                difference = abs(float(text) - float(stored))
                max_numeric = max(max_numeric, difference)
                ok = difference <= 1e-10
            elif stored is None:
                ok = text == ""
            else:
                ok = text == stored
            if not ok:
                row_mismatch.append({"identity": identity, "field": field, "v3": stored, "release": text})
    report["rows"] = {
        "v3_rows": len(v3["rows"]),
        "regenerated_rows": len(rows),
        "fields_compared": fields,
        "max_abs_numeric_discrepancy": max_numeric,
        "rule": "v3 stores pandas to_json default (10 decimal) values; numeric match when abs difference <= 1e-10 (one unit of the stored 10th decimal); bool, null-vs-empty and strings exact",
        "mismatches": row_mismatch,
    }
    table_diffs = []
    max_table = 0.0
    exact = 0
    cells = 0
    for old, new in zip(v3["principal_table"], table_values):
        if old[0] != new[0]:
            table_diffs.append({"label": [old[0], new[0]]})
        for a, c in zip(old[1:], new[1:]):
            cells += 1
            if a == c:
                exact += 1
            else:
                table_diffs.append({"label": old[0], "v3": a, "regenerated": c, "abs": abs(a - c)})
            max_table = max(max_table, abs(a - c))
    report["principal_table"] = {
        "rows_v3": len(v3["principal_table"]),
        "rows_regenerated": len(table_values),
        "cells": cells,
        "exact_float_equal": exact,
        "max_abs_discrepancy": max_table,
        "differences": table_diffs,
        "rule": "v3 floats from pandas read_csv; regenerated floats from Python float() of the same CSV strings",
    }
    hashes = []
    for rel, v3_path, expected in [
        (TEMPLATE, "template", v3["template_sha256"]),
        (V3_FIGURE_MAP, "figure_map", v3["figure_map_sha256"]),
    ] + [(rel, v3_rel, v3["methods_and_diagnostics"].get(v3_rel)) for rel, v3_rel in sorted(V3_PATHS.items()) if v3_rel in v3["methods_and_diagnostics"]]:
        observed = sha(inputs[rel])
        hashes.append({"release_path": rel, "v3_identity": v3_path, "expected_sha256": expected, "observed_sha256": observed, "status": "MATCH" if observed == expected else "MISMATCH"})
    hashes.append({"release_path": BIBLIOGRAPHY, "v3_identity": "bibliography_source_sha256 (full v2 manuscript.tex)", "expected_sha256": v3["bibliography_source_sha256"], "observed_sha256": sha(inputs[BIBLIOGRAPHY]), "status": "NOT_COMPARABLE_EXTRACTED_BLOCK"})
    report["provenance_hashes"] = hashes
    return report


def build(root, inputs, out):
    for rel in INPUTS:
        if rel not in inputs:
            raise KeyError(rel)
    target = Path(out) / "manuscript_build"
    target.mkdir(parents=True, exist_ok=True)
    output, substitutions, table_values, rows, uses, order = generate(inputs)
    (target / "manuscript.tex").write_bytes(output.encode("utf-8"))
    layout = {
        "rows": rows,
        "substitutions": substitutions,
        "principal_table": table_values,
        "template_sha256": sha(inputs[TEMPLATE]),
        "manuscript_sha256": hashlib.sha256(output.encode("utf-8")).hexdigest(),
        "figure_map_sha256": sha(inputs[V3_FIGURE_MAP]),
        "bibliography_input_sha256": sha(inputs[BIBLIOGRAPHY]),
        "bibliography_keys_in_order": order,
        "methods_and_diagnostics": {rel: sha(inputs[rel]) for rel in (CONFIG_RIDGE, CONFIG_TERMWISE, V10_DIAGNOSTIC, V11_ANALYSIS, V11_RECEIPT)},
    }
    (target / "SOURCE_MAP.json").write_bytes((json.dumps(layout, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
    report = compare(inputs, output, substitutions, table_values, rows)
    (target / "v3_comparison.json").write_bytes((json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
    notes = [
        f"TeX byte-identical to v3 snapshot: {report['tex']['byte_identical']} (regenerated sha256 {report['tex']['regenerated_sha256']})",
        f"Substitutions identical: {report['substitutions']['identical']} ({report['substitutions']['regenerated_count']} placeholders)",
        f"Source rows: {report['rows']['regenerated_rows']} regenerated vs {report['rows']['v3_rows']} v3, {report['rows']['fields_compared']} fields, max numeric discrepancy {report['rows']['max_abs_numeric_discrepancy']!r}, mismatches {len(report['rows']['mismatches'])}",
        f"Principal table: {report['principal_table']['exact_float_equal']}/{report['principal_table']['cells']} cells float-identical, max discrepancy {report['principal_table']['max_abs_discrepancy']!r}",
    ]
    for item in report["provenance_hashes"]:
        notes.append(f"Provenance hash {item['release_path']}: {item['status']}")
    return {"outputs": ["manuscript_build/SOURCE_MAP.json", "manuscript_build/manuscript.tex", "manuscript_build/v3_comparison.json"], "source_map": uses, "notes": notes}
