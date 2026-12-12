import csv
import io
import json
import math
import statistics
from decimal import Decimal, ROUND_HALF_EVEN

INPUTS = (
    "configs/public_selection_v8.json",
    "configs/public_selection_v8_diabetes_a2.json",
    "configs/smart_validation_v4.json",
    "results/evidence/manuscript_strengthening_v10/diagnostics/CHRONOLOGY_AND_PROVENANCE.md",
    "results/evidence/manuscript_strengthening_v10/diagnostics/METHOD_DETAILS.md",
    "results/evidence/manuscript_strengthening_v10/diagnostics/component_transfer.csv",
    "results/evidence/manuscript_strengthening_v10/diagnostics/confident_errors.csv",
    "results/evidence/manuscript_strengthening_v10/diagnostics/existing/arm_catalog.csv",
    "results/evidence/manuscript_strengthening_v10/diagnostics/existing/coefficient_summary.csv",
    "results/evidence/manuscript_strengthening_v10/diagnostics/existing/comparator_matrix.csv",
    "results/evidence/manuscript_strengthening_v10/diagnostics/existing/dataset_inventory.csv",
    "results/evidence/manuscript_strengthening_v10/diagnostics/existing/existing_bce_full_half.csv",
    "results/evidence/manuscript_strengthening_v10/diagnostics/existing/existing_contrasts.csv",
    "results/evidence/manuscript_strengthening_v10/diagnostics/existing/existing_half_minus_full.csv",
    "results/evidence/manuscript_strengthening_v10/diagnostics/existing/existing_policy_contrasts.csv",
    "results/evidence/manuscript_strengthening_v10/diagnostics/existing/existing_policy_metrics.csv",
    "results/evidence/manuscript_strengthening_v10/diagnostics/existing/existing_primary.csv",
    "results/evidence/manuscript_strengthening_v10/diagnostics/existing/existing_relative_bce.csv",
    "results/evidence/manuscript_strengthening_v10/diagnostics/existing/existing_secondary_metrics.csv",
    "results/evidence/manuscript_strengthening_v10/diagnostics/existing/selected_alpha_frequency.csv",
    "results/evidence/manuscript_strengthening_v10/diagnostics/loss_concentration.csv",
    "results/evidence/manuscript_strengthening_v10/diagnostics/loss_context.csv",
    "results/evidence/manuscript_strengthening_v10/diagnostics/loss_family.csv",
    "results/evidence/regularized_head_analysis_v10/ANALYSIS_SPECIFICATION.md",
    "results/evidence/regularized_head_analysis_v10/eta_alias_supplement/eta_summary_complete.csv",
    "results/evidence/regularized_head_analysis_v10/tables/arm_summary.csv",
    "results/evidence/regularized_head_analysis_v10/tables/contrasts.csv",
    "results/evidence/regularized_head_analysis_v10/tables/half_minus_full.csv",
    "results/evidence/regularized_head_analysis_v10/tables/policy_contrasts.csv",
    "results/evidence/regularized_head_analysis_v10/tables/policy_summary.csv",
    "results/evidence/regularized_head_analysis_v10/tables/primary.csv",
    "results/evidence/regularized_head_analysis_v10/tables/relative_bce.csv",
    "results/evidence/regularized_head_v10/METHOD_AND_REPRODUCTION.md",
    "results/evidence/termwise_analysis_v11/ANALYSIS_SPECIFICATION.md",
    "results/evidence/termwise_analysis_v11/CODEX_ANALYSIS.md",
    "results/evidence/termwise_analysis_v11/tables/arm_summary.csv",
    "results/evidence/termwise_analysis_v11/tables/contrasts.csv",
    "results/evidence/termwise_analysis_v11/tables/eta_summary.csv",
    "results/evidence/termwise_analysis_v11/tables/half_minus_full.csv",
    "results/evidence/termwise_analysis_v11/tables/primary.csv",
    "results/evidence/termwise_analysis_v11/tables/relative_bce.csv",
    "results/evidence/termwise_comparison_v11/context_coverage.csv",
    "results/evidence/termwise_comparison_v11/fit_summary.csv",
    "results/evidence/termwise_comparison_v11_r1/amendment_exports.csv",
    "results/evidence/two_component_analysis_v9/CODEX_ANALYSIS.md",
    "results/evidence/two_component_analysis_v9/INDEPENDENT_METHODS_REVIEW.md",
    "results/evidence/two_component_analysis_v9/tables/arm_summary.csv",
    "results/evidence/two_component_analysis_v9/tables/contrasts.csv",
    "results/evidence/two_component_analysis_v9/tables/eta_summary.csv",
    "results/evidence/two_component_analysis_v9/tables/half_minus_full.csv",
    "results/evidence/two_component_analysis_v9/tables/policy_contrasts.csv",
    "results/evidence/two_component_analysis_v9/tables/policy_summary.csv",
    "results/evidence/two_component_analysis_v9/tables/primary.csv",
    "results/evidence/two_component_analysis_v9/tables/relative_bce.csv",
    "results/evidence/two_component_calibration_v9/alias_references.csv",
    "results/evidence/two_component_calibration_v9/context_summary.csv",
)

TABLE_KEYS = {
    "evidence_long.csv": ["row_id"],
    "a1_principal_loss.csv": ["setting", "slot"],
    "a2_paired_primary.csv": ["comparison", "setting"],
    "a2_paired_contextual.csv": ["analysis_version", "setting", "candidate", "reference"],
    "a3_half_minus_full.csv": ["comparison", "dataset", "scale"],
    "a4_alpha_frequency.csv": ["dataset", "training", "selector", "alpha"],
    "a5_hgb_controls.csv": ["setting", "control", "metric", "kind"],
    "a5_hgb_recipe_facts.csv": ["fact_id"],
    "a6_secondary_metrics.csv": ["setting", "slot", "metric"],
    "a6_secondary_contrasts.csv": ["analysis_version", "setting", "candidate", "reference", "metric"],
    "a6_policy_metrics.csv": ["setting", "slot", "metric"],
    "a6_policy_contrasts.csv": ["analysis_version", "setting", "candidate", "reference", "metric"],
    "a6_policy_provenance.csv": ["arm_class"],
    "a7_datasets.csv": ["dataset"],
    "a8_coverage.csv": ["setting", "method_slot", "comparator_slot", "metric", "kind"],
    "b1_arrhythmia_half_contexts.csv": ["context"],
    "b1_summary.csv": ["quantity"],
    "b1_loss_concentration.csv": ["scope", "repeat", "q"],
    "b2_component_transfer.csv": ["context", "component"],
    "b2_coefficient_summary.csv": ["dataset", "training", "scale", "term"],
    "b2_confident_errors.csv": ["context", "arm", "tau"],
    "b2_definitions.csv": ["term"],
    "b3_sparsity_contexts.csv": ["context_id"],
    "b3_sparsity_settings.csv": ["dataset", "training"],
    "checks.csv": ["check_id"],
    "availability_issues.csv": ["issue_id"],
    "table_source_map.csv": ["output", "item"],
}

EV = "results/evidence/"
V9T = EV + "two_component_analysis_v9/tables/"
V10T = EV + "regularized_head_analysis_v10/tables/"
V11T = EV + "termwise_analysis_v11/tables/"
DG = EV + "manuscript_strengthening_v10/diagnostics/"
DX = DG + "existing/"
C9 = EV + "two_component_calibration_v9/"
T11 = EV + "termwise_comparison_v11/"
R11 = EV + "termwise_comparison_v11_r1/"
CFG8 = "configs/public_selection_v8.json"
CFGA2 = "configs/public_selection_v8_diabetes_a2.json"
CFG4 = "configs/smart_validation_v4.json"
V9_CODEX = EV + "two_component_analysis_v9/CODEX_ANALYSIS.md"
V9_METHODS = EV + "two_component_analysis_v9/INDEPENDENT_METHODS_REVIEW.md"
V10_SPEC = EV + "regularized_head_analysis_v10/ANALYSIS_SPECIFICATION.md"
V10_METHOD = EV + "regularized_head_v10/METHOD_AND_REPRODUCTION.md"
V11_SPEC = EV + "termwise_analysis_v11/ANALYSIS_SPECIFICATION.md"
V11_CODEX = EV + "termwise_analysis_v11/CODEX_ANALYSIS.md"
CHRON = DG + "CHRONOLOGY_AND_PROVENANCE.md"
MDET = DG + "METHOD_DETAILS.md"

VT = {"v9": V9T, "v10": V10T, "v11": V11T}

DATASETS = ("smart_transport", "smart_development", "ctg", "arrhythmia", "diabetes")
DLABEL = {
    "smart_transport": "SMART geographic",
    "smart_development": "SMART development",
    "ctg": "CTG",
    "arrhythmia": "Arrhythmia",
    "diabetes": "Diabetes",
}
SETTINGS = tuple((d, t) for d in DATASETS for t in ("full", "half"))
EVALUATED = tuple(s for s in SETTINGS if s != ("smart_transport", "half"))
HALF_DATASETS = ("smart_development", "ctg", "arrhythmia", "diabetes")
STD_LABEL = "Descriptive pointwise 95% group-reweighting range conditional on saved models, splits and choices; not full-training or confirmatory population uncertainty"
STD_LABEL_CODE = "conditional_pointwise_95_group_reweighting_range"

TOL = {
    "abs_reconstruction": 1e-15,
    "rel_reconstruction_pp": 1e-10,
    "hmf_absolute": 1e-15,
    "hmf_relative_pp": 1e-12,
    "cross_version": 1e-12,
    "diagnostic_copy_abs": 1e-15,
    "b1_contribution": 1e-16,
    "b1_net": 1e-15,
    "b1_share_pp": 1e-10,
    "b1_median": 1e-16,
    "b1_family_mean": 1e-15,
}

PLACES = {
    "bce": 6, "brier": 6, "ap": 4, "auroc": 4, "pauc": 4,
    "sensitivity": 4, "specificity": 4, "ppv": 4, "npv": 4, "flagged": 4,
    "bce_native_logit": 6,
}
REL_PLACES = 3

V9_ROLES = (
    "component_freedom_vs_inherited_primary",
    "component_freedom_vs_unattenuated",
    "historical_procedure_or_alternative",
    "matched_clipped_primary",
    "representation_inherited_primary",
    "solver_inherited_primary",
    "historical_reproduction",
    "A2_historical_companion",
)

SLOTS = (
    ("global", "GLOBAL"),
    ("selected_historical_scalar", "Selected historical scalar"),
    ("selected_exact_scalar", "Selected exact scalar"),
    ("exact_unattenuated", "Exact alpha=1"),
    ("free_mi", "FREE_MI"),
    ("ridge_mi_nested", "RIDGE_MI_NESTED"),
    ("termwise_nnl1_local", "TERMWISE_NNL1_LOCAL"),
    ("additive_ebm", "Additive EBM"),
    ("hgb_ranking_selected", "HGB ranking-selected"),
    ("hgb_raw_bce_selected", "HGB raw-BCE-selected"),
    ("a2_global", "A2 GLOBAL"),
    ("a2_selected_scalar", "A2 selected scalar"),
    ("a2_additive_ebm", "A2 additive EBM"),
    ("a2_hgb_ranking_selected", "A2 HGB ranking-selected"),
    ("a2_hgb_raw_bce_selected", "A2 HGB raw-BCE-selected"),
)
MAIN_SLOTS = tuple(s for s, _ in SLOTS if not s.startswith("a2_"))
A2_SLOTS = tuple(s for s, _ in SLOTS if s.startswith("a2_"))
SLOT_LABEL = dict(SLOTS)
SECONDARY = ("ap", "auroc", "pauc", "brier")
POLICY = ("sensitivity", "specificity", "ppv", "npv", "flagged")
PERF = ("bce", "ap", "auroc", "pauc", "brier")

PRIMARY_COMPARISONS = (
    ("v9_free_vs_selected_exact", "v9", "free_mi", "selected_exact_scalar"),
    ("v9_free_vs_exact_alpha1", "v9", "free_mi", "exact_unattenuated"),
    ("v10_ridge_vs_free", "v10", "ridge_mi_nested", "free_mi"),
    ("v10_ridge_vs_selected_exact", "v10", "ridge_mi_nested", "selected_exact_scalar"),
    ("v11_termwise_vs_selected_exact", "v11", "termwise_nnl1_local", "selected_exact_scalar"),
    ("v11_termwise_vs_ridge", "v11", "termwise_nnl1_local", "ridge_mi_nested"),
    ("historical_selected_scalar_vs_global", "v9", "selected_historical_scalar", "global"),
)
COMP_LABEL = {
    "v9_free_vs_selected_exact": "FREE_MI - selected exact scalar (v9 primary)",
    "v9_free_vs_exact_alpha1": "FREE_MI - exact alpha=1 (v9 primary)",
    "v10_ridge_vs_free": "RIDGE - FREE_MI (v10 primary)",
    "v10_ridge_vs_selected_exact": "RIDGE - selected exact scalar (v10 primary)",
    "v11_termwise_vs_selected_exact": "TERMWISE - selected exact scalar (v11 primary)",
    "v11_termwise_vs_ridge": "TERMWISE - RIDGE (v11 primary)",
    "historical_selected_scalar_vs_global": "Selected historical scalar - GLOBAL (v9 historical reproduction)",
}
CONTEXT_CANDIDATES = (("v9", "free_mi"), ("v10", "ridge_mi_nested"), ("v11", "termwise_nnl1_local"))
CONTEXT_REFERENCES = ("global", "selected_historical_scalar", "selected_exact_scalar", "exact_unattenuated",
                      "free_mi", "ridge_mi_nested", "additive_ebm", "hgb_ranking_selected", "hgb_raw_bce_selected",
                      "a2_global", "a2_selected_scalar", "a2_additive_ebm", "a2_hgb_ranking_selected",
                      "a2_hgb_raw_bce_selected")


def jkey(d):
    return json.dumps(d, sort_keys=True, separators=(",", ":"))


def sel(ds):
    return "NEST_CAL_MIN" if ds.startswith("smart") else "NEST_CAL_PAIRED"


def slot_arm(slot, ds):
    smart = ds.startswith("smart")
    if slot.startswith("a2_"):
        if ds != "diabetes":
            return None
        return {"a2_global": "A2_GLOBAL", "a2_selected_scalar": "A2_NEST_CAL_PAIRED", "a2_additive_ebm": "A2_ADD_FIXED",
                "a2_hgb_ranking_selected": "A2_HGB4", "a2_hgb_raw_bce_selected": "A2_HGB4_BCE"}[slot]
    m = {
        "global": "HIST_GLOBAL",
        "selected_historical_scalar": "HIST_" + sel(ds),
        "selected_exact_scalar": "EXACT_" + sel(ds),
        "exact_unattenuated": "EXACT_A100",
        "free_mi": "FREE_MI",
        "ridge_mi_nested": "RIDGE_MI_NESTED",
        "termwise_nnl1_local": "TERMWISE_NNL1_LOCAL",
        "additive_ebm": "HIST_ADD_F" if smart else "HIST_ADD_FIXED",
        "hgb_ranking_selected": "HIST_HGB4_F" if smart else "HIST_HGB4",
        "hgb_raw_bce_selected": None if smart else "HIST_HGB4_BCE",
    }
    return m[slot]


def slot_version(slot):
    if slot == "ridge_mi_nested":
        return "v10"
    if slot == "termwise_nnl1_local":
        return "v11"
    return "v9"


def origin(arm):
    if arm.startswith("HIST_"):
        return "historical_original"
    if arm.startswith("EXACT_"):
        return "v9_exact_recalibration"
    if arm.startswith("CLIPPED_"):
        return "v9_clipped_recalibration"
    if arm.startswith("A2_"):
        return "diabetes_a2_calibration_sensitivity"
    return {"FREE_MI": "v9", "RIDGE_MI_NESTED": "v10", "TERMWISE_NNL1_LOCAL": "v11"}.get(arm, "")


def calib(arm):
    if arm.startswith("HIST_"):
        return "historical_original_sigmoid_calibration"
    if arm.startswith("EXACT_"):
        return "v9_exact_score_logistic_recalibration"
    if arm.startswith("CLIPPED_"):
        return "v9_clipped_score_logistic_recalibration"
    if arm.startswith("A2_"):
        return "diabetes_a2_calibration_only_sensitivity"
    return {"FREE_MI": "v9_free_two_component_logistic_head",
            "RIDGE_MI_NESTED": "v10_ridge_two_component_logistic_head",
            "TERMWISE_NNL1_LOCAL": "v11_termwise_nonnegative_l1_head_no_extra_calibration"}.get(arm, "")


def qualification(ds, arms):
    if ds != "diabetes":
        return ""
    q = []
    if any(a and not a.startswith("A2_") for a in arms):
        q.append("diabetes_original_numerical_gate_failed_qualification_retained")
    if any(a and a.startswith("A2_") for a in arms):
        q.append("diabetes_a2_calibration_sensitivity")
    return ";".join(q)


def aggregation(ds, tr):
    if tr == "half_minus_full":
        return "paired_half_minus_full_of_setting_contrasts"
    if ds == "smart_transport":
        return "geographic_cohort_metric_per_repeat_then_3_repeats_equal"
    if tr == "full":
        return "fold_metric_then_5_folds_then_3_repeats_equal"
    return "complementary_half_metrics_within_fold_then_5_folds_then_3_repeats_equal"


def rnd(s, places, signed=False):
    if s is None or s == "":
        return ""
    d = Decimal(s)
    if not d.is_finite():
        return s
    q = d.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_EVEN)
    t = format(q, "f")
    if signed and q > 0:
        t = "+" + t
    return t


def fnum(s):
    return float(s) if s not in ("", None) else None


def repr_float(x):
    return repr(float(x))


class Cell:
    __slots__ = ("text", "parts")

    def __init__(self, text, parts):
        self.text = text
        self.parts = parts


def ref(path, key, column, value):
    return (path, key, column, value)


def cnum(r, places, signed=False):
    t = rnd(r[3], places, signed)
    return Cell(t, [(t, r, "round_half_even_%ddp%s" % (places, "_signed" if signed else ""))])


def crange(rp, rl, rh, places, signed=False):
    p = rnd(rp[3], places, signed)
    lo = rnd(rl[3], places, signed)
    hi = rnd(rh[3], places, signed)
    tr = "round_half_even_%ddp%s" % (places, "_signed" if signed else "")
    return Cell("%s [%s, %s]" % (p, lo, hi), [(p, rp, tr), (lo, rl, tr), (hi, rh, tr)])


def cint(r):
    return Cell(r[3], [(r[3], r, "copied_exact")])


def esc_tex(s):
    out = []
    for ch in s:
        if ch in "_%&#$":
            out.append("\\" + ch)
        elif ch == "~":
            out.append("\\textasciitilde{}")
        elif ch == "^":
            out.append("\\textasciicircum{}")
        else:
            out.append(ch)
    return "".join(out)


class Ctx:
    def __init__(self, inputs, out):
        self.inputs = inputs
        self.tdir = out / "tables"
        self.outputs = []
        self.smap = []
        self.checks = []
        self.issues = []
        self.dims = {}
        self.cache = {}
        self.reads = {}

    def rows(self, rel):
        if rel not in self.cache:
            with open(self.inputs[rel], newline="", encoding="utf-8") as f:
                self.cache[rel] = list(csv.DictReader(f))
            self.reads[rel] = "csv"
        return self.cache[rel]

    def text(self, rel):
        if rel not in self.cache:
            with open(self.inputs[rel], encoding="utf-8") as f:
                self.cache[rel] = f.read()
            self.reads[rel] = "text"
        return self.cache[rel]

    def js(self, rel):
        if rel not in self.cache:
            with open(self.inputs[rel], encoding="utf-8") as f:
                self.cache[rel] = json.load(f)
            self.reads[rel] = "json"
        return self.cache[rel]

    def check(self, cid, desc, tol, n, maxd, ok, detail=""):
        self.checks.append({
            "check_id": cid, "description": desc, "tolerance": tol, "n_compared": str(n),
            "max_discrepancy": "" if maxd is None else repr(float(maxd)),
            "outcome": "PASS" if ok else "FAIL", "detail": detail,
        })

    def issue(self, status, table, path, key, detail):
        self.issues.append({"status": status, "table": table, "source_path": path, "source_key": key, "detail": detail})

    def quote(self, rel, q, fact):
        found = q in self.text(rel)
        if not found:
            self.issue("SOURCE_INCONSISTENCY", "quote", rel, "", "quoted text not found: " + fact)
        return found

    def write(self, name, content):
        p = self.tdir / name
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.write(content)
        self.outputs.append("tables/" + name)

    def write_csv(self, name, header, rows, self_check=True):
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(header)
        for r in rows:
            w.writerow([r.get(h, "") for h in header])
        self.write(name, buf.getvalue())
        self.dims[name] = {"format": "csv", "rows": len(rows), "columns": len(header)}
        keys = TABLE_KEYS.get(name)
        if not self_check:
            return
        if keys is None:
            self.issue("PACKAGING_DEFECT", name, "", "", "no TABLE_KEYS entry")
        else:
            seen = set()
            dup = 0
            for r in rows:
                k = tuple(r.get(c, "") for c in keys)
                if k in seen:
                    dup += 1
                seen.add(k)
            self.check("key_unique:" + name, "composite key %s unique" % keys, "exact", len(rows), dup, dup == 0)

    def _map(self, name, item, cell):
        for k, (disp, r, tr) in enumerate(cell.parts):
            self.smap.append({
                "output": "tables/" + name, "item": "%s#%d" % (item, k), "source_path": r[0], "source_key": r[1],
                "source_column": r[2], "source_value": r[3], "displayed_value": disp, "transformation": tr,
            })

    def write_md(self, name, title, header, rows, notes=(), label_cols=1, pre=()):
        lines = ["# " + title, ""]
        for p in pre:
            lines += [p, ""]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "|".join("---" for _ in header) + "|")
        for i, row in enumerate(rows):
            label = " / ".join(c for c in row[:label_cols] if isinstance(c, str))
            cells = []
            for j, c in enumerate(row):
                if isinstance(c, Cell):
                    self._map(name, "row%03d[%s]|col%02d:%s" % (i + 1, label, j, header[j]), c)
                    cells.append(c.text)
                else:
                    cells.append(c)
            lines.append("| " + " | ".join(x.replace("|", "\\|") for x in cells) + " |")
        if notes:
            lines.append("")
            for n in notes:
                lines += [n, ""]
            lines.pop()
        self.write(name, "\n".join(lines) + "\n")
        self.dims[name] = {"format": "markdown", "rows": len(rows), "columns": len(header)}

    def write_tex(self, name, caption, label, header, rows, align, notes=(), label_cols=1, wide=True):
        env = "table*" if wide else "table"
        lines = ["\\begin{%s}[t]" % env, "\\centering", "\\scriptsize",
                 "\\caption{%s}" % esc_tex(caption), "\\label{%s}" % label,
                 "\\begin{tabular}{%s}" % align, "\\toprule",
                 " & ".join(esc_tex(h) for h in header) + " \\\\", "\\midrule"]
        for i, row in enumerate(rows):
            if row == "MIDRULE":
                lines.append("\\midrule")
                continue
            label_t = " / ".join(c for c in row[:label_cols] if isinstance(c, str))
            cells = []
            for j, c in enumerate(row):
                if isinstance(c, Cell):
                    self._map(name, "row%03d[%s]|col%02d:%s" % (i + 1, label_t, j, header[j]), c)
                    cells.append(esc_tex(c.text))
                else:
                    cells.append(esc_tex(c))
            lines.append(" & ".join(cells) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        for n in notes:
            lines.append("\\par\\smallskip\\parbox{\\linewidth}{\\scriptsize %s}" % esc_tex(n))
        lines.append("\\end{%s}" % env)
        self.write(name, "\n".join(lines) + "\n")
        self.dims[name] = {"format": "latex_booktabs", "rows": sum(1 for r in rows if r != "MIDRULE"), "columns": len(header)}


LONG_COLS = ["row_id", "analysis_version", "source_table", "dataset", "training", "setting", "method", "method_origin",
             "method_role", "method_calibration_state", "comparator", "comparator_origin", "comparator_role",
             "comparator_calibration_state", "contrast_id", "contrast_role", "primary", "metric", "metric_group", "view",
             "aggregation", "kind", "scale_unit", "favorable_direction", "point", "ci_lower", "ci_upper",
             "candidate_mean", "reference_mean", "half_effect", "full_effect", "n_draws", "n_valid", "n_invalid",
             "status", "point_direction", "interval_direction", "evidence_status", "numerical_qualification",
             "range_label", "source_path", "source_key"]


class Long:
    def __init__(self, ctx):
        self.ctx = ctx
        self.rows = []
        self.idx = {}
        self.roles = {}
        for r in ctx.rows(DX + "arm_catalog.csv"):
            self.roles[(r["dataset"], r["arm"])] = r["arm_role"]
        self.primary_keys = {}
        self.dup_checked = 0
        self.dup_mismatch = []

    def role(self, ds, arm):
        if not arm:
            return ""
        if (ds, arm) in self.roles:
            return self.roles[(ds, arm)]
        return {"RIDGE_MI_NESTED": "v10_ridge_two_component_head",
                "TERMWISE_NNL1_LOCAL": "v11_termwise_nonnegative_l1_head"}.get(arm, "")

    def add(self, version, table, path, r, keyfields, method, comparator, metric, kind, unit, training, srccols, group):
        ds = r["dataset"]
        label = r.get("interval_label", "")
        row = {
            "analysis_version": version, "source_table": table, "dataset": ds, "training": training,
            "setting": ds + "/" + training, "method": method, "method_origin": origin(method),
            "method_role": self.role(ds, method), "method_calibration_state": calib(method),
            "comparator": comparator, "comparator_origin": origin(comparator) if comparator else "",
            "comparator_role": self.role(ds, comparator), "comparator_calibration_state": calib(comparator) if comparator else "",
            "contrast_id": r.get("id", ""), "contrast_role": r.get("role", ""), "primary": r.get("primary", ""),
            "metric": metric, "metric_group": group, "view": r.get("view", ""),
            "aggregation": aggregation(ds, training), "kind": kind, "scale_unit": unit,
            "favorable_direction": r.get("favorable_direction", ""),
            "n_draws": r.get("n_draws", ""), "n_valid": r.get("n_valid", ""), "n_invalid": r.get("n_invalid", ""),
            "status": r.get("status", ""), "point_direction": r.get("point_direction", ""),
            "interval_direction": r.get("interval_direction", ""), "evidence_status": r.get("evidence_status", ""),
            "numerical_qualification": qualification(ds, [method, comparator]),
            "range_label": STD_LABEL_CODE if label == STD_LABEL else label,
            "source_path": path, "source_key": jkey({k: r[k] for k in keyfields}),
        }
        for c in ("point", "ci_lower", "ci_upper", "candidate_mean", "reference_mean", "half_effect", "full_effect"):
            sc = srccols.get(c, c)
            row[c] = r.get(sc, "") if sc else ""
        row["_src"] = dict((c, srccols.get(c, c)) for c in ("point", "ci_lower", "ci_upper", "candidate_mean",
                                                             "reference_mean", "half_effect", "full_effect"))
        row["row_id"] = "|".join([version, table, ds, training, method, comparator or "-", metric, kind])
        k = (version, table, ds, training, method, comparator, metric, kind)
        if k in self.idx:
            self.ctx.issue("SOURCE_INCONSISTENCY", "evidence_long", path, row["source_key"], "duplicate long key " + row["row_id"])
        self.idx[k] = row
        self.rows.append(row)

    def get(self, version, table, ds, tr, method, comparator, metric, kind):
        return self.idx.get((version, table, ds, tr, method, comparator, metric, kind))

    def pair(self, version, ds, tr, cand, refa, metric):
        a = self.get(version, "primary", ds, tr, cand, refa, metric, "difference") or \
            self.get(version, "contrasts", ds, tr, cand, refa, metric, "difference")
        r = self.get(version, "primary", ds, tr, cand, refa, metric, "relative") or \
            self.get(version, "relative_bce", ds, tr, cand, refa, metric, "relative")
        return a, r

    def arm(self, version, ds, tr, arm, metric, table="arm_summary"):
        return self.get(version, table, ds, tr, arm, "", metric, "absolute")


def lref(lrow, col):
    return ref(lrow["source_path"], lrow["source_key"], lrow["_src"][col], lrow[col])


def build_long(ctx):
    L = Long(ctx)
    v9arms = {}
    for version in ("v9", "v10", "v11"):
        base = VT[version]
        prim = ctx.rows(base + "primary.csv")
        for r in prim:
            kind = "difference" if r["scale"] == "absolute" else "relative"
            unit = "candidate_minus_reference" if kind == "difference" else "percent_of_reference_mean"
            L.add(version, "primary", base + "primary.csv", r,
                  ["dataset", "family", "candidate", "reference", "view", "metric", "scale"],
                  r["candidate"], r["reference"], r["metric"], kind, unit, r["family"], {}, "performance")
            L.primary_keys[(version, r["dataset"], r["family"], r["candidate"], r["reference"], r["metric"], kind)] = r
        tables = [("contrasts", "difference", "candidate_minus_reference", "performance"),
                  ("relative_bce", "relative", "percent_of_reference_mean", "performance")]
        if version != "v11":
            tables.append(("policy_contrasts", "difference", "candidate_minus_reference", "policy"))
        for tname, kind, unit, group in tables:
            p = base + tname + ".csv"
            for r in ctx.rows(p):
                if version == "v9" and r["role"] not in V9_ROLES:
                    continue
                pk = (version, r["dataset"], r["family"], r["candidate"], r["reference"], r["metric"], kind)
                if tname != "policy_contrasts" and pk in L.primary_keys:
                    pr = L.primary_keys[pk]
                    L.dup_checked += 1
                    for c in ("point", "ci_lower", "ci_upper", "candidate_mean", "reference_mean"):
                        if pr[c] != r[c]:
                            L.dup_mismatch.append((p, pk, c, pr[c], r[c]))
                    continue
                kf = ["dataset", "family", "candidate", "reference", "view", "metric"] + (["scale"] if tname == "relative_bce" else [])
                L.add(version, tname, p, r, kf, r["candidate"], r["reference"], r["metric"], kind, unit, r["family"], {}, group)
                if version == "v9":
                    v9arms.setdefault(r["dataset"], set()).update([r["candidate"], r["reference"]])
        p = base + "half_minus_full.csv"
        for r in ctx.rows(p):
            if version == "v9" and r["role"] not in V9_ROLES:
                continue
            kind = "difference" if r["scale"] == "absolute" else "relative"
            unit = "half_minus_full_metric_units" if kind == "difference" else "half_minus_full_percentage_points"
            group = "policy" if r["metric"] in POLICY else "performance"
            L.add(version, "half_minus_full", p, r, ["dataset", "candidate", "reference", "view", "metric", "scale"],
                  r["candidate"], r["reference"], r["metric"], kind, unit, "half_minus_full", {}, group)
    for r in ctx.rows(V9T + "primary.csv"):
        v9arms.setdefault(r["dataset"], set()).update([r["candidate"], r["reference"]])
    for ds in DATASETS:
        for slot in MAIN_SLOTS + A2_SLOTS:
            a = slot_arm(slot, ds)
            if a and slot_version(slot) == "v9":
                v9arms.setdefault(ds, set()).add(a)
    for version in ("v9", "v10", "v11"):
        base = VT[version]
        tabs = [("arm_summary", "performance")] + ([("policy_summary", "policy")] if version != "v11" else [])
        for tname, group in tabs:
            p = base + tname + ".csv"
            for r in ctx.rows(p):
                if version == "v9" and r["arm"] not in v9arms.get(r["dataset"], set()):
                    continue
                L.add(version, tname, p, r, ["dataset", "family", "arm", "view", "metric"], r["arm"], "", r["metric"],
                      "absolute", "metric_units", r["family"], {}, group)
    etas = [("v9", V9T + "eta_summary.csv"),
            ("v10", EV + "regularized_head_analysis_v10/eta_alias_supplement/eta_summary_complete.csv"),
            ("v11", V11T + "eta_summary.csv")]
    for version, p in etas:
        for r in ctx.rows(p):
            if version == "v9" and r["arm"] not in v9arms.get(r["dataset"], set()):
                continue
            L.add(version, "eta_summary", p, r, ["dataset", "family", "arm"], r["arm"], "", "bce_native_logit",
                  "absolute", "native_logit_bce_sensitivity", r["family"],
                  {"point": "eta_bce", "ci_lower": None, "ci_upper": None, "candidate_mean": None, "reference_mean": "historical_probability_bce",
                   "half_effect": None, "full_effect": None}, "sensitivity")
            L.add(version, "eta_summary", p, r, ["dataset", "family", "arm"], r["arm"], "", "bce_native_logit_minus_probability_bce",
                  "difference", "native_logit_minus_clipped_probability_bce", r["family"],
                  {"point": "eta_minus_historical_bce", "ci_lower": None, "ci_upper": None, "candidate_mean": "eta_bce",
                   "reference_mean": "historical_probability_bce", "half_effect": None, "full_effect": None}, "sensitivity")
    for row in L.rows:
        if row["source_table"] == "eta_summary":
            row["status"] = "separate_sensitivity_no_range"
    ctx.check("primary_rows_equal_contrast_rows", "primary.csv rows equal the matching contrasts/relative_bce rows (exact strings of point, ci, means); matching rows sourced once from primary.csv",
              "exact string", L.dup_checked, len(L.dup_mismatch), not L.dup_mismatch,
              "; ".join("%s %s %s" % (m[0], m[1], m[2]) for m in L.dup_mismatch[:5]))
    L.rows.sort(key=lambda r: r["row_id"])
    ctx.write_csv("evidence_long.csv", LONG_COLS, L.rows)
    excluded = {}
    for tname in ("contrasts", "relative_bce", "policy_contrasts", "half_minus_full"):
        for r in ctx.rows(V9T + tname + ".csv"):
            if r["role"] not in V9_ROLES:
                excluded[(tname, r["role"])] = excluded.get((tname, r["role"]), 0) + 1
    L.excluded = excluded
    return L


def cross_checks(ctx, L):
    pairs = [
        ("existing_primary", DX + "existing_primary.csv", V9T + "primary.csv",
         ["dataset", "family", "candidate", "reference", "metric", "scale"], ["point", "ci_lower", "ci_upper", "candidate_mean", "reference_mean"]),
        ("existing_relative_bce", DX + "existing_relative_bce.csv", V9T + "relative_bce.csv",
         ["dataset", "family", "candidate", "reference", "metric", "scale"], ["point", "ci_lower", "ci_upper", "candidate_mean", "reference_mean"]),
        ("existing_contrasts", DX + "existing_contrasts.csv", V9T + "contrasts.csv",
         ["dataset", "family", "candidate", "reference", "metric"], ["point", "ci_lower", "ci_upper", "candidate_mean", "reference_mean"]),
        ("existing_policy_contrasts", DX + "existing_policy_contrasts.csv", V9T + "policy_contrasts.csv",
         ["dataset", "family", "candidate", "reference", "metric"], ["point", "ci_lower", "ci_upper", "candidate_mean", "reference_mean"]),
        ("existing_half_minus_full", DX + "existing_half_minus_full.csv", V9T + "half_minus_full.csv",
         ["dataset", "candidate", "reference", "metric", "scale"], ["point", "ci_lower", "ci_upper", "half_effect", "full_effect"]),
        ("existing_policy_metrics", DX + "existing_policy_metrics.csv", V9T + "policy_summary.csv",
         ["dataset", "family", "arm", "metric"], ["point", "ci_lower", "ci_upper"]),
    ]
    arm9 = V9T + "arm_summary.csv"
    for name, a, b, keys, cols in pairs + [
        ("existing_secondary_metrics", DX + "existing_secondary_metrics.csv", arm9, ["dataset", "family", "arm", "metric"], ["point", "ci_lower", "ci_upper"]),
        ("existing_bce_full_half", DX + "existing_bce_full_half.csv", arm9, ["dataset", "family", "arm", "metric"], ["point", "ci_lower", "ci_upper"]),
    ]:
        bi = {tuple(r[k] for k in keys): r for r in ctx.rows(b)}
        miss = 0
        strdiff = 0
        bad = 0
        maxd = 0.0
        for r in ctx.rows(a):
            k = tuple(r[x] for x in keys)
            if k not in bi:
                miss += 1
                continue
            if any(r[c] != bi[k][c] for c in cols):
                strdiff += 1
            for c in cols:
                if r[c] == bi[k][c]:
                    continue
                if r[c] == "" or bi[k][c] == "":
                    bad += 1
                    continue
                x = float(r[c])
                y = float(bi[k][c])
                if x != y:
                    bad += 1
                    maxd = max(maxd, abs(x - y))
        n = len(ctx.rows(a))
        ok = miss == 0 and maxd <= TOL["diagnostic_copy_abs"]
        ctx.check("diagnostic_copy_equals_v9:" + name, "%s rows equal %s by key %s (%s)" % (a, b, keys, cols),
                  "abs %g" % TOL["diagnostic_copy_abs"], n, maxd, ok,
                  "missing=%d; rows with any string difference=%d; cells differing as binary64=%d; displays use the v9 original strings" % (miss, strdiff, bad))
        if miss or bad:
            ctx.issue("SOURCE_INCONSISTENCY", "cross_check", a, "",
                      "%d missing keys and %d cells whose binary64 value differs from %s (max abs %r, last-place serialization differences in the derivative copy; v9 originals used for all displays)" % (miss, bad, b, maxd))
    pol9 = {(r["dataset"], r["family"], r["arm"], r["metric"]): r for r in ctx.rows(V9T + "policy_summary.csv")}
    am9 = {(r["dataset"], r["family"], r["arm"], r["metric"]): r for r in ctx.rows(arm9)}
    maxd = 0.0
    n = 0
    bad = []
    for r in ctx.rows(DX + "comparator_matrix.csv"):
        src = am9 if r["kind"] == "metric" else pol9
        k = (r["dataset"], r["family"], r["arm"], r["metric"])
        if r["availability"] != "available":
            if k in src:
                bad.append(("unavailable_but_present",) + k)
            continue
        if k not in src:
            bad.append(("missing",) + k)
            continue
        for c in ("point", "ci_lower", "ci_upper"):
            n += 1
            d = abs(float(r[c]) - float(src[k][c]))
            maxd = max(maxd, d)
    ctx.check("comparator_matrix_equals_v9", "comparator_matrix.csv available slots equal v9 arm_summary/policy_summary values",
              "abs 0 (float equality)", n, maxd, maxd == 0 and not bad, "; ".join(map(str, bad[:5])))
    for version, tname in (("v10", "arm_summary"), ("v11", "arm_summary"), ("v10", "policy_summary")):
        maxd = 0.0
        n = 0
        ident = 0
        for row in L.rows:
            if row["analysis_version"] != version or row["source_table"] != tname:
                continue
            o = origin(row["method"])
            canon = "v10" if o == "v10" else ("v11" if o == "v11" else "v9")
            if canon == version:
                continue
            c = L.get(canon, tname, row["dataset"], row["training"], row["method"], "", row["metric"], "absolute")
            if c is None:
                ctx.issue("SOURCE_INCONSISTENCY", "cross_version", row["source_path"], row["source_key"], "no canonical %s row" % canon)
                continue
            for col in ("point", "ci_lower", "ci_upper"):
                n += 1
                if row[col] == c[col]:
                    ident += 1
                d = abs(float(row[col]) - float(c[col]))
                maxd = max(maxd, d)
        ok = maxd <= TOL["cross_version"]
        ctx.check("cross_version:%s_%s" % (version, tname), "shared-arm %s %s values equal the canonical-origin analysis table" % (version, tname),
                  "abs %g" % TOL["cross_version"], n, maxd, ok, "string-identical cells %d of %d" % (ident, n))


def settings_rows():
    return SETTINGS


def setting_label(ds, tr):
    return "%s, %s" % (DLABEL[ds], tr)


def build_a1(ctx, L):
    cm = {}
    for r in ctx.rows(DX + "comparator_matrix.csv"):
        cm[(r["dataset"], r["family"], r["slot"], r["metric"])] = r
    out = []
    for ds, tr in SETTINGS:
        for slot in MAIN_SLOTS + A2_SLOTS:
            arm = slot_arm(slot, ds)
            if slot.startswith("a2_") and ds != "diabetes":
                continue
            row = {"setting": ds + "/" + tr, "dataset": ds, "training": tr, "slot": slot, "slot_label": SLOT_LABEL[slot],
                   "arm": arm or "", "analysis_version": slot_version(slot), "method_origin": origin(arm) if arm else "",
                   "metric": "bce", "point": "", "ci_lower": "", "ci_upper": "", "display_point": "", "display_range": "",
                   "availability": "", "numerical_qualification": "", "note": "", "source_path": "", "source_key": ""}
            if (ds, tr) == ("smart_transport", "half"):
                row["availability"] = "NOT_EVALUATED"
                row["note"] = "SMART geographic evaluation has full training only; no half-training setting exists (not zero, not copied from development)"
            elif arm is None:
                row["availability"] = "UNAVAILABLE"
                c = cm.get((ds, tr, "hgb_raw_bce_selected", "bce"))
                row["note"] = "No HGB4_BCE companion for SMART; comparator_matrix availability=%s" % (c["availability"] if c else "absent")
                if c:
                    row["source_path"] = DX + "comparator_matrix.csv"
                    row["source_key"] = jkey({"dataset": ds, "family": tr, "slot": "hgb_raw_bce_selected", "metric": "bce"})
            else:
                lr = L.arm(slot_version(slot), ds, tr, arm, "bce")
                if lr is None:
                    row["availability"] = "UNAVAILABLE"
                    row["note"] = "no source row found"
                    ctx.issue("UNAVAILABLE", "a1", VT[slot_version(slot)] + "arm_summary.csv", "", "%s %s %s bce missing" % (ds, tr, arm))
                else:
                    row["availability"] = "QUALIFIED_SENSITIVITY" if slot.startswith("a2_") else "MEASURED"
                    for c in ("point", "ci_lower", "ci_upper"):
                        row[c] = lr[c]
                    row["display_point"] = rnd(lr["point"], 6)
                    row["display_range"] = "[%s, %s]" % (rnd(lr["ci_lower"], 6), rnd(lr["ci_upper"], 6))
                    row["numerical_qualification"] = lr["numerical_qualification"]
                    row["source_path"] = lr["source_path"]
                    row["source_key"] = lr["source_key"]
                    row["_lr"] = lr
                    if ds == "smart_development" and tr == "half" and slot == "hgb_ranking_selected":
                        row["note"] = "SMART development-half HGB uses the fixed 15-leaf, L2=1 stability recipe (bounded search caveat)"
            out.append(row)
    hdr = ["setting", "dataset", "training", "slot", "slot_label", "arm", "analysis_version", "method_origin", "metric",
           "availability", "point", "ci_lower", "ci_upper", "display_point", "display_range", "numerical_qualification",
           "note", "source_path", "source_key"]
    ctx.write_csv("a1_principal_loss.csv", hdr, out)
    idx = {(r["setting"], r["slot"]): r for r in out}

    def cellfor(r, token_ne="NE", token_ua="UA"):
        if r["availability"] == "NOT_EVALUATED":
            return token_ne
        if r["availability"] == "UNAVAILABLE":
            return token_ua
        return cnum(lref(r["_lr"], "point"), 6)

    hdr_md = ["Setting"] + [SLOT_LABEL[s] for s in MAIN_SLOTS]
    rows_md = []
    for ds, tr in SETTINGS:
        rows_md.append([setting_label(ds, tr)] + [cellfor(idx[(ds + "/" + tr, s)]) for s in MAIN_SLOTS])
    notes = ["Mean calibrated BCE (lower is better), metric-first aggregation (folds, complementary halves within fold, repeats). Values rounded half-even to 6 decimals from the exact source strings in a1_principal_loss.csv. NE = not evaluated (SMART geographic has full training only). UA = unavailable (SMART has no raw-BCE-selected HGB companion).",
             "Selected scalar: NEST_CAL_MIN for SMART, NEST_CAL_PAIRED for CTG/Arrhythmia/Diabetes. Additive/HGB controls: SMART HIST_ADD_F/HIST_HGB4_F; public HIST_ADD_FIXED/HIST_HGB4/HIST_HGB4_BCE. SMART development-half HGB is the fixed 15-leaf, L2=1 recipe.",
             "Diabetes rows retain the original numerical-gate-failed qualification; the separately named A2 calibration-sensitivity companions are listed below and do not replace them.",
             "Conditional ranges for every cell are in a1_principal_loss.csv (pointwise group-reweighting ranges conditional on saved models, splits and choices)."]
    a2rows = []
    for tr in ("full", "half"):
        a2rows.append([setting_label("diabetes", tr)] + [cellfor(idx[("diabetes/" + tr, s)]) for s in A2_SLOTS])
    ctx.write_md("a1_principal_loss.md", "A1. Principal calibrated BCE by setting and method", hdr_md, rows_md, notes)
    with open(ctx.tdir / "a1_principal_loss.md", encoding="utf-8") as f:
        body = f.read()
    buf = ["", "## Diabetes A2 calibration-sensitivity companions (qualified sensitivity)", "",
           "| " + " | ".join(["Setting"] + [SLOT_LABEL[s] for s in A2_SLOTS]) + " |",
           "|" + "|".join("---" for _ in range(len(A2_SLOTS) + 1)) + "|"]
    for i, row in enumerate(a2rows):
        cells = [row[0]]
        for j, c in enumerate(row[1:]):
            ctx._map("a1_principal_loss.md", "a2row%03d[%s]|col%02d:%s" % (i + 1, row[0], j + 1, SLOT_LABEL[A2_SLOTS[j]]), c)
            cells.append(c.text)
        buf.append("| " + " | ".join(cells) + " |")
    with open(ctx.tdir / "a1_principal_loss.md", "w", encoding="utf-8", newline="\n") as f:
        f.write(body + "\n".join(buf) + "\n")
    ctx.dims["a1_principal_loss.md"]["rows"] += len(a2rows)
    short = {"global": "GLOBAL", "selected_historical_scalar": "Hist. sel.", "selected_exact_scalar": "Exact sel.",
             "exact_unattenuated": "Exact a=1", "free_mi": "Free", "ridge_mi_nested": "Ridge",
             "termwise_nnl1_local": "Termwise", "additive_ebm": "Additive", "hgb_ranking_selected": "HGB rank",
             "hgb_raw_bce_selected": "HGB BCE"}
    tex_rows = [[setting_label(ds, tr)] + [cellfor(idx[(ds + "/" + tr, s)]) for s in MAIN_SLOTS] for ds, tr in SETTINGS]
    ctx.write_tex("a1_principal_loss.tex", "Mean calibrated BCE by setting and method (lower is better). NE: not evaluated; UA: unavailable.",
                  "tab:v12_a1_principal_loss", ["Setting"] + [short[s] for s in MAIN_SLOTS], tex_rows,
                  "l" + "r" * len(MAIN_SLOTS),
                  notes=["Exact values, conditional ranges, sources and the Diabetes A2 sensitivity companions are in a1_principal_loss.csv. Selected scalar is NEST_CAL_MIN for SMART and NEST_CAL_PAIRED for public tasks. Diabetes values retain the original numerical-gate qualification."])
    return out


def paired_row(ctx, L, version, ds, tr, cand, refa, comparison, extra):
    a, r = L.pair(version, ds, tr, cand, refa, "bce")
    row = dict(extra)
    row.update({"setting": ds + "/" + tr, "dataset": ds, "training": tr, "analysis_version": version,
                "candidate": cand, "reference": refa})
    if a is None or r is None:
        row["availability"] = "UNAVAILABLE"
        ctx.issue("UNAVAILABLE", comparison, VT[version], "", "%s %s %s-%s bce pair missing" % (ds, tr, cand, refa))
        return row, None, None
    row["availability"] = "QUALIFIED_SENSITIVITY" if (cand.startswith("A2_") or refa.startswith("A2_")) else "MEASURED"
    row["contrast_id"] = a["contrast_id"]
    row["contrast_role"] = a["contrast_role"]
    row["primary"] = a["primary"]
    row["candidate_mean"] = a["candidate_mean"]
    row["reference_mean"] = a["reference_mean"]
    for c in ("point", "ci_lower", "ci_upper"):
        row["abs_" + c] = a[c]
        row["rel_" + c] = r[c]
    row["n_valid_abs"] = a["n_valid"]
    row["n_valid_rel"] = r["n_valid"]
    row["interval_direction_rel"] = r["interval_direction"]
    row["numerical_qualification"] = a["numerical_qualification"]
    row["abs_source_path"] = a["source_path"]
    row["abs_source_key"] = a["source_key"]
    row["rel_source_path"] = r["source_path"]
    row["rel_source_key"] = r["source_key"]
    cm = Decimal(a["candidate_mean"])
    rm = Decimal(a["reference_mean"])
    if a["candidate_mean"] != r["candidate_mean"] or a["reference_mean"] != r["reference_mean"]:
        ctx.issue("SOURCE_INCONSISTENCY", comparison, a["source_path"], a["source_key"], "abs/rel rows disagree on means")
    da = abs(float(Decimal(a["point"]) - (cm - rm)))
    dr = abs(float(Decimal(r["point"]) - Decimal(100) * (cm - rm) / rm))
    row["abs_reconstruction_discrepancy"] = repr(da)
    row["rel_reconstruction_discrepancy_pp"] = repr(dr)
    row["display_candidate_mean"] = rnd(a["candidate_mean"], 6)
    row["display_reference_mean"] = rnd(a["reference_mean"], 6)
    row["display_abs"] = "%s [%s, %s]" % (rnd(a["point"], 6, True), rnd(a["ci_lower"], 6, True), rnd(a["ci_upper"], 6, True))
    row["display_rel_percent"] = "%s [%s, %s]" % (rnd(r["point"], REL_PLACES, True), rnd(r["ci_lower"], REL_PLACES, True), rnd(r["ci_upper"], REL_PLACES, True))
    return row, a, r


A2_HDR = ["comparison", "comparison_label", "analysis_version", "contrast_id", "contrast_role", "primary", "setting", "dataset",
          "training", "candidate", "reference", "availability", "candidate_mean", "reference_mean", "abs_point", "abs_ci_lower",
          "abs_ci_upper", "rel_point", "rel_ci_lower", "rel_ci_upper", "n_valid_abs", "n_valid_rel", "interval_direction_rel",
          "display_candidate_mean", "display_reference_mean", "display_abs", "display_rel_percent", "numerical_qualification",
          "abs_reconstruction_discrepancy", "rel_reconstruction_discrepancy_pp", "abs_source_path", "abs_source_key",
          "rel_source_path", "rel_source_key", "note"]


def build_a2(ctx, L):
    out = []
    disp = []
    maxa = 0.0
    maxr = 0.0
    n = 0
    for comp, version, cs, rs in PRIMARY_COMPARISONS:
        for ds, tr in SETTINGS:
            extra = {"comparison": comp, "comparison_label": COMP_LABEL[comp]}
            if (ds, tr) == ("smart_transport", "half"):
                row = dict(extra)
                row.update({"setting": ds + "/" + tr, "dataset": ds, "training": tr, "analysis_version": version,
                            "candidate": slot_arm(cs, ds), "reference": slot_arm(rs, ds), "availability": "NOT_EVALUATED",
                            "note": "SMART geographic has full training only"})
                out.append(row)
                continue
            row, a, r = paired_row(ctx, L, version, ds, tr, slot_arm(cs, ds), slot_arm(rs, ds), comp, extra)
            out.append(row)
            if a is None:
                continue
            n += 1
            maxa = max(maxa, float(row["abs_reconstruction_discrepancy"]))
            maxr = max(maxr, float(row["rel_reconstruction_discrepancy_pp"]))
            disp.append((comp, ds, tr, row, a, r))
    ctx.check("a2_abs_reconstruction", "absolute BCE difference equals candidate_mean - reference_mean (exact decimal of source strings)",
              "abs %g" % TOL["abs_reconstruction"], n, maxa, maxa <= TOL["abs_reconstruction"])
    ctx.check("a2_rel_reconstruction", "relative BCE percent equals 100*(candidate_mean-reference_mean)/reference_mean",
              "abs %g percentage points" % TOL["rel_reconstruction_pp"], n, maxr, maxr <= TOL["rel_reconstruction_pp"])
    ctx.write_csv("a2_paired_primary.csv", A2_HDR, out)
    hdr = ["Comparison", "Setting", "Candidate BCE", "Reference BCE", "Absolute difference [range]", "Relative % [range]"]
    rows = []
    for comp, ds, tr, row, a, r in disp:
        rows.append([COMP_LABEL[comp], setting_label(ds, tr), cnum(lref(a, "candidate_mean"), 6), cnum(lref(a, "reference_mean"), 6),
                     crange(lref(a, "point"), lref(a, "ci_lower"), lref(a, "ci_upper"), 6, True),
                     crange(lref(r, "point"), lref(r, "ci_lower"), lref(r, "ci_upper"), REL_PLACES, True)])
    notes = ["Candidate minus reference; negative values favor the candidate. Ranges are the existing pointwise 2.5th-97.5th percentile group-reweighting ranges conditional on saved models, partitions and choices (10,000 paired reweightings per block); they are copied, never formed from marginal endpoints, and are not population confidence intervals.",
             "Relative % = 100 x (candidate mean - reference mean) / reference mean after aggregation; the candidate and reference means shown reconstruct the denominator. SMART geographic half training is not evaluated. Diabetes rows retain the original numerical-gate qualification.",
             "Free-minus-scalar (v9) and ridge-minus-scalar (v10) are different comparisons and are listed as separate rows."]
    ctx.write_md("a2_paired_primary.md", "A2. Paired BCE comparisons (v9/v10/v11 primaries and the historical parent comparison)", hdr, rows, notes, label_cols=2)
    tex_rows = []
    last = None
    for row in rows:
        if last is not None and row[0] != last:
            tex_rows.append("MIDRULE")
        last = row[0]
        tex_rows.append(row)
    ctx.write_tex("a2_paired_primary.tex", "Paired BCE comparisons, candidate minus reference (negative favors the candidate). Ranges are existing conditional group-reweighting ranges.",
                  "tab:v12_a2_paired", hdr, tex_rows, "llrrrr", label_cols=2,
                  notes=["Exact values and source keys: a2_paired_primary.csv. SMART geographic half training is not evaluated."])
    ctxrows = []
    seen = set()
    for version, cslot in CONTEXT_CANDIDATES:
        for ds, tr in EVALUATED:
            cand = slot_arm(cslot, ds)
            for rslot in CONTEXT_REFERENCES:
                refa = slot_arm(rslot, ds)
                if refa is None or refa == cand:
                    continue
                if any(c[1] == version and slot_arm(c[2], ds) == cand and slot_arm(c[3], ds) == refa for c in PRIMARY_COMPARISONS):
                    continue
                a, r = L.pair(version, ds, tr, cand, refa, "bce")
                if a is None or r is None:
                    continue
                k = (version, ds + "/" + tr, cand, refa)
                if k in seen:
                    continue
                seen.add(k)
                row, a, r = paired_row(ctx, L, version, ds, tr, cand, refa, "contextual",
                                       {"comparison": "contextual", "comparison_label": "%s - %s" % (cand, refa)})
                ctxrows.append(row)
    ctxrows.sort(key=lambda x: (x["analysis_version"], DATASETS.index(x["dataset"]), x["training"], x["candidate"], x["reference"]))
    ctx.write_csv("a2_paired_contextual.csv", A2_HDR, ctxrows)
    rows = []
    for x in ctxrows:
        a = L.idx[(x["analysis_version"], "primary" if (x["analysis_version"], "primary", x["dataset"], x["training"], x["candidate"], x["reference"], "bce", "difference") in L.idx else "contrasts",
                   x["dataset"], x["training"], x["candidate"], x["reference"], "bce", "difference")]
        r = L.idx[(x["analysis_version"], "primary" if (x["analysis_version"], "primary", x["dataset"], x["training"], x["candidate"], x["reference"], "bce", "relative") in L.idx else "relative_bce",
                   x["dataset"], x["training"], x["candidate"], x["reference"], "bce", "relative")]
        rows.append([x["analysis_version"], setting_label(x["dataset"], x["training"]), x["candidate"], x["reference"],
                     cnum(lref(a, "candidate_mean"), 6), cnum(lref(a, "reference_mean"), 6),
                     crange(lref(r, "point"), lref(r, "ci_lower"), lref(r, "ci_upper"), REL_PLACES, True)])
    ctx.write_md("a2_paired_contextual.md", "A2 (contextual). BCE comparisons of FREE_MI, RIDGE and TERMWISE with the remaining A1 controls",
                 ["Analysis", "Setting", "Candidate", "Reference", "Candidate BCE", "Reference BCE", "Relative % [range]"], rows,
                 ["Candidate minus reference; negative favors the candidate. Existing contextual contrasts only; no new comparisons. HIST_*, EXACT_* and A2_* identities are distinct arms. Exact values, absolute differences and source keys: a2_paired_contextual.csv."],
                 label_cols=4)
    return out, ctxrows


def build_a3(ctx, L):
    out = []
    rows = []
    maxs = {"absolute": 0.0, "relative_percent": 0.0}
    maxe = 0.0
    n = 0
    for comp, version, cs, rs in PRIMARY_COMPARISONS:
        for ds in ("smart_transport",) + HALF_DATASETS:
            cand = slot_arm(cs, ds)
            refa = slot_arm(rs, ds)
            for scale, kind in (("absolute", "difference"), ("relative_percent", "relative")):
                row = {"comparison": comp, "comparison_label": COMP_LABEL[comp], "analysis_version": version, "dataset": ds,
                       "scale": scale, "candidate": cand, "reference": refa}
                if ds == "smart_transport":
                    row["availability"] = "NOT_EVALUATED"
                    row["note"] = "SMART geographic has full training only; no half-minus-full statistic"
                    out.append(row)
                    continue
                h = L.get(version, "half_minus_full", ds, "half_minus_full", cand, refa, "bce", kind)
                fa, fr = L.pair(version, ds, "full", cand, refa, "bce")
                ha, hr = L.pair(version, ds, "half", cand, refa, "bce")
                if h is None or fa is None or ha is None:
                    row["availability"] = "UNAVAILABLE"
                    ctx.issue("UNAVAILABLE", "a3", VT[version] + "half_minus_full.csv", "", "%s %s %s-%s" % (comp, ds, cand, refa))
                    out.append(row)
                    continue
                row["availability"] = "MEASURED"
                for c in ("point", "ci_lower", "ci_upper", "half_effect", "full_effect", "n_valid", "interval_direction", "point_direction"):
                    row[c] = h[c]
                row["full_candidate_mean"] = fa["candidate_mean"]
                row["full_reference_mean"] = fa["reference_mean"]
                row["half_candidate_mean"] = ha["candidate_mean"]
                row["half_reference_mean"] = ha["reference_mean"]
                fsrc = fa if kind == "difference" else fr
                hsrc = ha if kind == "difference" else hr
                d1 = abs(float(Decimal(h["point"]) - (Decimal(h["half_effect"]) - Decimal(h["full_effect"]))))
                d2 = max(abs(float(h["half_effect"]) - float(hsrc["point"])), abs(float(h["full_effect"]) - float(fsrc["point"])))
                maxs[scale] = max(maxs[scale], d1)
                maxe = max(maxe, d2)
                n += 1
                row["identity_discrepancy"] = repr(d1)
                row["effect_vs_setting_contrast_discrepancy"] = repr(d2)
                row["numerical_qualification"] = h["numerical_qualification"]
                row["source_path"] = h["source_path"]
                row["source_key"] = h["source_key"]
                row["full_source_key"] = fsrc["source_key"]
                row["half_source_key"] = hsrc["source_key"]
                pl = 6 if kind == "difference" else REL_PLACES
                row["display"] = "%s [%s, %s]" % (rnd(h["point"], pl, True), rnd(h["ci_lower"], pl, True), rnd(h["ci_upper"], pl, True))
                out.append(row)
                if kind == "relative":
                    rows.append((comp, ds, h, fsrc, hsrc, fa, ha))
    ctx.check("a3_half_minus_full_identity_absolute", "half_minus_full point equals half_effect - full_effect (absolute scale)",
              "abs %g" % TOL["hmf_absolute"], n // 2, maxs["absolute"], maxs["absolute"] <= TOL["hmf_absolute"])
    ctx.check("a3_half_minus_full_identity_relative", "half_minus_full point equals half_effect - full_effect (percentage points)",
              "abs %g" % TOL["hmf_relative_pp"], n // 2, maxs["relative_percent"], maxs["relative_percent"] <= TOL["hmf_relative_pp"])
    ctx.check("a3_effects_match_setting_contrasts", "half_effect/full_effect equal the half/full setting contrast points of the same comparison",
              "abs %g" % TOL["hmf_relative_pp"], n, maxe, maxe <= TOL["hmf_relative_pp"])
    hdr = ["comparison", "comparison_label", "analysis_version", "dataset", "scale", "candidate", "reference", "availability",
           "full_candidate_mean", "full_reference_mean", "half_candidate_mean", "half_reference_mean", "full_effect",
           "half_effect", "point", "ci_lower", "ci_upper", "n_valid", "point_direction", "interval_direction", "display",
           "identity_discrepancy", "effect_vs_setting_contrast_discrepancy", "numerical_qualification", "source_path",
           "source_key", "full_source_key", "half_source_key", "note"]
    ctx.write_csv("a3_half_minus_full.csv", hdr, out)
    mhdr = ["Comparison", "Task", "Full cand. BCE", "Full ref. BCE", "Half cand. BCE", "Half ref. BCE", "Full rel. %", "Half rel. %",
            "Half - full (pp) [range]"]
    mrows = []
    for comp, ds, h, fsrc, hsrc, fa, ha in rows:
        mrows.append([COMP_LABEL[comp], DLABEL[ds], cnum(lref(fa, "candidate_mean"), 6), cnum(lref(fa, "reference_mean"), 6),
                      cnum(lref(ha, "candidate_mean"), 6), cnum(lref(ha, "reference_mean"), 6),
                      cnum(lref(h, "full_effect"), REL_PLACES, True), cnum(lref(h, "half_effect"), REL_PLACES, True),
                      crange(lref(h, "point"), lref(h, "ci_lower"), lref(h, "ci_upper"), REL_PLACES, True)])
    notes = ["Existing paired half-minus-full contrasts of the relative BCE difference (percentage points); the range is the existing paired conditional range, not a difference of marginal ranges. Absolute-scale rows are in a3_half_minus_full.csv.",
             "Half-training metrics average the two complementary half-models within each fold, then folds and repeats equally; they are not metrics of pooled or ensembled probabilities.",
             "SMART geographic has full training only and has no half-minus-full statistic. Free-minus-scalar (v9, Arrhythmia half +15.415%) and ridge-minus-scalar (v10, Arrhythmia half +10.941%) are separate comparisons."]
    ctx.write_md("a3_half_minus_full.md", "A3. Full versus complementary-half training (paired half-minus-full)", mhdr, mrows, notes, label_cols=2)
    trows = []
    last = None
    for r in mrows:
        if last is not None and r[0] != last:
            trows.append("MIDRULE")
        last = r[0]
        trows.append(r)
    ctx.write_tex("a3_half_minus_full.tex", "Full versus complementary-half training: relative BCE differences and their paired half-minus-full change (percentage points).",
                  "tab:v12_a3_half_full", mhdr, trows, "llrrrrrrr", label_cols=2,
                  notes=["SMART geographic has no half-training setting. Ranges are existing paired conditional ranges. Exact values: a3_half_minus_full.csv."])
    return out


def build_a4(ctx):
    p = DX + "selected_alpha_frequency.csv"
    src = ctx.rows(p)
    groups = {}
    for r in src:
        groups.setdefault((r["dataset"], r["family"], r["selector"]), []).append(r)
    cat = {}
    for r in ctx.rows(C9 + "context_summary.csv"):
        cat[(r["dataset"], r["lane"])] = cat.get((r["dataset"], r["lane"]), 0) + 1
    alias = {}
    a2alias = {}
    for r in ctx.rows(C9 + "alias_references.csv"):
        if r["alias_kind"] != "INHERITED_SELECTOR_CHOICE" or not r["v9_profile"].startswith("EXACT_"):
            continue
        ds = r["context_id"].split("/")[0]
        tgt = a2alias if r["source_experiment"] == "v8_diabetes_a2" else alias
        k = (ds, r["lane"], r["arm"], r["context_id"])
        if k in tgt and tgt[k] != r["historical_alpha"]:
            ctx.issue("SOURCE_INCONSISTENCY", "a4", C9 + "alias_references.csv", jkey({"context_id": r["context_id"], "arm": r["arm"]}), "conflicting alphas")
        tgt[k] = r["historical_alpha"]
    acount = {}
    for (ds, lane, arm, cid), a in alias.items():
        acount[(ds, lane, arm, a)] = acount.get((ds, lane, arm, a), 0) + 1
    out = []
    sum_bad = []
    cat_bad = []
    alias_cmp = 0
    alias_bad = []
    for (ds, fam, selector) in sorted(groups, key=lambda k: (DATASETS.index(k[0]), k[1], k[2])):
        g = groups[(ds, fam, selector)]
        dens = set(r["contexts_denominator"] for r in g)
        alphas = sorted(r["alpha"] for r in g)
        total = sum(int(r["contexts_selected"]) for r in g)
        den = int(next(iter(dens)))
        if len(dens) != 1 or total != den:
            sum_bad.append((ds, fam, selector, total, sorted(dens)))
        if cat.get((ds, fam)) != den:
            cat_bad.append((ds, fam, selector, den, cat.get((ds, fam))))
        if alphas != ["0.0", "0.25", "0.5", "0.75", "1.0"]:
            ctx.issue("SOURCE_INCONSISTENCY", "a4", p, jkey({"dataset": ds, "family": fam, "selector": selector}), "alpha grid %s" % alphas)
        for r in sorted(g, key=lambda x: Decimal(x["alpha"])):
            ac = acount.get((ds, fam, selector, r["alpha"]), 0)
            has_alias = any(k[0] == ds and k[1] == fam and k[2] == selector for k in alias)
            if has_alias:
                alias_cmp += 1
                if ac != int(r["contexts_selected"]):
                    alias_bad.append((ds, fam, selector, r["alpha"], r["contexts_selected"], ac))
            out.append({
                "dataset": ds, "training": fam, "selector": selector, "alpha": r["alpha"],
                "contexts_selected": r["contexts_selected"], "contexts_denominator": r["contexts_denominator"],
                "primary_selector": "True" if selector == sel(ds) else "False",
                "selector_role": ("primary_minimum_rule" if ds.startswith("smart") else "primary_paired_allowance") if selector == sel(ds) else "secondary_or_historical_selector",
                "catalog_contexts": str(cat.get((ds, fam), "")),
                "alias_registry_count": str(ac) if has_alias else "",
                "source_version": "v7_smart_nested_analysis" if ds == "smart_development" else "v8_public_selection_analysis",
                "original_source_table": r["source"], "original_source_sha256": r["source_sha256"],
                "source_path": p, "source_key": jkey({"dataset": ds, "family": fam, "selector": selector, "alpha": r["alpha"]}),
            })
    ctx.check("a4_counts_sum_to_denominator", "per dataset/training/selector, counts over the five alphas sum to contexts_denominator",
              "exact", len(groups), len(sum_bad), not sum_bad, "; ".join(map(str, sum_bad)))
    ctx.check("a4_denominator_matches_catalog", "contexts_denominator equals the v9 context catalog count (3 geographic full, 15 full, 30 half)",
              "exact", len(groups), len(cat_bad), not cat_bad, "; ".join(map(str, cat_bad)))
    ctx.check("a4_counts_match_alias_registry", "alpha counts equal the per-context inherited selector alphas in alias_references.csv (original, non-A2 source experiments)",
              "exact", alias_cmp, len(alias_bad), not alias_bad, "; ".join(map(str, alias_bad[:10])))
    for b in alias_bad:
        ctx.issue("SOURCE_INCONSISTENCY", "a4", p, jkey({"dataset": b[0], "family": b[1], "selector": b[2], "alpha": b[3]}),
                  "frequency %s vs alias registry %s" % (b[4], b[5]))
    a2same = 0
    a2diff = []
    for k, v in a2alias.items():
        o = alias.get(k)
        if o is not None:
            if o == v:
                a2same += 1
            else:
                a2diff.append(k)
    ctx.check("a4_diabetes_a2_choices_equal_original", "Diabetes A2 inherited selector alphas equal the original per context (alias registry)",
              "exact", a2same + len(a2diff), len(a2diff), not a2diff)
    hdr = ["dataset", "training", "selector", "alpha", "contexts_selected", "contexts_denominator", "primary_selector",
           "selector_role", "catalog_contexts", "alias_registry_count", "source_version", "original_source_table",
           "original_source_sha256", "source_path", "source_key"]
    ctx.write_csv("a4_alpha_frequency.csv", hdr, out)
    idx = {(r["dataset"], r["training"], r["selector"], r["alpha"]): r for r in out}
    mh = ["Task", "Training", "Selector", "a=0", "a=.25", "a=.5", "a=.75", "a=1", "Denominator"]
    mrows = []
    trows = []
    for (ds, fam, selector) in sorted(groups, key=lambda k: (DATASETS.index(k[0]), k[1], k[2] != sel(k[0]), k[2])):
        cells = []
        for a in ("0.0", "0.25", "0.5", "0.75", "1.0"):
            r = idx[(ds, fam, selector, a)]
            cells.append(cint(ref(p, r["source_key"], "contexts_selected", r["contexts_selected"])))
        r0 = idx[(ds, fam, selector, "0.0")]
        den = cint(ref(p, r0["source_key"], "contexts_denominator", r0["contexts_denominator"]))
        lab = selector + (" (primary)" if selector == sel(ds) else "")
        mrows.append([DLABEL[ds], fam, lab] + cells + [den])
        if selector == sel(ds):
            trows.append([DLABEL[ds], fam, lab] + cells + [den])
    ctx.write_md("a4_alpha_frequency.md", "A4. Selected attenuation alpha: context counts by task, training and selector", mh, mrows,
                 ["Counts are fitted model contexts, not people. Explicit zeros are retained. SMART (geographic and development) uses the minimum rule (NEST_CAL_MIN); public tasks use the paired-allowance rule (NEST_CAL_PAIRED); other selectors are historical/secondary. Geographic SMART has 3 full contexts and no half setting; other tasks have 15 full and 30 half contexts.",
                  "Sources: SMART development from the v7 nested analysis selected-alpha table; SMART geographic and public tasks from the v8 public selection selector-frequency table, as authenticated in diagnostics/existing/selected_alpha_frequency.csv. The paired allowance is a deterministic selection heuristic, not an inferential standard error."],
                 label_cols=3)
    ctx.write_tex("a4_alpha_frequency.tex", "Selected attenuation alpha for the primary selector: number of fitted contexts (not people).",
                  "tab:v12_a4_alpha", mh, trows, "lllrrrrrr", label_cols=3, wide=False,
                  notes=["Primary selector: NEST_CAL_MIN (SMART), NEST_CAL_PAIRED (public). All selectors: a4_alpha_frequency.csv."])
    return out


def build_a5(ctx, L):
    cfg = ctx.js(CFG8)
    h = cfg["hgb"]
    facts = []

    def fact(fid, text, path, key, value, verified):
        facts.append({"fact_id": fid, "statement": text, "source_path": path, "source_locator": key, "source_value": value,
                      "verification": verified})

    for i, g in enumerate(h["grid_order"]):
        fact("public_grid_recipe_%d" % i, "Public HGB grid recipe index %d" % i, CFG8, "hgb.grid_order[%d]" % i,
             jkey(g), "copied_from_json")
    for k in ("max_iter", "learning_rate", "min_samples_leaf", "early_stopping", "class_weight", "max_bins", "selection_tolerance"):
        fact("public_shared_" + k, "Public HGB shared setting " + k, CFG8, "hgb." + k, json.dumps(h[k]), "copied_from_json")
    fact("public_hgb4_selection_order", "HGB4 (ranking-selected) lexicographic selection order", CFG8, "hgb.HGB4_selection", json.dumps(h["HGB4_selection"]), "copied_from_json")
    fact("public_hgb4_bce_selection_order", "HGB4_BCE (raw-BCE-selected) lexicographic selection order; raw inner BCE before calibration", CFG8,
         "hgb.HGB4_BCE_selection", json.dumps(h["HGB4_BCE_selection"]), "copied_from_json")
    fact("public_recipe_selection_ancestry", "Recipe selection ancestry", CFG8, "hgb.recipe_selection_ancestry", json.dumps(h["recipe_selection_ancestry"]), "copied_from_json")
    quotes = [
        ("chron_hgb_definitions", CHRON, "`HGB4` (ranking-selected among four recipes) and `HGB4_BCE` (minimum mean raw inner BCE before calibration, then AP, pAUC, grid order)"),
        ("chron_not_calibrated_bce", CHRON, "`HGB4_BCE` is not tuned on calibrated BCE."),
        ("chron_smart_no_companion", CHRON, "SMART has no `HGB4_BCE` companion; its rows are marked `unavailable_no_companion` in `comparator_matrix.csv`"),
        ("chron_hgb24", CHRON, "Earlier HGB24 results showed that a wider HGB search can improve pAUC (v4 HGB24 minus HGB4 +0.004157 full); HGB4 is therefore not the strongest possible tree reference"),
        ("v9_raw_bce_before_calibration", V9_CODEX, "Public HGB_BCE tunes raw BCE before calibration, not final calibrated BCE."),
        ("v9_smart_recipes", V9_CODEX, "SMART full/geographic HGB uses its earlier four-recipe ranking search, and SMART development-half HGB uses the fixed 15-leaf, L2=1 stability recipe."),
        ("v9_hgb24_relevant", V9_CODEX, "Prior SMART evidence from a wider 24-recipe HGB search remains relevant."),
        ("v9_bounded_scope", V9_CODEX, "None of these comparisons establishes superiority over all boosted-tree approaches."),
    ]
    for fid, path, q in quotes:
        ok = ctx.quote(path, q, fid)
        fact(fid, q, path, "exact substring", q, "substring_present" if ok else "SOURCE_INCONSISTENCY")
    ctx.write_csv("a5_hgb_recipe_facts.csv", ["fact_id", "statement", "source_path", "source_locator", "source_value", "verification"], facts)
    out = []
    mrows = []
    for ds, tr in SETTINGS:
        st = ds + "/" + tr
        ra = slot_arm("hgb_ranking_selected", ds)
        ba = slot_arm("hgb_raw_bce_selected", ds)
        recipe = "four-recipe ranking search" if not (ds == "smart_development" and tr == "half") else "fixed 15-leaf, L2=1 stability recipe"
        for metric in PERF:
            for ctl, arm in (("ranking_selected", ra), ("raw_bce_selected", ba)):
                row = {"setting": st, "control": ctl, "metric": metric, "kind": "absolute", "arm": arm or "",
                       "recipe_note": recipe if ctl == "ranking_selected" else ("four-recipe raw inner BCE selection before calibration" if arm else "")}
                if (ds, tr) == ("smart_transport", "half"):
                    row["availability"] = "NOT_EVALUATED"
                elif arm is None:
                    row["availability"] = "UNAVAILABLE"
                    row["note"] = "SMART has no HGB4_BCE companion"
                else:
                    lr = L.arm("v9", ds, tr, arm, metric)
                    row["availability"] = "MEASURED"
                    for c in ("point", "ci_lower", "ci_upper"):
                        row[c] = lr[c]
                    row["display"] = rnd(lr["point"], PLACES[metric])
                    row["source_path"] = lr["source_path"]
                    row["source_key"] = lr["source_key"]
                    row["numerical_qualification"] = lr["numerical_qualification"]
                    row["_lr"] = lr
                out.append(row)
            row = {"setting": st, "control": "raw_bce_selected_minus_ranking_selected", "metric": metric, "kind": "difference",
                   "arm": "%s - %s" % (ba or "", ra)}
            if (ds, tr) == ("smart_transport", "half"):
                row["availability"] = "NOT_EVALUATED"
            elif ba is None:
                row["availability"] = "UNAVAILABLE"
                row["note"] = "SMART has no HGB4_BCE companion"
            else:
                lr = L.get("v9", "contrasts", ds, tr, ba, ra, metric, "difference")
                if lr is None:
                    row["availability"] = "UNAVAILABLE"
                    ctx.issue("UNAVAILABLE", "a5", V9T + "contrasts.csv", "", "%s %s HGB4_BCE-HGB4 %s" % (ds, tr, metric))
                else:
                    row["availability"] = "MEASURED"
                    for c in ("point", "ci_lower", "ci_upper", "candidate_mean", "reference_mean"):
                        row[c] = lr[c]
                    row["display"] = "%s [%s, %s]" % (rnd(lr["point"], PLACES[metric], True), rnd(lr["ci_lower"], PLACES[metric], True), rnd(lr["ci_upper"], PLACES[metric], True))
                    row["source_path"] = lr["source_path"]
                    row["source_key"] = lr["source_key"]
                    row["numerical_qualification"] = lr["numerical_qualification"]
            out.append(row)
            if metric == "bce" and ba is not None and ds != "smart_transport":
                lr2 = L.get("v9", "relative_bce", ds, tr, ba, ra, "bce", "relative")
                row = {"setting": st, "control": "raw_bce_selected_minus_ranking_selected", "metric": "bce", "kind": "relative",
                       "arm": "%s - %s" % (ba, ra)}
                if lr2 is None:
                    row["availability"] = "UNAVAILABLE"
                else:
                    row["availability"] = "MEASURED"
                    for c in ("point", "ci_lower", "ci_upper", "candidate_mean", "reference_mean"):
                        row[c] = lr2[c]
                    row["display"] = "%s [%s, %s]" % (rnd(lr2["point"], REL_PLACES, True), rnd(lr2["ci_lower"], REL_PLACES, True), rnd(lr2["ci_upper"], REL_PLACES, True))
                    row["source_path"] = lr2["source_path"]
                    row["source_key"] = lr2["source_key"]
                    row["numerical_qualification"] = lr2["numerical_qualification"]
                out.append(row)
    hdr = ["setting", "control", "metric", "kind", "arm", "availability", "point", "ci_lower", "ci_upper", "candidate_mean",
           "reference_mean", "display", "recipe_note", "numerical_qualification", "note", "source_path", "source_key"]
    ctx.write_csv("a5_hgb_controls.csv", hdr, [{k: v for k, v in r.items() if k != "_lr"} for r in out])
    idx = {(r["setting"], r["control"], r["metric"], r["kind"]): r for r in out}
    mh = ["Setting", "Ranking-selected arm", "BCE", "AUROC", "AP", "Raw-BCE-selected arm", "BCE", "AUROC", "AP", "Recipe note"]
    for ds, tr in SETTINGS:
        st = ds + "/" + tr
        cells = [setting_label(ds, tr)]
        for ctl in ("ranking_selected", "raw_bce_selected"):
            r0 = idx[(st, ctl, "bce", "absolute")]
            cells.append(r0["arm"] or "-")
            for m in ("bce", "auroc", "ap"):
                r = idx[(st, ctl, m, "absolute")]
                if r["availability"] == "MEASURED":
                    cells.append(cnum(lref(r["_lr"], "point"), PLACES[m]))
                else:
                    cells.append("NE" if r["availability"] == "NOT_EVALUATED" else "UA")
        cells.append(idx[(st, "ranking_selected", "bce", "absolute")]["recipe_note"])
        mrows.append(cells)
    ctx.write_md("a5_hgb_controls.md", "A5. Histogram gradient boosting controls: ranking-selected and raw-BCE-selected", mh, mrows,
                 ["Ranking-selected (HGB4; SMART HGB4_F) selects by mean raw pAUC(FPR<=.10), then AP, then raw BCE. The public raw-BCE-selected control (HGB4_BCE) minimizes mean raw inner BCE before calibration, not final calibrated BCE; both are then sigmoid-calibrated. SMART has no raw-BCE-selected companion (UA). SMART development-half HGB is the fixed 15-leaf, L2=1 stability recipe; HGB scope is bounded to the recorded recipes and a wider historical 24-recipe SMART search remains relevant. NE = not evaluated.",
                  "Recipe grid, selection orders and quoted provenance: a5_hgb_recipe_facts.csv. Paired raw-BCE-selected minus ranking-selected contrasts (all five metrics, with ranges): a5_hgb_controls.csv."])
    orient = {"ctg": "0.105768856", "arrhythmia": "0.420864757", "diabetes": "0.299525069"}
    bad = []
    for ds, v in orient.items():
        r = idx[(ds + "/full", "raw_bce_selected", "bce", "absolute")]
        if rnd(r["point"], 9) != v:
            bad.append((ds, r["point"], v))
    ctx.check("a5_orientation_public_bce_selected_full", "full public HGB4_BCE BCE rounds (9 dp) to the contract orientation values CTG .105768856, Arrhythmia .420864757, Diabetes .299525069",
              "rounding to 9 dp", 3, len(bad), not bad, "; ".join(map(str, bad)))
    return out, facts


def build_a6(ctx, L):
    sec = []
    for ds, tr in SETTINGS:
        for slot in MAIN_SLOTS + A2_SLOTS:
            if slot.startswith("a2_") and ds != "diabetes":
                continue
            arm = slot_arm(slot, ds)
            for m in SECONDARY:
                row = {"setting": ds + "/" + tr, "slot": slot, "arm": arm or "", "metric": m, "analysis_version": slot_version(slot)}
                if (ds, tr) == ("smart_transport", "half"):
                    row["availability"] = "NOT_EVALUATED"
                elif arm is None:
                    row["availability"] = "UNAVAILABLE"
                    row["note"] = "SMART has no HGB4_BCE companion"
                else:
                    lr = L.arm(slot_version(slot), ds, tr, arm, m)
                    row["availability"] = "QUALIFIED_SENSITIVITY" if slot.startswith("a2_") else "MEASURED"
                    for c in ("point", "ci_lower", "ci_upper", "favorable_direction"):
                        row[c] = lr[c]
                    row["display"] = rnd(lr["point"], PLACES[m])
                    row["numerical_qualification"] = lr["numerical_qualification"]
                    row["source_path"] = lr["source_path"]
                    row["source_key"] = lr["source_key"]
                    row["_lr"] = lr
                sec.append(row)
    hdr = ["setting", "slot", "arm", "metric", "analysis_version", "availability", "favorable_direction", "point", "ci_lower",
           "ci_upper", "display", "numerical_qualification", "note", "source_path", "source_key"]
    ctx.write_csv("a6_secondary_metrics.csv", hdr, [{k: v for k, v in r.items() if k != "_lr"} for r in sec])
    idx = {(r["setting"], r["slot"], r["metric"]): r for r in sec}
    mrows = []
    for ds, tr in EVALUATED:
        for slot in MAIN_SLOTS + A2_SLOTS:
            if slot.startswith("a2_") and ds != "diabetes":
                continue
            cells = [setting_label(ds, tr), SLOT_LABEL[slot]]
            for m in SECONDARY:
                r = idx[(ds + "/" + tr, slot, m)]
                cells.append(cnum(lref(r["_lr"], "point"), PLACES[m]) if "_lr" in r else "UA")
            mrows.append(cells)
    ctx.write_md("a6_secondary_metrics.md", "A6. Secondary metrics by setting and method", ["Setting", "Method", "AP", "AUROC", "pAUC (std., FPR<=.10)", "Brier"],
                 mrows, ["Higher AP/AUROC/standardized partial AUROC and lower Brier are favorable. Metric-first aggregation as for BCE. UA = unavailable (no SMART raw-BCE-selected HGB companion). SMART geographic half is not evaluated. Ranges: a6_secondary_metrics.csv. A2 rows are Diabetes calibration-sensitivity companions."],
                 label_cols=2)
    con = []
    pairs = []
    for comp, version, cs, rs in PRIMARY_COMPARISONS:
        pairs.append((version, cs, rs, comp))
    for version, cslot in CONTEXT_CANDIDATES:
        for rslot in CONTEXT_REFERENCES:
            if not any(p[0] == version and p[1] == cslot and p[2] == rslot for p in pairs) and rslot != cslot:
                pairs.append((version, cslot, rslot, "contextual"))
    seen = set()
    for version, cs, rs, comp in pairs:
        for ds, tr in EVALUATED:
            cand = slot_arm(cs, ds)
            refa = slot_arm(rs, ds)
            if cand is None or refa is None:
                continue
            for m in SECONDARY:
                lr = L.get(version, "contrasts", ds, tr, cand, refa, m, "difference")
                if lr is None:
                    continue
                k = (version, ds + "/" + tr, cand, refa, m)
                if k in seen:
                    continue
                seen.add(k)
                row = {"analysis_version": version, "setting": ds + "/" + tr, "candidate": cand, "reference": refa, "metric": m,
                       "comparison": comp, "contrast_id": lr["contrast_id"], "contrast_role": lr["contrast_role"],
                       "availability": "QUALIFIED_SENSITIVITY" if "A2_" in cand + refa else "MEASURED"}
                for c in ("candidate_mean", "reference_mean", "point", "ci_lower", "ci_upper", "favorable_direction", "point_direction", "interval_direction", "n_valid"):
                    row[c] = lr[c]
                row["display"] = "%s [%s, %s]" % (rnd(lr["point"], PLACES[m], True), rnd(lr["ci_lower"], PLACES[m], True), rnd(lr["ci_upper"], PLACES[m], True))
                row["numerical_qualification"] = lr["numerical_qualification"]
                row["source_path"] = lr["source_path"]
                row["source_key"] = lr["source_key"]
                row["_lr"] = lr
                con.append(row)
    con.sort(key=lambda r: (r["analysis_version"], r["comparison"] == "contextual", r["comparison"], r["setting"], r["candidate"], r["reference"], r["metric"]))
    hdr = ["analysis_version", "setting", "candidate", "reference", "metric", "comparison", "contrast_id", "contrast_role",
           "availability", "favorable_direction", "candidate_mean", "reference_mean", "point", "ci_lower", "ci_upper", "n_valid",
           "point_direction", "interval_direction", "display", "numerical_qualification", "source_path", "source_key"]
    ctx.write_csv("a6_secondary_contrasts.csv", hdr, [{k: v for k, v in r.items() if k != "_lr"} for r in con])
    cidx = {(r["comparison"], r["setting"], r["metric"]): r for r in con if r["comparison"] != "contextual"}
    mrows = []
    for comp, version, cs, rs in PRIMARY_COMPARISONS:
        for ds, tr in EVALUATED:
            cells = [COMP_LABEL[comp], setting_label(ds, tr)]
            for m in SECONDARY:
                r = cidx.get((comp, ds + "/" + tr, m))
                cells.append(crange(lref(r["_lr"], "point"), lref(r["_lr"], "ci_lower"), lref(r["_lr"], "ci_upper"), PLACES[m], True) if r else "UA")
            mrows.append(cells)
    ctx.write_md("a6_secondary_contrasts.md", "A6. Secondary-metric paired differences for the primary comparisons",
                 ["Comparison", "Setting", "AP diff [range]", "AUROC diff [range]", "pAUC diff [range]", "Brier diff [range]"], mrows,
                 ["Candidate minus reference in native metric units; for AP/AUROC/pAUC positive favors the candidate, for Brier negative favors the candidate. Favorable, null and adverse results are all retained. Ranges are existing conditional group-reweighting ranges. Contextual comparisons: a6_secondary_contrasts.csv."],
                 label_cols=2)
    pol = []
    for ds, tr in SETTINGS:
        for slot in MAIN_SLOTS + A2_SLOTS:
            if slot.startswith("a2_") and ds != "diabetes":
                continue
            arm = slot_arm(slot, ds)
            for m in POLICY:
                row = {"setting": ds + "/" + tr, "slot": slot, "arm": arm or "", "metric": m, "analysis_version": slot_version(slot),
                       "value_unit": "metric_first_rate_over_fitted_contexts_repeated_prediction_occurrences_not_unique_records"}
                if (ds, tr) == ("smart_transport", "half"):
                    row["availability"] = "NOT_EVALUATED"
                elif arm is None:
                    row["availability"] = "UNAVAILABLE"
                    row["note"] = "SMART has no HGB4_BCE companion"
                elif slot == "termwise_nnl1_local":
                    row["availability"] = "UNAVAILABLE"
                    row["threshold_class"] = "none"
                    row["note"] = "NO_POLICY_COMPANION: v11 analysis specifies no threshold or policy analysis for TERMWISE_NNL1_LOCAL; its general prediction table does not supply one"
                else:
                    lr = L.arm(slot_version(slot), ds, tr, arm, m, "policy_summary")
                    if lr is None:
                        row["availability"] = "UNAVAILABLE"
                        ctx.issue("UNAVAILABLE", "a6_policy", VT[slot_version(slot)] + "policy_summary.csv", "", "%s %s %s %s" % (ds, tr, arm, m))
                    else:
                        row["availability"] = "QUALIFIED_SENSITIVITY" if slot.startswith("a2_") else "MEASURED"
                        for c in ("point", "ci_lower", "ci_upper"):
                            row[c] = lr[c]
                        row["display"] = rnd(lr["point"], PLACES[m])
                        row["numerical_qualification"] = lr["numerical_qualification"]
                        row["source_path"] = lr["source_path"]
                        row["source_key"] = lr["source_key"]
                        row["_lr"] = lr
                row.setdefault("threshold_class", threshold_class(arm, ds) if arm else "")
                pol.append(row)
    hdr = ["setting", "slot", "arm", "metric", "analysis_version", "availability", "threshold_class", "value_unit", "point",
           "ci_lower", "ci_upper", "display", "numerical_qualification", "note", "source_path", "source_key"]
    ctx.write_csv("a6_policy_metrics.csv", hdr, [{k: v for k, v in r.items() if k != "_lr"} for r in pol])
    pidx = {(r["setting"], r["slot"], r["metric"]): r for r in pol}
    mrows = []
    for ds, tr in EVALUATED:
        for slot in MAIN_SLOTS + A2_SLOTS:
            if slot.startswith("a2_") and ds != "diabetes":
                continue
            cells = [setting_label(ds, tr), SLOT_LABEL[slot]]
            for m in POLICY:
                r = pidx[(ds + "/" + tr, slot, m)]
                cells.append(cnum(lref(r["_lr"], "point"), PLACES[m]) if "_lr" in r else ("NPC" if slot == "termwise_nnl1_local" else "UA"))
            cells.append(pidx[(ds + "/" + tr, slot, "sensitivity")]["threshold_class"])
            mrows.append(cells)
    ctx.write_md("a6_policy_metrics.md", "A6. Frozen-threshold policy metrics", ["Setting", "Method", "Sensitivity", "Specificity", "PPV", "NPV", "Flagged", "Threshold class"],
                 mrows, ["Thresholds are the saved training-derived cutoffs; no threshold was recalibrated or chosen from evaluation outcomes. Values are metric-first averages over fitted contexts, so each evaluation record re-occurs across repeats (and both half-models); they are not unique-record counts. PPV/NPV depend on prevalence. NPC = no policy companion (termwise); UA = unavailable. Threshold provenance by class: a6_policy_provenance.csv."],
                 label_cols=2)
    pcon = []
    for version, cs, rs, comp in pairs:
        for ds, tr in EVALUATED:
            cand = slot_arm(cs, ds)
            refa = slot_arm(rs, ds)
            if cand is None or refa is None:
                continue
            for m in POLICY:
                k = (version, ds + "/" + tr, cand, refa, m)
                if k in {(r["analysis_version"], r["setting"], r["candidate"], r["reference"], r["metric"]) for r in pcon}:
                    continue
                row = {"analysis_version": version, "setting": ds + "/" + tr, "candidate": cand, "reference": refa, "metric": m, "comparison": comp,
                       "value_unit": "difference_of_metric_first_rates_repeated_prediction_occurrences"}
                if version == "v11":
                    row["availability"] = "UNAVAILABLE"
                    row["note"] = "NO_POLICY_COMPANION for TERMWISE_NNL1_LOCAL"
                    if comp == "contextual" and refa.startswith("A2_") and ds != "diabetes":
                        continue
                    pcon.append(row)
                    continue
                lr = L.get(version, "policy_contrasts", ds, tr, cand, refa, m, "difference")
                if lr is None:
                    continue
                row["availability"] = "QUALIFIED_SENSITIVITY" if "A2_" in cand + refa else "MEASURED"
                for c in ("contrast_id", "contrast_role"):
                    row[c] = lr[c]
                for c in ("candidate_mean", "reference_mean", "point", "ci_lower", "ci_upper", "favorable_direction", "interval_direction", "n_valid"):
                    row[c] = lr[c]
                row["display"] = "%s [%s, %s]" % (rnd(lr["point"], PLACES[m], True), rnd(lr["ci_lower"], PLACES[m], True), rnd(lr["ci_upper"], PLACES[m], True))
                row["numerical_qualification"] = lr["numerical_qualification"]
                row["source_path"] = lr["source_path"]
                row["source_key"] = lr["source_key"]
                pcon.append(row)
    pcon.sort(key=lambda r: (r["analysis_version"], r["comparison"] == "contextual", r["comparison"], r["setting"], r["candidate"], r["reference"], r["metric"]))
    hdr = ["analysis_version", "setting", "candidate", "reference", "metric", "comparison", "contrast_id", "contrast_role",
           "availability", "value_unit", "favorable_direction", "candidate_mean", "reference_mean", "point", "ci_lower",
           "ci_upper", "n_valid", "interval_direction", "display", "numerical_qualification", "note", "source_path", "source_key"]
    ctx.write_csv("a6_policy_contrasts.csv", hdr, pcon)
    prov = policy_provenance(ctx)
    return sec, con, pol, pcon, prov


def threshold_class(arm, ds):
    if arm.startswith("A2_"):
        return "diabetes_a2_calibrator_cutoff"
    if arm in ("HIST_ADD_F", "HIST_HGB4_F"):
        return "historical_smart_control_cutoff"
    if arm.startswith("HIST_"):
        return "historical_v7_v8_training_oof_cutoff"
    if arm.startswith("EXACT_") or arm.startswith("CLIPPED_") or arm == "FREE_MI":
        return "v9_head_training_oof_cutoff"
    if arm == "RIDGE_MI_NESTED":
        return "v10_ridge_training_oof_cutoff"
    if arm == "TERMWISE_NNL1_LOCAL":
        return "none"
    return ""


def policy_provenance(ctx):
    cfg = ctx.js(CFG8)
    thr = cfg["threshold"]
    a2 = ctx.js(CFGA2)
    v4 = ctx.js(CFG4)
    rows = []
    unit = "metric-first average over fitted contexts; evaluation records re-occur across repeats and half-models (repeated prediction occurrences), not unique-record counts"
    unit_src = "Rates use the same metric-first aggregation, not pooled confusion counts."
    unit_ok = ctx.quote(V10_SPEC, unit_src, "policy unit")
    frozen = "The saved training-derived threshold is retained for sensitivity, specificity, PPV, NPV and flagged fraction. No threshold is chosen from evaluation outcomes."
    frozen_ok = ctx.quote(V10_SPEC, frozen, "frozen threshold")
    q9 = "Policy cutoff: `ecg_smart_reciprocal.metrics.design_threshold(y_train, p_train, target=0.9)` on the same OOF training rows (training specificity target; in-sample relative to the head)."
    q9ok = ctx.quote(MDET, q9, "v9 cutoff")
    q9b = "The policy cutoff targets at least 90% specificity on the same OOF rows used to fit the head. Evaluation specificity is not guaranteed"
    q9bok = ctx.quote(V9_METHODS, q9b, "v9 cutoff review")
    q10 = "The cutoff is `design_threshold(y_T, p_T, 0.9)`, using `probability >= float(cutoff_repr)`."
    q10ok = ctx.quote(V10_METHOD, q10, "v10 cutoff")
    q11 = "No new threshold, policy, decision-curve, clinical-utility or outcome-dependent subgroup analysis is included."
    q11ok = ctx.quote(V11_SPEC, q11, "v11 no policy")
    rows.append({"arm_class": "historical_v7_v8_training_oof_cutoff", "arms": "HIST_GLOBAL, HIST_<selector>, HIST_A*, HIST_ADD_FIXED, HIST_HGB4, HIST_HGB4_BCE",
                 "threshold_rule": "target_training_specificity=%s; %s; source %s" % (thr["target_training_specificity"], thr["rule"], thr["source"]),
                 "training_provenance": thr["source_scores"], "value_unit": unit, "policy_companion": "present (v9 policy_summary)",
                 "source_path": CFG8, "source_locator": "threshold", "verification": "copied_from_json"})
    rows.append({"arm_class": "historical_smart_control_cutoff", "arms": "HIST_ADD_F, HIST_HGB4_F",
                 "threshold_rule": "geographic SMART controls: %s (smart_validation_v4 final_training.policy); development-control rule text is not restated in the packaged inputs" % v4["final_training"]["policy"],
                 "training_provenance": "historical SMART control exports; per-context cutoffs recorded with the historical prediction references", "value_unit": unit,
                 "policy_companion": "present (v9 policy_summary)", "source_path": CFG4, "source_locator": "final_training.policy", "verification": "copied_from_json; development-control rule UNAVAILABLE"})
    rows.append({"arm_class": "v9_head_training_oof_cutoff", "arms": "EXACT_*, CLIPPED_*, FREE_MI",
                 "threshold_rule": q9, "training_provenance": q9b, "value_unit": unit, "policy_companion": "present (v9 policy_summary)",
                 "source_path": MDET + " ; " + V9_METHODS, "source_locator": "exact substrings", "verification": "substring_present" if q9ok and q9bok else "SOURCE_INCONSISTENCY"})
    rows.append({"arm_class": "v10_ridge_training_oof_cutoff", "arms": "RIDGE_MI_NESTED",
                 "threshold_rule": q10, "training_provenance": frozen, "value_unit": unit_src, "policy_companion": "present (v10 policy_summary)",
                 "source_path": V10_METHOD + " ; " + V10_SPEC, "source_locator": "exact substrings", "verification": "substring_present" if q10ok and frozen_ok and unit_ok else "SOURCE_INCONSISTENCY"})
    rows.append({"arm_class": "diabetes_a2_calibrator_cutoff", "arms": "A2_*",
                 "threshold_rule": a2["policy"], "training_provenance": "A2 calibration-only sensitivity on the saved training inputs; separately named companion",
                 "value_unit": unit, "policy_companion": "present (v9 policy_summary)", "source_path": CFGA2, "source_locator": "policy", "verification": "copied_from_json"})
    rows.append({"arm_class": "none", "arms": "TERMWISE_NNL1_LOCAL", "threshold_rule": q11, "training_provenance": "not applicable",
                 "value_unit": "not applicable", "policy_companion": "NO_POLICY_COMPANION", "source_path": V11_SPEC,
                 "source_locator": "exact substring", "verification": "substring_present" if q11ok else "SOURCE_INCONSISTENCY"})
    hdr = ["arm_class", "arms", "threshold_rule", "training_provenance", "value_unit", "policy_companion", "source_path", "source_locator", "verification"]
    ctx.write_csv("a6_policy_provenance.csv", hdr, rows)
    ctx.write_md("a6_policy_provenance.md", "A6. Frozen-threshold provenance by arm class", ["Arm class", "Arms", "Threshold rule", "Training provenance", "Policy companion"],
                 [[r["arm_class"], r["arms"], r["threshold_rule"], r["training_provenance"], r["policy_companion"]] for r in rows],
                 ["Text is copied from the listed sources (JSON values or verified exact substrings). No threshold is recalibrated and no clinical-utility analysis is introduced. " + unit_src])
    return rows


def build_a7(ctx):
    inv = ctx.rows(DX + "dataset_inventory.csv")
    cfg = ctx.js(CFG8)["datasets"]
    q_diab = "Diabetes uses one eligible encounter per patient selected by smallest numeric `encounter_id`. This is deterministic and label-blind; it is not a verified chronological first-encounter rule"
    q_ctg = "CTG and Arrhythmia groups are exact original feature-vector groups; patient identity is unknown for these tasks."
    q_smart = "SMART development and geographic exact-vector overlap was checked: frozen flags report no within-external exact-vector duplicates and no exact-vector overlap with the derivation cohort. This does not establish patient identity or the absence of other dependence"
    ok_d = ctx.quote(CHRON, q_diab, "diabetes representative")
    ok_c = ctx.quote(CHRON, q_ctg, "ctg arrhythmia groups")
    ok_s = ctx.quote(CHRON, q_smart, "smart exact vector")
    out = []
    mrows = []
    for r in sorted(inv, key=lambda x: DATASETS.index(x["block"])):
        ds = r["block"]
        row = {"dataset": ds, "endpoint": r["endpoint"], "features": r["features"], "analyzed_records": r["rows"],
               "events": r["events"], "analysis_groups": r["groups"], "contexts": r["contexts"], "design": r["design"],
               "units": r["units"], "evaluation_outcomes_previously_exposed": r["evaluation_outcomes_previously_exposed"],
               "inventory_source_path": DX + "dataset_inventory.csv", "inventory_source_key": jkey({"block": ds})}
        if ds.startswith("smart"):
            c = cfg["smart_transport"]
            row["source_records"] = "derivation %s; geographic evaluation %s" % (c["derivation_rows"], c["evaluation_rows"])
            row["source_events"] = "derivation %s; geographic evaluation %s" % (c["derivation_events"], c["previously_known_evaluation_events"])
            row["eligibility_exclusion"] = "SMART derivation and external geographic validation files as released; target %s; feature set %s" % (c["target"], c["feature_key"])
            row["patient_identifier"] = "none available; exact original feature-vector groups"
            row["duplicate_protection"] = q_smart if ok_s else "SOURCE_INCONSISTENCY"
            row["config_locator"] = "datasets.smart_transport"
        elif ds == "ctg":
            c = cfg["ctg"]
            row["source_records"] = str(c["expected_source_rows"])
            row["source_events"] = str(c["expected_events"])
            row["eligibility_exclusion"] = "label %s positive %s vs negative %s; retained %s of %s; excluded predictors %s" % (
                c["label"], c["positive_values"], c["negative_values"], c["expected_retained_rows"], c["expected_source_rows"], c["excluded_predictors"])
            row["patient_identifier"] = "none available"
            row["duplicate_protection"] = q_ctg if ok_c else "SOURCE_INCONSISTENCY"
            row["config_locator"] = "datasets.ctg"
        elif ds == "arrhythmia":
            c = cfg["arrhythmia"]
            row["source_records"] = str(c["expected_source_rows"])
            row["source_events"] = str(c["expected_events"])
            row["eligibility_exclusion"] = "classes %s positive vs class %s negative; class %s excluded; retained %s of %s" % (
                c["positive_values"], c["negative_values"], c["exclude_class"], c["expected_retained_rows"], c["expected_source_rows"])
            row["patient_identifier"] = "none available"
            row["duplicate_protection"] = q_ctg if ok_c else "SOURCE_INCONSISTENCY"
            row["config_locator"] = "datasets.arrhythmia"
        else:
            c = cfg["diabetes"]
            row["source_records"] = str(c["expected_source_rows"])
            row["source_events"] = "UNAVAILABLE (not recorded in packaged inputs)"
            row["eligibility_exclusion"] = "label %s positive %s vs %s; excluded discharge_disposition_id %s; duplicate encounters: %s; representative: %s; patient cap %s (%s; target-label blind=%s)" % (
                c["label"], c["positive_values"], c["negative_values"], c["excluded_discharge_codes"], c["duplicate_encounter"],
                c["representative"], c["patient_cap"], c["cap_digest"], c["cap_is_target_label_blind"])
            row["patient_identifier"] = "%s (patient), %s (encounter)" % (c["patient_id"], c["encounter_id"])
            row["duplicate_protection"] = q_diab if ok_d else "SOURCE_INCONSISTENCY"
            row["config_locator"] = "datasets.diabetes"
            ctx.issue("UNAVAILABLE", "a7", CFG8, "datasets.diabetes", "source-file event count before eligibility not recorded in packaged inputs")
        row["config_source_path"] = CFG8
        out.append(row)
        mrows.append([DLABEL[ds], row["endpoint"], cint(ref(DX + "dataset_inventory.csv", row["inventory_source_key"], "features", r["features"])),
                      row["source_records"], cint(ref(DX + "dataset_inventory.csv", row["inventory_source_key"], "rows", r["rows"])),
                      cint(ref(DX + "dataset_inventory.csv", row["inventory_source_key"], "events", r["events"])),
                      cint(ref(DX + "dataset_inventory.csv", row["inventory_source_key"], "groups", r["groups"])),
                      cint(ref(DX + "dataset_inventory.csv", row["inventory_source_key"], "contexts", r["contexts"])),
                      row["patient_identifier"], row["units"]])
    hdr = ["dataset", "endpoint", "features", "source_records", "source_events", "analyzed_records", "events", "analysis_groups",
           "contexts", "design", "eligibility_exclusion", "patient_identifier", "duplicate_protection", "units",
           "evaluation_outcomes_previously_exposed", "inventory_source_path", "inventory_source_key", "config_source_path", "config_locator"]
    ctx.write_csv("a7_datasets.csv", hdr, out)
    ctx.write_md("a7_datasets.md", "A7. Tasks, cohorts and grouping", ["Task", "Endpoint", "Features", "Source records", "Analyzed records", "Events", "Groups", "Contexts", "Patient identifier", "Grouping unit"],
                 mrows, ["Four clinical tasks give five evaluation blocks (SMART development and SMART geographic are related parts of one study); CTG, Arrhythmia and Diabetes are not OMI validations. Records are evaluation records, not verified people, except Diabetes where one eligible encounter per patient is kept by the smallest numeric encounter_id (deterministic and label-blind, not a verified chronological first encounter).",
                         "Exact-vector groups outside Diabetes do not prove unique patients. The SMART cross-release exact-vector check found no exact-vector overlap but does not rule out all dependence. Source data are not bundled. Eligibility rules and duplicate protection: a7_datasets.csv."])
    return out


def build_a8(ctx, L):
    out = []
    cm = {}
    for r in ctx.rows(DX + "comparator_matrix.csv"):
        cm[(r["dataset"], r["family"], r["arm"], r["kind"], r["metric"])] = r

    def add(st, mslot, marm, cslot, carm, metric, kind, status, lr=None, note="", catalog=""):
        out.append({"setting": st, "method_slot": mslot, "method_arm": marm or "", "comparator_slot": cslot, "comparator_arm": carm or "",
                    "metric": metric, "kind": kind, "status": status, "analysis_version": lr["analysis_version"] if lr else "",
                    "source_path": lr["source_path"] if lr else "", "source_key": lr["source_key"] if lr else "",
                    "point": lr["point"] if lr else "", "catalog_binding": catalog, "note": note})

    for ds, tr in SETTINGS:
        st = ds + "/" + tr
        absvals = {}
        for slot in MAIN_SLOTS + A2_SLOTS:
            arm = slot_arm(slot, ds)
            for metric in PERF + POLICY:
                group = "policy_summary" if metric in POLICY else "arm_summary"
                if (ds, tr) == ("smart_transport", "half"):
                    add(st, slot, arm, "none", "", metric, "absolute", "NOT_EVALUATED", note="SMART geographic full training only")
                    continue
                if slot.startswith("a2_") and ds != "diabetes":
                    add(st, slot, "", "none", "", metric, "absolute", "NOT_APPLICABLE", note="A2 companions exist only for Diabetes")
                    continue
                if arm is None:
                    c = cm.get((ds, tr, "HIST_HGB4_BCE", "policy" if metric in POLICY else "metric", metric))
                    add(st, slot, arm, "none", "", metric, "absolute", "UNAVAILABLE", note="no SMART HGB4_BCE companion",
                        catalog="comparator_matrix:unavailable_no_companion" if c is None else "comparator_matrix:" + c["availability"])
                    continue
                if slot == "termwise_nnl1_local" and metric in POLICY:
                    add(st, slot, arm, "none", "", metric, "absolute", "UNAVAILABLE", note="NO_POLICY_COMPANION")
                    continue
                lr = L.arm(slot_version(slot), ds, tr, arm, metric, group)
                if lr is None:
                    add(st, slot, arm, "none", "", metric, "absolute", "UNAVAILABLE", note="source row absent")
                    ctx.issue("UNAVAILABLE", "a8", "", "", "%s %s %s" % (st, arm, metric))
                    continue
                vals = (lr["point"], lr["ci_lower"], lr["ci_upper"])
                alias_of = ""
                for prev_slot, pv in absvals.get(metric, []):
                    if pv == vals:
                        alias_of = prev_slot
                        break
                absvals.setdefault(metric, []).append((slot, vals))
                ck = cm.get((ds, tr, arm, "policy" if metric in POLICY else "metric", metric))
                catalog = ("comparator_matrix:" + ck["slot"]) if ck else ("v9_arm_catalog" if (ds, arm) in L.roles else "v10_v11_arm_summary")
                if alias_of:
                    status = "IDENTICAL_ALIAS"
                    note = "point and range strings identical to slot " + alias_of
                elif slot.startswith("a2_"):
                    status = "QUALIFIED_SENSITIVITY"
                    note = "Diabetes A2 calibration-sensitivity companion"
                else:
                    status = "MEASURED"
                    note = ""
                add(st, slot, arm, "none", "", metric, "absolute", status, lr, note, catalog)
        for version, cslot in CONTEXT_CANDIDATES:
            for rslot in CONTEXT_REFERENCES:
                if rslot == cslot:
                    continue
                if cslot == "free_mi" and rslot == "ridge_mi_nested":
                    continue
                for metric in PERF + POLICY:
                    for kind in (("difference", "relative") if metric == "bce" else ("difference",)):
                        cand = slot_arm(cslot, ds)
                        refa = slot_arm(rslot, ds)
                        if (ds, tr) == ("smart_transport", "half"):
                            add(st, cslot, cand, rslot, refa, metric, kind, "NOT_EVALUATED", note="SMART geographic full training only")
                            continue
                        if rslot.startswith("a2_") and ds != "diabetes":
                            add(st, cslot, cand, rslot, "", metric, kind, "NOT_APPLICABLE", note="A2 companions exist only for Diabetes")
                            continue
                        if refa is None:
                            add(st, cslot, cand, rslot, "", metric, kind, "UNAVAILABLE", note="no SMART HGB4_BCE companion")
                            continue
                        if version == "v11" and metric in POLICY:
                            add(st, cslot, cand, rslot, refa, metric, kind, "UNAVAILABLE", note="NO_POLICY_COMPANION")
                            continue
                        if metric in POLICY:
                            lr = L.get(version, "policy_contrasts", ds, tr, cand, refa, metric, kind)
                        elif kind == "difference":
                            lr = L.pair(version, ds, tr, cand, refa, metric)[0]
                        else:
                            lr = L.pair(version, ds, tr, cand, refa, metric)[1]
                        if lr is None:
                            add(st, cslot, cand, rslot, refa, metric, kind, "UNAVAILABLE", note="no existing contrast in the %s analysis matrix" % version)
                            continue
                        status = "QUALIFIED_SENSITIVITY" if "A2_" in cand + refa else "MEASURED"
                        add(st, cslot, cand, rslot, refa, metric, kind, status, lr, "", "%s:%s" % (version, lr["source_table"]))
    hdr = ["setting", "method_slot", "method_arm", "comparator_slot", "comparator_arm", "metric", "kind", "status", "analysis_version",
           "catalog_binding", "point", "source_path", "source_key", "note"]
    ctx.write_csv("a8_coverage.csv", hdr, out)
    counts = {}
    for r in out:
        k = (r["setting"], r["status"])
        counts[k] = counts.get(k, 0) + 1
    statuses = ("MEASURED", "IDENTICAL_ALIAS", "QUALIFIED_SENSITIVITY", "NOT_APPLICABLE", "UNAVAILABLE", "NOT_EVALUATED")
    mrows = [[setting_label(ds, tr)] + [str(counts.get((ds + "/" + tr, s), 0)) for s in statuses] for ds, tr in SETTINGS]
    unav = sorted(set((r["setting"], r["method_slot"], r["comparator_slot"], r["note"]) for r in out if r["status"] == "UNAVAILABLE"))
    ctx.write_md("a8_coverage.md", "A8. Coverage and availability of expected setting x method x metric x comparator slots",
                 ["Setting"] + list(statuses), mrows,
                 ["Slot counts by status. Every slot in a8_coverage.csv binds to a source row (MEASURED, IDENTICAL_ALIAS, QUALIFIED_SENSITIVITY) or states why none exists. IDENTICAL_ALIAS marks an absolute slot whose point and range strings equal those of an earlier slot in the same setting and metric (both retained).",
                  "Distinct unavailable slot reasons: " + "; ".join("%s %s vs %s: %s" % u for u in unav[:40]) + (" ..." if len(unav) > 40 else "")])
    return out


def build_b1(ctx, L):
    p = DG + "loss_context.csv"
    rows = [r for r in ctx.rows(p) if r["block"] == "arrhythmia" and r["family"] == "half"]
    fam = [r for r in ctx.rows(DG + "loss_family.csv") if r["block"] == "arrhythmia" and r["family"] == "half"][0]
    alias = {}
    for r in ctx.rows(C9 + "alias_references.csv"):
        if r["context_id"].startswith("arrhythmia/half/") and r["arm"] == "NEST_CAL_PAIRED" and r["alias_kind"] == "INHERITED_SELECTOR_CHOICE" and r["v9_profile"].startswith("EXACT_"):
            alias[r["context_id"]] = r
    contribs = []
    for r in rows:
        contribs.append(float(r["pooled_context_weight"]) * float(r["d_mean"]))
    net = math.fsum(contribs)
    expected_ctx = "arrhythmia/half/r2028/f3/h1"
    exp_contrib = 0.06360423189693312
    exp_net = 0.08148426269631484
    exp_share = 78.05707481698752
    worst_i = max(range(len(rows)), key=lambda i: contribs[i])
    out = []
    for i, r in enumerate(rows):
        a = alias.get(r["context"])
        d = float(r["d_mean"])
        row = {"context": r["context"], "comparison": r["comparison"], "repeat": r["repeat"], "fold": r["fold"], "half": r["half"],
               "n": r["n"], "n0": r["n0"], "n1": r["n1"], "candidate_bce": r["candidate_bce"], "reference_bce": r["reference_bce"],
               "d_mean": r["d_mean"], "pooled_context_weight": r["pooled_context_weight"],
               "records_positive_d": r["positive_d"], "records_negative_d": r["negative_d"], "records_zero_d": r["zero_d"],
               "inherited_scalar_alpha": a["historical_alpha"] if a else "UNAVAILABLE",
               "inherited_exact_alias": a["v9_profile"] if a else "UNAVAILABLE",
               "selector_override_present": ("True" if a["selector_override"] else "False") if a else "",
               "signed_contribution": repr(contribs[i]),
               "share_of_net_aggregate_excess_percent": repr(contribs[i] / net * 100.0),
               "direction": "favors_selected_scalar" if d > 0 else ("favors_free_mi" if d < 0 else "tie"),
               "highlight": "worst_context_selected_post_hoc_after_inspecting_loss" if i == worst_i else "",
               "source_path": p, "source_key": jkey({"comparison": r["comparison"], "context": r["context"]}),
               "alias_source_path": C9 + "alias_references.csv",
               "alias_source_key": jkey({"context_id": r["context"], "arm": "NEST_CAL_PAIRED", "alias_kind": "INHERITED_SELECTOR_CHOICE", "v9_profile": a["v9_profile"]}) if a else ""}
        if not a:
            ctx.issue("UNAVAILABLE", "b1", C9 + "alias_references.csv", r["context"], "no inherited NEST_CAL_PAIRED exact alias")
        out.append(row)
    out.sort(key=lambda x: x["context"])
    hdr = ["context", "comparison", "repeat", "fold", "half", "n", "n0", "n1", "candidate_bce", "reference_bce", "d_mean",
           "pooled_context_weight", "signed_contribution", "share_of_net_aggregate_excess_percent", "direction",
           "records_positive_d", "records_negative_d", "records_zero_d", "inherited_scalar_alpha", "inherited_exact_alias",
           "selector_override_present", "highlight", "source_path", "source_key", "alias_source_path", "alias_source_key"]
    ctx.write_csv("b1_arrhythmia_half_contexts.csv", hdr, out)
    worst = rows[worst_i]
    wc = contribs[worst_i]
    share = wc / net * 100.0
    nfree = sum(1 for r in rows if float(r["d_mean"]) < 0)
    nscal = sum(1 for r in rows if float(r["d_mean"]) > 0)
    nties = sum(1 for r in rows if float(r["d_mean"]) == 0)
    med = statistics.median(float(r["d_mean"]) for r in rows)
    wa = alias.get(worst["context"])
    candm = math.fsum(float(r["pooled_context_weight"]) * float(r["candidate_bce"]) for r in rows)
    refm = math.fsum(float(r["pooled_context_weight"]) * float(r["reference_bce"]) for r in rows)
    ctx.check("b1_context_count", "30 Arrhythmia half contexts present", "exact", len(rows), abs(len(rows) - 30), len(rows) == 30)
    ctx.check("b1_worst_context_identity", "largest signed contribution is %s" % expected_ctx, "exact", 1, 0 if worst["context"] == expected_ctx else 1,
              worst["context"] == expected_ctx, worst["context"])
    ctx.check("b1_worst_contribution", "pooled_context_weight*d_mean of worst context equals .06360423189693312",
              "abs %g" % TOL["b1_contribution"], 1, abs(wc - exp_contrib), abs(wc - exp_contrib) <= TOL["b1_contribution"], repr(wc))
    ctx.check("b1_net_vs_expected", "sum of signed contributions equals .08148426269631484", "abs %g" % TOL["b1_net"], 1,
              abs(net - exp_net), abs(net - exp_net) <= TOL["b1_net"], repr(net))
    ctx.check("b1_net_vs_loss_family", "sum of signed contributions equals loss_family contrast_D", "abs %g" % TOL["b1_net"], 1,
              abs(net - float(fam["contrast_D"])), abs(net - float(fam["contrast_D"])) <= TOL["b1_net"], fam["contrast_D"])
    ctx.check("b1_share", "worst-context share of signed net excess equals 78.05707481698752%", "abs %g pp" % TOL["b1_share_pp"], 1,
              abs(share - exp_share), abs(share - exp_share) <= TOL["b1_share_pp"], repr(share))
    ctx.check("b1_alpha", "worst context inherited alpha 1.0 with EXACT_A100", "exact", 1,
              0 if wa and wa["historical_alpha"] == "1.0" and wa["v9_profile"] == "EXACT_A100" else 1,
              bool(wa and wa["historical_alpha"] == "1.0" and wa["v9_profile"] == "EXACT_A100"))
    ctx.check("b1_sign_counts", "15 contexts favor each method, no ties", "exact", len(rows), abs(nfree - 15) + abs(nscal - 15) + nties,
              nfree == 15 and nscal == 15 and nties == 0, "favor_free=%d favor_scalar=%d ties=%d" % (nfree, nscal, nties))
    ctx.check("b1_median", "median context d_mean equals -0.0000132143138121 (reported; does not replace the mean result)",
              "abs %g" % TOL["b1_median"], 1, abs(med - (-0.0000132143138121)), abs(med - (-0.0000132143138121)) <= TOL["b1_median"], repr(med))
    ctx.check("b1_family_means", "weighted context candidate/reference BCE equal loss_family candidate_bce/reference_bce",
              "abs %g" % TOL["b1_family_mean"], 2, max(abs(candm - float(fam["candidate_bce"])), abs(refm - float(fam["reference_bce"]))),
              max(abs(candm - float(fam["candidate_bce"])), abs(refm - float(fam["reference_bce"]))) <= TOL["b1_family_mean"])
    conc = [r for r in ctx.rows(DG + "loss_concentration.csv") if r["block"] == "arrhythmia" and r["family"] == "half"]
    crow = [r for r in conc if r["scope"] == "pooled_repeats"]
    lc = DG + "loss_concentration.csv"
    lf = DG + "loss_family.csv"
    fk = jkey({"block": "arrhythmia", "comparison": fam["comparison"], "family": "half", "scope": fam["scope"]})
    ck = jkey({"block": "arrhythmia", "comparison": crow[0]["comparison"], "family": "half", "scope": "pooled_repeats", "q": crow[0]["q"]})
    summ = [
        ("contexts", str(len(rows)), "count of loss_context rows", p, jkey({"block": "arrhythmia", "family": "half"})),
        ("contexts_favoring_free_mi", str(nfree), "count d_mean < 0", p, ""),
        ("contexts_favoring_selected_scalar", str(nscal), "count d_mean > 0", p, ""),
        ("contexts_tied", str(nties), "count d_mean == 0", p, ""),
        ("median_context_d_mean", repr(med), "median of 30 context d_mean (descriptive; the prespecified result is the weighted mean)", p, ""),
        ("aggregate_free_mi_bce", fam["candidate_bce"], "copied", lf, fk),
        ("aggregate_selected_scalar_bce", fam["reference_bce"], "copied", lf, fk),
        ("aggregate_net_excess_contrast_D", fam["contrast_D"], "copied", lf, fk),
        ("aggregate_relative_percent", fam["relative_percent"], "copied", lf, fk),
        ("v9_relative_range_lower", fam["v9_ci_lower_relative"], "copied (from v9 primary)", lf, fk),
        ("v9_relative_range_upper", fam["v9_ci_upper_relative"], "copied (from v9 primary)", lf, fk),
        ("signed_net_sum_of_contributions", repr(net), "fsum(pooled_context_weight*d_mean)", p, ""),
        ("worst_context", worst["context"], "argmax signed contribution; selected post hoc after inspecting loss; a fit identity, not a patient", p, ""),
        ("worst_context_contribution", repr(wc), "pooled_context_weight*d_mean", p, jkey({"comparison": worst["comparison"], "context": worst["context"]})),
        ("worst_context_share_of_signed_net_percent", repr(share), "contribution / signed net sum * 100; not a share of positive mass, patients or harm", p, ""),
        ("remaining_contexts_contribution", repr(math.fsum(c for j, c in enumerate(contribs) if j != worst_i)), "accounting identity with original weights; not a reduced-dataset performance estimate", p, ""),
        ("worst_context_inherited_alpha", wa["historical_alpha"] if wa else "UNAVAILABLE", "copied", C9 + "alias_references.csv", jkey({"context_id": worst["context"], "arm": "NEST_CAL_PAIRED"})),
        ("worst_context_inherited_exact_alias", wa["v9_profile"] if wa else "UNAVAILABLE", "copied", C9 + "alias_references.csv", jkey({"context_id": worst["context"], "arm": "NEST_CAL_PAIRED"})),
        ("record_level_positive_excess_mass_P", crow[0]["P"], "copied; record-collapsed positive mass, own denominator", lc, ck),
        ("record_level_improvement_mass_N", crow[0]["N"], "copied; record-collapsed negative mass", lc, ck),
        ("record_level_D", crow[0]["D"], "copied; P - N", lc, ck),
    ]
    srows = [{"quantity": q, "value": v, "derivation": d, "source_path": sp, "source_key": sk} for q, v, d, sp, sk in summ]
    ctx.write_csv("b1_summary.csv", ["quantity", "value", "derivation", "source_path", "source_key"], srows)
    concrows = []
    for r in sorted(conc, key=lambda x: (x["scope"], x["repeat"], Decimal(x["q"]))):
        concrows.append({k: r[k] for k in ("scope", "repeat", "n_records", "P", "N", "D", "records_positive", "records_negative",
                                            "records_both", "q", "k", "k_fraction", "top_P", "share_denominator_P",
                                            "concentration_share", "share_status", "top_signed_D")})
        concrows[-1]["source_path"] = lc
        concrows[-1]["source_key"] = jkey({"block": "arrhythmia", "comparison": r["comparison"], "family": "half", "scope": r["scope"], "repeat": r["repeat"], "q": r["q"]})
    ctx.write_csv("b1_loss_concentration.csv", ["scope", "repeat", "n_records", "P", "N", "D", "records_positive", "records_negative",
                                                "records_both", "q", "k", "k_fraction", "top_P", "share_denominator_P",
                                                "concentration_share", "share_status", "top_signed_D", "source_path", "source_key"], concrows)
    mrows = []
    for x in out:
        sk = x["source_key"]
        mrows.append([x["context"], cnum(ref(p, sk, "candidate_bce", x["candidate_bce"]), 6), cnum(ref(p, sk, "reference_bce", x["reference_bce"]), 6),
                      cnum(ref(p, sk, "d_mean", x["d_mean"]), 6, True), cnum(ref(p, sk, "pooled_context_weight", x["pooled_context_weight"]), 6),
                      Cell(rnd(x["signed_contribution"], 6, True), [(rnd(x["signed_contribution"], 6, True), ref(p, sk, "pooled_context_weight*d_mean", x["signed_contribution"]), "computed_product_then_round_half_even_6dp_signed")]),
                      Cell(rnd(x["share_of_net_aggregate_excess_percent"], 3, True), [(rnd(x["share_of_net_aggregate_excess_percent"], 3, True), ref(p, sk, "pooled_context_weight*d_mean/sum*100", x["share_of_net_aggregate_excess_percent"]), "computed_share_then_round_half_even_3dp_signed")]),
                      Cell(x["inherited_scalar_alpha"], [(x["inherited_scalar_alpha"], ref(C9 + "alias_references.csv", x["alias_source_key"], "historical_alpha", x["inherited_scalar_alpha"]), "copied_exact")]),
                      x["inherited_exact_alias"], x["direction"], "yes (post hoc)" if x["highlight"] else ""])
    mh = ["Context (fit identity)", "FREE_MI BCE", "Selected scalar BCE", "d_mean", "Weight", "Signed contribution", "Share of net %", "Inherited alpha", "Exact alias", "Direction", "Highlighted"]
    notes = ["All 30 Arrhythmia half-training contexts (computational fit identities, not patients; overlapping fitted evaluations, not 30 cohorts). d_mean = mean FREE_MI minus selected-scalar record loss in the context; signed contribution = pooled_context_weight x d_mean; share = contribution / signed net aggregate excess (%s) x 100. Favorable contexts offset adverse ones in this signed net accounting." % rnd(repr(net), 6),
             "The highlighted context was selected for description after inspecting its loss. Its share is of signed net excess, not of positive-loss mass, patients or clinical harm; the remaining contexts' original-weight contribution is an accounting identity, not a reduced-dataset estimate. Record-level positive excess mass P = %s and improvement mass N = %s (loss_concentration.csv) use their own denominator. Contexts favoring FREE_MI / selected scalar / tied: %d / %d / %d. The near-zero median context difference does not replace the prespecified mean result." % (rnd(crow[0]["P"], 6), rnd(crow[0]["N"], 6), nfree, nscal, nties)]
    ctx.write_md("b1_arrhythmia_half_contexts.md", "B1. Arrhythmia half-training contexts: FREE_MI minus selected exact scalar", mh, mrows, notes)
    return out, srows


def build_b2(ctx):
    p = DG + "component_transfer.csv"
    named = ("arrhythmia/half/r2028/f3/h1", "arrhythmia/half/r2027/f0/h1")
    lc = {r["context"]: r for r in ctx.rows(DG + "loss_context.csv")}
    cols = ["n_train", "n_evaluation", "train_mean", "train_sd", "train_q01", "train_q99", "evaluation_mean", "evaluation_sd",
            "fraction_below_train_q01", "fraction_above_train_q99", "mean_shift_train_sd", "sd_ratio", "standardized_status"]
    out = []
    for r in ctx.rows(p):
        if r["context"] in named:
            row = {"context": r["context"], "component": r["component"]}
            for c in cols:
                row[c] = r[c]
            l = lc[r["context"]]
            row["free_minus_scalar_bce_d_mean"] = l["d_mean"]
            row["free_mi_bce"] = l["candidate_bce"]
            row["selected_scalar_bce"] = l["reference_bce"]
            row["role"] = "worst_context_selected_post_hoc" if r["context"] == named[0] else "favorable_counterexample"
            row["source_path"] = p
            row["source_key"] = jkey({"context": r["context"], "component": r["component"]})
            row["loss_source_key"] = jkey({"comparison": l["comparison"], "context": l["context"]})
            out.append(row)
    out.sort(key=lambda x: (named.index(x["context"]), x["component"]))
    exp = {("arrhythmia/half/r2028/f3/h1", "I", "train_sd"): 0.0556178874907879,
           ("arrhythmia/half/r2028/f3/h1", "I", "evaluation_sd"): 1.123020111554157,
           ("arrhythmia/half/r2028/f3/h1", "I", "sd_ratio"): 20.191707420389978,
           ("arrhythmia/half/r2027/f0/h1", "I", "sd_ratio"): 4.333956369722248,
           ("arrhythmia/half/r2027/f0/h1", "I", "free_minus_scalar_bce_d_mean"): -0.07206435376782531}
    idx = {(r["context"], r["component"]): r for r in out}
    bad = []
    for (c, comp, col), v in exp.items():
        got = idx.get((c, comp), {}).get(col)
        if got is None or float(got) != v:
            bad.append((c, comp, col, got, v))
    ctx.check("b2_component_transfer_values", "named component-transfer and loss values equal the contract values (float equality of source strings)",
              "exact float equality", len(exp), len(bad), not bad, "; ".join(map(str, bad)))
    hdr = ["context", "role", "component"] + cols + ["free_mi_bce", "selected_scalar_bce", "free_minus_scalar_bce_d_mean", "source_path", "source_key", "loss_source_key"]
    ctx.write_csv("b2_component_transfer.csv", hdr, out)
    mrows = []
    for r in out:
        sk = r["source_key"]
        mrows.append([r["context"], r["role"], r["component"], cnum(ref(p, sk, "train_sd", r["train_sd"]), 6),
                      cnum(ref(p, sk, "evaluation_sd", r["evaluation_sd"]), 6), cnum(ref(p, sk, "sd_ratio", r["sd_ratio"]), 3),
                      cnum(ref(p, sk, "fraction_above_train_q99", r["fraction_above_train_q99"]), 4),
                      cnum(ref(DG + "loss_context.csv", r["loss_source_key"], "d_mean", r["free_minus_scalar_bce_d_mean"]), 6, True)])
    ctx.write_md("b2_component_transfer.md", "B2. Component-scale transfer in two named Arrhythmia half contexts",
                 ["Context", "Role", "Component", "OOF (training) SD", "Final-parent evaluation SD", "SD ratio", "Fraction above training q99", "FREE_MI - scalar BCE"],
                 mrows, ["M = main component (parent intercept included), I = pair-interaction component, z = parent logit. The training SD is computed on the head's OOF fitting inputs; the evaluation SD on final-parent evaluation inputs. The ratio combines different upstream fitted models and different record sets, and its large value partly reflects a small denominator; it is not a validated causal mechanism, a covariate-shift test or an acceptance threshold. The favorable counterexample has a ratio of 4.334 with lower FREE_MI loss."],
                 label_cols=3)
    cp = DX + "coefficient_summary.csv"
    coef = []
    for r in ctx.rows(cp):
        if r["profile"] == "FREE_MI":
            row = {"dataset": r["block"], "training": r["training"], "scale": r["scale"], "term": r["term"]}
            for c in ("n", "mean", "median", "minimum", "maximum", "q25", "q75", "negative", "zero", "positive"):
                row[c] = r[c]
            row["original_source_table"] = r["source_table"]
            row["source_path"] = cp
            row["source_key"] = jkey({"block": r["block"], "training": r["training"], "profile": "FREE_MI", "scale": r["scale"], "term": r["term"]})
            coef.append(row)
    coef.sort(key=lambda x: (DATASETS.index(x["dataset"]), x["training"], x["scale"], x["term"]))
    ctx.write_csv("b2_coefficient_summary.csv", ["dataset", "training", "scale", "term", "n", "mean", "median", "minimum", "maximum",
                                                 "q25", "q75", "negative", "zero", "positive", "original_source_table", "source_path", "source_key"], coef)
    mrows = []
    for r in coef:
        sk = r["source_key"]
        mrows.append([setting_label(r["dataset"], r["training"]), r["scale"], r["term"], cint(ref(cp, sk, "n", r["n"])),
                      cnum(ref(cp, sk, "median", r["median"]), 4, True), cnum(ref(cp, sk, "minimum", r["minimum"]), 4, True),
                      cnum(ref(cp, sk, "maximum", r["maximum"]), 4, True), cint(ref(cp, sk, "negative", r["negative"])),
                      cint(ref(cp, sk, "positive", r["positive"]))])
    ctx.write_md("b2_coefficient_summary.md", "B2. FREE_MI coefficient summaries by setting (existing v9 coefficient summary)",
                 ["Setting", "Scale", "Term", "Contexts", "Median", "Min", "Max", "Negative", "Positive"], mrows,
                 ["Raw coefficients act on raw M and I; standardized coefficients act on fitting-subset-centered, population-RMS-scaled coordinates (beta_j = theta_j / s_j; b = theta_0 - sum_j theta_j mu_j / s_j). A large raw pair coefficient and a moderate standardized coefficient can both hold. Counts of negative/positive coefficients are over fitted contexts."],
                 label_cols=3)
    ep = DG + "confident_errors.csv"
    errs = []
    for r in ctx.rows(ep):
        row = {k: r[k] for k in ("context", "block", "family", "repeat", "fold", "half", "arm", "tau", "n", "n_class0", "n_class1",
                                 "confident_errors_class0", "confident_errors_class1", "confident_errors_total", "rate_all_records",
                                 "rate_class0", "rate_class1", "class0_status", "class1_status")}
        row["source_path"] = ep
        row["source_key"] = jkey({"context": r["context"], "arm": r["arm"], "tau": r["tau"]})
        errs.append(row)
    errs.sort(key=lambda x: (DATASETS.index(x["block"]), x["context"], x["arm"], Decimal(x["tau"])))
    ctx.write_csv("b2_confident_errors.csv", ["context", "block", "family", "repeat", "fold", "half", "arm", "tau", "n", "n_class0",
                                              "n_class1", "confident_errors_class0", "confident_errors_class1", "confident_errors_total",
                                              "rate_all_records", "rate_class0", "rate_class1", "class0_status", "class1_status",
                                              "source_path", "source_key"], errs)
    mrows = []
    for r in errs:
        if r["context"] in named:
            sk = r["source_key"]
            mrows.append([r["context"], r["arm"], r["tau"], cint(ref(ep, sk, "n", r["n"])), cint(ref(ep, sk, "confident_errors_class0", r["confident_errors_class0"])),
                          cint(ref(ep, sk, "confident_errors_class1", r["confident_errors_class1"])), cint(ref(ep, sk, "confident_errors_total", r["confident_errors_total"]))])
    ctx.write_md("b2_confident_errors.md", "B2. Confidently wrong predictions in the two named Arrhythmia half contexts (aggregate counts)",
                 ["Context", "Arm", "tau", "Evaluation records", "Class-0 errors (p>=tau)", "Class-1 errors (p<=1-tau)", "Total"], mrows,
                 ["Confident error: y=0 with p>=tau or y=1 with p<=1-tau, at frozen diagnostic levels tau .90 and .99; these are not the clinical operating cutoff. Counts are aggregates per fitted context; no individual probabilities or labels are released. All 183 contexts x 2 arms x 2 levels: b2_confident_errors.csv. These are mathematical loss summaries, not patient-harm claims."],
                 label_cols=3)
    defs = [
        ("record_loss", "Record loss `ell(y,p) = -y*log(p*) - (1-y)*log1p(-p*)`, `p* = clip(p, 1e-15, 1-1e-15)`; paired difference `d = ell(FREE_MI) - ell(selected exact scalar)` with hard binary outcomes. Positive d is excess free-head loss."),
        ("context_weight", "Context weight `w_c = 1/(R*F*H)`; overall contrast `D = sum_c w_c * sum_i(d_ci)/n_c`."),
        ("concentration", "Concentration: `P_i`, `N_i` are weighted positive and negative loss-difference masses collapsed to each canonical record"),
        ("component_bins", "Component descriptions use training OOF location and scale only; evaluation standardized bins `[-inf,-4,-2,-1,0,1,2,4,inf]`, left-inclusive except the final bin."),
        ("confident_error", "Confident errors at tau 0.90 and 0.99: `y=0, p>=tau` or `y=1, p<=1-tau`."),
        ("descriptive_scope", "These are descriptions of existing outputs. They compare different fitted scoring systems and samples and do not identify a causal mechanism."),
        ("components", "Parent score `z` (native EBM logit) and its pair-interaction component `I`. Main component `M = z - I`; the parent intercept is included in `M`."),
        ("standardization", "Standardization: centered by the training mean and divided by the training root-mean-square deviation (denominator n). Standardized-to-raw conversion: slope `beta_j = theta_j / s_j`; intercept `b = theta_0 - sum_j(theta_j * mu_j / s_j)`."),
    ]
    drows = []
    for term, q in defs:
        ok = ctx.quote(MDET, q, "definition " + term)
        drows.append({"term": term, "definition": q, "source_path": MDET, "verification": "substring_present" if ok else "SOURCE_INCONSISTENCY"})
    ctx.write_csv("b2_definitions.csv", ["term", "definition", "source_path", "verification"], drows)
    ctx.write_md("b2_definitions.md", "B. Diagnostic definitions (copied from METHOD_DETAILS.md)", ["Term", "Definition"],
                 [[d["term"], d["definition"]] for d in drows], ["Each definition is an exact substring of " + MDET + "."])
    return out, coef, errs, drows


def build_b3(ctx, L):
    p = T11 + "fit_summary.csv"
    fin = [r for r in ctx.rows(p) if r["role"] == "final"]
    cov = {r["context_id"]: r for r in ctx.rows(T11 + "context_coverage.csv")}
    amend = {r["context_id"]: r for r in ctx.rows(R11 + "amendment_exports.csv")}
    out = []
    mism = []
    for r in fin:
        c = cov.get(r["context_id"])
        if c is None or c["selected_k"] != r["k"] or c["final_n_active"] != r["n_active"] or c["final_terms"] != r["terms"]:
            mism.append(r["context_id"])
        if c and c["admitted_f1"] == "True":
            adm = "original_v11_f1"
        elif r["context_id"] in amend and amend[r["context_id"]]["admitted"] == "True":
            adm = "v11_r1_amendment"
        else:
            adm = "UNAVAILABLE"
            ctx.issue("UNAVAILABLE", "b3", R11 + "amendment_exports.csv", r["context_id"], "admission record absent")
        out.append({"context_id": r["context_id"], "dataset": r["block"], "training": r["family"], "repeat": r["repeat"], "fold": r["fold"],
                    "half": r["half"], "available_native_terms": r["terms"], "exactly_constant_terms": r["n_constant"],
                    "active_positive_weights": r["n_active"], "zero_weights": str(int(r["terms"]) - int(r["n_active"])),
                    "selected_path_index_k": r["k"], "selected_ratio_tau": r["tau"], "lambda": r["lambda"], "lambda_max": r["lambda_max"],
                    "final_kind": r["kind"], "final_status": r["status"], "admission": adm,
                    "loss_reference": "setting-level: %s primary.csv TERMWISE_NNL1_LOCAL vs EXACT_%s and vs RIDGE_MI_NESTED (%s/%s)" % (V11T, sel(r["block"]), r["block"], r["family"]),
                    "source_path": p, "source_key": jkey({"context_id": r["context_id"], "role": "final"})})
    out.sort(key=lambda x: (DATASETS.index(x["dataset"]), x["training"], x["context_id"]))
    ctx.check("b3_final_rows", "183 accepted final termwise heads in fit_summary (role=final, status=ACCEPTED)", "exact", len(fin),
              abs(len(fin) - 183) + sum(1 for r in fin if r["status"] != "ACCEPTED"), len(fin) == 183 and all(r["status"] == "ACCEPTED" for r in fin))
    ctx.check("b3_fit_summary_matches_context_coverage", "final fit_summary k/n_active/terms equal context_coverage selected_k/final_n_active/final_terms",
              "exact", len(fin), len(mism), not mism, "; ".join(mism[:5]))
    hdr = ["context_id", "dataset", "training", "repeat", "fold", "half", "available_native_terms", "exactly_constant_terms",
           "active_positive_weights", "zero_weights", "selected_path_index_k", "selected_ratio_tau", "lambda", "lambda_max",
           "final_kind", "final_status", "admission", "loss_reference", "source_path", "source_key"]
    ctx.write_csv("b3_sparsity_contexts.csv", hdr, out)
    expected = {("smart_transport", "full"): (47, 124, 45, 53), ("smart_development", "full"): (40, 124, 21, 49),
                ("ctg", "full"): (20, 71, 18, 25), ("arrhythmia", "full"): (10, 329, 4, 20), ("diabetes", "full"): (5, 97, 4, 6)}
    srows = []
    mrows = []
    bad = []

    def med(vals):
        m = statistics.median(vals)
        return str(int(m)) if float(m).is_integer() else repr(float(m))

    for ds, tr in SETTINGS:
        g = [r for r in out if r["dataset"] == ds and r["training"] == tr]
        row = {"dataset": ds, "training": tr}
        if not g:
            row["availability"] = "NOT_EVALUATED"
            srows.append(row)
            continue
        act = [int(r["active_positive_weights"]) for r in g]
        terms = [int(r["available_native_terms"]) for r in g]
        const = [int(r["exactly_constant_terms"]) for r in g]
        zero = [int(r["zero_weights"]) for r in g]
        ks = [int(r["selected_path_index_k"]) for r in g]
        row.update({"availability": "MEASURED", "contexts": str(len(g)), "median_active_positive_weights": med(act),
                    "min_active": str(min(act)), "max_active": str(max(act)), "median_available_native_terms": med(terms),
                    "min_terms": str(min(terms)), "max_terms": str(max(terms)), "median_exactly_constant_terms": med(const),
                    "min_constant": str(min(const)), "max_constant": str(max(const)), "median_zero_weights": med(zero),
                    "min_path_index_k": str(min(ks)), "max_path_index_k": str(max(ks)),
                    "codex_reported_median": "True" if (ds, tr) in expected else "False"})
        if (ds, tr) in expected:
            e = expected[(ds, tr)]
            got = (statistics.median(act), statistics.median(terms), min(act), max(act))
            if tuple(float(x) for x in got) != tuple(float(x) for x in e):
                bad.append((ds, tr, got, e))
        a, rr = L.pair("v11", ds, tr, "TERMWISE_NNL1_LOCAL", "EXACT_" + sel(ds), "bce")
        a2, rr2 = L.pair("v11", ds, tr, "TERMWISE_NNL1_LOCAL", "RIDGE_MI_NESTED", "bce")
        row["termwise_bce"] = a["candidate_mean"]
        row["selected_scalar_bce"] = a["reference_mean"]
        row["rel_vs_selected_scalar_percent"] = rr["point"]
        row["rel_vs_selected_scalar_ci_lower"] = rr["ci_lower"]
        row["rel_vs_selected_scalar_ci_upper"] = rr["ci_upper"]
        row["ridge_bce"] = a2["reference_mean"]
        row["rel_vs_ridge_percent"] = rr2["point"]
        row["rel_vs_ridge_ci_lower"] = rr2["ci_lower"]
        row["rel_vs_ridge_ci_upper"] = rr2["ci_upper"]
        row["loss_source_path"] = rr["source_path"]
        row["loss_source_key_selected_scalar"] = rr["source_key"]
        row["loss_source_key_ridge"] = rr2["source_key"]
        row["numerical_qualification"] = rr["numerical_qualification"]
        srows.append(row)
        sk = jkey({"block": ds, "family": tr, "role": "final"})
        mrows.append([setting_label(ds, tr), str(len(g)),
                      Cell(row["median_active_positive_weights"], [(row["median_active_positive_weights"], ref(p, sk, "median(n_active)", row["median_active_positive_weights"]), "median_over_contexts_of_existing_counts")]),
                      Cell(row["median_available_native_terms"], [(row["median_available_native_terms"], ref(p, sk, "median(terms)", row["median_available_native_terms"]), "median_over_contexts_of_existing_counts")]),
                      Cell("%s-%s" % (row["min_active"], row["max_active"]), [(row["min_active"], ref(p, sk, "min(n_active)", row["min_active"]), "min_over_contexts"), (row["max_active"], ref(p, sk, "max(n_active)", row["max_active"]), "max_over_contexts")]),
                      Cell("%s-%s" % (row["min_constant"], row["max_constant"]), [(row["min_constant"], ref(p, sk, "min(n_constant)", row["min_constant"]), "min_over_contexts"), (row["max_constant"], ref(p, sk, "max(n_constant)", row["max_constant"]), "max_over_contexts")]),
                      Cell("%s-%s" % (row["min_path_index_k"], row["max_path_index_k"]), [(row["min_path_index_k"], ref(p, sk, "min(k)", row["min_path_index_k"]), "min_over_contexts"), (row["max_path_index_k"], ref(p, sk, "max(k)", row["max_path_index_k"]), "max_over_contexts")]),
                      cnum(lref(a, "candidate_mean"), 6),
                      crange(lref(rr, "point"), lref(rr, "ci_lower"), lref(rr, "ci_upper"), REL_PLACES, True),
                      crange(lref(rr2, "point"), lref(rr2, "ci_lower"), lref(rr2, "ci_upper"), REL_PLACES, True)])
    ctx.check("b3_reported_full_medians", "full-training median active/terms and active ranges equal 47/124 (45-53), 40/124 (21-49), 20/71 (18-25), 10/329 (4-20), 5/97 (4-6)",
              "exact", len(expected), len(bad), not bad, "; ".join(map(str, bad)))
    pair_bad = []
    for ds, v in (("arrhythmia", "+24.163"), ("diabetes", "+0.967")):
        r = [x for x in srows if x["dataset"] == ds and x["training"] == "full"][0]
        if rnd(r["rel_vs_selected_scalar_percent"], 3, True) != v:
            pair_bad.append((ds, r["rel_vs_selected_scalar_percent"], v))
    ctx.check("b3_paired_loss_contrasts", "full Arrhythmia and Diabetes termwise-vs-selected-scalar relative BCE round to +24.163% and +0.967%",
              "rounding to 3 dp", 2, len(pair_bad), not pair_bad, "; ".join(map(str, pair_bad)))
    hdr = ["dataset", "training", "availability", "contexts", "median_active_positive_weights", "min_active", "max_active",
           "median_available_native_terms", "min_terms", "max_terms", "median_exactly_constant_terms", "min_constant", "max_constant",
           "median_zero_weights", "min_path_index_k", "max_path_index_k", "codex_reported_median", "termwise_bce", "selected_scalar_bce",
           "rel_vs_selected_scalar_percent", "rel_vs_selected_scalar_ci_lower", "rel_vs_selected_scalar_ci_upper", "ridge_bce",
           "rel_vs_ridge_percent", "rel_vs_ridge_ci_lower", "rel_vs_ridge_ci_upper", "numerical_qualification", "loss_source_path",
           "loss_source_key_selected_scalar", "loss_source_key_ridge"]
    ctx.write_csv("b3_sparsity_settings.csv", hdr, srows)
    mh = ["Setting", "Contexts", "Median active", "Median terms", "Active range", "Constant terms (range)", "Path index k (range)", "Termwise BCE", "vs selected scalar % [range]", "vs ridge % [range]"]
    q1 = "median active term counts are 47 of 124 in SMART geographic, 40 of 124 in SMART development full training, 20 of 71 in CTG full training, 10 of 329 in Arrhythmia full training and 5 of 97 in Diabetes full training."
    q2 = "These counts describe fitted term weights, not distinct biological features, measured latency or validated interpretability."
    ok1 = ctx.quote(V11_CODEX, q1, "v11 sparsity medians")
    ok2 = ctx.quote(V11_CODEX, q2, "v11 sparsity scope")
    ctx.check("b3_codex_sparsity_quote", "Codex v11 sparsity sentences present verbatim in CODEX_ANALYSIS.md", "exact substring", 2,
              (0 if ok1 else 1) + (0 if ok2 else 1), ok1 and ok2)
    notes = ["Active = positive fitted term weight as recorded by the producer (fit_summary n_active, role=final), excluding the fresh intercept; coefficient arrays were not read here. Codex (v11 CODEX_ANALYSIS.md): \"" + q2 + "\" The denominator is all native main and pair terms, including exactly constant columns fixed at zero; it is not the number of distinct original features or total learned parameters.",
             "Full-training medians match the Codex-reported values; half-training medians use the same definition but are packaging summaries not stated in the Codex report. Counts have no uncertainty and no trend or correlation is implied. These describe retained-term sparsity alongside predictive loss; they do not establish runtime, memory, file-size, usability or biological feature selection, and the prespecified adverse BCE result remains adverse.",
             "SMART geographic has no half-training setting."]
    ctx.write_md("b3_sparsity_settings.md", "B3. Termwise retained-term sparsity alongside predictive loss", mh, mrows, notes)
    ctx.write_tex("b3_sparsity_settings.tex", "Termwise retained-term counts (strictly positive weights) and the existing relative BCE contrasts (termwise minus reference).",
                  "tab:v12_b3_sparsity", ["Setting", "Ctx", "Med. active", "Med. terms", "Active range", "Const. range", "k range", "Termwise BCE", "vs sel. scalar %", "vs ridge %"],
                  mrows, "lrrrrrrrrr",
                  notes=["Terms include exactly constant columns fixed at zero; counts are not distinct features. Ranges for % are existing conditional group-reweighting ranges. Half-training medians are packaging summaries under the same definition."])
    mc = []
    for r in out:
        sk = r["source_key"]
        mc.append([r["context_id"], cint(ref(p, sk, "terms", r["available_native_terms"])), cint(ref(p, sk, "n_constant", r["exactly_constant_terms"])),
                   cint(ref(p, sk, "n_active", r["active_positive_weights"])),
                   Cell(r["zero_weights"], [(r["zero_weights"], ref(p, sk, "terms-n_active", r["zero_weights"]), "terms_minus_n_active")]),
                   cint(ref(p, sk, "k", r["selected_path_index_k"])), cnum(ref(p, sk, "tau", r["selected_ratio_tau"]), 6), r["admission"]])
    ctx.write_md("b3_sparsity_contexts.md", "B3. Termwise sparsity for all 183 primary contexts",
                 ["Context", "Native terms", "Constant terms", "Active weights", "Zero weights", "Path index k", "Ratio tau", "Admission"], mc,
                 ["Accepted final heads (fit_summary role=final). Zero weights = native terms - active weights (includes constant columns). Nine contexts were admitted through the V11-R1 reference repair with unchanged heads."])
    return out, srows


def verify_map(ctx):
    bad = 0
    n = 0
    for m in ctx.smap:
        t = m["transformation"]
        if t.startswith("round_half_even_") or t.startswith("computed_"):
            if t.startswith("computed_product"):
                places, signed = 6, True
            elif t.startswith("computed_share"):
                places, signed = 3, True
            else:
                spec = t[len("round_half_even_"):]
                places = int(spec.split("dp")[0])
                signed = spec.endswith("_signed")
            n += 1
            if rnd(m["source_value"], places, signed) != m["displayed_value"]:
                bad += 1
        elif t == "copied_exact":
            n += 1
            if m["source_value"] != m["displayed_value"]:
                bad += 1
    ctx.check("display_rounding", "every displayed numeric cell equals the documented rounding (or exact copy) of its source value",
              "exact string", n, bad, bad == 0)


def notes_md(ctx, L):
    lines = ["# V12 evidence tables: packaging notes", "",
             "Generated by `scripts/release_v12/tables.py` from copied aggregate tables only. Mechanical packaging: copying, sorting, exact-decimal rounding and the contract-defined arithmetic checks. No interpretation.", "",
             "## Operation counts", "",
             "| Operation | Count |", "|---|---|",
             "| Model fits | 0 |", "| Optimizer calls | 0 |", "| Inference calls | 0 |", "| Model/checkpoint loads | 0 |",
             "| Evaluation-row reads | 0 |", "| Resampling/bootstrap draws | 0 |", "| New statistics, endpoints, thresholds or subgroups | 0 |", "",
             "Basis: the module imports only the standard-library modules csv, io, json, math, statistics and decimal; it reads only the %d files in `INPUTS` through the supplied mapping (%d CSV, %d JSON, %d Markdown; none is a parquet, npy, pickle, joblib or model file). Files actually read this run: %d." % (
                 len(INPUTS), sum(1 for i in INPUTS if i.endswith(".csv")), sum(1 for i in INPUTS if i.endswith(".json")),
                 sum(1 for i in INPUTS if i.endswith(".md")), len(ctx.reads)), "",
             "Arithmetic performed: candidate/reference reconstruction checks, half-minus-full identity checks, alpha-count sums, B1 signed contributions (pooled_context_weight x d_mean), their sum and shares, the B1 median and weighted means as checks, and B3 medians/min/max of existing per-context counts. Ranges are only ever copied.", "",
             "## Tables", "", "| File | Format | Rows | Columns |", "|---|---|---|---|"]
    for name in sorted(ctx.dims):
        d = ctx.dims[name]
        lines.append("| %s | %s | %d | %d |" % (name, d["format"], d["rows"], d["columns"]))
    lines += ["", "Every CSV's unique composite key is declared in `TABLE_KEYS` in the module and checked at write time.", "",
              "## Source files", ""]
    for i in INPUTS:
        lines.append("- `%s`%s" % (i, "" if i in ctx.reads else " (declared, not read)"))
    lines += ["", "## evidence_long.csv scope", "",
              "Rows from v9, v10 and v11 `arm_summary`, `contrasts`, `relative_bce`, `primary`, `half_minus_full`, `policy_summary`, `policy_contrasts` (v11 has no policy tables) and the native-logit `eta_summary` sensitivities (v10 uses the complete eta alias supplement). Primary rows are taken from `primary.csv`; their identical rows in `contrasts.csv`/`relative_bce.csv` were verified equal and are not duplicated.",
              "", "v9 rows are limited to the roles %s and to arm rows for arms appearing in those contrasts or in the A1 slots. Excluded v9 rows remain unchanged in the byte-copied source tables:" % ", ".join(V9_ROLES), ""]
    for (t, role), c in sorted(L.excluded.items()):
        lines.append("- %s / %s: %d rows" % (t, role, c))
    lines += ["", "Range label code `%s` = \"%s\"." % (STD_LABEL_CODE, STD_LABEL), "",
              "Canonical source for absolute values in displays: HIST_*, EXACT_*, CLIPPED_*, A2_* and FREE_MI from v9; RIDGE_MI_NESTED from v10; TERMWISE_NNL1_LOCAL from v11. The same arms in later analysis tables are retained in evidence_long and cross-checked (below).",
              "", "## Display rounding", "",
              "Displayed values are `Decimal(source_string).quantize(10^-k, ROUND_HALF_EVEN)` of the exact source string; differences carry an explicit `+` when positive. k: BCE, Brier and absolute BCE differences 6; AP, AUROC, standardized pAUC and policy rates 4; relative percentages and percentage points 3; B2 SD ratio 3; B3 tau 6. Integers are copied. A displayed `-0.0000` (or similar) is the faithful rounding of a negative source value smaller in magnitude than the display precision; `0.0000` without sign is a non-negative value. Every displayed cell is listed in `table_source_map.csv` and re-verified (check `display_rounding`).",
              "", "## Declared tolerances (fixed before running)", "", "| Name | Value |", "|---|---|"]
    for k in sorted(TOL):
        lines.append("| %s | %g |" % (k, TOL[k]))
    lines += ["", "Justification: source values are stored with about 16 significant digits, so rounding error per stored value is at most about 5e-17 for BCE-scale numbers and 5e-15 for percentages; the tolerances exceed these by at least two orders of magnitude while remaining far below any displayed digit.", "",
              "## Checks", "", "| Check | Tolerance | Compared | Max discrepancy | Outcome | Detail |", "|---|---|---|---|---|---|"]
    for c in ctx.checks:
        lines.append("| %s | %s | %s | %s | %s | %s |" % (c["check_id"], c["tolerance"], c["n_compared"], c["max_discrepancy"], c["outcome"], c["detail"].replace("|", "/")))
    lines += ["", "## UNAVAILABLE / NOT_EVALUATED / NOT_APPLICABLE / SOURCE_INCONSISTENCY items", "",
              "- NOT_EVALUATED: SMART geographic half training (all slots, A1-A3, A5, A6, A8, B3). Not zero, not copied from development.",
              "- UNAVAILABLE: SMART (geographic and development) raw-BCE-selected HGB (HGB4_BCE) companion; comparator_matrix marks `unavailable_no_companion`.",
              "- UNAVAILABLE (NO_POLICY_COMPANION): TERMWISE_NNL1_LOCAL policy metrics and policy contrasts; the v11 analysis includes no threshold or policy analysis.",
              "- NOT_APPLICABLE: A2 calibration-sensitivity slots outside Diabetes.",
              "- UNAVAILABLE: per-context termwise loss (no context-level termwise metrics in the packaged inputs); B3 context rows reference the setting-level primary contrast instead.",
              "- UNAVAILABLE: a magnitude audit of the positive termwise weights cannot be repeated from the packaged inputs (coefficient arrays are not packaged); B3 uses the recorded n_active counts.",
              "- UNAVAILABLE: threshold rule text for historical SMART development controls (HIST_ADD_F/HIST_HGB4_F) is not restated in the packaged inputs; per-context cutoffs exist in the historical prediction references.", ""]
    for i, it in enumerate(ctx.issues):
        lines.append("- %s [%s] %s %s: %s" % (it["status"], it["table"], it["source_path"], it["source_key"], it["detail"]))
    lines += ["", "## Interpretation boundaries carried into table notes", "",
              "Context IDs are computational fit identities, not patients. Counts in A4 are fitted contexts. The B1 highlighted context was selected post hoc after inspecting its loss; its share is of signed net excess, not of positive mass, patients or harm. B2 ratios are descriptive and not a validated mechanism or acceptance threshold. B3 counts describe retained-term sparsity alongside loss and do not establish runtime, memory, usability or biological feature selection.", ""]
    return "\n".join(lines)


def build(root, inputs, out):
    for i in INPUTS:
        if i not in inputs:
            raise KeyError("missing input: " + i)
    ctx = Ctx(inputs, out)
    ctx.tdir.mkdir(parents=True, exist_ok=True)
    L = build_long(ctx)
    cross_checks(ctx, L)
    build_a1(ctx, L)
    build_a2(ctx, L)
    build_a3(ctx, L)
    build_a4(ctx)
    build_a5(ctx, L)
    build_a6(ctx, L)
    build_a7(ctx)
    build_a8(ctx, L)
    build_b1(ctx, L)
    build_b2(ctx)
    build_b3(ctx, L)
    verify_map(ctx)
    smap = sorted(ctx.smap, key=lambda m: (m["output"], m["item"]))
    ctx.write_csv("table_source_map.csv", ["output", "item", "source_path", "source_key", "source_column", "source_value",
                                           "displayed_value", "transformation"], smap)
    issues = [dict(it, issue_id="I%03d" % (i + 1)) for i, it in enumerate(ctx.issues)]
    ctx.write_csv("availability_issues.csv", ["issue_id", "status", "table", "source_path", "source_key", "detail"], issues)
    ids = [c["check_id"] for c in ctx.checks] + ["key_unique:checks.csv"]
    ndup = len(ids) - len(set(ids))
    ctx.check("key_unique:checks.csv", "composite key ['check_id'] unique", "exact", len(ids), ndup, ndup == 0)
    ctx.write_csv("checks.csv", ["check_id", "description", "tolerance", "n_compared", "max_discrepancy", "outcome", "detail"], list(ctx.checks), self_check=False)
    ctx.dims["TABLES_NOTES.md"] = {"format": "markdown", "rows": 0, "columns": 0}
    ctx.write("TABLES_NOTES.md", notes_md(ctx, L))
    cov = {"generator": "scripts/release_v12/tables.py", "tables": {k: ctx.dims[k] for k in sorted(ctx.dims)},
           "checks": {c["check_id"]: c["outcome"] for c in ctx.checks},
           "inputs_declared": len(INPUTS), "inputs_read": len(ctx.reads), "source_map_entries": len(smap)}
    ctx.write("table_coverage.json", json.dumps(cov, indent=2, sort_keys=True) + "\n")
    outputs = sorted(set(ctx.outputs))
    notes = ["%s %s" % (c["check_id"], c["outcome"]) for c in ctx.checks if c["outcome"] != "PASS"]
    notes += ["%s %s: %s" % (it["status"], it["table"], it["detail"]) for it in ctx.issues]
    return {"outputs": outputs, "source_map": smap, "notes": notes}
