from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import numpy as np

from . import common as C

SEAL_CODE = ("src/ecg_termwise_v11/seal.py",)


def _csv(path, rows, cols):
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})
    path.write_text(buf.getvalue())


def _ledger():
    out = []
    if C.LEDGER.exists():
        for x in C.LEDGER.read_text().splitlines():
            if x.strip():
                out.append(json.loads(x))
    return out


def tables():
    plan = C.read(C.INTAKE / "plan.json")
    F1 = C.read(C.FREEZE / "F1.json") if (C.FREEZE / "F1.json").exists() else {"admitted": {}, "ledger": []}
    led = _ledger()
    cov, sel_rows, fit_rows, ref_rows, pred_rows, src_rows, fail_rows, ident_rows, ext_rows, cost_rows = \
        [], [], [], [], [], [], [], [], [], []
    for r in plan["contexts"]:
        c = r["context_id"]
        e = C.read(C.INTAKE / "context_sources" / f"{C.slug(c)}.json")
        cd = C.ctx_dir(c)
        p = c.split("/")
        base = {"context_id": c, "block": e["block"], "family": e["lane"], "repeat": e["repeat"], "fold": e["fold"],
                "half": e["half"]}
        res = C.read(cd / "context_result.json") if (cd / "context_result.json").exists() else {"status": "NOT_RUN"}
        side = C.read(cd / "export/sidecar.json") if (cd / "export/sidecar.json").exists() else None
        fin = C.read(cd / "final.json") if (cd / "final.json").exists() else None
        sel = C.read(cd / "selection.json") if (cd / "selection.json").exists() else None
        rl = C.read(cd / "export/reload_check.json") if (cd / "export/reload_check.json").exists() else None
        cov.append({**base, "status": res["status"], "admitted_f1": c in F1["admitted"], "exported": side is not None,
                    "selected_k": sel["selected_k"] if sel else None, "final_kind": fin["kind"] if fin else None,
                    "final_n_active": fin["n_active"] if fin else None, "final_terms": fin["terms"] if fin else None,
                    "reference_disagreement": res.get("reference_disagreement"),
                    "implementation_dependence_final": side.get("implementation_dependence") if side else None,
                    "reload_status": rl["status"] if rl else None,
                    "failure_category": (res.get("failure") or {}).get("category"),
                    "n_train": e["n_train"], "n_eval": e["n_eval"]})
        if res.get("failure"):
            fail_rows.append({**base, "category": res["failure"].get("category"),
                              "identity": res["failure"].get("identity"),
                              "detail": str(res["failure"].get("error", ""))[:300]})
        if sel:
            for k in range(33):
                sel_rows.append({**base, "k": k, "tau": 10.0 ** (-k / 8.0), "pooled_held_loss": repr(sel["pooled"][k]),
                                 "fold0_sum": repr(sel["fold_sums"][0][k]), "fold1_sum": repr(sel["fold_sums"][1][k]),
                                 "fold2_sum": repr(sel["fold_sums"][2][k]), "fold_counts": json.dumps(sel["fold_counts"]),
                                 "in_tie_set": k in sel["tie_set"], "selected": k == sel["selected_k"]})
        for j in range(3):
            pj = cd / "fits" / f"c{j}" / "path.json"
            if not pj.exists():
                continue
            path = C.read(pj)
            for k in range(33):
                d = cd / "fits" / f"c{j}" / f"k{k:02d}"
                row = {**base, "role": f"clone_c{j}", "k": k, "tau": 10.0 ** (-k / 8.0),
                       "lambda_max": repr(path["lambda_max"]), "lambda": repr(path["lambdas"][k]),
                       "n_fit": path["n_fit"], "terms": path["terms"], "n_constant": len(path["constant_indices"])}
                if (d / "alias.json").exists():
                    a = C.read(d / "alias.json")
                    row.update({"kind": "ANALYTIC_ALIAS", "status": "ACCEPTED" if a["kkt_pass"] else "FAILED",
                                "kkt_max": a["kkt"]["max_violation"], "n_active": 0, "optimizer_starts": 0})
                elif (d / "completion.json").exists():
                    cp = C.read(d / "completion.json")
                    rec = C.read(d / cp["attempt"] / "receipt.json")
                    o = rec["outputs"]
                    row.update({"kind": "FIT", "status": "ACCEPTED", "attempt": cp["attempt"],
                                "attempts_used": len(list(d.glob("attempt_*"))), "kkt_max": o["kkt"]["max_violation"],
                                "objective": repr(o["objective"]), "n_active": o["n_active"], "nit": o["solver"]["nit"],
                                "seconds": o["seconds"], "termination": o["solver"]["message"],
                                "max_abs_eta": o["max_abs_eta"], "optimizer_starts": len(list(d.glob("attempt_*")))})
                elif (d / "failed.json").exists():
                    row.update({"kind": "FIT", "status": "FAILED", "failure": C.read(d / "failed.json")["category"],
                                "optimizer_starts": len(list(d.glob("attempt_*")))})
                else:
                    row.update({"kind": "NOT_RUN", "status": "NOT_RUN",
                                "optimizer_starts": len(list(d.glob("attempt_*"))) if d.exists() else 0})
                fit_rows.append(row)
        fd = cd / "fits" / "final"
        if fin:
            row = {**base, "role": "final", "k": fin["k"], "tau": fin["tau"], "lambda_max": repr(fin["lambda_max"]),
                   "lambda": repr(fin["lambda"]), "n_fit": fin["n_fit"], "terms": fin["terms"],
                   "n_constant": len(fin["constant_indices"]), "kind": fin["kind"], "status": "ACCEPTED",
                   "kkt_max": fin["kkt"]["max_violation"], "objective": repr(fin["objective"]),
                   "n_active": fin["n_active"]}
            if fin["kind"] == "NEW_FIT":
                cp = C.read(fd / "completion.json")
                o = C.read(fd / cp["attempt"] / "receipt.json")["outputs"]
                row.update({"attempt": cp["attempt"], "nit": o["solver"]["nit"], "seconds": o["seconds"],
                            "termination": o["solver"]["message"], "max_abs_eta": o["max_abs_eta"],
                            "optimizer_starts": len(list(fd.glob("attempt_*")))})
            else:
                row["optimizer_starts"] = 0
            fit_rows.append(row)
        for slot in ("c0_k16", "c0_k32", "final"):
            rp = cd / "refs" / slot / "reference.json"
            if c in C.config()["timing_contexts"]:
                rr = C.read(rp) if rp.exists() else {"kind": "NOT_RUN"}
                diag = rr.get("nongating_diagnostic") or {}
                ref_rows.append({**base, "slot": slot, "kind": rr.get("kind"), "accepted": rr.get("accepted"),
                                 "disagreement": rr.get("disagreement"), "objective_abs_diff":
                                     rr.get("objective_abs_diff", diag.get("objective_abs_diff")),
                                 "kkt_primary": rr.get("kkt_primary"),
                                 "kkt_reference": rr.get("kkt_reference", diag.get("kkt_reference_last")),
                                 "failure": (rr.get("failure") or {}).get("category"),
                                 "n_ref_coef_0_1e12": diag.get("n_reference_coef_in_0_1e-12"),
                                 "kkt_reference_excl_tiny_nongating": diag.get("kkt_reference_excluding_those"),
                                 "coef_max_abs_diff": rr.get("coef_max_abs_diff", diag.get("coef_max_abs_diff")),
                                 "train_prob_max_abs_diff": rr.get("train_prob_max_abs_diff",
                                                                   diag.get("train_prob_max_abs_diff")),
                                 "heldout_prob_max_abs_diff": rr.get("heldout_prob_max_abs_diff",
                                                                     diag.get("heldout_prob_max_abs_diff")),
                                 "implementation_dependence": rr.get("implementation_dependence"),
                                 "E_prob_max_abs_diff": side.get("reference_final_E_prob_max_abs_diff")
                                 if (side and slot == "final") else None,
                                 "optimizer_starts": len(list((cd / "refs" / slot).glob("attempt_*")))
                                 if (cd / "refs" / slot).exists() else 0})
        for role in ("parent", "c0", "c1", "c2"):
            for purpose, sub in (("training", "extract"), ("evaluation", "evaluation"), ("reload", "reload")):
                if purpose != "training" and role != "parent":
                    continue
                d = cd / sub / role
                if not d.exists():
                    continue
                atts = sorted(d.glob("attempt_*"))
                comp = C.read(d / "completion.json") if (d / "completion.json").exists() else None
                rec = C.read(d / comp["attempt"] / "receipt.json") if comp else None
                o = rec["outputs"] if rec else {}
                ext_rows.append({**base, "role": role, "purpose": purpose, "attempts": len(atts),
                                 "accepted": comp is not None, "rows": o.get("rows"), "terms": o.get("terms"),
                                 "chunks": o.get("chunks"), "reconstruction_max_abs": o.get("reconstruction_max_abs"),
                                 "eval_terms_calls": (rec or {}).get("counters", {}).get("eval_terms_calls"),
                                 "decision_function_calls": (rec or {}).get("counters", {}).get("decision_function_calls"),
                                 "seconds_extract": o.get("seconds_extract_total"), "seconds_prepare": o.get("seconds_prepare"),
                                 "seconds_model_load": o.get("seconds_model_load"), "peak_rss_bytes": o.get("peak_rss_bytes"),
                                 "schema_digest": o.get("schema_digest"), "Z_sha256": (o.get("files") or {}).get("Z.npy")})
        ident_rows.append({**base, "n_clone_ratio_cells": 99, "final_identity": f"{c}::final",
                           "reference_slots": 3 if c in C.config()["timing_contexts"] else 0,
                           "reload_slot": c in C.config()["reload_contexts"]})
        pred_rows.append({**base, "arm": "TERMWISE_NNL1_LOCAL", "status": "EXPORTED" if side else
                          ("NOT_ADMITTED" if c not in F1["admitted"] else "NOT_EXPORTED"),
                          "prediction_path": side["prediction_path"] if side else None,
                          "prediction_sha256": side["prediction_sha256"] if side else None,
                          "ordered_row_keys_digest": side["ordered_row_keys_digest"] if side else None,
                          "head_path": side["head_path"] if side else None, "head_sha256": side["head_sha256"] if side else None,
                          "schema_digest": side["parent_schema_digest"] if side else None,
                          "parent_model_sha256": e["models"]["parent"]["model_sha256"],
                          "f1_sha256": side["f1_sha256"] if side else None, "selected_k": side["selected_k"] if side else None,
                          "final_kind": side["final_kind"] if side else None, "rows": side["rows"] if side else None,
                          "missing_dependency_reason": None if side else (res.get("failure") or {}).get("category")
                          or ("REFERENCE_DISAGREEMENT" if res.get("reference_disagreement") else res["status"])})
        for role, m in e["models"].items():
            src_rows.append({**base, "role": role, "model_path": m.get("model_path"), "model_sha256": m.get("model_sha256"),
                             "encoder_path": m.get("encoder_path"), "encoder_sha256": m.get("encoder_sha256"),
                             "resolution": m.get("resolution"), "model_authenticated": m.get("model_authenticated"),
                             "expected_matrix_digest": m.get("expected_matrix_digest"),
                             "matrix_digest_source": m.get("matrix_digest_source")})
        cost_rows.append({**base, **{k: v for k, v in (res.get("timings") or {}).items()}})
    return {"context_coverage": cov, "selection": sel_rows, "fit_summary": fit_rows, "reference_checks": ref_rows,
            "prediction_references": pred_rows, "source_references": src_rows, "failures": fail_rows,
            "identity_registry": ident_rows, "extraction_registry": ext_rows, "runtime_cost": cost_rows,
            "ledger": led}


COLS = {
    "context_coverage": ["context_id", "block", "family", "repeat", "fold", "half", "status", "admitted_f1", "exported",
                         "selected_k", "final_kind", "final_n_active", "final_terms", "reference_disagreement",
                         "implementation_dependence_final", "reload_status", "failure_category", "n_train", "n_eval"],
    "selection": ["context_id", "block", "family", "repeat", "fold", "half", "k", "tau", "pooled_held_loss",
                  "fold0_sum", "fold1_sum", "fold2_sum", "fold_counts", "in_tie_set", "selected"],
    "fit_summary": ["context_id", "block", "family", "repeat", "fold", "half", "role", "k", "tau", "lambda_max",
                    "lambda", "n_fit", "terms", "n_constant", "kind", "status", "attempt", "attempts_used",
                    "optimizer_starts", "kkt_max", "objective", "n_active", "nit", "seconds", "termination",
                    "max_abs_eta", "failure"],
    "reference_checks": ["context_id", "block", "family", "slot", "kind", "accepted", "disagreement",
                         "objective_abs_diff", "kkt_primary", "kkt_reference", "failure", "n_ref_coef_0_1e12",
                         "kkt_reference_excl_tiny_nongating", "coef_max_abs_diff", "train_prob_max_abs_diff",
                         "heldout_prob_max_abs_diff", "implementation_dependence", "E_prob_max_abs_diff",
                         "optimizer_starts"],
    "prediction_references": ["context_id", "block", "family", "repeat", "fold", "half", "arm", "status",
                              "prediction_path", "prediction_sha256", "ordered_row_keys_digest", "head_path",
                              "head_sha256", "schema_digest", "parent_model_sha256", "f1_sha256", "selected_k",
                              "final_kind", "rows", "missing_dependency_reason"],
    "source_references": ["context_id", "block", "family", "role", "model_path", "model_sha256", "encoder_path",
                          "encoder_sha256", "resolution", "model_authenticated", "expected_matrix_digest",
                          "matrix_digest_source"],
    "failures": ["context_id", "block", "family", "category", "identity", "detail"],
    "identity_registry": ["context_id", "block", "family", "repeat", "fold", "half", "n_clone_ratio_cells",
                          "final_identity", "reference_slots", "reload_slot"],
    "extraction_registry": ["context_id", "block", "family", "role", "purpose", "attempts", "accepted", "rows",
                            "terms", "chunks", "reconstruction_max_abs", "eval_terms_calls", "decision_function_calls",
                            "seconds_extract", "seconds_prepare", "seconds_model_load", "peak_rss_bytes",
                            "schema_digest", "Z_sha256"],
    "runtime_cost": ["context_id", "block", "family", "extraction_s", "clone_paths_s", "final_s", "references_s",
                     "total_s"],
}


def write_tables(out_dir: Path):
    t = tables()
    for name, cols in COLS.items():
        _csv(out_dir / f"{name}.csv", t[name], cols)
    return t


def seal(extra_files=()):
    act = C.SEAL / "ACTIVE.json"
    gens = sorted(int(p.name.split("_")[1]) for p in C.SEAL.glob("gen_*")) if C.SEAL.exists() else []
    n = (gens[-1] + 1) if gens else 1
    gd = C.SEAL / f"gen_{n:04d}"
    gd.mkdir(parents=True)
    arts = []
    for base in (C.INTAKE, C.PRIVATE, C.RECEIPTS, C.FREEZE, C.ROOT / "verify"):
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and not p.name.endswith(".lock") and ".tmp" not in p.name:
                arts.append({"path": str(p.relative_to(C.ROOT)), "sha256": C.filehash(p), "bytes": p.stat().st_size})
    for p in extra_files:
        q = C.REPO / p
        arts.append({"path": p, "sha256": C.filehash(q), "bytes": q.stat().st_size, "repo_relative": True})
    idx = {"kind": "termwise_v11_artifact_index", "generation": n, "root": C.rel(C.ROOT), "utc": C.utc(),
           "n": len(arts), "artifacts": arts}
    ih = C.write_json(gd / "ARTIFACT_INDEX.json", idx, exclusive=True)
    f1h = C.filehash(C.FREEZE / "F1.json") if (C.FREEZE / "F1.json").exists() else None
    f2h = C.write_json(gd / "F2.json", {"kind": "termwise_v11_F2", "artifact_index_sha256": ih, "F1_sha256": f1h,
                                         "F0_sha256": C.filehash(C.FREEZE / "F0.json"), "utc": C.utc()}, exclusive=True)
    ch = C.write_json(gd / "COMPLETION.json", {"kind": "termwise_v11_completion", "F2_sha256": f2h,
                                               "artifact_index_sha256": ih, "generation": C.rel(gd), "utc": C.utc()},
                      exclusive=True)
    C.write_json(act, {"generation": C.rel(gd), "F2_sha256": f2h, "artifact_index_sha256": ih,
                       "completion_sha256": ch, "utc": C.utc()})
    return {"generation": C.rel(gd), "artifact_index_sha256": ih, "F2_sha256": f2h, "completion_sha256": ch,
            "n_artifacts": len(arts)}


COMPARATOR_FILES = ("configs/regularized_head_analysis_v10.json",
                    "docs/results/regularized_head_v10/ANALYSIS_INPUTS.json",
                    "docs/results/regularized_head_v10/comparator_references.csv",
                    "docs/results/regularized_head_v10/prediction_references.csv",
                    "artifacts/regularized_head/v10/seal/ACTIVE.json",
                    "artifacts/two_component_calibration/v9/seal/ACTIVE.json",
                    "configs/two_component_analysis_v9.json")


def analysis_inputs(seal_info, counts, verification):
    comps = {p: (C.filehash(C.REPO / p) if (C.REPO / p).exists() else None) for p in COMPARATOR_FILES}
    cfg = C.config()
    return {"kind": "termwise_v11_analysis_inputs", "study_id": cfg["study_id"], "arm": "TERMWISE_NNL1_LOCAL",
            "seal": seal_info, "F0_sha256": C.filehash(C.FREEZE / "F0.json"),
            "F1_sha256": C.filehash(C.FREEZE / "F1.json"),
            "prediction_references": {"tracked": "docs/results/termwise_comparison_v11/prediction_references.csv",
                                      "private_root": C.rel(C.ROOT),
                                      "file_schema": "parquet columns context_id,row_key,logit,probability (float64)"},
            "comparator_dependencies": {
                "files_sha256": comps,
                "rule": "Bind RIDGE_MI_NESTED (incl. lambda-zero FREE_MI aliases) and inherited arms from the sealed "
                        "v10/v9 analysis inputs; SMART primary reference EXACT_NEST_CAL_MIN, CTG/Arrhythmia/Diabetes "
                        "EXACT_NEST_CAL_PAIRED; contextual FREE_MI, EXACT_A100, HIST_GLOBAL, additive, available HGB, "
                        "historical nested selectors and separately named Diabetes A2 companions. Original Diabetes "
                        "controls are not replaced by A2. No comparator prediction was regenerated by Claude.",
                "per_block_arms_source": "configs/regularized_head_analysis_v10.json blocks.*.arms"},
            "analysis_specification": {"source": cfg["contract"]["master"], "section": 16,
                                       "master_sha256": cfg["contract"]["master_sha256"],
                                       "primary": ["TERMWISE_NNL1_LOCAL - inherited selected exact scalar",
                                                   "TERMWISE_NNL1_LOCAL - RIDGE_MI_NESTED"],
                                       "metrics_primary": "absolute and relative probability BCE, clip [1e-15,1-1e-15]",
                                       "metrics_secondary": ["AP", "AUROC", "standardized pAUROC FPR<=0.10", "Brier"],
                                       "sensitivity": "saved-logit BCE",
                                       "reweighting": "10,000 unstratified group reweightings, seed 20261205, chunk 128, "
                                                      "linear 2.5/97.5, >=9,900 defined draws"},
            "coverage": counts, "verification": verification,
            "label_access": "Claude read training labels from v9 train_inputs for T only; no evaluation labels read",
            "not_computed_by_claude": ["evaluation metrics", "outcome joins", "uncertainty", "comparisons",
                                       "interpretation"]}
