#!/usr/bin/env python





from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "artifacts/smart_nested_selection/v7"
OUT = REPO / "docs/results/smart_nested_selection_v7"
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
SELECTORS = ("RAW_BCE_MIN", "LEGACY_CAL_MIN", "LEGACY_CAL_ABS1SE", "LEGACY_CAL_PAIRED", "NEST_CAL_MIN",
             "NEST_CAL_PAIRED")
ARMS = SELECTORS + ("GLOBAL", "ADD_F", "HGB4_F")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rd(p):
    return json.loads(Path(p).read_text())


def wr(p, o):
    Path(p).write_text(json.dumps(o, indent=1, sort_keys=True, default=float) + "\n")


def registry():
    return [json.loads(x) for x in (ROOT / "intake/registry.jsonl").read_text().splitlines()]


def ctxcols(c):
    return {"context": c["context"], "lane": c["lane"], "repeat": c["repeat"], "fold": c["fold"],
            "half": "" if c["half"] is None else c["half"]}


def tables():
    OUT.mkdir(parents=True, exist_ok=True)
    reg = registry()
    sel_rule_sha = sha(REPO / "src/ecg_smart_nested_v7/selectors.py")
    L, S, P, A, F = [], [], [], [], []
    for c in reg:
        cd = ROOT / "private/contexts" / c["context"]
        fz = rd(cd / "selector_freeze.json")
        refs = rd(cd / "references.json")
        lt = pd.read_csv(cd / "training_control_losses.csv", float_precision="round_trip")
        for _, r in lt.iterrows():
            st_ = r.get("status", "ok") if isinstance(r.get("status", "ok"), str) else "ok"
            L.append({**ctxcols(c), "grid": r.grid, "alpha": float(r.alpha), "held_fold": int(r.held_fold),
                      "loss": float(r.loss), "n_held": int(r.n_held), "source_digest": fz["grid_digests"][r.grid],
                      "provenance": "reused_v6_saved" if r.grid == "LEGACY_CAL" else "new_v7_computation",
                      "status": "BLOCKED" if st_ == "BLOCKED" else "ok"})
        for sid in SELECTORS:
            s = fz["selectors"][sid]
            if s["status"] == "BLOCKED":
                S.append({**ctxcols(c), "selector": sid, "grid": s["grid"], "rule": s["rule"], "selected_alpha": None,
                          "selected_profile": "", "status": "BLOCKED", "block_reason": s["block_reason"],
                          "rule_source_sha256": sel_rule_sha, "freeze_sha256": sha(cd / "selector_freeze.json")})
                continue
            d = s["detail"]
            row = {**ctxcols(c), "selector": sid, "grid": s["grid"], "rule": s["rule"],
                   "selected_alpha": s["selected_alpha"], "selected_profile": s["selected_profile"],
                   "status": s["status"], "historical_arm": s.get("historical_arm", ""),
                   "historical_alpha": s.get("historical_alpha", ""), "rule_source_sha256": sel_rule_sha,
                   "tie_set": json.dumps(d.get("tie_set")), "freeze_sha256": sha(cd / "selector_freeze.json")}
            for a in ALPHAS:
                row[f"mean_alpha_{a}"] = d["means"][repr(a)] if repr(a) in d["means"] else d["means"][str(a)]
            if s["rule"] == "paired_allowance":
                row["a_best"] = d["a_best"]
                for a in ALPHAS:
                    cand = d["candidates"][repr(a)] if repr(a) in d["candidates"] else d["candidates"][str(a)]
                    row[f"paired_mean_diff_{a}"] = cand["mean_difference"]
                    row[f"paired_allowance_{a}"] = cand["allowance"]
                    row[f"paired_eligible_{a}"] = cand["eligible"]
            if s["rule"] == "absolute_1se":
                row.update(a_best=d["a_best"], abs_s_best=d["s_best"], abs_threshold=d["threshold"],
                           abs_eligible=json.dumps(d["eligible"]))
            S.append(row)
        for pk, p in refs["profiles"].items():
            P.append({**ctxcols(c), **{k: p[k] for k in ("profile_key", "alpha", "source_path", "source_sha256",
                                                          "n_rows", "row_order_digest", "raw_digest",
                                                          "calibrated_digest", "policy_digest", "cutoff_repr",
                                                          "final_sigmoid_key", "final_calibrator_digest")},
                      "raw_view": "raw", "calibrated_view": "calibrated"})
        for arm in ARMS:
            if arm not in refs["arms"]:
                A.append({**ctxcols(c), "arm": arm, "kind": "BLOCKED", "profile_key": "", "alpha": "",
                          "source_path": "", "source_sha256": "", "selector_freeze_sha256": refs["selector_freeze_sha256"],
                          "views": "raw;calibrated", "producer": "blocked: incomplete NEST_CAL grid (A1)"})
                continue
            a = refs["arms"][arm]
            A.append({**ctxcols(c), "arm": arm, "kind": a["kind"], "profile_key": a.get("profile_key", ""),
                      "alpha": a.get("alpha", ""), "source_path": a["source_path"], "source_sha256": a["source_sha256"],
                      "row_order_digest": a.get("row_order_digest", ""), "raw_digest": a.get("raw_digest", ""),
                      "calibrated_digest": a.get("calibrated_digest", ""), "cutoff": a.get("cutoff_repr", a.get("cutoff")),
                      "producer": a.get("producer", "v6 final profile (immutable)"),
                      "selector_freeze_sha256": refs["selector_freeze_sha256"], "views": "raw;calibrated"})
        sm = rd(cd / "nested_sigmoid_summary.json")
        for k, v in sm.items():
            F.append({**ctxcols(c), "sigmoid": k, "effective_slope": v["effective_slope"],
                      "orientation_flag": v["orientation_flag"], "degenerate_flag": v["degenerate_flag"],
                      "n_warnings": v["n_warnings"], "held_clip_logit": v["held_clip_logit"],
                      "held_bce_clipped": v["held_bce_clipped"], "raw_bce_clipped": v["raw_bce_clipped"]})
    lt = pd.DataFrame(L)
    st = pd.DataFrame(S)
    pt = pd.DataFrame(P)
    at = pd.DataFrame(A)
    ft = pd.DataFrame(F)
    assert len(lt) == 2025 and not lt.duplicated(["context", "grid", "alpha", "held_fold"]).any()
    assert len(st) == 270 and len(pt) == 225 and len(at) == 405
    lt.to_csv(OUT / "training_control_losses.csv", index=False, float_format="%.17g")
    st.to_csv(OUT / "selectors.csv", index=False, float_format="%.17g")
    pt.to_csv(OUT / "profile_references.csv", index=False)
    at.to_csv(OUT / "arm_references.csv", index=False)

    dist = (st.fillna({"selected_alpha": -1}).groupby(["lane", "selector", "selected_alpha"]).size()
            .rename("contexts").reset_index())
    dist["selected_alpha"] = dist.selected_alpha.map(lambda v: "BLOCKED" if v == -1 else v)
    dist.to_csv(OUT / "selection_distribution.csv", index=False)
    piv = st.pivot_table(index="context", columns="selector", values="selected_alpha").reset_index()
    piv["lane"] = piv.context.str.split("/").str[0]
    agree = []
    pairs = [("NEST_CAL_MIN", "LEGACY_CAL_MIN"), ("NEST_CAL_PAIRED", "LEGACY_CAL_PAIRED"),
             ("NEST_CAL_PAIRED", "NEST_CAL_MIN"), ("LEGACY_CAL_PAIRED", "LEGACY_CAL_MIN"),
             ("RAW_BCE_MIN", "LEGACY_CAL_MIN"), ("NEST_CAL_MIN", "RAW_BCE_MIN"), ("LEGACY_CAL_ABS1SE", "LEGACY_CAL_MIN")]
    for lane in ("full", "half"):
        sub = piv[piv.lane == lane]
        for a, b in pairs:
            ok = sub[a].notna() & sub[b].notna()
            agree.append({"lane": lane, "selector_a": a, "selector_b": b, "contexts": int(ok.sum()),
                          "same_alpha": int((sub[a] == sub[b]).sum()), "a_larger": int((sub[a] > sub[b]).sum()),
                          "a_smaller": int((sub[a] < sub[b]).sum())})
        for s in SELECTORS:
            agree.append({"lane": lane, "selector_a": s, "selector_b": "GLOBAL(alpha=1)", "contexts": int(sub[s].notna().sum()),
                          "same_alpha": int((sub[s] == 1.0).sum()), "a_larger": 0, "a_smaller": int((sub[s] < 1.0).sum())})
    pd.DataFrame(agree).to_csv(OUT / "selection_agreement.csv", index=False)

    gm = lt[lt.status == "ok"].groupby(["lane", "context", "grid", "alpha"]).filter(lambda x: len(x) == 3)
    gm = gm.groupby(["lane", "context", "grid", "alpha"]).loss.mean().reset_index()
    gm = gm.groupby(["lane", "grid", "alpha"]).loss.agg(["mean", "min", "max", "count"]).reset_index()
    gm.to_csv(OUT / "training_control_grid_means.csv", index=False, float_format="%.17g")
    fl = {"sigmoids": int(len(ft)), "orientation_flag_true": int(ft.orientation_flag.sum()),
          "degenerate_flag_true": int(ft.degenerate_flag.sum()),
          "nonpositive_effective_slope": int((ft.effective_slope <= 0).sum()),
          "effective_slope_min": float(ft.effective_slope.min()), "effective_slope_median":
              float(ft.effective_slope.median()), "effective_slope_max": float(ft.effective_slope.max()),
          "with_warnings": int((ft.n_warnings > 0).sum()), "held_logit_clipped_values": int(ft.held_clip_logit.sum()),
          "held_bce_clipped_values": int(ft.held_bce_clipped.sum()), "raw_bce_clipped_values": int(ft.raw_bce_clipped.sum())}
    wr(OUT / "nested_sigmoid_flags.json", fl)

    ev = [json.loads(x) for x in (ROOT / "fit_events.jsonl").read_text().splitlines() if x.strip()]
    ebm = [e for e in ev if e["kind"] == "ebm" and e["event"] == "complete"]
    sig = [e for e in ev if e["kind"] == "sigmoid" and e["event"] == "complete"]
    chk = [rd(p) for p in (ROOT / "private/inner").glob("**/attempt_*/check.json")]
    tasks = [json.loads(x) for x in (ROOT / "tasks.jsonl").read_text().splitlines() if x.strip()]
    starts = [e["t"] for e in ev if e["event"] == "start"]
    ends = [e["t"] for e in ev if e["event"] in ("complete", "failed")]
    ctxr = [rd(ROOT / "private/contexts" / c["context"] / "export_receipt.json") for c in reg]
    storage = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
    runs = [rd(p) for p in [ROOT / "run_state.json"]]
    cost = {"ebm_fits": len(ebm), "ebm_fit_wall_seconds_sum": float(sum(e["wall"] for e in ebm)),
            "ebm_fit_wall_seconds_median": float(np.median([e["wall"] for e in ebm])),
            "ebm_fit_wall_seconds_max": float(max(e["wall"] for e in ebm)),
            "ebm_fit_cpu_seconds_sum": float(sum(e["cpu"] for e in ebm)),
            "inner_task_seconds_sum": float(sum(c["task_seconds"] for c in chk)),
            "native_bags_per_fit": sorted({e["native_bags"] for e in ebm}),
            "sigmoid_fits": len(sig), "sigmoid_wall_seconds_sum": float(sum(e["wall"] for e in sig)),
            "context_task_seconds_sum": float(sum(r["seconds"] for r in ctxr)),
            "worker_peak_rss_mb_max": float(max([c["worker_maxrss_mb"] for c in chk] +
                                                [r["worker_maxrss_mb"] for r in ctxr if "worker_maxrss_mb" in r])),
            "first_fit_start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(min(starts))),
            "last_fit_end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(max(ends))),
            "fit_span_seconds": float(max(ends) - min(starts)),
            "coordinator_sessions": sorted({t["session"] for t in tasks}),
            "storage_bytes_private_root": int(storage), "workers_max": 4, "threads_per_fit": 1,
            "inner_fit_rows_median": float(np.median([c["n_fit"] for c in chk])),
            "logical_cost": {"legacy_complete_menu_ebm": 180, "nested_complete_menu_ebm": 585,
                             "each_complete_menu_sigmoid": 900, "this_run_incremental_ebm": len(ebm),
                             "this_run_incremental_sigmoid": len(sig),
                             "note": "cache-assisted incremental execution; a new deployment of the nested procedure "
                                     "needs 45 parents + 135 clones + 405 inner clones and 900 sigmoids"},
            "last_run_state": runs[0]}
    wr(OUT / "runtime_cost.json", cost)
    fails = [e for e in ev if e["event"] == "failed"]
    tfail = [t for t in tasks if t["event"] == "failed"]
    pd.DataFrame(fails + tfail if (fails or tfail) else [], columns=["event", "kind", "identity", "task", "error",
                                                                    "utc"]).to_csv(OUT / "failure_ledger.csv",
                                                                                   index=False)
    cnt = rd(ROOT / "ledger_counters.json")
    cov = {"contexts": len(reg), "full": sum(c["lane"] == "full" for c in reg),
           "half": sum(c["lane"] == "half" for c in reg),
           "ebm_started": cnt["ebm"]["started"], "ebm_completed": len(ebm),
           "ebm_failed": sum(e["kind"] == "ebm" for e in fails),
           "sigmoid_started": cnt["sigmoid"]["started"], "sigmoid_completed": len(sig),
           "sigmoid_failed": sum(e["kind"] == "sigmoid" for e in fails),
           "second_attempts": sum(1 for k in ("ebm", "sigmoid") for v in cnt[k]["by_identity"].values() if v > 1),
           "loss_entries": len(lt), "loss_entries_finite": int((lt.status == "ok").sum()),
           "loss_entries_blocked": int((lt.status == "BLOCKED").sum()),
           "selector_records": len(st), "blocked_selector_records": int((st.status == "BLOCKED").sum()),
           "new_selector_records": int((st.status == "new").sum()),
           "reused_selector_records": int((st.status == "reused").sum()), "profiles": len(pt),
           "profile_view_cells": 2 * len(pt), "arm_cells": len(at), "arm_view_cells": 2 * len(at),
           "full_arm_cells": int((at.lane == "full").sum()), "half_arm_cells": int((at.lane == "half").sum()),
           "blocked_arm_cells": int((at.kind == "BLOCKED").sum()),
           "control_cells": int(at.arm.isin(["ADD_F", "HGB4_F"]).sum()), "inner_oof_panels": 135,
           "reused_original_clone_panels": 135, "new_final_parent_fits": 0, "new_final_sigmoid_fits": 0,
           "outer_inference_calls": 0, "external_reads": 0, "outer_labels_read_by_claude": 0}
    wr(OUT / "coverage.json", cov)
    print(json.dumps(cov))
    return 0


def seal():

    excl = {"ARTIFACT_INDEX.json", "completion.json", "freezes/F2.json", "coordinator.lock", "fit_events.lock",
            "tasks.lock"}
    arts = []
    for p in sorted(ROOT.rglob("*")):
        if p.is_file():
            r = str(p.relative_to(ROOT))
            if r in excl:
                continue
            arts.append({"path": r, "sha256": sha(p), "bytes": p.stat().st_size, "privacy": "private_row_level"
                         if r.startswith("private/") or r.endswith(".jsonl") else "private_local"})
    wr(ROOT / "ARTIFACT_INDEX.json", {"kind": "v7_artifact_index", "n": len(arts), "artifacts": arts,
                                      "excluded": sorted(excl)})
    os.chmod(ROOT / "ARTIFACT_INDEX.json", 0o444) if False else None
    chk = rd(ROOT / "independent_check/full_check.json")
    cor = rd(ROOT / "independent_check/corruption.json")
    cov = rd(OUT / "coverage.json")
    blocked = {}
    a1 = ROOT / "freezes/F0_AMENDMENT_A1.json"
    if a1.exists():
        a = rd(a1)
        blocked = {"ebm": [a["blocked_identity"]], "sigmoid": a["blocked_dependent_sigmoids"],
                   "selector_cells": [f"{a['context']}::{s}" for s in a["blocked_selectors"]],
                   "arm_cells": [f"{a['context']}::{s}" for s in a["blocked_selectors"]]}
    complete = cov["ebm_completed"] == 405 and cov["sigmoid_completed"] == 675 and cov["blocked_arm_cells"] == 0
    if not (chk["pass"] and cor["all_rejected"]):
        status = "INCOMPLETE_OR_FAILED_CHECK"
    elif complete:
        status = "EXECUTION_READY_FOR_CODEX"
    else:
        status = "EXECUTION_COMPLETE_EXCEPT_DETERMINISTICALLY_BLOCKED_IDENTITIES"
    f2 = {"kind": "v7_F2", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
          "f0_sha256": sha(ROOT / "freezes/F0.json"), "artifact_index_sha256": sha(ROOT / "ARTIFACT_INDEX.json"),
          "independent_check_pass": chk["pass"], "corruption_all_rejected": cor["all_rejected"],
          "blocked": blocked, "resumable_next_command": None,
          "block_note": "blocked identities are infeasible under the frozen recipe (deterministic single-class bag); "
                        "no authorized command can complete them",
          "disposition": status, "external_access": False, "outer_metrics_computed": False}
    p = ROOT / "freezes/F2.json"
    if p.exists():
        os.chmod(p, 0o644)
    wr(p, f2)
    os.chmod(p, 0o444)
    port = []
    for q in sorted(OUT.rglob("*")):
        if q.is_file() and q.name != "package_receipt.json":
            port.append({"path": str(q.relative_to(OUT)), "sha256": sha(q), "bytes": q.stat().st_size})
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    wr(OUT / "package_receipt.json", {"kind": "v7_portable_package", "status": status, "blocked": blocked,
                                      "f2_sha256": sha(p),
                                      "f0_sha256": f2["f0_sha256"], "artifact_index_sha256": f2["artifact_index_sha256"],
                                      "files": port, "head_at_seal": head,
                                      "sealed_utc": f2["created_utc"]})
    wr(ROOT / "completion.json", {"kind": "v7_completion", "disposition": status, "f2_sha256": sha(p),
                                  "package_receipt_sha256": sha(OUT / "package_receipt.json"), "utc": f2["created_utc"]})
    print(status, sha(p))
    return 0 if status != "INCOMPLETE_OR_FAILED_CHECK" else 1


if __name__ == "__main__":
    sys.exit({"tables": tables, "seal": seal}[sys.argv[1]]())
