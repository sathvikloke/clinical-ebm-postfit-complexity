





from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from ecg_smart_interactions.estimators import apply_sigmoid
from ecg_smart_reciprocal.metrics import design_threshold

from . import components as K
from .core import (ALPHAS, BASES, FULL_ARMS, HALF_ARMS, METRICS, REPO, TOL, VIEWS, filehash, parent_ids,
                   profile_key, profile_keys, read, utc, write)
from .fitting import ledger_events
from .profiles import select_alpha


class Checks:
    def __init__(self):
        self.rows = []

    def add(self, name, ok, detail=None):
        self.rows.append({"check": name, "pass": bool(ok), "detail": detail})
        return ok

    @property
    def errors(self):
        return [r for r in self.rows if not r["pass"]]


def verify_ledger(root, graph, ch: Checks):
    ev = ledger_events(root)
    for kind, ids, n in (("ebm", graph["clones"], 135), ("sigmoid", graph["sigmoids"], 1620)):
        starts = [e for e in ev if e["kind"] == kind and e["event"] == "start"]
        comps = [e for e in ev if e["kind"] == kind and e["event"] == "complete"]
        allowed = set(ids)
        ch.add(f"ledger_{kind}_identities_allowed", all(e["identity"] in allowed for e in starts))
        per = {}
        for e in starts:
            per[e["identity"]] = per.get(e["identity"], 0) + 1
        ch.add(f"ledger_{kind}_max_two_attempts", all(v <= 2 for v in per.values()), max(per.values() or [0]))
        done = {e["identity"] for e in comps}
        ch.add(f"ledger_{kind}_all_identities_complete", done == allowed, f"{len(done)}/{n}")
        ch.add(f"ledger_{kind}_starts_within_cap", len(starts) <= 2 * n, len(starts))
        ids_by_att = {e["attempt_id"] for e in starts}
        ch.add(f"ledger_{kind}_terminal_event_per_attempt",
               ids_by_att == {e["attempt_id"] for e in ev if e["kind"] == kind and e["event"] in ("complete",
                                                                                                    "failed")})
    c = read(root / "ledger_counters.json")
    ch.add("ledger_counter_matches_events", c["ebm"]["started"] == sum(1 for e in ev if e["kind"] == "ebm" and
                                                                       e["event"] == "start") and
           c["sigmoid"]["started"] == sum(1 for e in ev if e["kind"] == "sigmoid" and e["event"] == "start"))
    return ev


def verify_clones(root, graph, ch: Checks):
    worst = 0.0
    n_ok = 0
    for key in graph["clones"]:
        pid, j = key.rsplit("/calibration/c", 1)
        path = root / "private/clones" / pid / f"c{j}"
        m = read(path / "completion.json")
        d = path / m["attempt"]
        ok = m["state"] == "accepted" and all(filehash(d / f) == h for f, h in m["files"].items())
        b = read(d / "bridge.json")
        ok = ok and b["bridge_pass"] and b["trace_ok"] and b["raw_oof_bridge_max_abs"] <= TOL["raw_oof_bridge_abs"]
        ok = ok and b["score_reconstruction_max_abs"] <= TOL["score_reconstruction_abs"]
        worst = max(worst, b["raw_oof_bridge_max_abs"])
        n_ok += bool(ok)
    ch.add("clones_accepted_bridged", n_ok == 135, f"{n_ok}/135; worst raw OOF bridge {worst}")
    return worst


def verify_parent(root, pid, ch: Checks) -> dict:
    d = root / "private/parents" / pid
    fz = read(d / "parent_freeze.json")
    rec = read(d / "evaluation_receipt.json")
    ok_order = rec["parent_freeze_sha256"] == filehash(d / "parent_freeze.json") and fz["created_utc"] <= \
        rec["completed_utc"] and fz["outer_rows_used"] is False and rec["scored_after_freeze"]
    oof = pd.read_parquet(d / "component_oof.parquet")
    lab = pd.read_parquet(d / "oof_labels.parquet")
    y = lab.label.to_numpy().astype(np.int64)
    ok_rows = np.array_equal(oof.row_index.to_numpy(), lab.row_index.to_numpy())
    ok_sel, ok_cal, ok_cut, ok_prof, worst_app = True, True, True, True, 0.0
    ev_comp = pd.read_parquet(d / "eval_components.parquet")
    pred = pd.read_parquet(d / "profile_predictions.parquet")
    for basis in BASES:
        tbl = [{"alpha": a, "mean_bce": fz["profiles"][profile_key(basis, a)]["mean_meta_bce"]} for a in ALPHAS]
        s = select_alpha(tbl)
        ok_sel &= s["selected_alpha"] == fz["selection"][basis]["selected_alpha"]
        for a in ALPHAS:
            pr = fz["profiles"][profile_key(basis, a)]
            ok_sel &= abs(float(np.mean(pr["meta_fold_bce"])) - pr["mean_meta_bce"]) <= 1e-15
    for pk, pr in fz["profiles"].items():
        basis = "RAW" if pr["basis"] == "COMMON" else pr["basis"]
        z = K.profile_score(oof.z_base.to_numpy(), oof.I_raw.to_numpy(), oof.I_pure.to_numpy(), basis, pr["alpha"])
        raw = expit(z)
        cal = pr["sigmoids"]["final"]["calibrator"]
        mine = expit(-(cal["a_"] * np.log(np.clip(raw, 1e-15, 1 - 1e-15) / (1 - np.clip(raw, 1e-15, 1 - 1e-15)))
                       + cal["b_"]))
        prod, _ = apply_sigmoid(cal, raw)
        app = float(np.max(np.abs(mine - prod)))
        worst_app = max(worst_app, app)
        ok_cal &= app <= TOL["sigmoid_application_abs"]
        cut, _, _ = design_threshold(y, prod, 0.9)
        ok_cut &= cut == pr["cutoff"]
        ze = K.profile_score(ev_comp.z_base.to_numpy(), ev_comp.I_raw.to_numpy(), ev_comp.I_pure.to_numpy(), basis,
                             pr["alpha"])
        p = pred[pred.profile_key == pk]
        ce, _ = apply_sigmoid(cal, expit(ze))
        ok_prof &= np.array_equal(p.raw.to_numpy(), expit(ze)) and np.array_equal(p.calibrated.to_numpy(), ce) and \
            np.array_equal(p.policy_positive.to_numpy(), ce >= pr["cutoff"])
    ch.add(f"{pid}:freeze_before_scoring", ok_order)
    ch.add(f"{pid}:oof_alignment", ok_rows)
    ch.add(f"{pid}:selection_recomputed", ok_sel)
    ch.add(f"{pid}:sigmoid_application", ok_cal, worst_app)
    ch.add(f"{pid}:cutoffs_recomputed", ok_cut)
    ch.add(f"{pid}:outer_profiles_recomputed", ok_prof)
    ch.add(f"{pid}:nine_profiles", sorted(fz["profiles"]) == sorted(profile_keys()))
    ch.add(f"{pid}:historical_alpha_one_raw", rec["historical_comparison"]["alpha_one_raw_vs_historical_raw_max_abs"]
           <= TOL["alpha_one_probability_abs"])
    return {"worst_application": worst_app}


def verify_tables(root, ch: Checks):
    t = root / "tables"
    pm = pd.read_csv(t / "profile_metrics.csv")
    am = pd.read_csv(t / "arm_metrics.csv")
    ch.add("profile_metric_rows", len(pm) == 405 * 2 * 5 and pm[["context", "profile_key", "view", "metric"]]
           .drop_duplicates().shape[0] == len(pm), len(pm))
    ch.add("arm_metric_rows", len(am) == 330 * 2 * 5 and am[["context", "arm", "view", "metric"]]
           .drop_duplicates().shape[0] == len(am), len(am))
    cells = am[["context", "arm"]].drop_duplicates()
    ch.add("logical_cells_330", len(cells) == 330 and (cells.context.str.startswith("full").sum() == 120))
    ch.add("no_undefined_primary_metrics", am.value.notna().all(), int(am.value.isna().sum()))
    pol = pd.read_csv(t / "policy_counts.csv")
    ch.add("policy_rows", len(pol) == 330 + 405, len(pol))
    con = pd.read_csv(t / "contrasts.csv")
    prim = con[(con.family == "full") & (con.a == "PURE_ADAPT") & (con.b == "GLOBAL") & (con.level == "overall")]
    ch.add("primary_contrast_complete", len(prim) == 10 and prim.complete.all())
    r = read(t / "routing.json")
    ch.add("routing_present", r.get("route") in ("PROMISING_DEV_SIGNAL", "ADVERSE_DEV_TRADEOFF",
                                                 "WEAK_OR_MIXED_DEV_SIGNAL", "INTEGRITY_INCOMPLETE_NO_ROUTE"),
           r.get("route"))
    ha = pd.read_csv(t / "half_agreement.csv")
    ch.add("half_agreement_rows", len(ha) == 15 * 7, len(ha))
    prof_inv = pd.read_csv(t / "profile_inventory.csv")
    ch.add("profile_inventory_405", len(prof_inv) == 405 and prof_inv.common_alpha_one.sum() == 45)


def verify_preservation(root, ch: Checks):
    base = read(root / "intake/preservation_baseline.json")["files"]
    changed = [f for f, h in base.items() if filehash(REPO / f) != h]
    ch.add("historical_touched_files_unchanged", not changed, changed[:5])


def main(root: Path, stage: str = "complete") -> int:
    t0 = time.time()
    ch = Checks()
    graph = read(root / "intake/expected_graph.json")
    verify_ledger(root, graph, ch)
    worst_bridge = verify_clones(root, graph, ch)
    worst = 0.0
    for pid in parent_ids():
        worst = max(worst, verify_parent(root, pid, ch)["worst_application"])
    verify_tables(root, ch)
    verify_preservation(root, ch)
    out = {"stage": stage, "utc": utc(), "seconds": time.time() - t0, "n_checks": len(ch.rows),
           "n_errors": len(ch.errors), "errors": ch.errors, "worst_raw_oof_bridge": worst_bridge,
           "worst_sigmoid_application": worst, "checks": ch.rows,
           "verifier_fitting_calls": 0}
    name = f"producer_{stage}.json"
    p = root / "verification" / name
    if p.exists():
        k = len(list((root / "verification").glob(f"producer_{stage}*.json")))
        p = root / "verification" / f"producer_{stage}_run{k + 1}.json"
    write(p, out)
    print(json.dumps({k: out[k] for k in ("n_checks", "n_errors", "worst_raw_oof_bridge",
                                          "worst_sigmoid_application")}), flush=True)
    for e in ch.errors[:20]:
        print("FAIL", e, flush=True)
    return 0 if not ch.errors else 1
