
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from ecg_smart_attenuation_v5.core import REPO, filehash, read, utc, write
from ecg_smart_attenuation_v5.fitting import ledger_events
from ecg_smart_interactions.estimators import apply_sigmoid
from ecg_smart_reciprocal.metrics import design_threshold

from . import selectors as SEL
from .pipeline import KEY_OF_ALPHA, profile_raw
from .sources import ALPHA_OF, RAW_KEYS, V5_ROOT, parent_ids


def main(root: Path) -> int:
    checks = []

    def add(name, ok, detail=None):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})
    g = read(root / "intake/identity_graph.json")
    ev = ledger_events(root)
    for kind, n, cap in (("ebm", 51, 102), ("sigmoid", 260, 520)):
        st = [e for e in ev if e["kind"] == kind and e["event"] == "start"]
        co = {e["identity"] for e in ev if e["kind"] == kind and e["event"] == "complete"}
        per = {}
        for e in st:
            per[e["identity"]] = per.get(e["identity"], 0) + 1
        add(f"ledger_{kind}_allowlist", set(per) <= set(g[kind]))
        add(f"ledger_{kind}_complete", co == set(g[kind]), f"{len(co)}/{n}")
        add(f"ledger_{kind}_attempts", max(per.values() or [0]) <= 2 and len(st) <= cap, len(st))
    rows = {json.loads(x)["parent_id"]: json.loads(x) for x in (root / "intake/source_manifest.jsonl").read_text()
            .splitlines()}
    n_alpha1 = 0
    for pid in parent_ids():
        d = root / "private/contexts" / pid
        fz, rec = read(d / "scoring_freeze.json"), read(d / "evaluation_receipt.json")
        add(f"{pid}:freeze_before_score", rec["scoring_freeze_sha256"] == filehash(d / "scoring_freeze.json") and
            fz["created_utc"] <= rec["completed_utc"] and fz["outer_rows_used"] is False)
        recs, stored = SEL.records_from_profiles(fz["profiles"], KEY_OF_ALPHA, fz["training_controls_sha256"])
        s = SEL.select(recs, fz["training_controls_sha256"], stored)
        add(f"{pid}:selector_recomputed", s == fz["selector"])
        add(f"{pid}:one_se_ge_adapt", s["RAW_1SE_BASELINE_alpha"] >= s["RAW_ADAPT_alpha"])
        n_alpha1 += s["RAW_1SE_BASELINE_alpha"] == 1.0
        add(f"{pid}:arms", fz["arms"] == {"GLOBAL": "COMMON/alpha_1p0", "RAW_ZERO": "RAW/alpha_0p0",
                                          "RAW_ADAPT": KEY_OF_ALPHA[s["RAW_ADAPT_alpha"]],
                                          "RAW_1SE_BASELINE": KEY_OF_ALPHA[s["RAW_1SE_BASELINE_alpha"]]})
        pred = pd.read_parquet(d / "profile_predictions.parquet")
        lab = pd.read_parquet(d / "eval_labels.parquet")
        if rec["source"] == "v6_new":
            oof = pd.read_parquet(d / "component_oof.parquet")
            y = pd.read_parquet(d / "oof_labels.parquet").label.to_numpy()
            evc = pd.read_parquet(d / "eval_components.parquet")
            ok = True
            for pk, p in fz["profiles"].items():
                raw = profile_raw(oof.z_base.to_numpy(), oof.I_raw.to_numpy(), p["alpha"])
                cal = apply_sigmoid(p["sigmoids"]["final"]["calibrator"], raw)[0]
                ok &= design_threshold(y, cal, 0.9)[0] == p["cutoff"]
                re = profile_raw(evc.z_base.to_numpy(), evc.I_raw.to_numpy(), p["alpha"])
                ce = apply_sigmoid(p["sigmoids"]["final"]["calibrator"], re)[0]
                q = pred[pred.profile_key == pk]
                ok &= np.array_equal(q.raw.to_numpy(), re) and np.array_equal(q.calibrated.to_numpy(), ce) and \
                    np.array_equal(q.policy_positive.to_numpy(), ce >= p["cutoff"])
            add(f"{pid}:new_profiles_recomputed", ok)
        else:
            v5p = pd.read_parquet(V5_ROOT / rows[pid]["v5_parent_dir"] / "profile_predictions.parquet")
            v5p = v5p[v5p.profile_key.isin(RAW_KEYS)][["profile_key", "row_index", "raw", "calibrated",
                                                       "policy_positive"]].reset_index(drop=True)
            add(f"{pid}:alias_equals_v5", v5p.equals(pred))
            v5fz = read(V5_ROOT / rows[pid]["v5_parent_dir"] / "parent_freeze.json")
            add(f"{pid}:inherited_coefficients", all(fz["profiles"][k]["sigmoids"] == v5fz["profiles"][k]["sigmoids"]
                                                     and fz["profiles"][k]["cutoff"] == v5fz["profiles"][k]["cutoff"]
                                                     for k in RAW_KEYS))
        add(f"{pid}:labels_rows", np.array_equal(lab.row_index.to_numpy(),
                                                 pred[pred.profile_key == "COMMON/alpha_1p0"].row_index.to_numpy()))
    t = root / "tables"
    am, pm = pd.read_csv(t / "arm_metrics.csv"), pd.read_csv(t / "profile_metrics.csv")
    add("arm_cells_270", am[["context", "arm"]].drop_duplicates().shape[0] == 270 and len(am) == 2700)
    add("profiles_225", pm[["context", "profile_key"]].drop_duplicates().shape[0] == 225 and len(pm) == 2250)
    add("no_null_primary_metrics", am.value.notna().all())
    con = pd.read_csv(t / "contrasts.csv")
    add("contrasts_complete", con[con.level == "overall"]["diff"].notna().all() and
        len(con[con.level == "overall"]) == 2 * 10 * 2 * 5)
    add("routing_present", read(t / "routing.json")["route"].startswith("COMPLETE") or
        read(t / "routing.json")["route"].startswith("PARTIAL"))
    base = read(root / "intake/preservation_baseline.json")["files"]
    changed = [f for f, h in base.items() if filehash(REPO / f) != h]
    add("historical_preserved", not changed, changed[:3])
    errs = [c for c in checks if not c["pass"]]
    out = {"utc": utc(), "n_checks": len(checks), "n_errors": len(errs), "errors": errs, "checks": checks,
           "one_se_alpha1_contexts": n_alpha1, "verifier_fitting_calls": 0}
    p = root / "verification/producer.json"
    if p.exists():
        p = root / f"verification/producer_run{len(list((root / 'verification').glob('producer*.json'))) + 1}.json"
    write(p, out)
    print(json.dumps({k: out[k] for k in ("n_checks", "n_errors", "one_se_alpha1_contexts")}))
    for e in errs[:15]:
        print("FAIL", e)
    return 0 if not errs else 1
