
from __future__ import annotations

from collections import Counter

import pandas as pd

from .core import ROOT, load_config, now, read_json, sha256_file, write_csv, write_json
from .plan import cell_specs, final_specs, screening_specs, spec_id


def fit_ledger() -> dict:
    cfg = load_config()
    m = cfg["matrix"]
    st = read_json(ROOT / "state" / "state.json")
    tasks = st["tasks"]
    tc = pd.read_csv(ROOT / "tables" / "training_costs.csv")
    sc = pd.read_csv(ROOT / "tables" / "screening_costs.csv")
    exp_of = lambda t: t.split("|")[1] if t.startswith("C|") else ("E7" if t.startswith("F|") else "S")
    tc["experiment"] = tc.task_id.map(exp_of)
    executed = tc.groupby("experiment").size().to_dict()
    retries = {t: r.get("attempts", 1) - 1 for t, r in tasks.items() if r.get("attempts", 1) > 1}
    failures = {t: len(r.get("errors", [])) for t, r in tasks.items() if r.get("errors")}
    planned = {"E1+E2": m["primary_and_curve_base_fit_request_cap"], "E3": m["half_sample_base_fit_request_cap"],
               "E4": m["adequacy_base_fit_request_cap"], "E7": m["final_base_fit_request_cap"],
               "screening": m["screening_fit_cap"]}
    led = {"utc": now(), "planned_request_caps": planned, "total_cap_before_retries": m[
        "total_training_fit_request_cap_before_retries"],
        "executed_base_fits": {"E1+E2": int(executed.get("E1", 0) + executed.get("E2", 0)),
                               "E3": int(executed.get("E3", 0)), "E4": int(executed.get("E4", 0)),
                               "E7": int(executed.get("E7", 0))},
        "screening_contexts_built": int(sc.built_here.sum()), "screening_contexts_total": int(len(sc)),
        "screening_fits_executed": int(sc[sc.built_here].n_fits.sum()),
        "screening_cache_hits_in_cells": int(tc.screening_cache_hit.sum()),
        "base_fits_without_screening": int((~tc.screening_cache_hit).sum()),
        "task_retries": retries, "task_failures": failures,
        "note": "cells are not fits; screening fits are reference additive EBMs (1 full + 12 subsample per context); "
                "FREQ/MEAN/FAST share each context's rankings (cache hits are lookups, not fits)"}
    led["executed_total_training_fits"] = sum(led["executed_base_fits"].values()) + led["screening_fits_executed"]
    write_json(ROOT / "fit_ledger.json", led)
    return led


def task_inventory() -> int:
    cfg = load_config()
    st = read_json(ROOT / "state" / "state.json")["tasks"]
    rows = []
    for c in cell_specs(cfg) + final_specs(cfg):
        r = st.get(c["task_id"], {})
        rows.append({"task_id": c["task_id"], "kind": "final_model" if c["experiment"] == "E7" else "development_cell",
                     "experiment": c["experiment"], "repeat": c["repeat"], "fold": c["fold"], "arm": c["arm"],
                     "half": c["half"], "state": r.get("state", "pending"), "attempts": r.get("attempts", 0),
                     "dir": (r.get("result") or {}).get("dir"), "identity": (r.get("result") or {}).get("identity")})
    for s in screening_specs():
        r = st.get(spec_id(s), {})
        rows.append({"task_id": spec_id(s), "kind": "screening_context", "experiment": "S", "repeat": s[1],
                     "fold": None, "arm": None, "half": None, "state": r.get("state", "pending"),
                     "attempts": r.get("attempts", 0), "dir": None, "identity": (r.get("result") or {}).get("key")})
    write_csv(ROOT / "task_inventory.csv", pd.DataFrame(rows))
    return len(rows)


def artifact_index() -> dict:
    files = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file() or p.name == "ARTIFACT_INDEX.json" or "/screening/.locks/" in str(p):
            continue
        rel = str(p.relative_to(ROOT))
        priv = ("private" in rel or rel.startswith(("cells/", "screening/", "external/private")))
        files.append({"path": rel, "bytes": p.stat().st_size, "sha256": sha256_file(p),
                      "privacy": "LOCAL_ROW_LEVEL_OR_MODEL" if priv else "AGGREGATE"})
    idx = {"utc": now(), "root": "artifacts/smart_interactions/v1", "n_files": len(files),
           "by_privacy": dict(Counter(f["privacy"] for f in files)), "files": files}
    write_json(ROOT / "ARTIFACT_INDEX.json", idx)
    return {"n_files": len(files)}
