#!/usr/bin/env python3







from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "artifacts/smart_interactions_diagnosis/2026-11-27/repair_dev_v2"
OUT = ROOT / "tables" / "extraction"
CONFIG = REPO / "configs/smart_repair_dev_v2.json"


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(p, v):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(v, indent=2, allow_nan=False, default=float) + "\n")


def main() -> int:
    comp = read(ROOT / "completion.json")
    if comp["status"] != "DEVELOPMENT_READY_FOR_CODEX":
        print("refusing: run not complete", file=sys.stderr)
        return 1
    cfg = read(CONFIG)
    OUT.mkdir(parents=True, exist_ok=True)


    cells = []
    for cp in sorted((ROOT / "cells").glob("r*/f*/*/completion.json")):
        cm = read(cp)
        r = read(cp.parent / cm["attempt"] / "result.json")
        fam = r["family"]
        grid = cfg["families"][fam]["grid"]
        bi = np.asarray(r["best_iteration"], dtype=float) if r["best_iteration"] else np.zeros((0, 0))
        rec = {
            "arm": r["arm"], "family": fam, "selector": r["selector"], "repeat": r["repeat"], "fold": r["fold"],
            "completed_attempt": cm["attempt"],
            "selected_position": r["selected_position"],
            "selected_params": json.dumps(r["selected_params"], sort_keys=True),
            "selected_on_grid_boundary": r["selected_position"] in (0, len(grid) - 1),
            "n_pairs": r["n_pairs"], "nonzero_pairs": r["nonzero_pairs"],
            "zero_pair_model": bool(r["n_pairs"] > 0 and r["nonzero_pairs"] == 0),
            "effective_calibration_slope": r["calibrator"]["effective_slope"],
            "calibration_intercept_b": r["calibrator"]["b_"],
            "calibration_orientation_flag": r["calibrator"].get("orientation_flag"),
            "calibration_degenerate_flag": r["calibrator"].get("degenerate_flag"),
            "oof_clipped": r["calibrator"].get("oof_clipped"),
            "cutoff": r["cutoff"],
            "outer_sensitivity": r["policy"]["sensitivity"],
            "outer_specificity": r["policy"]["observed_specificity"],
            "train_specificity": r["train_policy"]["train_specificity"],
            "train_extreme_low_fraction": r["train_extreme_low_fraction"],
            "n_train": r["n_train"], "train_events": r["train_events"], "n_eval": r["n_eval"],
            "eval_events": r["eval_events"],
            "base_fit_seconds_sum": r["seconds"],
        }
        for v in ("raw", "calibrated"):
            for m in ("pauc", "ap", "auroc", "bce", "brier"):
                rec[f"outer_{v}_{m}"] = r[v][m]
                rec[f"train_{v}_{m}"] = r[f"train_{v}"][m]
        rec["raw_pauc_train_minus_outer"] = rec["train_raw_pauc"] - rec["outer_raw_pauc"]
        rec["raw_bce_outer_minus_train"] = rec["outer_raw_bce"] - rec["train_raw_bce"]

        if bi.size:
            for si in range(bi.shape[0]):
                stage = "main" if si == 0 else "pair"
                rec[f"final_{stage}_best_iter_mean"] = float(bi[si].mean())
                rec[f"final_{stage}_best_iter_min"] = float(bi[si].min())
                rec[f"final_{stage}_best_iter_max"] = float(bi[si].max())
                rec[f"final_{stage}_bags"] = int(bi.shape[1])
        cells.append(rec)
    cdf = pd.DataFrame(cells)
    assert len(cdf) == 120, len(cdf)
    cdf.to_csv(OUT / "model_level_summary.csv", index=False)


    sel = (cdf.groupby(["arm", "family", "selector", "selected_position", "selected_params"]).size()
           .rename("cells").reset_index())
    sel.to_csv(OUT / "candidate_selection_counts.csv", index=False)






    stop_rows = []
    for cp in sorted((ROOT / "cells").glob("r*/f*/*/completion.json")):
        cm = read(cp)
        fits = read(cp.parent / cm["attempt"] / "fits.json")
        r = read(cp.parent / cm["attempt"] / "result.json")
        for x in fits:
            bi = np.asarray(x.get("best_iteration") or [], dtype=float)
            if bi.size == 0:
                continue
            fam = r["family"]
            rounds = (cfg["families"]["REG"]["common_overrides"]["max_rounds"] if fam == "REG"
                      else x["params"]["max_rounds"])
            for si in range(bi.shape[0]):
                n_terms = 25 if si == 0 else len(x["pairs"])
                cap = rounds * n_terms
                for b in range(bi.shape[1]):
                    steps = float(bi[si, b])
                    stop_rows.append({"arm": r["arm"], "family": fam, "repeat": r["repeat"],
                                      "fold": r["fold"], "fit_kind": x["kind"],
                                      "fit_role": "final" if x["kind"] == "final" else x["kind"].split("_")[0],
                                      "stage": "main" if si == 0 else "pair", "bag": b, "max_rounds": rounds,
                                      "n_terms": n_terms, "step_cap": cap, "steps_executed": steps,
                                      "equivalent_rounds": steps / n_terms, "hit_step_cap": steps >= cap,
                                      "fraction_of_cap": steps / cap})
    sdf = pd.DataFrame(stop_rows)
    if len(sdf):
        stop = (sdf.groupby(["family", "arm", "fit_role", "stage"])
                .agg(bag_stage_instances=("steps_executed", "size"),
                     steps_mean=("steps_executed", "mean"), steps_median=("steps_executed", "median"),
                     steps_min=("steps_executed", "min"), steps_max=("steps_executed", "max"),
                     equiv_rounds_mean=("equivalent_rounds", "mean"), equiv_rounds_min=("equivalent_rounds", "min"),
                     equiv_rounds_max=("equivalent_rounds", "max"),
                     max_fraction_of_cap=("fraction_of_cap", "max"),
                     hit_step_cap=("hit_step_cap", "sum")).reset_index())
        stop["stopped_early"] = stop.bag_stage_instances - stop.hit_step_cap
        stop["semantics"] = "interpret 0.7.8 best_iteration_ = executed progress steps; cap = max_rounds*n_terms"
        stop.to_csv(OUT / "stopping_counts.csv", index=False)


    arm = cdf.groupby(["arm", "family", "selector"]).agg(
        cells=("arm", "size"),
        train_raw_pauc_mean=("train_raw_pauc", "mean"), outer_raw_pauc_mean=("outer_raw_pauc", "mean"),
        raw_pauc_gap_mean=("raw_pauc_train_minus_outer", "mean"),
        train_raw_bce_mean=("train_raw_bce", "mean"), outer_raw_bce_mean=("outer_raw_bce", "mean"),
        outer_calibrated_bce_mean=("outer_calibrated_bce", "mean"),
        raw_bce_gap_mean=("raw_bce_outer_minus_train", "mean"),
        train_extreme_low_fraction_mean=("train_extreme_low_fraction", "mean"),
        slope_mean=("effective_calibration_slope", "mean"), slope_min=("effective_calibration_slope", "min"),
        slope_max=("effective_calibration_slope", "max"),
        orientation_flags=("calibration_orientation_flag", "sum"), degenerate_flags=("calibration_degenerate_flag", "sum"),
        outer_sensitivity_mean=("outer_sensitivity", "mean"), outer_specificity_mean=("outer_specificity", "mean"),
        zero_pair_models=("zero_pair_model", "sum"), nonzero_pairs_mean=("nonzero_pairs", "mean"),
        nonzero_pairs_min=("nonzero_pairs", "min"),
        boundary_selected=("selected_on_grid_boundary", "sum"),
        base_fit_seconds_sum=("base_fit_seconds_sum", "sum")).reset_index()
    arm.to_csv(OUT / "arm_diagnostics.csv", index=False)


    scr = []
    for mp in sorted((ROOT / "screening").glob("*/manifest.json")):
        m = read(mp)
        z = np.load(mp.parent / "rankings.npz")
        subs = z["sub_strengths"]
        scr.append({"key": m["key"], "family": m["identity"]["family"], "repeat": m["identity"]["repeat"],
                    "completed_attempt": m["attempt"], "attempt_dirs": len(list(mp.parent.glob("attempt_*"))),
                    "full_all_zero": bool(np.all(z["full_strength"] == 0)),
                    "full_nonzero_pairs": int((z["full_strength"] > 0).sum()),
                    "sub_all_zero": int(sum(np.all(s == 0) for s in subs)), "subsamples": int(len(subs)),
                    "fits": len(m["fits"]), "fit_seconds": float(sum(f["seconds"] for f in m["fits"]))})
    scdf = pd.DataFrame(scr)
    scdf.drop(columns=["key"]).to_csv(OUT / "screening_contexts.csv", index=False)
    scr_sum = scdf.groupby("family").agg(contexts=("family", "size"), full_all_zero=("full_all_zero", "sum"),
                                         full_nonzero_pairs_min=("full_nonzero_pairs", "min"),
                                         full_nonzero_pairs_median=("full_nonzero_pairs", "median"),
                                         sub_rankings=("subsamples", "sum"), sub_all_zero=("sub_all_zero", "sum"),
                                         screening_fits=("fits", "sum"), fit_seconds=("fit_seconds", "sum"),
                                         contexts_needing_second_attempt=("attempt_dirs", lambda s: int((s > 1).sum()))
                                         ).reset_index()
    scr_sum.to_csv(OUT / "screening_degeneracy.csv", index=False)


    events = [json.loads(l) for l in (ROOT / "fit_events.jsonl").read_text().splitlines() if l.strip()]
    starts = {e["fit_id"]: e for e in events if e["event"] == "start"}
    done = {e["fit_id"]: e for e in events if e["event"] == "complete"}
    failed = [e for e in events if e["event"] == "failed"]
    start_counts = Counter(e["fit_id"] for e in events if e["event"] == "start")
    unfinished = sorted(set(starts) - set(done))

    attempt_info = []
    for d in sorted((ROOT / "cells").glob("r*/f*/*")):
        cm = read(d / "completion.json")
        for a in sorted(d.glob("attempt_*")):
            fits = read(a / "fits.json") if (a / "fits.json").exists() else []
            attempt_info.append({"cell": str(d.relative_to(ROOT / "cells")), "attempt": a.name,
                                 "used_for_result": a.name == cm["attempt"], "recorded_base_fits": len(fits),
                                 "failure_receipt": (a / "failure.json").exists(),
                                 "fit_seconds": float(sum(x["seconds"] for x in fits))})
    adf = pd.DataFrame(attempt_info)
    adf.to_csv(OUT / "cell_attempts.csv", index=False)
    scr_attempts = []
    for d in sorted((ROOT / "screening").iterdir()):
        if not d.is_dir():
            continue
        man = read(d / "manifest.json") if (d / "manifest.json").exists() else None
        for a in sorted(d.glob("attempt_*")):
            fits = read(a / "fits.json") if (a / "fits.json").exists() else []
            scr_attempts.append({"context": d.name[:16], "attempt": a.name,
                                 "used_for_result": bool(man and man["attempt"] == a.name),
                                 "recorded_fits": len(fits), "failure_receipt": (a / "failure.json").exists()})
    sadf = pd.DataFrame(scr_attempts)
    sadf.to_csv(OUT / "screening_attempts.csv", index=False)
    state = read(ROOT / "run_state.json")
    sessions = [{"index": i, "start_utc": datetime.fromtimestamp(s["start"], timezone.utc).isoformat(),
                 "end_utc": datetime.fromtimestamp(s["end"], timezone.utc).isoformat() if s.get("end") else None,
                 "seconds": (s["end"] - s["start"]) if s.get("end") else None,
                 "interrupted": bool(s.get("interrupted", False)), "reason": s.get("reason")}
                for i, s in enumerate(state["sessions"])]
    by_session = defaultdict(lambda: Counter())
    for e in events:
        if e["event"] != "complete":
            continue
        st = starts.get(e["fit_id"], {}).get("utc")
        idx = next((i for i, s in enumerate(state["sessions"]) if st is not None and s["start"] <= st <= (s.get("end") or 1e18)), None)
        by_session[idx][e["kind"]] += 1
        by_session[idx]["native_bags"] += e.get("native_bags", 0)
        by_session[idx]["seconds"] += e.get("seconds", 0.0)
    abandoned_cell_fits = int(adf[~adf.used_for_result].recorded_base_fits.sum())
    abandoned_screen_fits = int(sadf[~sadf.used_for_result].recorded_fits.sum()) if len(sadf) else 0
    complete_ev = [e for e in events if e["event"] == "complete"]
    accounting = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "clean_run_ceiling": {"base_fits": cfg["matrix"]["base_fits"], "screening_fits": cfg["matrix"]["screening_fits"],
                              "total": cfg["matrix"]["total_fits_cap_before_retries"]},
        "fit_events": {"started": int(sum(start_counts.values())),
                       "duplicate_fit_ids_started": int(sum(c > 1 for c in start_counts.values())),
                       "completed": len(complete_ev), "failed_events": len(failed),
                       "started_never_completed": len(unfinished),
                       "unfinished_fit_kinds": dict(Counter(starts[f]["kind"] for f in unfinished)),
                       "base_completed": sum(e["kind"] == "base" for e in complete_ev),
                       "screen_completed": sum(e["kind"] == "screen" for e in complete_ev),
                       "native_bags_completed": sum(e.get("native_bags", 0) for e in complete_ev),
                       "summed_fit_seconds_completed": float(sum(e.get("seconds", 0.0) for e in complete_ev)),
                       "summed_fit_seconds_by_kind": {k: float(sum(e.get("seconds", 0.0) for e in complete_ev if e["kind"] == k))
                                                      for k in ("base", "screen")}},
        "used_fits": {"base_records_in_completed_cells": int(adf[adf.used_for_result].recorded_base_fits.sum()),
                      "screening_records_in_completed_contexts": int(scdf.fits.sum())},
        "repeated_work_from_interruption": {
            "abandoned_partial_cell_attempts": int((~adf.used_for_result).sum()),
            "completed_base_fits_in_abandoned_cell_attempts": abandoned_cell_fits,
            "abandoned_partial_screening_attempts": int((~sadf.used_for_result).sum()) if len(sadf) else 0,
            "completed_screening_fits_in_abandoned_attempts": abandoned_screen_fits,
            "cause": "user-directed ownership transfer: Codex stopped its coordinator mid-run (2026-11-27T06:52:32Z); "
                     "Claude resumed via the runner's attempt_002 recovery path",
            "failure_receipts": int(adf.failure_receipt.sum()) + (int(sadf.failure_receipt.sum()) if len(sadf) else 0)},
        "completed_fits_by_session": {str(k): dict(v) for k, v in by_session.items()},
        "sessions": sessions,
        "active_hours_charged": state["active_seconds"] / 3600,
        "wall_cap_hours": cfg["operations"]["wall_cap_hours"],
        "timing_note": "Per-fit seconds start after REG bag construction and exclude it; session seconds are coordinator wall "
                       "time including dataset loading, bag construction, screening/FAST measurement and I/O. Summed fit "
                       "seconds are not end-to-end training cost.",
        "external_access": False,
    }
    write_json(OUT / "execution_accounting.json", accounting)
    print(json.dumps({"models": len(cdf), "screen_contexts": len(scdf), "accounting": accounting["fit_events"],
                      "repeated": accounting["repeated_work_from_interruption"]}, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
