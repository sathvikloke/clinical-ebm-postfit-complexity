







from __future__ import annotations

import csv
import fnmatch
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .common import PROJECT_ROOT, digest_json, sha256_file, training_source_identity, write_json

SEEDS = (2027, 2028, 2029)
SPEC_DOC = PROJECT_ROOT / "docs" / "BIBM_RESULTS_FIRST_CONTINUATION_2026-11-14.md"
RECIPE = PROJECT_ROOT / "configs" / "public_omi_recipe.json"

PERMITTED_INPUTS = (
    "queue/inventory.json", "queue/events.jsonl",
    "runs/*/result.json", "runs/*/recipe.json", "runs/*/.lock", "runs/*/events.jsonl", "runs/*/train.log",
    "runs/*/val_logits_selected.parquet", "runs/*/selected.pt", "runs/*/final.pt",
    "selection/trial_*.json", "selection/bstar.json",
    "data/training_control.parquet", "data/dataset_manifest.json", "data/split_summary.json",
    "PROJECT:configs/public_omi_recipe.json", "PROJECT:configs/public_omi_priority.json",
    "PROJECT:docs/BIBM_RESULTS_FIRST_CONTINUATION_2026-11-14.md",
)
FORBIDDEN_FRAGMENTS = ("locked_labels", "clinical_labels", "analysis_masks", "partition_records",
                       "representative_records", "source_records", "freeze/", "export/")
DEFINITIONS = {
    "val_ap": "sklearn.metrics.average_precision_score(omi, raw_logit) over validation representatives, "
              "recorded by the trainer for the inference checkpoint (best-validation checkpoint; final checkpoint "
              "for fixed-update E2/E3 cells)",
    "val_bce": "unweighted mean torch binary_cross_entropy_with_logits(raw_logit, omi) over the same population",
    "missing": "empty cell in CSV / null in JSON; never zero. Nonfinite recorded values are reported as missing "
               "with nonfinite_flag=True",
    "diff": "method minus comparator, same seed; AP higher is better, BCE lower is better",
    "mean_3seed": "populated only when all three matched seed pairs exist",
}
CAVEATS = [
    "Selected development evidence: validation AP chose trials and checkpoints, so values carry selection optimism.",
    "Not the registered final analysis (locked-test partial AUROC etc.); no locked data were read.",
    "Seeds are repeated trainings on the same patients, not independent cohorts; no confidence statement is made.",
    "Seed-2027 selected fits are the tuning trials themselves and are not independent confirmation of tuning.",
    "driver_allocated_bytes is a terminal MPS allocator observation, not measured peak memory.",
    "Elapsed seconds are wall time on a shared M4 Pro with concurrent workers, not dedicated accelerator time; "
    "see concurrency columns. Resumed runs exclude the lost partial epoch.",
    "Energy, monetary cost, deployment latency and verified peak memory are not measured (null).",
    "This snapshot declares no contribution and triggers no tuning, seed or scope change; Codex interprets it.",
]


class _Reader:


    def __init__(self, root):
        self.root = Path(root).resolve()
        self.read = set()

    def _check(self, path):
        path = Path(path).resolve()
        if str(path).startswith(str(self.root) + "/"):
            rel = str(path.relative_to(self.root))
        elif str(path).startswith(str(PROJECT_ROOT.resolve()) + "/"):
            rel = "PROJECT:" + str(path.relative_to(PROJECT_ROOT.resolve()))
        else:
            raise PermissionError(f"development snapshot may not read {path}")
        if any(f in rel for f in FORBIDDEN_FRAGMENTS) or not any(fnmatch.fnmatchcase(rel, p) for p in PERMITTED_INPUTS):
            raise PermissionError(f"development snapshot may not read {rel}")
        self.read.add(rel)
        return path

    def json(self, path):
        return json.loads(self._check(path).read_text())

    def jsonl(self, path):
        p = self._check(path)
        return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []

    def parquet(self, path, columns=None):
        return pd.read_parquet(self._check(path), columns=columns)

    def sha(self, path):
        return sha256_file(self._check(path))

    def exists(self, path):
        return self._check(path).exists()

    def mtime(self, path):
        p = self._check(path)
        return p.stat().st_mtime if p.exists() else None


def _finite(v):
    return v is not None and isinstance(v, (int, float)) and math.isfinite(v)


def _num(v):
    return float(v) if _finite(v) else None


def _ap(y, s):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, s))


def _bce(y, s):
    s = np.asarray(s, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return float(np.mean(np.maximum(s, 0) - s * y + np.log1p(np.exp(-np.abs(s)))))


def _select(trials):

    winner = trials[0]
    for row in trials[1:]:
        if row[1] > winner[1] + 1e-8 or (abs(row[1] - winner[1]) <= 1e-8 and row[2] < winner[2] - 1e-8):
            winner = row
    return winner[0]


def _segments(reader, root, cell_id, history, now, alive_lock):

    ev = [e for e in reader.jsonl(root / "runs" / cell_id / "events.jsonl") if e["event"] in ("start", "resume")]
    done = [e for e in reader.jsonl(root / "runs" / cell_id / "events.jsonl") if e["event"] == "completed"]
    secs = {h["epoch"]: h.get("seconds", 0.0) for h in (history or [])}
    out = []
    for i, e in enumerate(ev):
        nxt = ev[i + 1] if i + 1 < len(ev) else None
        if nxt is not None:
            if history:
                end = e["time"] + sum(secs.get(k, 0.0) for k in range(e["epoch"] + 1, nxt["epoch"] + 1))
                out.append((e["time"], min(end, nxt["time"]), True))
            else:
                out.append((e["time"], nxt["time"], True))
        elif done:
            out.append((e["time"], done[-1]["time"], False))
        elif alive_lock:
            out.append((e["time"], now, False))
        else:
            log_m = reader.mtime(root / "runs" / cell_id / "train.log")
            out.append((e["time"], max(e["time"], log_m or e["time"]), True))
    return out


def _overlap(a, b):
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def _light_state(reader, root, cid):

    import os
    import socket
    rp = root / "runs" / cid / "result.json"
    if reader.exists(rp) and reader.json(rp).get("status") == "completed":
        return "completed"
    lp = root / "runs" / cid / ".lock"
    if reader.exists(lp):
        try:
            info = reader.json(lp)
            os.kill(int(info["pid"]), 0)
            alive = info.get("host") == socket.gethostname()
        except PermissionError:
            alive = True
        except (OSError, ValueError, KeyError):
            alive = False
        return "running" if alive else "interrupted"
    return "not_completed"


def _pair_cell(cell, cfg, bstar):
    if cell["family"] in ("E2", "E3"):
        return True
    method = cell["method"]
    if method == "BSTAR":
        if bstar is None:
            return True
        method = bstar["bstar"]
    return cfg["methods"][method].get("pair") is not None


def control_cells(cells, family):


    fits = [c for c in cells if c["family"] == family and c["kind"] == "fit"]
    arms = list(dict.fromkeys(c["method"] for c in fits))
    return arms, {a: [c["cell_id"] for c in fits if c["method"] == a] for a in arms}


def build_snapshot(root, label=None, now=None, notes=None):
    root = Path(root)
    reader = _Reader(root)
    now = now or time.time()
    stamp = datetime.fromtimestamp(now, timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    label = label or "manual"
    out_dir = root / "development" / f"{stamp}_{label}"
    out_dir.mkdir(parents=True, exist_ok=False)

    inventory = reader.json(root / "queue" / "inventory.json")
    cells = inventory["cells"]
    by_id = {c["cell_id"]: c for c in cells}
    cfg = reader.json(RECIPE)
    baselines = list(cfg["baseline_eligible_simplicity_order"])

    control = reader.parquet(root / "data" / "training_control.parquet",
                             columns=["record_id", "partition", "is_representative", "omi"])
    val = control[(control["partition"] == "val") & control["is_representative"]].sort_values("record_id")
    if set(val["partition"]) != {"val"}:
        raise AssertionError("validation table contains non-validation rows")
    val_keys = val["record_id"].astype(str).tolist()
    keyset_sha = hashlib.sha256("\n".join(val_keys).encode()).hexdigest()
    labels = val[["record_id", "omi"]].reset_index(drop=True)
    y_by_key = dict(zip(labels["record_id"].astype(str), labels["omi"].astype(int)))
    n_val, n_pos = len(labels), int(labels["omi"].sum())

    bstar = reader.json(root / "selection" / "bstar.json") if reader.exists(root / "selection" / "bstar.json") else None
    states = {c["cell_id"]: _light_state(reader, root, c["cell_id"]) for c in cells if c["kind"] == "fit"}
    current_training_sha = training_source_identity()["training_source_sha256"]
    data_sha = reader.sha(root / "data" / "dataset_manifest.json")
    split_sha = reader.sha(root / "data" / "split_summary.json")


    results, logits_frames, rows = {}, [], []
    pair_flag = {c["cell_id"]: _pair_cell(c, cfg, bstar) for c in cells if c["kind"] == "fit"}
    for c in cells:
        if c["kind"] != "fit":
            continue
        cid = c["cell_id"]
        rpath = root / "runs" / cid / "result.json"
        if not reader.exists(rpath):
            continue
        res = reader.json(rpath)
        if res.get("status") != "completed":
            continue
        results[cid] = res
    lock_alive = {cid for cid, s in states.items() if s == "running"}
    segs = {}
    for c in cells:
        if c["kind"] != "fit":
            continue
        cid = c["cell_id"]
        if reader.exists(root / "runs" / cid / "events.jsonl"):
            segs[cid] = _segments(reader, root, cid, (results.get(cid) or {}).get("history"), now, cid in lock_alive)

    for cid, res in results.items():
        c = by_id[cid]
        rec = reader.json(root / "runs" / cid / "recipe.json")
        spec = rec["spec"]
        inf = res["inference_checkpoint"]
        hist = res.get("history") or []
        ap = inf.get("val_ap", inf.get("final_val_ap"))
        bce = inf.get("val_bce", inf.get("final_val_bce"))
        ckpt = root / "runs" / cid / inf["checkpoint"]
        ckpt_ok = reader.exists(ckpt) and reader.sha(ckpt) == inf["checkpoint_sha256"]
        lpath = root / "runs" / cid / "val_logits_selected.parquet"
        keyset_ok, recompute_ap, recompute_bce = False, None, None
        if reader.exists(lpath):
            lg = reader.parquet(lpath)
            lg["record_id"] = lg["record_id"].astype(str)
            keyset_ok = sorted(lg["record_id"]) == val_keys and not lg["record_id"].duplicated().any()
            if keyset_ok and np.isfinite(lg["logit"].to_numpy()).all():
                yy = lg["record_id"].map(y_by_key).to_numpy()
                recompute_ap, recompute_bce = _ap(yy, lg["logit"]), _bce(yy, lg["logit"])
                logits_frames.append(pd.DataFrame({"cell_id": cid, "record_id": lg["record_id"], "logit": lg["logit"]}))
        identity_ok = (rec["dataset_manifest_sha256"] == data_sha and rec["split_summary_sha256"] == split_sha)
        epochs = [h["epoch"] for h in hist]
        my_segs = segs.get(cid, [])
        ov_pair = ov_non = 0.0
        for other, osegs in segs.items():
            if other == cid:
                continue
            tot = sum(_overlap(a, b) for a in my_segs for b in osegs)
            if pair_flag.get(other):
                ov_pair += tot
            else:
                ov_non += tot
        span = sum(b - a for a, b, _ in my_segs) or None
        pair_cell = pair_flag[cid]
        zero_pair_epochs = sum(1 for h in hist if h.get("pair_anchors", 0) == 0) if pair_cell else None
        assign = [h["assignment"] for h in hist if h.get("assignment")]
        unchanged = None
        if assign:
            vals = [v.get("unchanged_fraction") for a in assign for v in a.values() if _finite(v.get("unchanged_fraction"))]
            unchanged = float(np.mean(vals)) if vals else None
        condition = {"E5": f"label_budget_{c.get('budget')}", "E6": "native_resolution"}.get(c["family"], "full_data")
        invalid = []
        if not ckpt_ok:
            invalid.append("checkpoint_digest")
        if not keyset_ok:
            invalid.append("validation_keyset")
        if not identity_ok:
            invalid.append("data_or_split_identity")
        if not (_finite(ap) and _finite(bce)):
            invalid.append("nonfinite_metric")
        rows.append({
            "cell_id": cid, "family": c["family"], "method": c["method"],
            "resolved_method": spec.get("resolved_method") or c["method"], "trial": c.get("trial") or "",
            "seed": c["seed"], "condition": condition, "input_contract": spec.get("input_contract", "primary"),
            "budget": c.get("budget"), "run_dir": f"runs/{cid}", "state": states[cid],
            "artifact_valid": not invalid, "invalid_reasons": ";".join(invalid),
            "pair_cell": pair_cell,
            "training_source_sha256": rec["training_source_sha256"],
            "training_source_matches_current": rec["training_source_sha256"] == current_training_sha,
            "recipe_config_sha256": rec["recipe_config_sha256"], "dataset_manifest_sha256": rec["dataset_manifest_sha256"],
            "split_summary_sha256": rec["split_summary_sha256"], "recipe_hash": res["recipe_hash"],
            "device": res.get("device"), "torch": rec.get("torch"),
            "hyperparameters": json.dumps(spec.get("hyperparameters"), sort_keys=True),
            "inference_policy": inf["policy"], "checkpoint_file": inf["checkpoint"],
            "checkpoint_sha256": inf["checkpoint_sha256"], "checkpoint_digest_verified": ckpt_ok,
            "selected_epoch": inf.get("epoch"), "selected_updates": inf.get("updates"),
            "epochs_executed": res["epochs"], "updates_executed": res["updates"], "stop_reason": res["stop_reason"],
            "max_epochs": cfg["max_epochs"], "patience": cfg["patience"], "fixed_updates": spec.get("fixed_updates"),
            "val_ap": _num(ap), "val_bce": _num(bce), "nonfinite_flag": not (_finite(ap) and _finite(bce)),
            "val_population": "validation_representatives", "n_val_representatives": res.get("validation_representatives"),
            "n_val_omi_positive": n_pos if keyset_ok else None,
            "logits_recomputed_ap_absdiff": abs(recompute_ap - ap) if recompute_ap is not None and _finite(ap) else None,
            "logits_recomputed_bce_absdiff": abs(recompute_bce - bce) if recompute_bce is not None and _finite(bce) else None,
            "history_complete": epochs == list(range(1, res["epochs"] + 1)),
            "first_epoch_val_ap": _num(hist[0]["val_ap"]) if hist else None,
            "last_epoch_val_ap": _num(hist[-1]["val_ap"]) if hist else None,
            "last_epoch_val_bce": _num(hist[-1]["val_bce"]) if hist else None,
            "last_train_supervised_loss": _num(hist[-1].get("train_supervised_loss")) if hist else None,
            "last_train_pair_loss": _num(hist[-1].get("train_pair_loss")) if hist else None,
            "pair_anchors_total": sum(h.get("pair_anchors", 0) for h in hist),
            "epochs_with_zero_pair_anchors": zero_pair_epochs,
            "missing_positive_total": sum(h.get("missing_positive", 0) for h in hist),
            "missing_negative_total": sum(h.get("missing_negative", 0) for h in hist),
            "positive_fallback_total": sum(h.get("positive_fallback", 0) for h in hist),
            "assignment_unchanged_fraction_mean": unchanged,
            "gathered_records_total": sum(h.get("gathered_unique_records", 0) for h in hist),
            "hard_candidates_encoded_total": sum(h.get("hard_candidates_encoded", 0) for h in hist),
            "wall_seconds": _num(res.get("wall_seconds")),
            "epoch_seconds_sum": float(sum(h.get("seconds", 0.0) for h in hist)),
            "resumed": len(my_segs) > 1, "run_segments": len(my_segs),
            "overlap_seconds_with_pair_cells": round(ov_pair, 1),
            "overlap_seconds_with_nonpair_cells": round(ov_non, 1),
            "span_seconds_estimated": round(span, 1) if span else None,
            "contention_class": ("pair_with_pair" if pair_cell and span and ov_pair > 0.1 * span else
                                 "mixed_or_shared" if span and (ov_pair + ov_non) > 0.1 * span else "mostly_solo"),
            "parameter_count": res.get("parameter_count"),
            "driver_allocated_bytes_terminal": res.get("driver_allocated_bytes"),
            "peak_memory_bytes": None, "energy_joules": None, "monetary_cost": None, "deployment_latency_ms": None,
        })
    fits = pd.DataFrame(rows)
    fit = {r["cell_id"]: r for r in rows}


    e1_methods = list(cfg["methods"])
    sel_rows, summary_rows = [], []
    selected_trial = {}
    for m in e1_methods:
        trials = [f"E1__{m}__t{k}__s2027" for k in range(4)]
        have = [t for t in trials if t in fit and fit[t]["artifact_valid"]]
        grid_complete = len(have) == 4
        recorded = None
        if reader.exists(root / "selection" / f"trial_{m}.json"):
            recorded = reader.json(root / "selection" / f"trial_{m}.json")
        st = None
        if grid_complete:
            st = _select([(t.split("__")[2], fit[t]["val_ap"], fit[t]["val_bce"]) for t in trials])
            if recorded and recorded["selected_trial"] != st:
                raise AssertionError(f"recorded selection for {m} disagrees with the prescribed rule")
        selected_trial[m] = st
        for seed in SEEDS:
            if seed == 2027:
                src = f"E1__{m}__{st}__s2027" if st else None
                status = "selected_after_complete_grid" if st else "incomplete_grid"
                alias = src
            else:
                src = f"E1__{m}__sel__s{seed}"
                alias = None
                if src in fit:
                    status = "selected_seed_complete" if fit[src]["artifact_valid"] else "invalid_artifact"
                elif not grid_complete:
                    status = "incomplete_grid"
                else:
                    status = "selected_seed_pending"
            r = fit.get(src) if src else None
            sel_rows.append({"method": m, "seed": seed, "status": status, "source_cell": src or "",
                             "alias_of": alias or "", "adds_independent_fit": seed != 2027,
                             "cell_state": states.get(src, "") if src else "",
                             "selected_trial": st or "", "val_ap": r["val_ap"] if r else None,
                             "val_bce": r["val_bce"] if r else None,
                             "selected_updates": r["selected_updates"] if r else None})
        seed_rows = [s for s in sel_rows if s["method"] == m]
        aps = [s["val_ap"] for s in seed_rows if s["status"] in ("selected_after_complete_grid", "selected_seed_complete")]
        bces = [s["val_bce"] for s in seed_rows if s["status"] in ("selected_after_complete_grid", "selected_seed_complete")]
        full = len(aps) == 3
        tune_wall = [fit[t]["wall_seconds"] for t in have]
        sel_fits = [fit[s["source_cell"]] for s in seed_rows if s["source_cell"] in fit]
        summary_rows.append({
            "family": "E1", "method_or_arm": m, "role": "proposed" if m == "M_FULL" else
            ("baseline" if m in baselines else "component_variant"),
            "tuning_trials_complete": len(have), "grid_status": "complete" if grid_complete else "incomplete",
            "selected_trial": st or "",
            "selected_hyperparameters": fit[f"E1__{m}__{st}__s2027"]["hyperparameters"] if st else "",
            "seeds_complete": len(aps),
            **{f"val_ap_s{s['seed']}": s["val_ap"] for s in seed_rows},
            **{f"val_bce_s{s['seed']}": s["val_bce"] for s in seed_rows},
            "val_ap_mean_3seed": float(np.mean(aps)) if full else None,
            "val_ap_min": min(aps) if aps else None, "val_ap_max": max(aps) if aps else None,
            "val_bce_mean_3seed": float(np.mean(bces)) if full else None,
            "tuning_search_wall_seconds": float(sum(tune_wall)) if tune_wall else None,
            "tuning_search_complete": grid_complete,
            "tuning_search_epochs": sum(fit[t]["epochs_executed"] for t in have),
            "tuning_search_updates": sum(fit[t]["updates_executed"] for t in have),
            "tuning_search_gathered_records": sum(fit[t]["gathered_records_total"] for t in have),
            "selected_fit_wall_seconds_mean": float(np.mean([f["wall_seconds"] for f in sel_fits])) if sel_fits else None,
            "selected_fits_resumed": sum(bool(f["resumed"]) for f in sel_fits),
            "selected_fits_pair_with_pair": sum(f["contention_class"] == "pair_with_pair" for f in sel_fits),
            "shared_fixed_updates": "",
        })
    for fam in ("E2", "E3"):
        arms, arm_ids = control_cells(cells, fam)
        for arm in arms:
            ids = arm_ids[arm]
            got = [fit[i] for i in ids if i in fit and fit[i]["artifact_valid"]]
            aps = [g["val_ap"] for g in got]
            summary_rows.append({
                "family": fam, "method_or_arm": arm, "role": "control_arm", "seeds_complete": len(got),
                **{f"val_ap_s{s}": fit[f"{fam}__{arm}__s{s}"]["val_ap"] if f"{fam}__{arm}__s{s}" in fit else None for s in SEEDS},
                **{f"val_bce_s{s}": fit[f"{fam}__{arm}__s{s}"]["val_bce"] if f"{fam}__{arm}__s{s}" in fit else None for s in SEEDS},
                "val_ap_mean_3seed": float(np.mean(aps)) if len(got) == 3 else None,
                "val_ap_min": min(aps) if aps else None, "val_ap_max": max(aps) if aps else None,
                "val_bce_mean_3seed": float(np.mean([g["val_bce"] for g in got])) if len(got) == 3 else None,
                "shared_fixed_updates": ";".join(sorted({str(g["fixed_updates"]) for g in got})),
                "grid_status": "", "selected_trial": "", "tuning_search_complete": "",
            })


    def seed_value(method, seed):
        row = next((s for s in sel_rows if s["method"] == method and s["seed"] == seed), None)
        if row and row["status"] in ("selected_after_complete_grid", "selected_seed_complete"):
            return row
        return None

    comps = []
    comparators = ["C_BCE"] + [b for b in baselines if b != "C_BCE"] + \
                  [m for m in e1_methods if m not in baselines and m != "M_FULL"]
    targets = [(f"M_FULL_vs_{c}", c, "specified_baseline" if c in baselines else "component_variant") for c in comparators]
    targets.append(("M_FULL_vs_final_BSTAR", bstar["bstar"] if bstar else None, "final_bstar"))
    for name, comp, kind in targets:
        diffs_ap, diffs_bce, pairs = [], [], 0
        for seed in SEEDS:
            m = seed_value("M_FULL", seed)
            cmp_ = seed_value(comp, seed) if comp else None
            missing = []
            if m is None:
                missing.append(f"M_FULL seed {seed}")
            if comp is None:
                missing.append("final B* not yet selected (needs all 9 baselines x 3 seeds)")
            elif cmp_ is None:
                missing.append(f"{comp} seed {seed}")
            row = {"comparison": name, "comparator": comp or "", "comparator_kind": kind, "seed": str(seed),
                   "m_source_cell": m["source_cell"] if m else "", "comparator_source_cell": cmp_["source_cell"] if cmp_ else "",
                   "m_val_ap": m["val_ap"] if m else None, "comparator_val_ap": cmp_["val_ap"] if cmp_ else None,
                   "diff_val_ap": None, "m_val_bce": m["val_bce"] if m else None,
                   "comparator_val_bce": cmp_["val_bce"] if cmp_ else None, "diff_val_bce": None,
                   "status": "complete" if not missing else "missing", "missing": "; ".join(missing),
                   "same_validation_keyset": None, "same_data_split_identity": None}
            if m and cmp_:
                a, b = fit[m["source_cell"]], fit[cmp_["source_cell"]]
                row["diff_val_ap"] = m["val_ap"] - cmp_["val_ap"]
                row["diff_val_bce"] = m["val_bce"] - cmp_["val_bce"]
                row["same_validation_keyset"] = bool(a["artifact_valid"] and b["artifact_valid"])
                row["same_data_split_identity"] = (a["dataset_manifest_sha256"] == b["dataset_manifest_sha256"]
                                                   and a["split_summary_sha256"] == b["split_summary_sha256"])
                diffs_ap.append(row["diff_val_ap"])
                diffs_bce.append(row["diff_val_bce"])
                pairs += 1
            comps.append(row)
        comps.append({"comparison": name, "comparator": comp or "", "comparator_kind": kind, "seed": "mean_3seed",
                      "diff_val_ap": float(np.mean(diffs_ap)) if pairs == 3 else None,
                      "diff_val_bce": float(np.mean(diffs_bce)) if pairs == 3 else None,
                      "status": "complete" if pairs == 3 else f"incomplete_{pairs}_of_3_pairs",
                      "missing": "" if pairs == 3 else "complete mean needs all three matched seed pairs",
                      "diff_val_ap_min": min(diffs_ap) if diffs_ap else None,
                      "diff_val_ap_max": max(diffs_ap) if diffs_ap else None})


    def fits_for(method):
        return [f"E1__{method}__t{k}__s2027" for k in range(4)] + [f"E1__{method}__sel__s{s}" for s in (2028, 2029)]

    def missing(ids):
        return [i for i in ids if not (i in fit and fit[i]["artifact_valid"])]

    e2_ids = sum(control_cells(cells, "E2")[1].values(), [])
    e3_ids = sum(control_cells(cells, "E3")[1].values(), [])
    readiness = {
        "M_FULL_tuning_complete": not missing(fits_for("M_FULL")[:4]),
        "M_FULL_selected_seeds_complete": not missing(fits_for("M_FULL")),
        "M_vs_C_BCE_complete": not missing(fits_for("M_FULL") + fits_for("C_BCE")),
        "baselines_complete_for_final_bstar": not missing(sum((fits_for(b) for b in baselines), [])),
        "final_bstar_selected": bstar is not None,
        "M_vs_final_BSTAR_complete": bstar is not None and not missing(fits_for("M_FULL")),
        "E2_complete": bool(e2_ids) and not missing(e2_ids),
        "E3_complete": bool(e3_ids) and not missing(e3_ids),
    }
    missing_by_question = {
        "M_vs_C_BCE": missing(fits_for("M_FULL") + fits_for("C_BCE")),
        "M_vs_final_BSTAR": missing(fits_for("M_FULL") + sum((fits_for(b) for b in baselines), [])),
        "E2_factorial": missing(e2_ids),
        "E3_assignment": missing(e3_ids),
    }


    def write_csv(name, data):
        frame = pd.DataFrame(data)
        frame.to_csv(out_dir / name, index=False, quoting=csv.QUOTE_MINIMAL)

    write_csv("all_fits.csv", fits.to_dict("records"))
    write_csv("selected_fits.csv", sel_rows)
    write_csv("method_summary.csv", summary_rows)
    write_csv("comparisons.csv", comps)
    labels.to_parquet(out_dir / "validation_labels.parquet", index=False)
    if logits_frames:
        pd.concat(logits_frames, ignore_index=True).to_parquet(out_dir / "validation_logits.parquet", index=False)
    files = {p.name: sha256_file(p) for p in sorted(out_dir.iterdir()) if p.is_file()}
    expected = {}
    for c in cells:
        if c["kind"] == "fit":
            expected[c["family"]] = expected.get(c["family"], 0) + 1
    available = {}
    for r in rows:
        available[r["family"]] = available.get(r["family"], 0) + 1
    manifest = {
        "schema_version": 1, "scope": "validation_representatives_only", "notes": notes,
        "purpose": "development_review_not_confirmatory", "label": label,
        "created_unix": now, "created_utc": stamp, "snapshot_dir": str(out_dir),
        "specification": {"path": str(SPEC_DOC.relative_to(PROJECT_ROOT)), "sha256": reader.sha(SPEC_DOC)},
        "reporting_source_sha256": {"src/ecg_public/devsnapshot.py": sha256_file(Path(__file__)),
                                    "src/ecg_public/queue.py": sha256_file(Path(__file__).with_name("queue.py"))},
        "training_source_sha256_current": current_training_sha,
        "training_source_sha256_in_fits": sorted({r["training_source_sha256"] for r in rows}),
        "dataset_manifest_sha256": data_sha, "split_summary_sha256": split_sha,
        "inventory_digest": digest_json(inventory), "recipe_config_sha256": reader.sha(RECIPE),
        "validation_keyset_sha256": keyset_sha, "n_validation_representatives": n_val,
        "n_validation_omi_positive": n_pos,
        "counts": {"expected_fit_cells": expected, "completed_fits_available": available,
                   "completed_fits_total": len(rows), "invalid_artifacts": int((~fits["artifact_valid"]).sum()) if len(fits) else 0,
                   "running_cells": sorted(lock_alive)},
        "readiness": readiness, "missing_by_question": missing_by_question,
        "final_bstar": bstar["bstar"] if bstar else None,
        "bstar_status": "final" if bstar else "pending (all nine baselines x three seeds required)",
        "definitions": DEFINITIONS, "caveats": CAVEATS,
        "locked_data_read": False, "inference_run": False, "freeze_or_export_invoked": False,
        "selection_files_written": False,
        "permitted_inputs": list(PERMITTED_INPUTS), "forbidden_fragments": list(FORBIDDEN_FRAGMENTS),
        "inputs_read_patterns": sorted({fnmatch_pattern(r) for r in reader.read}),
        "n_input_files_read": len(reader.read), "files": files,
    }
    manifest["manifest_digest"] = digest_json(manifest)
    write_json(out_dir / "manifest.json", manifest)
    write_json(root / "development" / "LATEST.json",
               {"snapshot_dir": str(out_dir), "label": label, "created_utc": stamp,
                "manifest_sha256": sha256_file(out_dir / "manifest.json")})
    return manifest


def fnmatch_pattern(rel):
    for pat in PERMITTED_INPUTS:
        if fnmatch.fnmatchcase(rel, pat):
            return pat
    return rel


MILESTONES = ("M_FULL_tuning_complete", "M_FULL_selected_seeds_complete", "final_bstar_selected",
              "attribution_controls_complete")


def milestones(root):

    root = Path(root)
    reader = _Reader(root)

    def done(cid):
        p = root / "runs" / cid / "result.json"
        return reader.exists(p) and reader.json(p).get("status") == "completed"
    m_tune = all(done(f"E1__M_FULL__t{k}__s2027") for k in range(4))
    cells = reader.json(root / "queue" / "inventory.json")["cells"]
    controls = sum(control_cells(cells, "E2")[1].values(), []) + sum(control_cells(cells, "E3")[1].values(), [])
    return {"M_FULL_tuning_complete": m_tune,
            "M_FULL_selected_seeds_complete": m_tune and all(done(f"E1__M_FULL__sel__s{s}") for s in (2028, 2029)),
            "final_bstar_selected": reader.exists(root / "selection" / "bstar.json"),
            "attribution_controls_complete": all(done(c) for c in controls)}


def refresh_on_milestones(root, log=print):

    root = Path(root)
    record_path = root / "development" / "milestones.json"
    record = json.loads(record_path.read_text()) if record_path.exists() else {}
    built = []
    for name, reached in milestones(root).items():
        if reached and name not in record:
            manifest = build_snapshot(root, label=name)
            record[name] = {"snapshot_dir": manifest["snapshot_dir"], "created_utc": manifest["created_utc"],
                            "manifest_digest": manifest["manifest_digest"]}
            write_json(record_path, record)
            built.append(name)
            log(f"development snapshot for {name}: {manifest['snapshot_dir']}")
    return built
