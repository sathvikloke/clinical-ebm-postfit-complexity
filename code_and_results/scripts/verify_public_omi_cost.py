#!/usr/bin/env python3






from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import pandas as pd

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts/public_omi"
COST = ROOT / "artifacts/public_omi_analysis/v1/cost"
CORE = ("C_BCE", "C_AUX_STEMI", "M_FULL")
RTOL, ATOL = 1e-12, 1e-8


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def normalized(value):
    if isinstance(value, str) and value.startswith("["):
        return json.loads(value)
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return value


def compare(actual, expected, location, errors):
    actual, expected = normalized(actual), normalized(expected)
    if isinstance(expected, dict):
        require(set(actual) == set(expected), f"{location}: field set mismatch")
        for key in expected:
            compare(actual[key], expected[key], f"{location}.{key}", errors)
    elif isinstance(expected, list):
        require(len(actual) == len(expected), f"{location}: length mismatch")
        for i, (a, e) in enumerate(zip(actual, expected)):
            compare(a, e, f"{location}[{i}]", errors)
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        require(isinstance(actual, (int, float)), f"{location}: missing numeric value")
        require(math.isclose(actual, expected, rel_tol=RTOL, abs_tol=ATOL),
                f"{location}: saved={actual!r}, recomputed={expected!r}")
        errors.append(abs(actual - expected))
    else:
        require(actual == expected, f"{location}: saved={actual!r}, recomputed={expected!r}")


def table(name, rows, keys, checks):
    saved = pd.read_csv(COST / name).to_dict("records")
    order = lambda row: tuple(str(row[k]) for k in keys)
    errors = []
    compare(sorted(saved, key=order), sorted(rows, key=order), name, errors)
    checks[name] = {"rows": len(rows), "numeric_fields_checked": len(errors),
                    "max_absolute_error": max(errors, default=0)}


def verify():
    summary = read(COST / "summary.json")
    inventory = read(ART / "queue/inventory.json")
    freeze = read(ART / "freeze/analysis_freeze.json")
    manifest = read(ROOT / "artifacts/public_omi_analysis/v1/inputs/manifest.json")
    sources = dict(summary["sources"])
    require(len(sources) == 234, "Expected 234 original recipe/result files")
    sources["artifacts/public_omi/queue/inventory.json"] = freeze["inventory_sha256"]
    for entry in manifest["input_files"]:
        if entry["path"].endswith(("queue/inventory.json", "freeze/analysis_freeze.json")):
            sources[entry["path"]] = entry["sha256"]
    for name in ("model", "train"):
        sources[f"src/ecg_public/{name}.py"] = summary[f"source_{name}_sha256"]
    for name, expected in sources.items():
        require(sha(ROOT / name) == expected, f"Source hash mismatch: {name}")
    require(freeze["freeze_sha256"] == summary["source_freeze_digest"], "Freeze mismatch")
    cells = [c for c in inventory["cells"] if c["kind"] == "fit"]
    require(len(cells) == 117, "Expected 117 non-alias fits")
    fits, results, specs = [], {}, {}
    for cell in cells:
        cid = cell["cell_id"]
        result = read(ART / "runs" / cid / "result.json")
        recipe = read(ART / "runs" / cid / "recipe.json")
        spec, hist, selected = recipe["spec"], result["history"], result["inference_checkpoint"]
        require(result["status"] == "completed" and result["cell_id"] == cid, f"Fit status: {cid}")
        require(result["recipe_hash"] == recipe["recipe_hash"], f"Recipe linkage: {cid}")
        require(len(hist) == result["epochs"], f"Epoch history coverage: {cid}")
        require(sum(h["steps"] for h in hist) == result["updates"], f"Update coverage: {cid}")
        total = lambda field: sum(h[field] for h in hist)
        slots, anchors = total("supervised_slots"), total("pair_anchors")
        fits.append({"cell_id": cid, "family": cell["family"], "method": cell["method"],
            "seed": cell["seed"], "trial": cell.get("trial"), "epochs_completed": result["epochs"],
            "optimizer_updates": result["updates"], "selected_epoch": selected.get("epoch"),
            "selected_updates": selected["updates"], "selected_policy": selected["policy"],
            "wall_seconds_recorded": result["wall_seconds"], "sum_epoch_seconds": total("seconds"),
            "training_patients": result["training_patients"], "training_records": result["training_records"],
            "parameter_count_training": result["parameter_count"],
            "terminal_driver_allocated_bytes": result["driver_allocated_bytes"],
            "supervised_slots": slots, "pair_anchors": anchors, "pair_support_fraction": anchors / slots,
            "pair_anchors_per_epoch_min": min(h["pair_anchors"] for h in hist),
            "pair_anchors_per_epoch_max": max(h["pair_anchors"] for h in hist),
            "missing_positive": total("missing_positive"), "missing_negative": total("missing_negative"),
            "negative_count_distribution": [sum(h["negative_count_distribution"][i] for h in hist) for i in range(5)],
            "gathered_records_sum": total("gathered_unique_records"),
            **{k: spec["hyperparameters"].get(k) for k in ("learning_rate", "pair_weight", "aux_weight")},
            "training_source_sha256": recipe["training_source_sha256"]})
        results[cid], specs[cid] = result, spec
    byid = {f["cell_id"]: f for f in fits}
    families = []
    for family in sorted({f["family"] for f in fits}):
        rows = [f for f in fits if f["family"] == family]
        families.append({"family": family, "fits": len(rows),
            "sum_fit_wall_hours": sum(r["wall_seconds_recorded"] for r in rows) / 3600,
            "sum_optimizer_updates": sum(r["optimizer_updates"] for r in rows),
            "sum_completed_epochs": sum(r["epochs_completed"] for r in rows)})
    selected = [{**byid[c["artifact_cell"]], "export_cell": c["cell_id"]}
                for c in freeze["cells"] if c["family"] == "E1" and c["method"] in CORE]
    search = []
    for method in CORE:
        rows = [f for f in fits if f["family"] == "E1" and f["method"] == method]
        tuning = [f for f in rows if f["trial"] is not None]
        chosen = [f for f in selected if f["method"] == method]
        require(len(chosen) == 3, f"Selected seed count: {method}")
        search.append({"method": method, "total_fits": len(rows), "tuning_fits": len(tuning),
            "all_six_fit_hours": sum(f["wall_seconds_recorded"] for f in rows) / 3600,
            "four_tuning_fit_hours": sum(f["wall_seconds_recorded"] for f in tuning) / 3600,
            "selected_three_fit_hours": sum(f["wall_seconds_recorded"] for f in chosen) / 3600})
    support = []
    for f in fits:
        if f["family"] not in ("E2", "E3", "E5"):
            continue
        support.append({**{k: f[k] for k in ("family", "method", "seed", "cell_id", "training_patients", "training_records", "supervised_slots", "pair_anchors", "missing_positive", "missing_negative")},
            "budget": str(round(100 * specs[f["cell_id"]].get("budget", 1))),
            "epochs": f["epochs_completed"], "updates": f["optimizer_updates"],
            "support_fraction": f["pair_support_fraction"],
            "all_pair_anchors_have_four_negatives": f["negative_count_distribution"] == [0, 0, 0, 0, f["pair_anchors"]] if f["pair_anchors"] else None})
    support_summary = []
    for key in dict.fromkeys((f["family"], f["budget"], f["method"]) for f in support):
        rows = [f for f in support if (f["family"], f["budget"], f["method"]) == key]
        support_summary.append({"family": key[0], "budget": key[1], "method": key[2], "fits": len(rows),
            "patient_counts": sorted({f["training_patients"] for f in rows}),
            "record_counts": sorted({f["training_records"] for f in rows}),
            "support_min": min(f["support_fraction"] for f in rows), "support_max": max(f["support_fraction"] for f in rows),
            "four_negatives_all": all(f["all_pair_anchors_have_four_negatives"] for f in rows) if rows[0]["pair_anchors"] else None,
            "missing_positive_total": sum(f["missing_positive"] for f in rows),
            "missing_negative_total": sum(f["missing_negative"] for f in rows)})

    module_spec = importlib.util.spec_from_file_location("omi_cost_model", ROOT / "src/ecg_public/model.py")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    count = lambda net: sum(p.numel() for p in net.parameters()) if net is not None else 0
    architecture = []
    for method in CORE:
        net = module.OMINet(2027, projector=method == "M_FULL", aux_head=method == "C_AUX_STEMI")
        architecture.append({"method": method, "training_parameters_recomputed": count(net),
            "inference_path_parameters": count(net.backbone) + count(net.head),
            "backbone_parameters": count(net.backbone), "omi_head_parameters": count(net.head),
            "projector_parameters": count(net.projector), "aux_head_parameters": count(net.aux)})
    shuffle = []
    for stream in ("2031", "2032"):
        fractions = [h["assignment"][stream]["unchanged_fraction"] for cid, r in results.items()
                     if cid.startswith("E3__REAL__") for h in r["history"]]
        require(len(fractions) == 18, "Expected 18 real-arm seed/epoch assignment contexts")
        shuffle.append({"stream": stream, "unique_real_arm_seed_epoch_contexts": len(fractions),
            "unchanged_fraction_min": min(fractions), "unchanged_fraction_mean": sum(fractions) / len(fractions),
            "unchanged_fraction_max": max(fractions)})
    checks = {}
    for name, rows, keys in [("fit_costs.csv", fits, ["cell_id"]), ("family_costs.csv", families, ["family"]),
            ("selected_e1.csv", selected, ["export_cell"]), ("e1_search_cost.csv", search, ["method"]),
            ("architecture.csv", architecture, ["method"])]:
        table(name, rows, keys, checks)
    table("support.csv", [{**r, "budget": int(r["budget"])} for r in support], ["cell_id"], checks)
    errors = []
    compare(read(COST / "support_summary.json"), support_summary, "support_summary.json", errors)
    checks["support_summary.json"] = {"rows": len(support_summary), "numeric_fields_checked": len(errors), "max_absolute_error": max(errors)}
    values = {"all_fits": len(fits), "families": families, "selected_e1": selected, "e1_search_cost": search,
              "architecture": architecture, "shuffle_assignment_unchanged": shuffle,
              "recorded_total_fit_wall_hours": sum(f["wall_seconds_recorded"] for f in fits) / 3600}
    errors = []
    for key, value in values.items():
        compare(summary[key], value, f"summary.json.{key}", errors)
    checks["summary.json"] = {"numeric_fields_checked": len(errors), "max_absolute_error": max(errors)}
    return {"status": "PASS", "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "generator_provenance": "Original ad-hoc cost generator command unknown; this is a separately authored independent reproduction verifier.",
        "command": ".venv/bin/python scripts/verify_public_omi_cost.py", "verifier_sha256": sha(Path(__file__)),
        "source_hashes_verified": sources, "output_hashes_verified": {p.name: sha(p) for p in COST.iterdir() if p.is_file()},
        "checks": checks, "all_fits": len(fits), "optimizer_updates": sum(f["optimizer_updates"] for f in fits),
        "recorded_total_fit_wall_hours": values["recorded_total_fit_wall_hours"], "e1_search_cost": search,
        "architecture": architecture, "support_summary": support_summary, "shuffle_assignment_unchanged": shuffle,
        "numeric_tolerance": {"absolute": ATOL, "relative": RTOL},
        "limits": [summary["wall_time_definition"], summary["memory_definition"],
                   "Uses aggregate recorded execution metadata; no patient data, model forward pass, training or new timing measurement."]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, help="Write a new JSON receipt; existing paths are never overwritten")
    args = parser.parse_args()
    try:
        evidence = verify()
        if args.receipt:
            with args.receipt.open("x") as handle:
                json.dump(evidence, handle, indent=2, sort_keys=True, allow_nan=False)
                handle.write("\n")
        print(json.dumps(evidence, sort_keys=True, allow_nan=False))
    except Exception as exc:
        print(json.dumps({"status": "FAIL", "error_type": type(exc).__name__, "error": str(exc)}))
        sys.exit(1)
