
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np

from .common import PROJECT_ROOT, digest_json, read_json, sha256_file, write_json

RECIPE_PATH = PROJECT_ROOT / "configs" / "public_omi_recipe.json"
SEEDS = (2027, 2028, 2029)


def recipe():
    return read_json(RECIPE_PATH)


def grid(method_cfg):
    keys = list(method_cfg["grid"])
    return [dict(zip(keys, values)) for values in itertools.product(*(method_cfg["grid"][k] for k in keys))]


def build_cells():
    cfg = recipe()
    cells = []
    for method, mcfg in cfg["methods"].items():
        for k, hp in enumerate(grid(mcfg)):
            cells.append({"cell_id": f"E1__{method}__t{k}__s2027", "family": "E1", "kind": "fit", "method": method,
                          "trial": f"t{k}", "seed": 2027, "hyperparameters": hp, "depends_on": [],
                          "resolve": None, "stopping": "early", "export": False})
        tune_ids = [f"E1__{method}__t{k}__s2027" for k in range(4)]
        cells.append({"cell_id": f"E1__{method}__sel__s2027", "family": "E1", "kind": "alias", "method": method,
                      "seed": 2027, "depends_on": tune_ids, "resolve": "selected_trial", "export": True,
                      "alias_rule": "selected seed-2027 tuning fit reused (identical recipe)"})
        for seed in SEEDS[1:]:
            cells.append({"cell_id": f"E1__{method}__sel__s{seed}", "family": "E1", "kind": "fit", "method": method,
                          "seed": seed, "depends_on": tune_ids, "resolve": "selected_hyperparameters",
                          "stopping": "early", "export": True})
    m_tune = [f"E1__M_FULL__t{k}__s2027" for k in range(4)]
    for arm in ("F00", "F10", "F01", "F11"):
        for seed in SEEDS:
            cells.append({"cell_id": f"E2__{arm}__s{seed}", "family": "E2", "kind": "fit", "method": arm, "seed": seed,
                          "depends_on": m_tune, "resolve": "factorial", "stopping": "fixed_updates", "export": True})
    for arm in ("REAL", "SHUF2031", "SHUF2032"):
        for seed in SEEDS:
            cells.append({"cell_id": f"E3__{arm}__s{seed}", "family": "E3", "kind": "fit", "method": arm, "seed": seed,
                          "depends_on": m_tune, "resolve": "assignment", "stopping": "fixed_updates", "export": True})
    selected = [c["cell_id"] for c in cells if c["family"] == "E1" and c.get("resolve") in ("selected_trial", "selected_hyperparameters")]
    for fraction in (50, 25):
        for method in ("C_BCE", "BSTAR", "M_FULL"):
            for seed in SEEDS:
                cells.append({"cell_id": f"E5__{method}__f{fraction}__s{seed}", "family": "E5", "kind": "fit",
                              "method": method, "seed": seed, "budget": fraction / 100, "depends_on": selected,
                              "resolve": "budget", "stopping": "early", "export": True,
                              "alias_rule": "BSTAR cells alias C_BCE cells when B* == C_BCE"})
    for method in ("BSTAR", "M_FULL"):
        for seed in SEEDS:
            cells.append({"cell_id": f"E6__{method}__s{seed}", "family": "E6", "kind": "fit", "method": method,
                          "seed": seed, "input_contract": "full_resolution", "depends_on": selected,
                          "resolve": "full_resolution", "stopping": "early", "export": True})
    return cells


def write_inventory(root):
    root = Path(root)
    cells = build_cells()
    body = {"schema_version": 1, "study_id": "acs_omi_public_v1", "recipe_sha256": sha256_file(RECIPE_PATH),
            "dataset_manifest_sha256": sha256_file(root / "data" / "dataset_manifest.json"),
            "split_summary_sha256": sha256_file(root / "data" / "split_summary.json"), "cells": cells}
    revision = digest_json(body)
    path = root / "queue" / "inventory.json"
    if path.exists():
        old = read_json(path)
        if old["inventory_revision"] == revision:
            return old
        archive = root / "queue" / f"inventory_{old['inventory_revision'][:12]}.json"
        write_json(archive, old)
        body["supersedes"] = old["inventory_revision"]
    fits = [c for c in cells if c["kind"] == "fit"]
    body["summary"] = {"cells": len(cells), "planned_fits": len(fits),
                       "by_family": {f: sum(c["family"] == f for c in fits) for f in ("E1", "E2", "E3", "E5", "E6")},
                       "planned_exports": sum(c.get("export", False) for c in cells),
                       "note": "E5 BSTAR cells become aliases if B* == C_BCE (decided mechanically on validation)"}
    body["inventory_revision"] = revision
    write_json(path, body)
    return body




def run_dir(root, cell_id):
    return Path(root) / "runs" / cell_id


def completed_result(root, cell_id):
    path = run_dir(root, cell_id) / "result.json"
    if not path.exists():
        return None
    result = read_json(path)
    return result if result.get("status") == "completed" else None


def select_trial(root, method):

    rows = []
    for k in range(4):
        result = completed_result(root, f"E1__{method}__t{k}__s2027")
        if result is None:
            return None
        best = result["inference_checkpoint"]
        rows.append((f"t{k}", best["val_ap"], best["val_bce"], result))
    winner = rows[0]
    for row in rows[1:]:
        if row[1] > winner[1] + 1e-8 or (abs(row[1] - winner[1]) <= 1e-8 and row[2] < winner[2] - 1e-8):
            winner = row
    spec = read_json(run_dir(root, f"E1__{method}__{winner[0]}__s2027") / "recipe.json")["spec"]
    record = {"method": method, "selected_trial": winner[0], "hyperparameters": spec["hyperparameters"],
              "selected_checkpoint_updates": winner[3]["inference_checkpoint"]["updates"],
              "trials": [{"trial": t, "val_ap": ap, "val_bce": b} for t, ap, b, _ in rows],
              "rule": "max validation AP; tie<1e-8 lower raw-logit BCE; then lexicographically smaller trial id"}
    write_json(Path(root) / "selection" / f"trial_{method}.json", record)
    return record


def select_bstar(root):

    cfg = recipe()
    rows = []
    for method in cfg["baseline_eligible_simplicity_order"]:
        sel = select_trial(root, method)
        if sel is None:
            return None
        aps, bces = [], []
        for seed in SEEDS:
            cell = f"E1__{method}__{sel['selected_trial']}__s2027" if seed == 2027 else f"E1__{method}__sel__s{seed}"
            result = completed_result(root, cell)
            if result is None:
                return None
            aps.append(result["inference_checkpoint"]["val_ap"])
            bces.append(result["inference_checkpoint"]["val_bce"])
        rows.append({"method": method, "mean_val_ap": float(np.mean(aps)), "mean_val_bce": float(np.mean(bces)),
                     "seed_val_ap": aps, "seed_val_bce": bces})
    order = cfg["baseline_eligible_simplicity_order"]
    best = rows[0]
    for row in rows[1:]:
        if row["mean_val_ap"] > best["mean_val_ap"] + 1e-8 or (
                abs(row["mean_val_ap"] - best["mean_val_ap"]) <= 1e-8 and row["mean_val_bce"] < best["mean_val_bce"] - 1e-8):
            best = row
    record = {"bstar": best["method"], "candidates": rows, "simplicity_order": order,
              "rule": "max mean validation AP over seeds 2027-2029; tie<1e-8 lower mean BCE; then simplicity order",
              "scope": "mechanical validation-only selection; not a scientific comparison"}
    path = Path(root) / "selection" / "bstar.json"
    if path.exists() and read_json(path)["bstar"] != record["bstar"]:
        raise AssertionError("B* changed after it was frozen")
    write_json(path, record)
    return record
