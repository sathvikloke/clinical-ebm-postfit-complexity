
from __future__ import annotations

import fnmatch
import json
import os
import socket
import time
import traceback
from pathlib import Path

from .common import PROJECT_ROOT, append_jsonl, read_json, sha256_file, write_json
from .inventory import completed_result, recipe, run_dir, select_bstar, select_trial

MAX_ATTEMPTS = 3
PRIORITY_PATH = PROJECT_ROOT / "configs" / "public_omi_priority.json"
WORKER_KINDS = ("all", "nonpair", "pair_first")




WORKER_RUNTIME_ENV = {"PYTORCH_MPS_LOW_WATERMARK_RATIO": "0.4"}


def runtime_env_record():
    return {k: os.environ.get(k) for k in sorted(set(WORKER_RUNTIME_ENV) | {
        "PYTORCH_MPS_HIGH_WATERMARK_RATIO", "PYTORCH_ENABLE_MPS_FALLBACK"})}


def _events(root):
    return Path(root) / "queue" / "events.jsonl"


def _alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except PermissionError:
        return True
    except (OSError, ValueError):
        return False


def cell_state(root, cell, cells_by_id):
    if cell["kind"] == "alias":
        sel = select_trial(root, cell["method"]) if all(completed_result(root, d) for d in cell["depends_on"]) else None
        return "VERIFIED_ALIAS" if sel else "PLANNED"
    directory = run_dir(root, cell["cell_id"])
    alias = resolve_alias(root, cell)
    if alias:
        return "VERIFIED_ALIAS" if completed_result(root, alias) else "WAITING_DEPENDENCY"
    if completed_result(root, cell["cell_id"]):
        return "ARTIFACTS_WRITTEN"
    lock = directory / ".lock"
    if lock.exists():
        info = read_json(lock)
        return "RUNNING" if _alive(info["pid"]) and info.get("host") == socket.gethostname() else "INTERRUPTED"
    failures = directory / "failures.jsonl"
    attempts = sum(1 for _ in open(failures)) if failures.exists() else 0
    if attempts >= MAX_ATTEMPTS:
        return "RECOVERY_REQUIRED"
    if not deps_ready(root, cell):
        return "WAITING_DEPENDENCY"
    return "READY"


def deps_ready(root, cell):
    if not all(completed_result(root, d) or _alias_done(root, d) for d in cell["depends_on"]):
        return False
    if cell["family"] in ("E5", "E6"):
        return select_bstar(root) is not None
    return True


def _alias_done(root, cell_id):

    parts = cell_id.split("__")
    if parts[0] == "E1" and parts[2] == "sel" and parts[3] == "s2027":
        return select_trial(root, parts[1]) is not None
    return False


def resolve_alias(root, cell):
    if cell["family"] == "E5" and cell["method"] == "BSTAR":
        bstar = select_bstar(root) if deps_ready(root, {**cell, "family": "E1"}) else None
        if bstar and bstar["bstar"] == "C_BCE":
            return cell["cell_id"].replace("__BSTAR__", "__C_BCE__")
    return None


def resolve_spec(root, cell):
    cfg = recipe()
    spec = {"cell_id": cell["cell_id"], "family": cell["family"], "seed": cell["seed"], "mode": "core",
            "input_contract": cell.get("input_contract", "primary")}
    if cell["family"] == "E1":
        method = cell["method"]
        hp = cell["hyperparameters"] if cell.get("trial") else select_trial(root, method)["hyperparameters"]
        spec.update(method=method, method_cfg=cfg["methods"][method], hyperparameters=hp)
    elif cell["family"] in ("E2", "E3"):
        sel = select_trial(root, "M_FULL")
        hp = {"learning_rate": sel["hyperparameters"]["learning_rate"], "pair_weight": sel["hyperparameters"]["pair_weight"]}
        if cell["family"] == "E2":
            pair = cfg["factorial"][cell["method"]]
            spec.update(mode="factorial")
        else:
            pair = cfg["methods"]["M_FULL"]["pair"]
            spec.update(mode="assignment", assignment_stream=cfg["assignment_control"]["arms"][cell["method"]])
        spec.update(method=cell["method"], hyperparameters=hp,
                    method_cfg={"loss": "bce", "sampler": "uniform", "pair": {"positive": pair["positive"], "negative": pair["negative"]}},
                    fixed_updates=int(sel["selected_checkpoint_updates"]),
                    fixed_update_source="E1__M_FULL__" + sel["selected_trial"] + "__s2027")
    else:
        method = cell["method"]
        resolved = select_bstar(root)["bstar"] if method == "BSTAR" else method
        spec.update(method=method, resolved_method=resolved, method_cfg=cfg["methods"][resolved],
                    hyperparameters=select_trial(root, resolved)["hyperparameters"])
        if cell["family"] == "E5":
            spec["budget"] = cell["budget"]
    return spec


def _claim(root, cell, worker_id):
    directory = run_dir(root, cell["cell_id"])
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / ".lock"
    if lock.exists():
        info = read_json(lock)
        if _alive(info["pid"]) and info.get("host") == socket.gethostname():
            return False
        append_jsonl(_events(root), {"event": "stale_lock_recovered", "cell": cell["cell_id"], "old": info, "time": time.time()})
        lock.unlink()
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as handle:
        json.dump({"pid": os.getpid(), "host": socket.gethostname(), "worker": worker_id, "time": time.time()}, handle)
    return True


def is_pair_cell(root, cell):

    if cell["family"] in ("E2", "E3"):
        return True
    method = cell["method"]
    if method == "BSTAR":
        bstar = select_bstar(root)
        if bstar is None:
            return True
        method = bstar["bstar"]
    return recipe()["methods"][method].get("pair") is not None


def load_priority(path=PRIORITY_PATH):





    path = Path(path)
    if not path.exists():
        return [], None
    cfg = read_json(path)
    if cfg.get("schema_version") != 1 or cfg.get("purpose") != "scheduling_only":
        raise ValueError("priority overlay must declare schema_version 1 and purpose scheduling_only")
    tiers = cfg.get("tiers")
    if not isinstance(tiers, list) or not tiers:
        raise ValueError("priority overlay needs a non-empty tiers list")
    names = set()
    for tier in tiers:
        if not isinstance(tier.get("name"), str) or tier["name"] in names:
            raise ValueError(f"priority tier name missing or duplicated: {tier!r}")
        names.add(tier["name"])
        pats = tier.get("patterns")
        if not isinstance(pats, list) or not pats or not all(isinstance(x, str) and x for x in pats):
            raise ValueError(f"priority tier {tier['name']} needs non-empty string patterns")
    return tiers, sha256_file(path)


def priority_order(cells, tiers):




    def rank(cell):
        for i, tier in enumerate(tiers):
            if any(fnmatch.fnmatchcase(cell["cell_id"], pat) for pat in tier["patterns"]):
                return i, tier["name"]
        return len(tiers), "inventory_fallback"
    ranked = sorted(((rank(c), idx, c) for idx, c in enumerate(cells)), key=lambda r: (r[0][0], r[1]))
    ordered = [c for _, _, c in ranked]
    if len(ordered) != len(cells) or {c["cell_id"] for c in ordered} != {c["cell_id"] for c in cells}:
        raise AssertionError("priority ordering is not a permutation of the inventory")
    return ordered, {c["cell_id"]: r[1] for r, _, c in ranked}


def eligible_cells(root, cells, by_id, kinds="all", tiers=()):

    if kinds not in WORKER_KINDS:
        raise ValueError(f"unknown worker kinds {kinds!r}")
    ordered, tier_of = priority_order(cells, list(tiers))
    out = []
    for cell in ordered:
        if cell["kind"] != "fit":
            continue
        state = cell_state(root, cell, by_id)
        if state not in ("READY", "INTERRUPTED"):
            continue
        pair = is_pair_cell(root, cell)
        if kinds == "nonpair" and pair:
            continue
        out.append({"cell": cell, "state": state, "pair": pair, "tier": tier_of[cell["cell_id"]]})
    if kinds == "pair_first":
        out = [e for e in out if e["pair"]] + [e for e in out if not e["pair"]]
    return out


def run_worker(root, device="mps", families=("E1", "E2", "E3", "E5", "E6"), max_cells=None, worker_id="w0",
               kinds="all", priority=PRIORITY_PATH):
    from .train import fit_cell
    root = Path(root)
    inventory = read_json(root / "queue" / "inventory.json")
    cells = [c for c in inventory["cells"] if c["family"] in families]
    by_id = {c["cell_id"]: c for c in inventory["cells"]}
    done = 0
    overlay_error = None
    while max_cells is None or done < max_cells:
        launched = False
        tiers, overlay_sha = [], None
        if priority is not None:
            try:
                tiers, overlay_sha = load_priority(priority)
                overlay_error = None
            except Exception as exc:
                if repr(exc) != overlay_error:
                    append_jsonl(_events(root), {"event": "priority_overlay_invalid", "worker": worker_id,
                                                 "error": repr(exc), "time": time.time()})
                overlay_error = repr(exc)
        for entry in eligible_cells(root, cells, by_id, kinds, tiers):
            cell, state = entry["cell"], entry["state"]
            if not _claim(root, cell, worker_id):
                continue

            if completed_result(root, cell["cell_id"]):
                (run_dir(root, cell["cell_id"]) / ".lock").unlink(missing_ok=True)
                continue
            spec = resolve_spec(root, cell)
            directory = run_dir(root, cell["cell_id"])
            log_path = directory / "train.log"
            append_jsonl(_events(root), {"event": "RUNNING", "cell": cell["cell_id"], "pid": os.getpid(),
                                         "worker": worker_id, "kinds": kinds, "prior_state": state,
                                         "priority_overlay_sha256": overlay_sha, "priority_tier": entry["tier"],
                                         "runtime_env": runtime_env_record(), "time": time.time()})
            try:
                with open(log_path, "a") as log:
                    fit_cell(spec, root, directory, device=device,
                             log=lambda m: (log.write(m + "\n"), log.flush()))
                append_jsonl(_events(root), {"event": "ARTIFACTS_WRITTEN", "cell": cell["cell_id"], "time": time.time()})
            except Exception as exc:
                append_jsonl(directory / "failures.jsonl", {"time": time.time(), "error": repr(exc),
                                                            "traceback": traceback.format_exc()[-4000:]})
                append_jsonl(_events(root), {"event": "FAILED", "cell": cell["cell_id"], "error": repr(exc), "time": time.time()})
            finally:
                (directory / ".lock").unlink(missing_ok=True)
            done += 1
            launched = True
            break
        if not launched:
            states = [cell_state(root, c, by_id) for c in cells if c["kind"] == "fit"]
            if any(s in ("RUNNING", "WAITING_DEPENDENCY", "READY", "INTERRUPTED") for s in states):
                time.sleep(60)
                continue
            append_jsonl(_events(root), {"event": "worker_idle_exit", "worker": worker_id, "time": time.time()})
            return


def print_schedule(root, priority=PRIORITY_PATH, limit=8):
    root = Path(root)
    inventory = read_json(root / "queue" / "inventory.json")
    by_id = {c["cell_id"]: c for c in inventory["cells"]}
    tiers, sha = load_priority(priority) if priority is not None else ([], None)
    print("priority overlay:", priority if sha else "none (inventory order)", sha or "")
    for kinds in ("pair_first", "nonpair"):
        rows = eligible_cells(root, inventory["cells"], by_id, kinds, tiers)
        print(f"next for kinds={kinds}:")
        for e in rows[:limit]:
            print(f"    {e['cell']['cell_id']:34s} {e['state']:11s} pair={e['pair']!s:5s} tier={e['tier']}")


def print_status(root):
    root = Path(root)
    inventory = read_json(root / "queue" / "inventory.json")
    by_id = {c["cell_id"]: c for c in inventory["cells"]}
    table = {}
    for cell in inventory["cells"]:
        state = cell_state(root, cell, by_id)
        table.setdefault(cell["family"], {}).setdefault(state, []).append(cell["cell_id"])
    for family, states in table.items():
        print(family, {k: len(v) for k, v in states.items()})
        for state in ("RUNNING", "INTERRUPTED", "RECOVERY_REQUIRED"):
            for cid in states.get(state, []):
                print("   ", state, cid)
