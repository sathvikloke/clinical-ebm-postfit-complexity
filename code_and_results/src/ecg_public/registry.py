



from __future__ import annotations

import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from .common import PROJECT_ROOT, read_json, sha256_file

COHORT = "acs_omi_public_v1"
STATUS = {"ARTIFACTS_WRITTEN": "completed", "VERIFIED_ALIAS": "completed", "RUNNING": "running",
          "INTERRUPTED": "interrupted", "RECOVERY_REQUIRED": "failed"}
DEFAULT_REGISTRY = PROJECT_ROOT / "experiments" / "REGISTRY.csv"


class RegistryError(RuntimeError):
    pass


def _iso(ts):
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat() if ts else ""


def generate(root, registry=DEFAULT_REGISTRY):
    from .queue import cell_state, resolve_alias
    root, registry = Path(root), Path(registry)
    with open(registry, newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        rows = [r for r in reader if r["cohort"] != COHORT]
    if not fields or "cohort" not in fields:
        raise RegistryError("registry header missing")
    inventory = read_json(root / "queue" / "inventory.json")
    by_id = {c["cell_id"]: c for c in inventory["cells"]}
    dataset_sha = sha256_file(root / "data" / "dataset_manifest.json")
    split_sha = sha256_file(root / "data" / "split_summary.json")
    for cell in inventory["cells"]:
        if cell["kind"] != "fit":
            continue
        state = cell_state(root, cell, by_id)
        alias = resolve_alias(root, cell)
        artifact_cell = alias or cell["cell_id"]
        run = root / "runs" / artifact_cell
        row = {k: "" for k in fields}
        row.update(run_id=cell["cell_id"], task_id=f"OMI-{cell['family']}", status=STATUS.get(state, "planned"),
                   config_sha256=inventory["recipe_sha256"], dataset_manifest_sha256=dataset_sha,
                   split_manifest_sha256=split_sha, seed=cell["seed"], model=cell["method"], cohort=COHORT,
                   artifact_uri=f"artifacts/public_omi/runs/{artifact_cell}",
                   notes=f"inventory_state={state}; inventory_revision={inventory['inventory_revision'][:12]}"
                         + (f"; alias_of={alias}" if alias else ""))
        if (run / "result.json").exists() and state in ("ARTIFACTS_WRITTEN", "VERIFIED_ALIAS"):
            result = read_json(run / "result.json")
            recipe = read_json(run / "recipe.json")
            times = [json.loads(e)["time"] for e in (run / "events.jsonl").read_text().splitlines()]
            row.update(started_utc=_iso(min(times)), finished_utc=_iso(max(times)),
                       git_commit=recipe["full_source_identity"]["git_revision"] or "",
                       checkpoint_sha256=result["inference_checkpoint"]["checkpoint_sha256"], exit_code=0,
                       notes=row["notes"] + f"; stop={result['stop_reason']}; epochs={result['epochs']}; "
                             f"updates={result['updates']}; recipe_hash={result['recipe_hash'][:12]}; "
                             f"device={result['device']}")
        rows.append(row)
    tmp = registry.with_name(registry.name + ".tmp")
    with open(tmp, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, registry)
    return {"rows": len(rows), "public_omi_rows": sum(r["cohort"] == COHORT for r in rows),
            "registry_sha256": sha256_file(registry)}


def check(root, registry=DEFAULT_REGISTRY):

    root, registry = Path(root), Path(registry)
    errors = []
    try:
        with open(registry, newline="") as handle:
            rows = [r for r in csv.DictReader(handle) if r.get("cohort") == COHORT]
    except (OSError, csv.Error, KeyError) as exc:
        return [f"registry unreadable: {exc!r}"]
    inventory = read_json(root / "queue" / "inventory.json")
    fits = [c for c in inventory["cells"] if c["kind"] == "fit"]
    by_run = {}
    for r in rows:
        if r["run_id"] in by_run:
            errors.append(f"duplicate registry row {r['run_id']}")
        by_run[r["run_id"]] = r
    for cell in fits:
        r = by_run.get(cell["cell_id"])
        if r is None:
            errors.append(f"registry missing {cell['cell_id']}")
            continue
        if r["status"] != "completed":
            errors.append(f"registry status {r['status']} for {cell['cell_id']}")
            continue
        run = root / "runs" / Path(r["artifact_uri"]).name
        if not (run / "result.json").exists():
            errors.append(f"registry artifact missing for {cell['cell_id']}")
            continue
        result = read_json(run / "result.json")
        if result["inference_checkpoint"]["checkpoint_sha256"] != r["checkpoint_sha256"]:
            errors.append(f"registry checkpoint hash mismatch for {cell['cell_id']}")
        if r["config_sha256"] != inventory["recipe_sha256"]:
            errors.append(f"registry config hash mismatch for {cell['cell_id']}")
    extra = set(by_run) - {c["cell_id"] for c in fits}
    if extra:
        errors.append(f"registry has undeclared public OMI rows: {sorted(extra)[:5]}")
    return errors
