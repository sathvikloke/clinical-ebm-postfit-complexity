from __future__ import annotations

from pathlib import Path

from . import common as C

SPRINT_ROOT = C.REPO / "artifacts/manuscript_strengthening/v10"
SPRINT_TRACKED = C.REPO / "docs/results/manuscript_strengthening_v10"


def _tree(root):
    out = []
    root = Path(root)
    if not root.exists():
        return out
    for p in sorted(root.rglob("*")):
        if p.is_file() and not p.name.startswith(".") and "repro_env" not in p.parts and "lock_env" not in p.parts:
            out.append({"path": C.rel(p), "sha256": C.filehash(p), "bytes": p.stat().st_size})
    return out


def sprint_index(lanes):
    r1 = C.read(C.ROOT / "seal/ACTIVE.json")
    items = {"R1": {"active": C.rel(C.ROOT / "seal/ACTIVE.json"), "active_sha256": C.filehash(C.ROOT / "seal/ACTIVE.json"),
                    "category": r1["category"], "generation": r1["generation"], "index_sha256": r1["index_sha256"],
                    "analysis_inputs_sha256": r1["analysis_inputs_sha256"]}}
    for name, rec in lanes.items():
        items[name] = rec
    tracked = _tree(SPRINT_TRACKED) + _tree(C.TRACKED)
    idx = {"kind": "v10_sprint_index", "assignment": C.ASSIGNMENT, "lanes": items, "tracked_files": tracked,
           "utc": C.utc()}
    p = SPRINT_ROOT / "SPRINT_INDEX.json"
    n = 1
    while p.exists():
        n += 1
        p = SPRINT_ROOT / f"SPRINT_INDEX_gen_{n}.json"
    h = C.write_new(p, idx)
    return {"path": C.rel(p), "sha256": h, "lanes": {k: v.get("category", v.get("disposition")) for k, v in items.items()}}
