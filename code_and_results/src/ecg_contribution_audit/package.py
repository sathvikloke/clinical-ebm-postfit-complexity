
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from .common import OUT, now, sha256_file, write_json

PRIVACY = (("private/", "PATIENT_LEVEL_LOCAL_ONLY"), ("literature/fulltext/", "COPYRIGHTED_FULLTEXT_LOCAL_ONLY"),
           ("logs/", "OPERATIONAL_LOG"), ("intake/", "AGGREGATE_OR_IDENTITY"))
TASK_OF = (("diagnostics/D1", "D1"), ("diagnostics/D2", "D2"), ("diagnostics/D3", "D3"), ("diagnostics/D4", "D4"),
           ("diagnostics/D5", "D5"), ("diagnostics/D6", "D6"), ("verification/", "D6"),
           ("diagnostics/diagnostic_spec", "SPEC"), ("intake/", "INTAKE"), ("literature/", "LIT"),
           ("data_inventory/", "DATA"), ("candidates/", "CAND"), ("experiment_cards/", "EXP"), ("private/D1", "D1"),
           ("private/D3", "D3"), ("logs/", "OPS"))
ROOT_FILES = {"ARTIFACT_INDEX.json"}


def classify(rel: str):
    privacy = next((c for p, c in PRIVACY if rel.startswith(p)), "AGGREGATE")
    task = next((t for p, t in TASK_OF if rel.startswith(p)), "ROOT")
    return privacy, task


def build_index() -> dict:
    files = []
    for p in sorted(OUT.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(OUT))
        if rel in ROOT_FILES:
            continue
        privacy, task = classify(rel)
        files.append({"path": rel, "bytes": p.stat().st_size, "sha256": sha256_file(p), "task": task,
                      "privacy": privacy})
    idx = {"utc": now(), "root": "artifacts/contribution_audit/2026-11-26/v1", "n_files": len(files),
           "total_bytes": sum(f["bytes"] for f in files), "by_privacy": dict(Counter(f["privacy"] for f in files)),
           "excluded": sorted(ROOT_FILES), "files": files}
    write_json(OUT / "ARTIFACT_INDEX.json", idx)
    return idx


def literature_counts(papers_csv: Path) -> dict:
    rows = list(csv.DictReader(open(papers_csv)))
    states = Counter(r["reading_state"] for r in rows)
    elig = Counter(r["eligibility"] for r in rows)
    counted = [r for r in rows if r["eligibility"] == "PRIMARY_ELIGIBLE"
               and r["reading_state"] in ("FULLTEXT_EXTRACTED", "FULLTEXT_EXTRACTION_CHECKED")]
    return {"rows": len(rows), "reading_states": dict(states), "eligibility": dict(elig),
            "counted_primary_fulltext": len(counted)}


if __name__ == "__main__":
    print(json.dumps({k: v for k, v in build_index().items() if k != "files"}, indent=1))
