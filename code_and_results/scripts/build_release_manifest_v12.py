import sys

sys.dont_write_bytecode = True

import argparse
import ast
import csv
import hashlib
import json
import subprocess
from pathlib import Path

MODULES = {
    "tables": ("scripts/release_v12/tables.py", 1),
    "figures": ("scripts/release_v12/figures.py", 2),
    "manuscript_build": ("scripts/release_v12/manuscript_build.py", 3),
}
COMMITTED = "results/paper/v12"
GROUPS = ["tables", "figures", "manuscript_build", "source_maps"]
UNLISTED = [".venv", ".venv-presentation", ".pytest_cache", "verification_v12", "reproduced_v12", "reproduced_v12_b", "release_manifest_v12.sha256"]
CLASSES = [
    ("results/evidence/", "evidence_aggregate"),
    ("results/archive/", "historical_archive"),
    ("results/historical_reproduction/", "historical_reproduction_code"),
    ("results/paper/manuscript_v3_snapshot/", "manuscript_v3_snapshot"),
    ("results/paper/presentation_v8_2026-12-05/", "historical_presentation"),
    ("results/paper/v12/inputs/", "render_input"),
    ("results/paper/v12/supporting/", "supporting_document"),
    ("results/paper/v12/", "rendered_output"),
    ("results/provenance/", "provenance_record"),
    ("src/", "source_code"),
    ("scripts/", "source_code"),
    ("tests/", "historical_test_unexecuted"),
    ("configs/", "configuration"),
]


def static_value(node, constants, path):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in constants:
            raise SystemExit(f"{path}: reference to non-literal name {node.id}")
        return constants[node.id]
    if isinstance(node, (ast.Tuple, ast.List)):
        return tuple(static_value(e, constants, path) for e in node.elts)
    if isinstance(node, ast.Dict):
        return {static_value(k, constants, path): static_value(v, constants, path) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return static_value(node.left, constants, path) + static_value(node.right, constants, path)
    raise SystemExit(f"{path}: unsupported static expression {ast.dump(node)[:80]}")


def literal(path, name):
    tree = ast.parse(Path(path).read_text())
    constants = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target = node.targets[0].id
            try:
                constants[target] = static_value(node.value, constants, path)
            except SystemExit:
                if target == name:
                    raise
    return constants.get(name)


def classify(rel):
    for prefix, name in CLASSES:
        if rel.startswith(prefix):
            return name
    return "release_metadata"


def candidate_files(root):
    out = subprocess.run(["git", "-C", str(root), "ls-files", "-co", "--exclude-standard", "-z"], capture_output=True, check=True).stdout
    names = sorted({n for n in out.decode().split("\0") if n})
    return [n for n in names if (root / n).is_file() and not any(n == u or n.startswith(u + "/") for u in UNLISTED) and n != "release_manifest_v12.json"]


def main():
    parser = argparse.ArgumentParser(prog="build_release_manifest_v12")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--qualifications", required=True, type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    files = []
    for rel in candidate_files(root):
        data = (root / rel).read_bytes()
        files.append({"path": rel, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "class": classify(rel)})
    inputs = set()
    modules = {}
    for name, (rel, order) in MODULES.items():
        declared = literal(root / rel, "INPUTS")
        if declared is None:
            raise SystemExit(f"{rel} has no literal INPUTS")
        inputs.update(declared)
        modules[name] = {"path": rel, "order": order, "inputs": len(declared)}
    keys = literal(root / MODULES["tables"][0], "TABLE_KEYS") or {}
    schemas = []
    for name, key in sorted(keys.items()):
        p = root / COMMITTED / "tables" / name
        with p.open(newline="") as handle:
            rows = list(csv.reader(handle))
        schemas.append({"path": f"{COMMITTED}/tables/{name}", "columns": rows[0], "rows": len(rows) - 1, "key": key})
    docs = sorted(f["path"] for f in files if f["path"].endswith(".md") and (
        f["path"] in {"README.md", "ACKNOWLEDGMENTS.md", "results/README.md"}
        or f["path"].startswith(("results/paper/v12/", "results/historical_reproduction/", "results/provenance/"))
        or f["path"] in {"results/paper/README.md", "results/paper/REPRODUCING.md", "results/paper/AUTHORS.md", "results/paper/presentation_v8_2026-12-05/HISTORICAL.md", "results/evidence/README.md"}))
    manifest = {
        "generation": "v12",
        "title": "Evaluating Post-Fit Complexity in Clinical Explainable Boosting Machines",
        "venue": "IEEE EMBC 2027 (Full Contributed Paper)",
        "status": "LOCAL_RELEASE_CANDIDATE_NOT_PUBLISHED",
        "renderer": {"modules": modules, "guard": "scripts/release_v12_guard.py", "inputs": sorted(inputs), "committed_output": COMMITTED, "output_groups": GROUPS},
        "unlisted_allowed_prefixes": UNLISTED,
        "link_checked_documents": docs,
        "required_qualifications": json.loads(args.qualifications.read_text()),
        "table_schemas": schemas,
        "files": files,
    }
    text = json.dumps(manifest, indent=1, sort_keys=False) + "\n"
    (root / "release_manifest_v12.json").write_text(text)
    digest = hashlib.sha256(text.encode()).hexdigest()
    (root / "release_manifest_v12.sha256").write_text(f"{digest}  release_manifest_v12.json\n")
    print(json.dumps({"files": len(files), "render_inputs": len(inputs), "table_schemas": len(schemas), "link_documents": len(docs), "manifest_sha256": digest}))


if __name__ == "__main__":
    main()
