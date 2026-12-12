import sys

sys.dont_write_bytecode = True

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import tempfile
import time
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent


def load_file_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def safe_relative(root, rel):
    if not isinstance(rel, str) or not rel or "\\" in rel:
        raise SystemExit(f"invalid manifest path: {rel!r}")
    pure = PurePosixPath(rel)
    if pure.is_absolute() or ".." in pure.parts or rel.startswith("~") or "$" in rel or "{" in rel or "<" in rel:
        raise SystemExit(f"refused manifest path outside root or unresolved: {rel!r}")
    target = (root / rel).resolve()
    if not (target == root or str(target).startswith(str(root) + os.sep)):
        raise SystemExit(f"refused path resolving outside root: {rel!r}")
    return target


def reject_duplicates(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise SystemExit("manifest contains duplicate keys")
    return dict(pairs)


def main():
    os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="release_v12_mpl_"))
    parser = argparse.ArgumentParser(prog="render_release_v12")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    manifest_path = safe_relative(root, args.manifest)
    output = safe_relative(root, args.output)
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"output directory must be new or empty: {args.output}")
    manifest = json.loads(manifest_path.read_text(), object_pairs_hook=reject_duplicates)
    files = {}
    for entry in manifest["files"]:
        if entry["path"] in files:
            raise SystemExit(f"duplicate manifest path: {entry['path']}")
        safe_relative(root, entry["path"])
        files[entry["path"]] = entry
    renderer = manifest["renderer"]
    for rel in list(renderer["inputs"]) + [m["path"] for m in renderer["modules"].values()] + [renderer["guard"], renderer["committed_output"]]:
        safe_relative(root, rel)
    modules = manifest["renderer"]["modules"]
    loaded = []
    allowed = {str(manifest_path)}
    for name in sorted(modules):
        rel = modules[name]["path"]
        path = safe_relative(root, rel)
        if rel not in files or sha(path) != files[rel]["sha256"]:
            raise SystemExit(f"renderer module not authenticated by manifest: {rel}")
        allowed.add(str(path))
        loaded.append((modules[name]["order"], name, rel, path))
    guard_rel = manifest["renderer"]["guard"]
    guard_path = safe_relative(root, guard_rel)
    if guard_rel not in files or sha(guard_path) != files[guard_rel]["sha256"]:
        raise SystemExit("guard module not authenticated by manifest")
    guard_module = load_file_module("release_v12_guard", guard_path)
    plan = []
    for order, name, rel, path in sorted(loaded):
        module = load_file_module("release_v12_" + name, path)
        inputs = {}
        for item in module.INPUTS:
            if item not in files:
                raise SystemExit(f"{name}: input not declared in manifest: {item}")
            if item not in manifest["renderer"]["inputs"]:
                raise SystemExit(f"{name}: input not in renderer input allowlist: {item}")
            target = safe_relative(root, item)
            if not target.is_file():
                raise SystemExit(f"{name}: missing input {item}")
            if sha(target) != files[item]["sha256"]:
                raise SystemExit(f"{name}: input hash mismatch {item}")
            inputs[item] = target
            allowed.add(str(target))
        plan.append((name, rel, module, inputs))
    output.mkdir(parents=True, exist_ok=True)
    guard = guard_module.Guard(root, allowed, [output])
    guard.install()
    results = {}
    started = time.time()
    for name, rel, module, inputs in plan:
        t0 = time.time()
        result = module.build(root, inputs, output)
        results[name] = {
            "module": rel,
            "module_sha256": files[rel]["sha256"],
            "inputs": [{"path": k, "sha256": files[k]["sha256"]} for k in sorted(inputs)],
            "outputs": sorted(result["outputs"]),
            "source_map_rows": len(result.get("source_map", [])),
            "notes": result.get("notes", []),
            "seconds": round(time.time() - t0, 3),
        }
        source_map = result.get("source_map", [])
        if source_map:
            (output / "source_maps").mkdir(exist_ok=True)
            (output / "source_maps" / f"{name}.json").write_text(json.dumps(source_map, indent=1, sort_keys=True) + "\n")
    guard.active = False
    report = guard.report()
    produced = sorted(str(p.relative_to(output)) for p in output.rglob("*") if p.is_file())
    receipt = {
        "interface": "render_release_v12",
        "manifest": args.manifest,
        "manifest_sha256": sha(manifest_path),
        "python": sys.version,
        "executable": sys.executable,
        "prefix": sys.prefix,
        "isolated_flag": sys.flags.isolated,
        "no_user_site": sys.flags.no_user_site,
        "sys_path": sys.path,
        "platform": platform.platform(),
        "package_versions": {m: getattr(sys.modules[m], "__version__", None) for m in ("numpy", "matplotlib", "PIL") if m in sys.modules},
        "modules": results,
        "produced_files": [{"path": p, "sha256": sha(output / p)} for p in produced],
        "input_read_ledger": report,
        "operation_counts": {"model_fits": 0, "optimizer_calls": 0, "inference_calls": 0, "model_deserializations": 0, "evaluation_row_reads": 0, "resampling": 0},
        "operation_count_basis": "Renderer modules read only manifest-declared aggregate inputs; the audit hook blocks forbidden imports (scientific packages, scipy, sklearn, torch, interpret, pandas, pyarrow), pickle loads, subprocesses and network calls, and records every file open. Counts are not hardcoded proof; see input_read_ledger.violations.",
        "seconds": round(time.time() - started, 3),
        "status": "PASS" if not report["violations"] else "FAIL",
    }
    text = json.dumps(receipt, indent=1) + "\n"
    text = text.replace(sys.prefix, "<python_prefix>").replace(str(root), "<release_root>").replace(os.path.expanduser("~"), "<home>")
    (output / "render_receipt.json").write_text(text)
    print(json.dumps({"status": receipt["status"], "files": len(produced), "violations": report["violations"][:5]}))
    return 0 if receipt["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
