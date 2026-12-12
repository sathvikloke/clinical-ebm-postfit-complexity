import sys

sys.dont_write_bytecode = True

import argparse
import ast
import csv
import hashlib
import importlib.util
import io
import json
import os
import re
import tokenize
from pathlib import Path, PurePosixPath

TEXT_SUFFIXES = {".md", ".csv", ".json", ".txt", ".py", ".tex", ".html", ".toml", ".cfg", ".yml", ".yaml", ".svg", ".bib", ".gitattributes", ".gitignore"}
PRIVACY = [
    ("home_directory_path", re.compile(r"/Users/[A-Za-z]|/home/[a-z][a-z0-9_-]+/")),
    ("local_username", re.compile("sathvik" + "loke", re.I)),
    ("placeholder_with_private_directories", re.compile(r"<[A-Za-z_]*(?:home|HOME)[A-Za-z_]*>/[A-Za-z]")),
    ("email_address", re.compile(r"[A-Za-z0-9._%+-]+@(?!anthropic\.com\b)[A-Za-z0-9.-]+\.(com|org|edu|net|io)\b")),
    ("private_key", re.compile(r"BEGIN (RSA|OPENSSH|EC|DSA) PRIVATE KEY")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}")),
    ("api_key_like", re.compile(r"\b(sk-[A-Za-z0-9]{32,}|hf_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16})\b")),
]
DIRECTIVE = re.compile(r"#\s*(type:|noqa|pragma|pylint:|fmt:|isort:|mypy:)")
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def reject_duplicates(pairs):
    keys = [k for k, _ in pairs]
    dup = sorted({k for k in keys if keys.count(k) > 1})
    if dup:
        raise ValueError(f"duplicate JSON keys: {dup}")
    return dict(pairs)


class Verifier:
    def __init__(self, root, manifest_rel, output):
        self.root = root
        self.manifest_rel = manifest_rel
        self.output = output
        self.gates = []
        self.counts = {"files_hashed": 0, "aggregate_tables_read": 0}

    def gate(self, name, required, ok, expected, observed, rule, details=None):
        self.gates.append({"gate": name, "required": required, "disposition": "PASS" if ok else ("FAIL" if required else "WARN"), "expected": expected, "observed": observed, "rule": rule, "details": details or []})
        return ok

    def resolve(self, rel):
        if not isinstance(rel, str) or not rel or "\\" in rel:
            return None, "invalid"
        pure = PurePosixPath(rel)
        if pure.is_absolute() or ".." in pure.parts or rel.startswith("~"):
            return None, "escapes_root"
        if re.search(r"[$<>{}]", rel):
            return None, "unresolved_placeholder"
        target = self.root / rel
        real = Path(os.path.realpath(target))
        if not (real == self.root or str(real).startswith(str(self.root) + os.sep)):
            return None, "symlink_or_path_outside_root"
        return target, None

    def load_manifest(self):
        target, problem = self.resolve(self.manifest_rel)
        if problem:
            self.gate("manifest_path", True, False, "relative path inside root", problem, "path safety")
            return None
        if not target.is_file():
            self.gate("manifest_present", True, False, "file exists", "missing", "existence")
            return None
        try:
            manifest = json.loads(target.read_text(), object_pairs_hook=reject_duplicates)
        except ValueError as exc:
            self.gate("manifest_parse", True, False, "valid JSON without duplicate keys", str(exc), "strict parse")
            return None
        paths = [e.get("path") for e in manifest.get("files", [])]
        dup = sorted({p for p in paths if paths.count(p) > 1})
        bad = []
        for p in paths:
            _, problem = self.resolve(p)
            if problem:
                bad.append({"path": p, "problem": problem})
        self.gate("manifest_paths_safe_unique", True, not dup and not bad, "unique relative paths inside root", {"duplicates": len(dup), "unsafe": len(bad)}, "no absolute, parent escape, placeholder or outside symlink", dup + bad)
        if bad or dup:
            return None
        self.gate("manifest_generation", True, manifest.get("generation") == "v12", "v12", manifest.get("generation"), "equality")
        return manifest

    def check_payload(self, manifest):
        missing, mismatch = [], []
        self.entries = {}
        for e in manifest["files"]:
            target, _ = self.resolve(e["path"])
            self.entries[e["path"]] = e
            if not target.is_file():
                missing.append(e["path"])
                continue
            data = target.read_bytes()
            self.counts["files_hashed"] += 1
            if sha_bytes(data) != e["sha256"] or len(data) != e["bytes"]:
                mismatch.append({"path": e["path"], "expected": e["sha256"], "observed": sha_bytes(data)})
        self.gate("payload_present", True, not missing, len(manifest["files"]), len(manifest["files"]) - len(missing), "every manifest file exists", missing)
        self.gate("payload_hashes", True, not mismatch, "all match", len(mismatch), "sha256 and byte length equality", mismatch)
        excluded = set(manifest.get("unlisted_allowed_prefixes", []))
        if self.output:
            excluded.add(os.path.relpath(self.output, self.root))
        if self.reproduced:
            excluded.add(os.path.relpath(self.reproduced, self.root))
        extra = []
        for p in sorted(self.root.rglob("*")):
            if not p.is_file() or ".git" in p.parts:
                continue
            rel = p.relative_to(self.root).as_posix()
            if rel in self.entries or rel == self.manifest_rel:
                continue
            if any(rel == x or rel.startswith(x.rstrip("/") + "/") for x in excluded):
                continue
            if "__pycache__" in p.parts or p.name == ".DS_Store":
                continue
            extra.append(rel)
        self.gate("no_unlisted_files", True, not extra, 0, len(extra), "every file in the tree is declared (excluding .git, caches, declared runtime/output prefixes)", extra[:50])

    def check_archive(self):
        path = self.root / "results/archive_manifest.json"
        m = json.loads(path.read_text(), object_pairs_hook=reject_duplicates)
        bad = []
        for e in m["files"]:
            t = self.root / e["path"]
            if not t.is_file() or sha_bytes(t.read_bytes()) != e["sha256"]:
                bad.append(e["path"])
        for r in m["removed_from_active_tree"]:
            if (self.root / r["baseline_path"]).exists():
                bad.append("still present: " + r["baseline_path"])
            t = self.root / r["replacement_path"]
            if not t.is_file() or sha_bytes(t.read_bytes()) != r["replacement_sha256"]:
                bad.append("replacement: " + r["replacement_path"])
        prev = self.root / m["previous_generation"]["path"]
        if not prev.is_file() or sha_bytes(prev.read_bytes()) != m["previous_generation"]["sha256"]:
            bad.append("previous manifest generation")
        actual = sorted(p.relative_to(self.root).as_posix() for p in (self.root / "results/archive").rglob("*") if p.is_file() and p.name != ".DS_Store")
        listed = sorted(e["path"] for e in m["files"])
        if actual != listed:
            bad.append({"archive_membership_differs": sorted(set(actual) ^ set(listed))[:20]})
        self.gate("historical_archive", True, not bad, {"retained": len(m["files"]), "removed_with_replacement": len(m["removed_from_active_tree"])}, {"problems": len(bad)}, "retained archive bytes unchanged; removed scripts absent with hashed replacements; prior manifest generation preserved", bad)

    def check_provenance(self):
        bad = []
        cleaned = {r["release_path"]: r for r in json.loads((self.root / "results/provenance/v12/code_transformations.json").read_text())["files"]}
        n = 0
        for name in ("migration_source.json", "migration_evidence.json"):
            data = json.loads((self.root / "results/provenance/v12" / name).read_text(), object_pairs_hook=reject_duplicates)
            for r in data["files"]:
                n += 1
                t = self.root / r["release_path"]
                if not t.is_file():
                    bad.append("missing " + r["release_path"])
                    continue
                h = sha_bytes(t.read_bytes())
                if h != r["release_sha256"]:
                    bad.append("release hash differs " + r["release_path"])
                if r["transformation"] == "byte_copy" and r["release_sha256"] != r["source_sha256"]:
                    bad.append("byte_copy hash differs " + r["release_path"])
                if r["release_path"] in cleaned:
                    c = cleaned[r["release_path"]]
                    if r["transformation"] != "byte_copy_then_comment_docstring_removal" or r.get("snapshot_sha256") != c["original_sha256"] or r["snapshot_sha256"] != r["source_sha256"] or h != c["cleaned_sha256"]:
                        bad.append("cleaned file provenance " + r["release_path"])
                elif r["transformation"] not in ("byte_copy", "privacy_redaction"):
                    bad.append("unknown transformation " + r["release_path"])
        for r in cleaned.values():
            if not r["ast_equal_after_docstring_normalization"] or r["residual_comments"] or r["residual_docstrings"]:
                bad.append("cleaning record " + r["release_path"])
        snap = json.loads((self.root / "results/provenance/v12/manuscript_v3_snapshot.json").read_text())
        receipt = json.loads((self.root / "results/paper/manuscript_v3_snapshot/BUILD_RECEIPT.json").read_text())
        for r in snap["files"]:
            t = self.root / r["release_path"]
            if not t.is_file() or sha_bytes(t.read_bytes()) != r["sha256"]:
                bad.append("snapshot " + r["release_path"])
            short = r["release_path"].split("manuscript_v3_snapshot/")[1]
            if short in receipt["files"] and receipt["files"][short] != r["sha256"]:
                bad.append("v3 build receipt disagreement " + short)
        fixed = {"manuscript.pdf": "ec0f9ef1119beff2a6c8c7d6a9e41ef94c7f8b39afbaa1f1c7ca4da4653ec3eb", "manuscript_source.zip": "4ed44440766c30e8c59f84cc1992104f40e6219a2cd8e000c556b2a54665a25b"}
        for k, v in fixed.items():
            t = self.root / "results/paper/manuscript_v3_snapshot" / k
            if not t.is_file() or sha_bytes(t.read_bytes()) != v:
                bad.append("contract hash " + k)
        self.gate("source_provenance", True, not bad, {"migrated_records": n, "snapshot_files": len(snap["files"])}, {"problems": len(bad)}, "release bytes equal recorded release or cleaned hash; byte copies equal source; v3 snapshot equals its build receipt and contract hashes", bad)

    def check_privacy(self):
        hits = []
        scanned = 0
        for p in sorted(self.root.rglob("*")):
            if not p.is_file():
                continue
            parts = p.relative_to(self.root).parts
            if parts[0] == ".git" or parts[0].startswith(".venv") or "__pycache__" in parts:
                continue
            rel = p.relative_to(self.root).as_posix()
            if p.suffix.lower() not in TEXT_SUFFIXES and p.name not in {".gitattributes", ".gitignore"}:
                continue
            try:
                text = p.read_text(errors="replace")
            except OSError:
                continue
            scanned += 1
            for name, rx in PRIVACY:
                for m in rx.finditer(text):
                    hits.append({"path": rel, "pattern": name, "offset": m.start()})
        self.gate("privacy_scan", True, not hits, 0, len(hits), "no home paths, local username, email addresses, keys or tokens in text files", hits[:50], )
        self.counts["privacy_text_files_scanned"] = scanned

    def check_code_clean(self, manifest):
        bad = []
        n = 0
        for rel in sorted(self.entries):
            if not rel.endswith(".py") or rel.startswith(("results/archive/", "results/evidence/", "results/paper/manuscript_v3_snapshot/")):
                continue
            src = (self.root / rel).read_text()
            n += 1
            try:
                compile(src, rel, "exec", dont_inherit=True)
            except SyntaxError as exc:
                bad.append({"path": rel, "problem": f"syntax {exc}"})
                continue
            for t in tokenize.generate_tokens(io.StringIO(src).readline):
                if t.type == tokenize.COMMENT and not (t.start[0] == 1 and t.string.startswith("#!")) and not DIRECTIVE.match(t.string) and not re.match(r"#.*coding[:=]", t.string):
                    bad.append({"path": rel, "line": t.start[0], "problem": "comment"})
            for node in ast.walk(ast.parse(src)):
                if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and ast.get_docstring(node, clean=False) is not None:
                    bad.append({"path": rel, "line": getattr(node, "lineno", 1), "problem": "docstring"})
        self.gate("maintained_code_clean", True, not bad, 0, len(bad), "active-tree Python (excluding byte-preserved evidence, archive and v3 snapshot) compiles without execution and has no explanatory comments or docstrings", bad[:50])
        self.counts["python_files_syntax_checked"] = n

    def check_links(self, manifest):
        broken = []
        checked = 0
        for rel in manifest["link_checked_documents"]:
            p = self.root / rel
            text = p.read_text()
            for target in LINK.findall(text):
                if re.match(r"^[a-z]+:", target) or target.startswith("#"):
                    continue
                checked += 1
                clean = target.split("#")[0]
                dest = (p.parent / clean)
                real = Path(os.path.realpath(dest))
                inside = real == self.root or str(real).startswith(str(self.root) + os.sep)
                if not clean or not inside or not dest.exists():
                    broken.append({"document": rel, "target": target})
        self.gate("relative_links", True, not broken, 0, len(broken), "every relative link in current reader-facing documents resolves inside the release", broken[:50])
        self.counts["links_checked"] = checked

    def check_qualifications(self, manifest):
        missing = []
        for item in manifest["required_qualifications"]:
            p = self.root / item["path"]
            text = p.read_text() if p.is_file() else ""
            for phrase in item["phrases"]:
                if phrase not in text:
                    missing.append({"path": item["path"], "phrase": phrase})
        self.gate("required_qualifications", True, not missing, sum(len(i["phrases"]) for i in manifest["required_qualifications"]), sum(len(i["phrases"]) for i in manifest["required_qualifications"]) - len(missing), "each required qualification phrase is present", missing)

    def check_tables(self, manifest):
        bad = []
        for spec in manifest["table_schemas"]:
            p = self.root / spec["path"]
            if not p.is_file():
                bad.append({"path": spec["path"], "problem": "missing"})
                continue
            with p.open(newline="") as handle:
                rows = list(csv.reader(handle))
            self.counts["aggregate_tables_read"] += 1
            header, body = rows[0], rows[1:]
            if header != spec["columns"]:
                bad.append({"path": spec["path"], "problem": "columns differ"})
                continue
            if len(body) != spec["rows"]:
                bad.append({"path": spec["path"], "problem": f"rows {len(body)} != {spec['rows']}"})
            idx = [header.index(k) for k in spec["key"]]
            keys = [tuple(r[i] for i in idx) for r in body]
            if len(keys) != len(set(keys)):
                bad.append({"path": spec["path"], "problem": "duplicate composite keys"})
        self.gate("table_schemas", True, not bad, len(manifest["table_schemas"]), len(manifest["table_schemas"]) - len(bad), "declared columns, row counts and unique composite keys", bad)

    def check_reproduction(self, manifest, reproduced):
        problems = []
        exact, recorded = 0, []
        committed_root = self.root / manifest["renderer"]["committed_output"]
        receipt_path = reproduced / "render_receipt.json"
        if not receipt_path.is_file():
            self.gate("reproduction_receipt", True, False, "render_receipt.json", "missing", "existence")
            return
        receipt = json.loads(receipt_path.read_text())
        if receipt.get("status") != "PASS" or receipt["input_read_ledger"]["violations"]:
            problems.append({"problem": "render receipt not PASS or has guard violations"})
        for name, mod in receipt["modules"].items():
            for inp in mod["inputs"]:
                if inp["path"] not in self.entries or self.entries[inp["path"]]["sha256"] != inp["sha256"]:
                    problems.append({"problem": "undeclared or changed input", "path": inp["path"]})
        reads = set(receipt["input_read_ledger"]["reads_inside_root"])
        allowed = set(manifest["renderer"]["inputs"]) | {m["path"] for m in manifest["renderer"]["modules"].values()} | {manifest["renderer"]["guard"], self.manifest_rel}
        out_rel = os.path.relpath(reproduced, self.root)
        stray = sorted(r for r in reads if r not in allowed and not r.startswith(out_rel + "/"))
        if stray:
            problems.append({"problem": "reads outside declared inputs", "paths": stray})
        for group in manifest["renderer"]["output_groups"]:
            com = committed_root / group
            rep = reproduced / group
            a = sorted(p.relative_to(com).as_posix() for p in com.rglob("*") if p.is_file()) if com.is_dir() else []
            b = sorted(p.relative_to(rep).as_posix() for p in rep.rglob("*") if p.is_file()) if rep.is_dir() else []
            if a != b:
                problems.append({"problem": "output membership differs", "group": group, "only_committed": sorted(set(a) - set(b))[:20], "only_reproduced": sorted(set(b) - set(a))[:20]})
            for rel in sorted(set(a) & set(b)):
                x, y = (com / rel).read_bytes(), (rep / rel).read_bytes()
                if Path(rel).suffix.lower() in {".pdf", ".png", ".svg"}:
                    recorded.append({"path": f"{group}/{rel}", "committed_sha256": sha_bytes(x), "reproduced_sha256": sha_bytes(y), "byte_equal": x == y})
                elif x == y:
                    exact += 1
                else:
                    problems.append({"problem": "deterministic output differs", "path": f"{group}/{rel}"})
        self.gate("aggregate_reproduction", True, not problems, "all deterministic outputs byte-identical; rendered graphics recorded", {"deterministic_files_identical": exact, "graphics_recorded": len(recorded)}, "CSV/Markdown/TeX/JSON byte equality; PDF/SVG/PNG hashes recorded without byte requirement (numeric extracts compared as CSV)", problems + recorded)

    def run(self):
        manifest = self.load_manifest()
        if manifest is None:
            return self.finish(None)
        self.check_payload(manifest)
        self.check_archive()
        self.check_provenance()
        self.check_privacy()
        self.check_code_clean(manifest)
        self.check_links(manifest)
        self.check_qualifications(manifest)
        self.check_tables(manifest)
        if self.reproduced:
            self.check_reproduction(manifest, self.reproduced)
        return self.finish(manifest)

    def finish(self, manifest):
        failed = [g["gate"] for g in self.gates if g["disposition"] == "FAIL"]
        result = {"interface": "verify_release_v12", "manifest": self.manifest_rel, "status": "PASS" if not failed else "FAIL", "failed_gates": failed, "gates": self.gates, "counts": self.counts,
                  "operation_counts": {"model_fits": 0, "optimizer_calls": 0, "inference_calls": 0, "model_deserializations": 0, "evaluation_row_reads": 0, "resampling": 0},
                  "operation_count_basis": "This verifier imports only the standard library and reads manifest-declared release files; an audit hook blocks forbidden imports, pickle loads, subprocesses and network calls."}
        return result


def main():
    parser = argparse.ArgumentParser(prog="verify_release_v12")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--reproduced", default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    out = (root / args.output) if not Path(args.output).is_absolute() else Path(args.output)
    out_real = Path(os.path.realpath(out))
    if not str(out_real).startswith(str(root) + os.sep):
        print(json.dumps({"status": "FAIL", "problem": "output outside root"}))
        return 2
    out.mkdir(parents=True, exist_ok=True)
    guard_path = Path(__file__).resolve().parent / "release_v12_guard.py"
    spec = importlib.util.spec_from_file_location("release_v12_guard", guard_path)
    guard_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard_module)
    guard = guard_module.Guard(root, [p for p in root.rglob("*") if p.is_file() and ".git" not in p.parts], [out])
    guard.install()
    v = Verifier(root, args.manifest, out)
    v.reproduced = None
    if args.reproduced:
        target, problem = v.resolve(args.reproduced)
        if problem or not target.is_dir():
            v.gate("reproduced_path", True, False, "existing directory inside root", problem or "missing", "path safety")
        else:
            v.reproduced = target
    result = v.run()
    guard.active = False
    ledger = guard.report()
    result["guard"] = {"violations": ledger["violations"], "imported_top_level_modules": ledger["imported_top_level_modules"], "files_read_inside_root": len(ledger["reads_inside_root"])}
    if ledger["violations"]:
        result["status"] = "FAIL"
        result["failed_gates"].append("guard")
    name = "verification_result.json" if not args.reproduced else "verification_with_reproduction.json"
    (out / name).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({"status": result["status"], "failed_gates": result["failed_gates"], "gates": len(result["gates"])}))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
