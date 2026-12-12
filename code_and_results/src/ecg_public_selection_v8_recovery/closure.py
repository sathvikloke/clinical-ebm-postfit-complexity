










from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
V8 = REPO / "artifacts/public_selection/v8"
REC = V8 / "recovery_a1"
TRACKED = REPO / "docs/results/public_selection_v8_recovery_a1"
FORBIDDEN_PARTS = ("seal", "closures", "history")
LANES = ("smart_transport", "ctg", "diabetes", "arrhythmia")
SOURCE = Path(__file__)


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write(p, obj, mode=None):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str) + "\n")
    os.replace(tmp, p)
    if mode is not None:
        os.chmod(p, mode)



def export(lane: str, root: Path = V8) -> dict:

    sys.path.insert(0, str(REPO / "src"))
    from ecg_public_selection_v8 import common as C
    from ecg_public_selection_v8 import exports as X
    out = REC / "lanes" / lane / "exports"
    orig_out = root / "private" / lane / "exports"
    keep = None
    if orig_out.exists():
        keep = REC / "lanes" / lane / ".orig_exports_tmp"
        if keep.exists():
            shutil.rmtree(keep)
        shutil.copytree(orig_out, keep)
    try:
        summary = X.export_lane(lane)
        out.mkdir(parents=True, exist_ok=True)
        for p in orig_out.iterdir():
            shutil.copyfile(p, out / p.name)
    finally:
        if keep is not None:
            shutil.rmtree(orig_out)
            shutil.copytree(keep, orig_out)
            shutil.rmtree(keep)
        elif orig_out.exists():
            shutil.rmtree(orig_out)
    import pandas as pd
    cov = pd.read_csv(out / "coverage.csv")
    ev = X.ledger_events(lane)
    summary["attempts"] = {"starts": int(sum(e["event"] == "start" for e in ev)),
                           "completes": int(sum(e["event"] == "complete" for e in ev)),
                           "failed_events": int(sum(e["event"] == "failed" for e in ev)),
                           "administrative_reconciliations": int(sum(e.get("error") == "administrative_reconciliation_process_absent" for e in ev)),
                           "second_attempts": int(sum(e["event"] == "start" and e["attempt_ordinal"] == 2 for e in ev)),
                           "unique_accepted_identities": int((cov.state == "accepted").sum())}
    summary["export_module_sha256"] = sha(Path(X.__file__))
    summary["a1_closure_module_sha256"] = sha(SOURCE)
    summary["location"] = str(out.relative_to(REPO))
    write(out / "export_summary.json", summary)
    return summary



def payload_files(lane: str, root: Path = V8, rec: Path = REC) -> list:
    roots = [root / "private" / lane / "contexts", root / "intake" / lane, rec / "lanes" / lane / "exports",
             rec / "verification" / lane]
    files = [root / "freezes/F0_common.json", root / f"freezes/F0_{lane}.json", root / "invocation_receipt.json",
             rec / "recovery_ack.json", rec / "recovery_authorization.json", rec / "A1_amendment.json"]
    if lane == "smart_transport":
        files += [root / "freezes/F1_smart_transport.json", root / "private/smart_transport/arm_refs.json",
                  root / "private/smart_transport/scoring_receipt.json"]
    if lane == "diabetes":
        files.append(rec / "orphan_reconciliation.json")
    out = []
    for r in roots:
        if r.exists():
            out += [p for p in sorted(r.rglob("*")) if p.is_file()]
    out += [p for p in files if p.exists()]
    out = sorted(set(out))
    for p in out:
        parts = set(Path(p).parts)
        if parts & set(FORBIDDEN_PARTS) or p.name.startswith("."):
            raise RuntimeError(f"payload enumeration reached a forbidden closure/history path: {p}")
    return out


def build_index(lane, root=V8, rec=REC):
    files = payload_files(lane, root, rec)
    base = root.parent.parent.parent
    ents = [{"path": str(p.relative_to(base)), "sha256": sha(p), "bytes": p.stat().st_size} for p in files]
    paths = [e["path"] for e in ents]
    if len(paths) != len(set(paths)):
        raise RuntimeError("duplicate index path")
    return ents



def lane_status(lane, rec=REC):
    ex = read(rec / "lanes" / lane / "exports/export_summary.json")
    v = rec / "verification" / lane
    ck = read(v / "check.json")
    co = read(v / "corruption.json")
    complete = ex["arm_cells_complete"] == ex["arm_cells"] and ex["contexts_complete"] == ex["contexts"]
    integrity = (bool(ck.get("integrity_pass")) and bool(ck.get("matrix_complete"))
                 and bool(ck.get("sigmoid_gradient_gate_pass", False)))
    corr = bool(co.get("clean_control_pass")) and bool(co.get("all_rejected_as_intended"))
    same_checker = ck.get("checker_sha256") == co.get("checker_sha256")
    ready = complete and integrity and corr and same_checker
    status = ("EXECUTION_READY_FOR_CODEX" if ready else
              "PARTIAL_VERIFIED_FOR_CODEX" if bool(ck.get("integrity_pass")) else "PARTIAL_UNVERIFIED")
    return status, {"matrix_complete": complete, "integrity_pass": bool(ck.get("integrity_pass")),
                    "sigmoid_gradient_gate_pass": bool(ck.get("sigmoid_gradient_gate_pass", False)),
                    "sigmoid_gradient_exceedances": (ck.get("sigmoid_gradient_gate") or {}).get("exceeding"),
                    "checker_matrix_complete": bool(ck.get("matrix_complete")), "corruption_pass": corr,
                    "clean_and_corruption_same_checker": same_checker}, ex, ck, co


def stale_inputs(ck: dict, base: Path = REPO) -> list:

    bad = []
    for e in ck["input_manifest"]["files"]:
        p = base / e["path"]
        if not p.exists() or sha(p) != e["sha256"]:
            bad.append(e["path"])
    return bad


def verify_generation(lane, gen: Path, tracked: Path, base: Path = REPO) -> dict:
    idx = read(gen / "ARTIFACT_INDEX.json")
    mism = []
    for e in idx["artifacts"]:
        p = base / e["path"]
        if not p.exists() or p.stat().st_size != e["bytes"] or sha(p) != e["sha256"]:
            mism.append(e["path"])
        if set(Path(e["path"]).parts) & set(FORBIDDEN_PARTS):
            mism.append(f"forbidden:{e['path']}")
    f2 = read(gen / "F2.json")
    comp = read(gen / "completion.json")
    port = read(tracked / "package_receipt.json")
    chain = {"f2_binds_index": f2["artifact_index_sha256"] == sha(gen / "ARTIFACT_INDEX.json"),
             "portable_binds_f2": port["F2_sha256"] == sha(gen / "F2.json"),
             "completion_binds_f2": comp["F2_sha256"] == sha(gen / "F2.json"),
             "completion_binds_portable": comp["package_receipt_sha256"] == sha(tracked / "package_receipt.json")}
    listed = {f["path"]: f for f in port["files"]}
    actual = sorted(str(q.relative_to(tracked)) for q in tracked.rglob("*") if q.is_file() and q.name != "package_receipt.json")
    port_ok = sorted(listed) == actual and all(sha(tracked / k) == v["sha256"] for k, v in listed.items())
    suspicious = [a for a in actual if a.endswith((".parquet", ".joblib", ".npz"))]
    return {"indexed_files_checked": len(idx["artifacts"]), "mismatches": mism, "chain": chain,
            "portable_file_list_matches": port_ok, "patient_level_like_files_in_tracked": suspicious,
            "pass": not mism and all(chain.values()) and port_ok and not suspicious, "utc": utc()}


def package(lane: str, root: Path = V8, rec: Path = REC, tracked: Path = TRACKED, repo: Path = REPO) -> int:
    global V8, REC, TRACKED, REPO
    V8, REC, TRACKED, REPO = root, rec, tracked, repo
    status, flags, ex, ck, co = lane_status(lane, rec)
    stale = stale_inputs(ck, repo)
    if stale:
        raise RuntimeError(f"check receipt is stale for {len(stale)} bound inputs, e.g. {stale[:3]}")
    ents = build_index(lane, root, rec)
    cdir = rec / "closures" / lane
    active = cdir / "ACTIVE.json"
    if active.exists():
        a = read(active)
        g = repo / a["generation"]
        if read(g / "ARTIFACT_INDEX.json")["artifacts"] == ents and a["status"] == status:
            print("reuse", a["generation"], status)
            return 0
    n = 1 + max([int(p.name.split("_")[1]) for p in cdir.glob("gen_*")] or [0])
    gen = cdir / f"gen_{n}"
    gen.mkdir(parents=True, exist_ok=False)
    write(gen / "ARTIFACT_INDEX.json", {"kind": "v8_A1_payload_index", "lane": lane, "generation": n, "n": len(ents),
                                        "artifacts": ents, "inclusion": "explicit roots in closure.payload_files",
                                        "exclusion_enforced_in_code": list(FORBIDDEN_PARTS), "utc": utc()}, 0o444)
    f2 = {"kind": "v8_A1_F2", "lane": lane, "generation": n, "status": status, **flags,
          "artifact_index_sha256": sha(gen / "ARTIFACT_INDEX.json"),
          "F0_common_sha256": sha(V8 / "freezes/F0_common.json"), "F0_lane_sha256": sha(V8 / f"freezes/F0_{lane}.json"),
          "check_receipt_sha256": sha(REC / "verification" / lane / "check.json"),
          "corruption_receipt_sha256": sha(REC / "verification" / lane / "corruption.json"),
          "checker_sha256": ck["checker_sha256"], "closure_module_sha256": sha(SOURCE),
          "input_manifest_sha256": ck["input_manifest"]["digest"],
          "supersedes": (f"artifacts/public_selection/v8/freezes/F2_{lane}.json (gen0; preserved in "
                         f"recovery_a1/history/gen0_original_closures)" if (V8 / f"freezes/F2_{lane}.json").exists() else None),
          "export_summary": ex, "outcome_metrics_computed_by_claude": False, "utc": utc()}
    write(gen / "F2.json", f2, 0o444)
    port = TRACKED / lane
    if port.exists():
        shutil.rmtree(port)
    port.mkdir(parents=True)
    exd = REC / "lanes" / lane / "exports"
    for nm in ("arm_references.csv", "training_control_losses.csv", "selectors.csv", "hgb_selectors.csv",
               "context_status.csv", "cost.json", "export_summary.json"):
        if (exd / nm).exists():
            shutil.copyfile(exd / nm, port / nm)
    import pandas as pd
    cov = pd.read_csv(exd / "coverage.csv")
    cov.groupby(["kind", "state"]).size().reset_index(name="n").to_csv(port / "coverage_summary.csv", index=False)
    ckp = {k: v for k, v in ck.items() if k != "input_manifest"}
    ckp["input_manifest_digest"] = ck["input_manifest"]["digest"]
    ckp["input_manifest_files"] = len(ck["input_manifest"]["files"])
    write(port / "checker_receipt.json", ckp)
    shutil.copyfile(REC / "verification" / lane / "corruption.json", port / "corruption_receipt.json")
    ir = read(V8 / "intake" / lane / "intake_receipt.json")
    write(port / "intake_summary.json", {k: v for k, v in ir.items() if k not in ("support_inventory",)})
    pf = [{"path": str(q.relative_to(port)), "sha256": sha(q), "bytes": q.stat().st_size}
          for q in sorted(port.rglob("*")) if q.is_file()]
    write(port / "package_receipt.json", {"kind": "v8_A1_portable_receipt", "lane": lane, "generation": n,
                                          "status": status, "F2_sha256": sha(gen / "F2.json"),
                                          "F2_path": str((gen / "F2.json").relative_to(REPO)), "files": pf, "utc": utc()})
    write(gen / "completion.json", {"lane": lane, "generation": n, "status": status, "F2_sha256": sha(gen / "F2.json"),
                                    "package_receipt_sha256": sha(port / "package_receipt.json"), "utc": utc()}, 0o444)
    v = verify_generation(lane, gen, port, repo)
    write(gen / "post_publication_verification.json", v, 0o444)
    if v["pass"]:
        write(active, {"lane": lane, "generation": str(gen.relative_to(REPO)), "status": status,
                       "F2_sha256": sha(gen / "F2.json"), "verification_sha256": sha(gen / "post_publication_verification.json"),
                       "tools_ready_sha256": sha(REC / "a1_tools_ready.json") if (REC / "a1_tools_ready.json").exists() else None,
                       "utc": utc()})
    print(status if v["pass"] else "CLOSURE_VERIFICATION_FAILED", sha(gen / "F2.json"), f"gen_{n}")
    return 0 if v["pass"] else 1


if __name__ == "__main__":
    cmd, lane = sys.argv[1], sys.argv[2]
    if lane not in LANES:
        raise SystemExit(f"unknown lane {lane}")
    if cmd == "export":
        export(lane)
        sys.exit(0)
    sys.exit(package(lane))
