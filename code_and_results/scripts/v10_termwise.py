from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import pandas as pd

from ecg_v10_termwise import common as C
from ecg_v10_termwise import extract as E
from ecg_v10_termwise import inventory as I

PROFILE_LEDGER = C.PRIVATE / "profile_start_ledger.jsonl"


def cmd_inventory(_):
    r = I.build()
    df = pd.DataFrame(r["records"])
    C.PRIVATE.mkdir(parents=True, exist_ok=True)
    C.TRACKED.mkdir(parents=True, exist_ok=True)
    cols = ["context_id", "block", "lane", "role", "file_kind", "path", "bytes", "recorded_sha256", "actual_sha256",
            "hash_match", "resolution", "category", "attempt", "n_fit", "n_held"] + \
           sorted(c for c in df.columns if c.startswith("check_"))
    df = df.reindex(columns=cols).sort_values(["context_id", "role", "file_kind"], kind="stable")
    df.to_csv(C.TRACKED / "model_inventory.csv", index=False, lineterminator="\n")
    m = df[df.file_kind == "model"]
    checks = [c for c in df.columns if c.startswith("check_")]
    regs = r["registry"]
    by_block = {}
    for reg in regs:
        b = by_block.setdefault(reg["block"], {"contexts": 0, "full": 0, "half": 0, "n_train_total": 0})
        b["contexts"] += 1
        b[reg["lane"]] += 1
        b["n_train_total"] += int(reg["n_train"])
    for blk, b in by_block.items():
        mb = m[m.block == blk]
        b["final_parents_authenticated"] = int(((mb.role == "final_parent") & mb.hash_match).sum())
        b["clones_authenticated"] = int((mb.role.str.startswith("clone") & mb.hash_match).sum())
        b["clone_fit_rows_sum"] = int(mb[mb.role.str.startswith("clone")].n_fit.sum())
        b["clone_held_rows_sum"] = int(mb[mb.role.str.startswith("clone")].n_held.sum())
        enc = df[(df.block == blk) & (df.file_kind == "encoder")]
        b["encoders_authenticated"] = int(enc.hash_match.sum())
    cov = {"utc": C.utc(), "registry": C.rel(C.REGISTRY), "registry_sha256": C.REGISTRY_SHA256,
           "v6_manifest_sha256": C.V6_MANIFEST_SHA256, "contexts_expected": 183, "contexts_resolved": len(regs) -
           len(r["failures"]), "context_failures": r["failures"],
           "model_files_expected": 732, "model_records": int(len(m)), "model_files_distinct": int(m.path.nunique()),
           "model_bytes_distinct": int(m.drop_duplicates("path").bytes.sum()),
           "model_hash_matches": int(m.hash_match.sum()),
           "final_parents": int((m.role == "final_parent").sum()), "original_clones": int(m.role.str.startswith("clone").sum()),
           "encoders": int((df.file_kind == "encoder").sum()), "encoder_hash_matches": int(df[df.file_kind == "encoder"].hash_match.sum()),
           "checks_all_true": {c: {"true": int((df[c] == True).sum()), "false": int((df[c] == False).sum()),
                                   "not_applicable": int(df[c].isna().sum())} for c in checks},
           "clone_ancestry_fit_rows_equal_T_minus_Vj": int((m.check_fit_rows_equal_T_minus_Vj == True).sum()),
           "clone_ancestry_held_rows_equal_Vj": int((m.check_held_rows_equal_Vj == True).sum()),
           "by_block": by_block, "v8_closures": r["v8_closures"],
           "operations": {"model_deserializations": 0, "hashing_only": True, "labels_read": False,
                          "train_inputs_columns_read": ["row", "cal_fold"]},
           "unresolved_for_full_experiment": [
               "Native term schemas of the 549 clones and 178 unprofiled parents are not extracted; per-model eval_terms compatibility is certified only for the five profiled parents.",
               "Clone-internal ancestry (vocabulary, pair selection, bags, stopping) is bound by recorded fit_rows digests equal to T minus Vj; internal EBM validation splits are inside Dj by construction of the historical fitters but were not re-derived here.",
               "SMART development reused v3/v5 parents are authenticated through the v6 manifest and source completions; 33 such parents are not listed in a v6/v5 ARTIFACT_INDEX."]}
    C.write(C.TRACKED / "coverage.json", cov)
    print(json.dumps({k: cov[k] for k in ("contexts_resolved", "model_records", "model_files_distinct",
                                          "model_bytes_distinct", "model_hash_matches", "encoders")}))


def _entries():
    regs = {r["context_id"]: r for r in C.registry()}
    man = C.v6_manifest()
    return [E.spec_entry(regs[c], man) for c in C.PROFILE_CONTEXTS]


def cmd_dry_data(_):
    out = []
    for e in _entries():
        t = time.perf_counter()
        try:
            T, X, keys, info, md = E.training_matrix(e)
            out.append({"context_id": e["context_id"], "status": "matrix_digest_match", "rows": int(len(T)),
                        "features": int(X.shape[1]), "seconds": time.perf_counter() - t})
        except Exception as exc:
            out.append({"context_id": e["context_id"], "status": "failed", "error": f"{type(exc).__name__}: {exc}"})
    C.write(C.PRIVATE / "dry_data_check.json", {"utc": C.utc(), "model_loads": 0, "results": out})
    print(json.dumps(out, indent=1))


def cmd_freeze(_):
    p = C.PRIVATE / "EXTRACTION_SPEC.json"
    if p.exists():
        raise SystemExit("EXTRACTION_SPEC.json already frozen; changes require an explicit amendment")
    spec = {"kind": "v10_termwise_extraction_spec", "frozen_utc": C.utc(), "lane_start": C.read(C.PRIVATE / "lane_start.json"),
            "code_sha256": E.code_hashes(), "runtime": E.runtime(), "profiles": _entries(),
            "profile_order": list(C.PROFILE_CONTEXTS),
            "schema_output_rules": {
                "per_profile_private": ["Z.npy float64 rows x terms in model.term_features_ order",
                                        "row_keys.npy", "schema.json (feature/term names, term_features, bins digest)"],
                "per_profile_public": "aggregate receipt only: counts, timings, memory, hashes, reconstruction error",
                "row_order": "ascending authenticated training row index T",
                "reconstruction": "max_abs(intercept_ + row_sum(eval_terms) - decision_function) <= 1e-9",
                "reject": ["nonfinite contributions", "unexpected output dimensions", "reconstruction above tolerance",
                           "training matrix digest mismatch", "model/encoder/source hash mismatch"]},
            "resource_limits": {"max_profile_starts": C.MAX_PROFILE_STARTS, "retries": 0, "concurrency": 1,
                                "wall_seconds_per_profile": C.PROFILE_WALL_SECONDS, "chunk_rows_max": C.CHUNK_ROWS,
                                "eval_terms_traversals": 1, "decision_function_traversals": 1, "threads": 1,
                                "gpu": False},
            "prohibited": ["evaluation/outer/opposite-half/external rows", "label reads", "termwise optimizer fits",
                           "parent or clone fits", "predict_proba or other convenience prediction calls"]}
    C.write(p, spec)
    C.write(C.PRIVATE / "EXTRACTION_SPEC.sha256.json", {"sha256": C.filehash(p), "utc": C.utc()})
    print(C.filehash(p))


def cmd_profile_child(a):
    out = C.PRIVATE / "profiles" / E.slug(a.ctx)
    try:
        rec = E.profile(a.ctx, out)
    except Exception as exc:
        import traceback
        rec = {"context_id": a.ctx, "status": "FAILED", "error": f"{type(exc).__name__}: {exc}"[:1000],
               "traceback": traceback.format_exc()[-3000:]}
    out.mkdir(parents=True, exist_ok=True)
    C.write(out / "receipt.json", rec)
    sys.exit(0 if rec["status"] == "ACCEPTED" else 3)


def _starts():
    return sum(1 for x in PROFILE_LEDGER.read_text().splitlines() if x.strip()) if PROFILE_LEDGER.exists() else 0


def cmd_profiles(a):
    spec_sha = C.read(C.PRIVATE / "EXTRACTION_SPEC.sha256.json")["sha256"]
    if C.filehash(C.PRIVATE / "EXTRACTION_SPEC.json") != spec_sha:
        raise SystemExit("spec changed")
    lane = C.read(C.PRIVATE / "lane_start.json")
    import calendar
    start_epoch = calendar.timegm(time.strptime(lane["start_utc"], "%Y-%m-%dT%H:%M:%SZ"))
    done = set()
    if PROFILE_LEDGER.exists():
        done = {json.loads(x)["context_id"] for x in PROFILE_LEDGER.read_text().splitlines() if x.strip()}
    for ctx in C.PROFILE_CONTEXTS:
        if ctx in done:
            continue
        if _starts() >= C.MAX_PROFILE_STARTS:
            break
        if time.time() + C.PROFILE_WALL_SECONDS > start_epoch + 80 * 60:
            print("stopping: closure reserve")
            break
        with open(PROFILE_LEDGER, "a", newline="\n") as f:
            f.write(json.dumps({"context_id": ctx, "start_utc": C.utc(), "spec_sha256": spec_sha}) + "\n")
        t = time.time()
        rc, timed_out = None, False
        try:
            p = subprocess.run([sys.executable, str(Path(__file__).resolve()), "profile-child", "--ctx", ctx],
                               env=C.single_thread_env(), timeout=C.PROFILE_WALL_SECONDS, capture_output=True, text=True)
            rc = p.returncode
            tail = (p.stderr or "")[-1500:]
        except subprocess.TimeoutExpired:
            timed_out, tail = True, "timeout"
        rp = C.PRIVATE / "profiles" / E.slug(ctx) / "receipt.json"
        rec = C.read(rp) if rp.exists() and not timed_out else {"context_id": ctx, "status": "FAILED"}
        rec.update({"start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t)), "end_utc": C.utc(),
                    "wall_seconds": time.time() - t, "exit_status": rc, "timed_out": timed_out,
                    "stderr_tail": tail if rc not in (0,) else None})
        C.write(rp, rec)
        print(ctx, rec["status"], round(rec["wall_seconds"], 2), rec.get("reconstruction_max_abs"))


def cmd_synthetic(_):
    from ecg_v10_termwise import synthetic as S
    res = S.run()
    res["utc"] = C.utc()
    C.write(C.PRIVATE / "synthetic_run.json", res)
    print(json.dumps({"all_passed": res["all_passed"], "starts": res["optimizer_starts_this_run"],
                      "cumulative": res["cumulative_synthetic_starts"],
                      "failed": [c["check"] for c in res["checks"] if not c["passed"]]}))


def cmd_report(_):
    from ecg_v10_termwise import report
    report.main()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("inventory", "dry-data", "freeze", "profiles", "synthetic", "report"):
        sub.add_parser(name)
    pc = sub.add_parser("profile-child")
    pc.add_argument("--ctx", required=True)
    a = ap.parse_args()
    {"inventory": cmd_inventory, "dry-data": cmd_dry_data, "freeze": cmd_freeze, "profiles": cmd_profiles,
     "synthetic": cmd_synthetic, "report": cmd_report, "profile-child": cmd_profile_child}[a.cmd](a)


if __name__ == "__main__":
    main()
