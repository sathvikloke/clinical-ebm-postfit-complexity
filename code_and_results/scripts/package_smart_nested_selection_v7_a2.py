#!/usr/bin/env python




from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
A2 = REPO / "artifacts/smart_nested_selection/v7_bag_support_a2"
OUT = REPO / "docs/results/smart_nested_selection_v7_a2"
CTX = "half/r2029/f0/h0"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rd(p):
    return json.loads(Path(p).read_text())


def wr(p, o):
    Path(p).write_text(json.dumps(o, indent=1, sort_keys=True, default=float) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    comp = rd(A2 / "intake/bag_compatibility.json")
    b = comp["blocked_identity"]
    acc = [r for r in comp["rows"] if r["status"] == "accepted_reuse"]
    keys = [k for k in acc[0] if k.endswith(("qualify", "helper", "rule", "trace"))]
    wr(OUT / "bag_compatibility_summary.json", {
        "rule": comp["rule"], "identities": comp["identities"], "accepted_reuse": comp["accepted_reuse"],
        "accepted_reuse_all_compatible": comp["accepted_reuse_all_compatible"],
        "per_check_true_counts": {k: sum(bool(r[k]) for r in acc) for k in keys}, "hard_blocks": comp["hard_blocks"],
        "seconds": comp["seconds"]})
    wr(OUT / "amended_bag_support.json", {
        "identity": b["identity"], "n_fit_rows": b["n_A"], "fit_events": b["events_A"], "bag_seeds": b["bag_seeds"],
        "chosen_fold_index_per_bag": b["chosen"], "amended_bags_digest": b["amended_bags_digest"],
        "original_first_fold_bags_digest": b["original_first_fold_bags_digest"],
        "candidates_per_bag": [{"bag": r["bag"], "chosen_index": r["chosen_index"], "candidates": r["candidates"]}
                               for r in b["per_bag"]],
        "stopping_membership_change_counts": b["membership_difference_vs_original_first_fold"]})
    inner = A2 / "private/inner" / CTX / "c2/w1"
    ic = rd(inner / "completion.json")
    chk = rd(inner / ic["attempt"] / "check.json")
    cdir = A2 / "private/contexts" / CTX
    fz = rd(cdir / "selector_freeze.json")
    sig = rd(cdir / "nested_sigmoid_summary.json")
    ev = [json.loads(x) for x in (A2 / "fit_events.jsonl").read_text().splitlines() if x.strip()]
    cnt = rd(A2 / "ledger_counters.json")
    wr(OUT / "repair_results.json", {
        "inner_fit": {k: chk[k] for k in ("pass", "fit_rows_digest_equals_A", "bags_digest_equals_amended",
                                         "score_reconstruction_max_abs", "alpha_one_probability_max_abs", "n_pairs",
                                         "native_bags", "n_fit", "n_held", "fit_seconds", "task_seconds",
                                         "worker_maxrss_mb", "n_warnings", "warnings")},
        "sigmoids": {k: {kk: v[kk] for kk in ("effective_slope", "orientation_flag", "degenerate_flag", "n_warnings",
                                             "held_clip_logit", "held_bce_clipped")} for k, v in sig.items()},
        "nest_cal_c2_losses": {a: fz["grids"]["NEST_CAL"][a][2] for a in fz["grids"]["NEST_CAL"]},
        "new_selections": {s: fz["selectors"][s]["selected_alpha"] for s in ("NEST_CAL_MIN", "NEST_CAL_PAIRED")},
        "repaired_selector_freeze": {"path": str((cdir / "selector_freeze.json").relative_to(REPO)),
                                     "sha256": sha(cdir / "selector_freeze.json")},
        "superseded_partial_freeze": fz["supersedes_partial_freeze"],
        "ledger": {k: {"started": v["started"], "by_identity": v["by_identity"]} for k, v in cnt.items()},
        "ledger_failed_events": sum(e["event"] == "failed" for e in ev)})
    for n in ("arm_references.csv", "training_control_losses.csv", "selectors.csv"):
        shutil.copyfile(A2 / n, OUT / n)
    fc = rd(A2 / "independent_check/full_check.json")
    co = rd(A2 / "independent_check/corruption.json")
    tests = sorted((A2 / "verification").glob("tests_run*.json"))
    wr(OUT / "verification.json", {"tests": rd(tests[-1])["tail"], "independent_check": fc, "corruption": co})

    excl = {"ARTIFACT_INDEX.json", "completion.json", "freezes/F2.json", "fit_events.lock"}
    arts = [{"path": str(p.relative_to(A2)), "sha256": sha(p), "bytes": p.stat().st_size}
            for p in sorted(A2.rglob("*")) if p.is_file() and str(p.relative_to(A2)) not in excl]
    wr(A2 / "ARTIFACT_INDEX.json", {"kind": "v7_A2_artifact_index", "n": len(arts), "artifacts": arts,
                                    "excluded": sorted(excl)})
    ok = fc["pass"] and co["rejected"] and chk["pass"] and len(sig) == 5
    status = "A2_EXECUTION_READY_FOR_CODEX" if ok else "A2_INCOMPLETE"
    f2p = A2 / "freezes/F2.json"
    if f2p.exists():
        os.chmod(f2p, 0o644)
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    wr(f2p, {"kind": "v7_A2_F2", "created_utc": now, "f0_sha256": sha(A2 / "freezes/F0.json"),
             "artifact_index_sha256": sha(A2 / "ARTIFACT_INDEX.json"), "status": status,
             "original_strict_v7_incomplete": True,
             "original_v7": {"F2_sha256": "3a485a1e176817dbf7373d114dc159de95bcb7bffd2a70270664d6764c57b3e8",
                             "artifact_index_sha256": "458d5f151dce6667b6aade8c040d5328da7784354d74dc16e0efbb28941d3fbc",
                             "status": "EXECUTION_COMPLETE_EXCEPT_DETERMINISTICALLY_BLOCKED_IDENTITIES"},
             "independent_check_pass": fc["pass"], "corruption_rejected": co["rejected"],
             "outer_labels_read": False, "outer_inference": 0, "external_access": False})
    os.chmod(f2p, 0o444)
    port = [{"path": str(q.relative_to(OUT)), "sha256": sha(q), "bytes": q.stat().st_size}
            for q in sorted(OUT.rglob("*")) if q.is_file() and q.name != "package_receipt.json"]
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    wr(OUT / "package_receipt.json", {
        "kind": "v7_A2_portable_package", "status": status, "original_strict_v7_incomplete": True,
        "f0_sha256": sha(A2 / "freezes/F0.json"), "f2_sha256": sha(f2p),
        "artifact_index_sha256": sha(A2 / "ARTIFACT_INDEX.json"),
        "combined_exports": {n: {"path": str((A2 / n).relative_to(REPO)), "sha256": sha(A2 / n),
                                 "bytes": (A2 / n).stat().st_size}
                             for n in ("arm_references.csv", "training_control_losses.csv", "selectors.csv",
                                       "profile_references.csv")},
        "repaired_selector_freeze": {"path": str((cdir / "selector_freeze.json").relative_to(REPO)),
                                     "sha256": sha(cdir / "selector_freeze.json")},
        "files": port, "head_at_seal": head, "sealed_utc": now})
    wr(A2 / "completion.json", {"kind": "v7_A2_completion", "status": status, "f2_sha256": sha(f2p),
                                "package_receipt_sha256": sha(OUT / "package_receipt.json"),
                                "original_strict_v7_incomplete": True, "utc": now})
    print(status, sha(f2p))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
