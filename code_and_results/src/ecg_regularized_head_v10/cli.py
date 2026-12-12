from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import common as C
from . import pipeline as P

VERBS = ["intake", "test", "freeze", "fit", "freeze-heads", "export", "verify", "seal", "status", "run"]
TESTS = ["tests/test_regularized_head_v10_solver.py", "tests/test_regularized_head_v10_pipeline.py"]


def real_env(config):
    cfg = C.load_config(config)
    ack = C.read(C.ROOT / "runtime_ack.json")
    if ack["assignment"] != C.ASSIGNMENT or ack["renewable"] is not False:
        raise C.IntegrityError("runtime acknowledgment identity")
    deadline = {k: ack[k] for k in ("ack_utc", "ack_epoch", "deadline_utc", "deadline_epoch", "cleanup_start_utc",
                                     "cleanup_start_epoch")}
    man = C.read(C.MANIFEST)
    docs = {"bundle": {"path": C.rel(C.BUNDLE), "sha256": C.BUNDLE_SHA256},
            "manifest": {"path": C.rel(C.MANIFEST), "sha256": C.MANIFEST_SHA256},
            "config": {"path": C.rel(config), "sha256": C.CONFIG_SHA256},
            "documents": {p: r["sha256"] for p, r in man["files"].items()}}
    rv = C.ROOT / "verification/reviewer_pre_F0.json"
    reviewer = {"path": C.rel(rv), "sha256": C.filehash(rv)} if rv.exists() else None

    def factory():
        from .sources import RealSources
        return RealSources(cfg)
    return P.Env(C.ROOT, cfg, factory, deadline=deadline, tracked=C.TRACKED, code_files=P.real_code_files(),
                 docs=docs, reviewer=reviewer)


def run_tests(env):
    t0 = time.time()
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *[str(C.REPO / t) for t in TESTS]],
                       capture_output=True, text=True, cwd=C.REPO, env={**os.environ, "PYTHONPATH": str(C.REPO / "src")})
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    rec = {"returncode": r.returncode, "summary": tail, "seconds": time.time() - t0, "code": P.code_hashes(env),
           "utc": C.utc(), "real_data_used": False, "tests": TESTS}
    n = len(list(env.p("verification").glob("synthetic_tests_receipt_*.json"))) + 1 if env.p("verification").exists() else 1
    C.write(env.p(f"verification/synthetic_tests_receipt_{n}.json"), {**rec, "stdout_tail": r.stdout[-4000:]})
    if r.returncode != 0:
        raise C.IntegrityError(f"synthetic tests failed: {tail}")
    return {**rec, "receipt": C.rel(env.p(f"verification/synthetic_tests_receipt_{n}.json"))}


def freeze_real(env):
    if env.reviewer is None:
        raise C.IntegrityError("F0 requires the pre-F0 reviewer receipt")
    return P.freeze(env, run_tests(env))


def verify_real(env):
    from .synthetic import corruption_suite
    from .verify import verify
    P.require_f1(env)
    t0 = time.time()
    res = verify(env)
    res["seconds"] = time.time() - t0
    with tempfile.TemporaryDirectory() as td:
        cs = corruption_suite(Path(td))
    n = len(list(env.p("verification").glob("verification_*.json"))) + 1
    C.write(env.p(f"verification/corruption_suite_{n}.json"), cs)
    prot = {p: C.filehash(C.REPO / p) == h for p, h in env.cfg["source_sha256"].items()}
    man = C.read_jsonl(env.p("intake/source_manifest.jsonl"))
    changed = sorted({m["path"] for m in man if not (C.REPO / m["path"]).exists() or
                      C.filehash(C.REPO / m["path"]) != m["sha256"]})
    res.update({"corruption_suite": C.rel(env.p(f"verification/corruption_suite_{n}.json")),
                "corruption_all_detected": cs["all_detected_as_intended"],
                "protected_anchors_unchanged": all(prot.values()), "source_files_checked": len({m["path"] for m in man}),
                "source_files_changed": changed, "checker_code": P.code_hashes(env), "utc": C.utc()})
    res["pass"] = bool(res["pass"] and cs["all_detected_as_intended"] and res["protected_anchors_unchanged"] and not changed)
    C.write(env.p(f"verification/verification_{n}.json"), res)
    C.write(env.p("verification/LATEST.json"), {"path": C.rel(env.p(f"verification/verification_{n}.json")),
                                                "sha256": C.filehash(env.p(f"verification/verification_{n}.json"))})
    env.event("verification_written", n=n, passed=res["pass"], findings=res["n_findings"])
    return res


def status(env):
    out = {"root": C.rel(env.root), "time_left_min": round(env.time_left() / 60, 1)}
    for f in ("intake/intake_receipt.json", "freezes/F0.json", "freezes/F1.json", "verification/LATEST.json",
              "seal/ACTIVE.json", "lock/OWNER.json"):
        out[f] = env.p(f).exists()
    fits = env.p("private/fits")
    comps = list(fits.rglob("completion.json")) if fits.exists() else []
    out["identity_completions"] = len(comps)
    out["contexts_selected"] = len(list(env.p("private/contexts").rglob("selection.json"))) \
        if env.p("private/contexts").exists() else 0
    out["contexts_exported"] = len(list(env.p("private/contexts").rglob("export_receipt.json"))) \
        if env.p("private/contexts").exists() else 0
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="regularized_head_v10",
                                 description="v10 nested ridge two-component head (R1). verify/status never fit.")
    ap.add_argument("verb", choices=VERBS)
    ap.add_argument("--config", required=True)
    ap.add_argument("--final", action="store_true", help="time-bound partial freeze/seal")
    a = ap.parse_args(argv)
    env = real_env(Path(a.config).resolve())
    if a.verb == "status":
        print(json.dumps(status(env), indent=1))
        return 0
    if a.verb == "verify" and not env.p("freezes/F1.json").exists():
        print("verify requires F1")
        return 2
    P.take_lock(env)
    from . import package as K
    steps = {"intake": lambda: P.intake(env), "test": lambda: run_tests(env), "freeze": lambda: freeze_real(env),
             "fit": lambda: P.fit(env), "freeze-heads": lambda: P.freeze_heads(env, final=a.final),
             "export": lambda: P.export(env), "verify": lambda: verify_real(env),
             "seal": lambda: K.seal_real(env, a.final)}
    order = ["intake", "freeze", "fit", "freeze-heads", "export", "verify", "seal"]
    todo = order if a.verb == "run" else [a.verb]
    for v in todo:
        env.event("verb_start", verb=v)
        t0 = time.time()
        res = steps[v]()
        env.event("verb_finish", verb=v, seconds=time.time() - t0)
        if isinstance(res, dict):
            print(v, json.dumps({k: res[k] for k in list(res)[:14] if not isinstance(res[k], (list, dict))}))
        else:
            print(v, res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
