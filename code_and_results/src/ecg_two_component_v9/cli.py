from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import common as C
from . import package as K
from . import pipeline as P


def real_env(config):
    cfg = C.load_config(config)
    ack = C.read(C.ROOT / "runtime_ack.json")
    if ack["assignment"] != C.ASSIGNMENT or ack["renewable"] is not False:
        raise C.IntegrityError("runtime acknowledgment identity")
    deadline = {k: ack[k] for k in ("ack_utc", "ack_epoch", "deadline_utc", "deadline_epoch", "cleanup_start_utc",
                                     "cleanup_start_epoch")}
    from .sources import real_sources
    docs = {"master": {"path": cfg["master"], "sha256": C.MASTER_SHA256},
            "appendix": {"path": cfg["appendix"], "sha256": C.APPENDIX_SHA256},
            "config": {"path": C.rel(config), "sha256": C.CONFIG_SHA256}}
    return P.Env(C.ROOT, cfg, lambda: real_sources(cfg), deadline=deadline, tracked=C.TRACKED,
                 code_files=P.real_code_files(), docs=docs)


def run_tests(env):
    t0 = time.time()
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        str(C.REPO / "tests/test_two_component_v9.py")], capture_output=True, text=True,
                       cwd=C.REPO, env={**os.environ, "PYTHONPATH": str(C.REPO / "src")})
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    rec = {"returncode": r.returncode, "summary": tail, "seconds": time.time() - t0, "code": P.code_hashes(env),
           "utc": C.utc(), "real_data_used": False}
    C.write(env.p("verification/synthetic_tests_receipt.json"), {**rec, "stdout_tail": r.stdout[-4000:]})
    if r.returncode != 0:
        raise C.IntegrityError(f"synthetic tests failed: {tail}")
    return rec


def analysis_inputs(env, gd, ih, ch, cat):
    cfg = env.cfg
    ref = lambda p: {"path": p, "sha256": C.filehash(C.REPO / p)}
    root = C.rel(env.root)
    return {
        "kind": "v9_analysis_inputs", "assignment": C.ASSIGNMENT, "category": cat, "path_base": "repository root",
        "package": {"active": f"{root}/seal/ACTIVE.json", "generation": C.rel(gd), "index_sha256": ih,
                    "completion_sha256": ch, "F0": ref(f"{root}/freezes/F0.json"), "F1": ref(f"{root}/freezes/F1.json"),
                    "head_index": ref(f"{root}/freezes/HEAD_INDEX.json"),
                    "verification": ref(f"{root}/verification/verification.json")},
        "new_predictions": {
            "references": ref(f"{root}/exports/prediction_references.csv"),
            "schema": cfg["prediction_schema"],
            "resolve": "one row per identity; use prediction_path and prediction_sha256 (repository-relative); "
                       "sidecar <profile>.json binds context, profile, head record and evaluation components",
            "policy": "policy_positive == (probability >= float(cutoff_repr)); cutoff from training OOF rows only",
            "row_keys": {"ctg|arrhythmia|diabetes": "public cohort row_key (join to evaluation labels by row_key)",
                         "smart_transport": "smart_external:{zero-based data-row ordinal of the release CSV}",
                         "smart_development": "smart_derivation:{derivation row_index}"}},
        "aliases": {"references": ref(f"{root}/exports/alias_references.csv"),
                    "kinds": {"HISTORICAL_REFERENCE": "original historical arm and prediction file, unchanged",
                              "INHERITED_SELECTOR_CHOICE": "historical selected alpha mapped to the v9 EXACT/CLIPPED "
                                                           "profile in the same context; not a new selector"},
                    "primary_arms": {"smart_transport": "NEST_CAL_MIN (configs/public_selection_v8.json smart_primary)",
                                     "public": "NEST_CAL_PAIRED (public_primary_each_dataset)",
                                     "smart_development": "NEST_CAL_MIN (v7 primary; A2 selector override)"}},
        "tables": {t: ref(f"{root}/aggregate/{t}") for t in K.TABLES},
        "historical_bindings": {p: {"sha256": h} for p, h in cfg["source_sha256"].items()},
        "outcome_join_definitions": {
            "v8_analysis_freeze": "artifacts/public_selection_analysis/v8/ANALYSIS_FREEZE.json",
            "v8_recovery_analysis_inputs": "docs/results/public_selection_v8_recovery_a1/ANALYSIS_INPUTS.json",
            "v7_analysis_config": "configs/smart_nested_analysis_v7.json",
            "label_sources_for_codex_only": {
                "public": "artifacts/public_selection/v8/intake/{dataset}/private/evaluation_labels.parquet",
                "smart_transport": "artifacts/public_readiness/acs/SMART_External_validation_dataset.csv "
                                   "(Outcome_Occlusion_MI)",
                "smart_development": "v6/v5 eval_labels.parquet bound by the v6 manifest"},
            "note": "Claude did not open these label sources; paths are given for Codex's joins."},
        "analysis_plan": cfg["analysis_reserved_for_codex"],
        "not_computed_by_claude": ["evaluation BCE", "Brier", "AUROC", "AP", "pAUROC", "evaluation policy metrics",
                                   "bootstrap intervals", "interpretation"]}


def seal_real(env, final=False):
    vp = env.p("verification/verification.json")
    if not vp.exists():
        raise C.IntegrityError("seal requires verification")
    K.build_tables(env)
    s = K.seal(env, vp, analysis_inputs, final)
    t = env.tracked
    t.mkdir(parents=True, exist_ok=True)
    for name in K.TABLES:
        shutil.copyfile(env.p("aggregate", name), t / name)
    shutil.copyfile(s["dir"] / "ANALYSIS_INPUTS.json", t / "ANALYSIS_INPUTS.json")
    return {k: v for k, v in s.items() if k != "dir"}


def verify_real(env):
    from .synthetic import corruption_suite
    from .verify import verify
    P.require_f1(env)
    t0 = time.time()
    res = verify(env, reread=True)
    res["seconds"] = time.time() - t0
    with tempfile.TemporaryDirectory() as td:
        cs = corruption_suite(Path(td))
    C.write(env.p("verification/corruption_suite.json"), cs)
    protected = {}
    for path, h in env.cfg["source_sha256"].items():
        protected[path] = C.filehash(C.REPO / path) == h
    intake_files = C.read(env.p("intake/files_read.json"))["files"]
    changed = [k for k, h in intake_files.items() if not (C.REPO / k).exists() or C.filehash(C.REPO / k) != h]
    res.update({"corruption_suite_sha256": C.filehash(env.p("verification/corruption_suite.json")),
                "corruption_all_detected": cs["all_detected_as_intended"],
                "protected_sources_unchanged": all(protected.values()), "intake_files_changed": changed,
                "verifier_code_sha256": {k: v for k, v in P.code_hashes(env).items()},
                "fitting_api_called": False, "evaluation_labels_joined": False, "utc": C.utc()})
    res["pass"] = bool(res["pass"] and cs["all_detected_as_intended"] and res["protected_sources_unchanged"]
                       and not changed)
    C.write(env.p("verification/verification.json"), res)
    env.event("verification_written", passed=res["pass"], findings=res["n_findings"])
    return res


def status(env):
    out = {"root": C.rel(env.root), "time_left_min": round(env.time_left() / 60, 1)}
    for f in ("intake/intake_receipt.json", "freezes/F0.json", "freezes/F1.json", "verification/verification.json",
              "seal/ACTIVE.json"):
        out[f] = env.p(f).exists()
    fits = env.p("private/fits")
    out["completions"] = sum(1 for _ in fits.rglob("completion.json")) if fits.exists() else 0
    out["contexts_trained"] = sum(1 for _ in env.p("private/contexts").rglob("training.json")) \
        if env.p("private/contexts").exists() else 0
    out["contexts_exported"] = sum(1 for _ in env.p("private/contexts").rglob("export_receipt.json")) \
        if env.p("private/contexts").exists() else 0
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="two_component_v9")
    ap.add_argument("verb", choices=["intake", "freeze", "fit", "freeze-heads", "export", "verify", "seal", "status",
                                     "run"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args(argv)
    env = real_env(Path(a.config).resolve())
    if a.verb == "status":
        print(json.dumps(status(env), indent=1))
        return 0
    P.take_lock(env)
    steps = {"intake": lambda: P.intake(env), "freeze": lambda: P.freeze(env, run_tests(env)),
             "fit": lambda: P.fit(env), "freeze-heads": lambda: P.freeze_heads(env, final=a.final),
             "export": lambda: P.export(env), "verify": lambda: verify_real(env), "seal": lambda: seal_real(env, a.final)}
    order = ["intake", "freeze", "fit", "freeze-heads", "export", "verify", "seal"]
    todo = order if a.verb == "run" else [a.verb]
    for v in todo:
        env.event("verb_start", verb=v)
        t0 = time.time()
        res = steps[v]()
        env.event("verb_finish", verb=v, seconds=time.time() - t0)
        if isinstance(res, dict):
            print(v, json.dumps({k: res[k] for k in list(res)[:12] if not isinstance(res[k], (list, dict))}))
        else:
            print(v, res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
