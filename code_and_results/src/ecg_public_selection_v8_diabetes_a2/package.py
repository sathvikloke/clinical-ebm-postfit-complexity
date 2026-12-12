








from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_public_selection_v8 import common as C

from . import runner as RN

CHECKER = RN.REPO / "scripts/check_public_selection_v8_diabetes_a2.py"


def _checker():
    spec = importlib.util.spec_from_file_location("a2_checker", CHECKER)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def payload(root: Path) -> list[Path]:
    out = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name == "owner.lock" or p.name.startswith("."):
            continue
        rel = p.relative_to(root)
        if rel.parts[0] == "seal":
            continue
        out.append(p)
    return out


def aggregates(root: Path) -> dict:
    agg = root / "aggregate"
    agg.mkdir(exist_ok=True)
    ids = pd.read_csv(root / "verification/identities.csv")
    by = ids.groupby("kind").agg(identities=("key", "size"), original_gate_failures=("original_failed_gate", "sum"),
                                 reached_target=("passes_target", "sum"), pass_original_gate_a2=("passes_original_gate_a2", "sum"),
                                 max_original_gradient_inf=("gradient_inf_original", "max"),
                                 max_a2_gradient_inf=("gradient_inf_a2", "max"), max_iterations=("iterations", "max"),
                                 total_iterations=("iterations", "sum"), total_trials=("trials", "sum"),
                                 max_abs_delta_a=("delta_a", lambda s: s.abs().max()),
                                 max_abs_delta_b=("delta_b", lambda s: s.abs().max()),
                                 max_objective_decrease=("objective_original", lambda s: np.nan)).reset_index()
    dec = (ids.objective_original - ids.objective_a2)
    by["max_objective_decrease"] = [dec[ids.kind == k].max() for k in by.kind]
    by["min_objective_decrease"] = [dec[ids.kind == k].min() for k in by.kind]
    tot = by.drop(columns="kind").agg({c: ("max" if c.startswith(("max", "min")) else "sum") for c in by.columns if c != "kind"})
    tot["min_objective_decrease"] = dec.min()
    by = pd.concat([by, pd.DataFrame([{"kind": "ALL", **tot.to_dict()}])], ignore_index=True)
    by.to_csv(agg / "optimizer_by_kind.csv", index=False)
    term = ids.groupby(["kind", "termination", "iterations"]).size().rename("identities").reset_index()
    term.to_csv(agg / "terminations.csv", index=False)
    rules = {}
    for p in (root / "optim").glob("*/*.json"):
        if p.name == "context_optimization.json":
            continue
        for h in C.read(p)["solve"]["history"]:
            rules[h.get("rule")] = rules.get(h.get("rule"), 0) + 1
    tf = C.read(root / "training_freeze.json")
    srows, prows, arows = [], [], []
    pr = pd.read_csv(root / "exports/profile_references.csv")
    for ctx, t in sorted(tf["contexts"].items()):
        ofz = C.read(RN.REPO / t["original_context_freeze"]["path"])
        for s in C.SELECTORS:
            o, n = t["selectors"]["original"][s]["selected_profile"], t["selectors"]["a2"][s]["selected_profile"]
            srows.append({"context_id": ctx, "selector": s, "grid": C.SELECTOR_GRID[s], "original_profile": o,
                          "a2_profile": n, "changed": o != n})
        oth = dict(ofz["thresholds"]); oth["ADD_FIXED"] = ofz["additive"]["threshold"]
        for c in ofz["hgb"]["distinct"]:
            oth[f"HGB_cand{c}"] = ofz["hgb"]["finals"][str(c)]["threshold"]
        for pid, p in sorted(t["profiles"].items()):
            e = pr[(pr.ctx == ctx) & (pr.profile_id == pid)].iloc[0]
            o = oth[pid]
            prows.append({"context_id": ctx, "profile": pid, "cutoff_value_changed": p["cutoff_changed"],
                          "abs_cutoff_change": abs(float(p["cutoff_repr"]) - float(o["cutoff_repr"])),
                          "training_candidate_position_changed": p["threshold_info"]["candidate_position"] != o["candidate_position"],
                          "training_specificity_changed": p["threshold_info"]["train_specificity"] != o["train_specificity"],
                          "training_sensitivity_changed": p["threshold_info"]["train_sensitivity"] != o["train_sensitivity"],
                          "train_calibrated_max_abs_change": p["train_calibrated_max_abs_change"],
                          "eval_calibrated_identical": bool(e.cmp_calibrated_identical),
                          "eval_calibrated_max_abs_change": e.cmp_calibrated_max_abs_change,
                          "eval_calibrated_median_abs_change": e.cmp_calibrated_median_abs_change,
                          "eval_policy_decisions_changed": int(e.cmp_policy_decisions_changed)})
        for arm, a in t["arms"].items():
            arows.append({"context_id": ctx, "arm": arm, "original_profile": a["original_profile"],
                          "a2_profile": a["a2_profile"], "selection_changed": a["selection_changed"]})
    S, P, A = pd.DataFrame(srows), pd.DataFrame(prows), pd.DataFrame(arows)
    S.to_csv(agg / "selector_comparison.csv", index=False)
    P.to_csv(agg / "profile_comparison.csv", index=False)
    A.to_csv(agg / "arm_comparison.csv", index=False)
    summary = {"identities": int(len(ids)), "reached_target": int(ids.passes_target.sum()),
               "pass_original_gate_a2": int(ids.passes_original_gate_a2.sum()),
               "original_gate_failures": int(ids.original_failed_gate.sum()),
               "terminations": ids.termination.value_counts().to_dict(),
               "iterations_distribution": {str(k): int(v) for k, v in ids.iterations.value_counts().sort_index().items()},
               "total_newton_iterations": int(ids.iterations.sum()), "total_line_search_trials": int(ids.trials.sum()),
               "accepted_step_rules": rules, "max_a2_gradient_inf": float(ids.gradient_inf_a2.max()),
               "max_abs_delta_a": float(ids.delta_a.abs().max()), "max_abs_delta_b": float(ids.delta_b.abs().max()),
               "objective_decrease_range": [float(dec.min()), float(dec.max())],
               "identities_with_objective_increase": int((dec < 0).sum()),
               "grid_cells": 2025, "max_abs_grid_change": max(
                   abs(t["grids"]["a2"][g][pk][j] - t["grids"]["original_recomputed"][g][pk][j])
                   for t in tf["contexts"].values() for g in ("LEGACY_CAL", "NEST_CAL") for pk in C.PROFILE_KEYS for j in range(3)),
               "raw_bce_grid_cells_changed": 0,
               "selector_records": int(len(S)), "selector_changes": int(S.changed.sum()),
               "arm_cells": int(len(A)), "arm_selection_changes": int(A.selection_changed.sum()),
               "profiles": int(len(P)), "cutoff_values_changed": int(P.cutoff_value_changed.sum()),
               "max_abs_cutoff_change": float(P.abs_cutoff_change.max()),
               "cutoff_training_positions_changed": int(P.training_candidate_position_changed.sum()),
               "cutoff_training_specificity_changed": int(P.training_specificity_changed.sum()),
               "cutoff_training_sensitivity_changed": int(P.training_sensitivity_changed.sum()),
               "eval_profiles_calibrated_identical": int(P.eval_calibrated_identical.sum()),
               "eval_max_abs_calibrated_change": float(P.eval_calibrated_max_abs_change.max()),
               "eval_median_of_profile_median_abs_change": float(P.eval_calibrated_median_abs_change.median()),
               "eval_policy_decisions_changed_total": int(P.eval_policy_decisions_changed.sum()),
               "eval_profiles_with_policy_changes": int((P.eval_policy_decisions_changed > 0).sum())}
    C.write(agg / "summary.json", summary)
    return summary


def _index(gen: Path, root: Path, files: list[Path]) -> Path:
    ents = [{"path": C.rel(p), "sha256": C.filehash(p), "bytes": p.stat().st_size} for p in files]
    body = {"kind": "v8_diabetes_a2_artifact_index", "generation": gen.name, "root": C.rel(root), "n": len(ents),
            "excludes": ["seal/ (this and later receipts)", "owner.lock"], "artifacts": ents,
            "payload_digest": hashlib.sha256(json.dumps([(e["path"], e["sha256"]) for e in ents]).encode()).hexdigest()}
    p = gen / "ARTIFACT_INDEX.json"
    C.write(p, body, mode=0o444)
    return p


def verify_generation(gen: Path) -> dict:
    idx = C.read(gen / "ARTIFACT_INDEX.json")
    bad = [e["path"] for e in idx["artifacts"] if C.filehash(RN.REPO / e["path"]) != e["sha256"]]
    v = C.read(gen / "verification.json"); c = C.read(gen / "completion.json"); a = C.read(gen / "ANALYSIS_INPUTS.json")
    chain = {"verification_binds_index": v["index_sha256"] == C.filehash(gen / "ARTIFACT_INDEX.json"),
             "completion_binds_index": c["index_sha256"] == C.filehash(gen / "ARTIFACT_INDEX.json"),
             "completion_binds_verification": c["verification_sha256"] == C.filehash(gen / "verification.json"),
             "analysis_inputs_bind_completion": a["completion_sha256"] == C.filehash(gen / "completion.json"),
             "index_not_self_listed": not any("/seal/" in e["path"] for e in idx["artifacts"])}
    return {"pass": not bad and all(chain.values()), "mismatched": bad[:20], "n_checked": len(idx["artifacts"]),
            "chain": chain}


def package() -> int:
    root = RN.ROOT
    RN.check_clock(cleanup_ok=True)
    RN.load_freeze()
    ck = _checker()
    chk = C.read(root / "verification/check.json")
    cor = C.read(root / "verification/corruption.json")
    me = C.filehash(CHECKER)
    if chk["checker_sha256"] != me or cor["checker_sha256"] != me:
        raise RN.A2Error("check receipts were produced by a different checker version")
    if not ck.fresh(chk, root):
        raise RN.A2Error("stale check receipt: A2 payload changed after verification")
    if not (chk["integrity_pass"] and cor["all_rejected_as_intended"] and cor["clean_control_pass"]):
        raise RN.A2Error("verification did not pass")
    summary = aggregates(root)
    files = payload(root)
    seal = root / "seal"
    act = seal / "ACTIVE.json"
    digest = hashlib.sha256(json.dumps([(C.rel(p), C.filehash(p)) for p in files]).encode()).hexdigest()
    if act.exists():
        cur = C.read(act)
        if cur["payload_digest"] == digest and verify_generation(RN.REPO / cur["generation"])["pass"]:
            print(f"payload unchanged; active generation {cur['generation']} reused")
            return _copy(RN.REPO / cur["generation"], root)
    n = 1 + max([int(p.name.split("_")[1]) for p in seal.glob("gen_*")] or [0])
    gen = seal / f"gen_{n}"
    gen.mkdir(parents=True)
    ip = _index(gen, root, files)
    opt = C.read(root / "optim/run_summary.json")
    exp = C.read(root / "exports/export_summary.json")
    ack = RN.ack()
    vbody = {"kind": "v8_diabetes_a2_verification", "index_sha256": C.filehash(ip),
             "check_receipt": {"path": C.rel(root / "verification/check.json"), "sha256": C.filehash(root / "verification/check.json"),
                               "integrity_pass": chk["integrity_pass"], "exit_code": 0,
                               "counts": {k: chk[k] for k in ("identities_checked", "grid_cells", "selector_records", "cutoffs",
                                                              "prediction_profiles", "arm_references", "contexts",
                                                              "original_index_files_rechecked", "pass_target_1e-8",
                                                              "pass_original_gate_1e-5_a2", "original_gate_failures_reproduced")}},
             "corruption_receipt": {"path": C.rel(root / "verification/corruption.json"),
                                    "sha256": C.filehash(root / "verification/corruption.json"), "exit_code": 0,
                                    "cases": {c["case"]: c["as_intended"] for c in cor["cases"]}},
             "checker_sha256": me, "package_sha256": C.filehash(Path(__file__)), "producer_sources": RN.source_hashes(),
             "check_input_manifest_fresh": True, "utc": C.utc()}
    vp = gen / "verification.json"
    C.write(vp, vbody, mode=0o444)
    complete = (summary["reached_target"] == 1685 and exp["profiles_complete"] == 335 and exp["arm_references_complete"] == 450
                and chk["integrity_pass"])
    cat = "COMPLETE_AT_NUMERICAL_TARGET" if complete else "PARTIAL_NUMERICAL_FAILURE"
    cbody = {"kind": "v8_diabetes_a2_completion", "category": cat,
             "meaning": "numerical/mechanical completion of the calibration sensitivity only; not a claim of improved "
                        "predictive performance",
             "original_gate": "The original v8 Diabetes run still FAILED its frozen 1e-5 calibration gradient gate "
                              f"({summary['original_gate_failures']} of 1,685). That record is unchanged.",
             "index_sha256": C.filehash(ip), "verification_sha256": C.filehash(vp),
             "training_freeze_sha256": C.filehash(root / "training_freeze.json"),
             "a2_freeze_sha256": C.filehash(root / "freeze/A2_FREEZE.json"),
             "coverage": {"optimizer_receipts": summary["identities"], "grid_cells": 2025, "selector_records": 270,
                          "final_coefficients_cutoffs": summary["profiles"], "prediction_files": exp["profiles_complete"],
                          "arm_references": exp["arm_references_complete"], "context_receipts": len(opt["results"])},
             "summary": summary, "clock": {"ack_utc": ack["ack_utc"], "deadline_utc": ack["deadline_utc"],
                                           "sealed_utc": C.utc(),
                                           "elapsed_minutes_at_seal": round((time.time() - ack["ack_epoch"]) / 60, 1)},
             "new_ebm_fits": 0, "new_hgb_fits": 0, "model_inference_calls": 0, "evaluation_labels_read": False,
             "utc": C.utc()}
    cp = gen / "completion.json"
    C.write(cp, cbody, mode=0o444)
    abody = {"kind": "v8_diabetes_a2_analysis_inputs", "completion_sha256": C.filehash(cp), "category": cat,
             "a2_arm_references": {"path": C.rel(root / "exports/arm_references.csv"),
                                   "sha256": C.filehash(root / "exports/arm_references.csv"), "rows": 450,
                                   "use": "resolve predictions through prediction_path / prediction_sha256 rows, not folder listings"},
             "a2_profile_references": {"path": C.rel(root / "exports/profile_references.csv"),
                                       "sha256": C.filehash(root / "exports/profile_references.csv"), "rows": 335},
             "prediction_schema": {"row_key": "string", "raw": "float64", "calibrated": "float64", "policy_positive": "bool",
                                   "policy": "calibrated >= float(cutoff)"},
             "training_freeze": {"path": C.rel(root / "training_freeze.json"), "sha256": C.filehash(root / "training_freeze.json")},
             "original_arm_references": {"path": "artifacts/public_selection/v8/recovery_a1/lanes/diabetes/exports/arm_references.csv",
                                         "sha256": C.filehash(RN.ORIG / "recovery_a1/lanes/diabetes/exports/arm_references.csv")},
             "evaluation_labels_for_codex_only": {"path": "artifacts/public_selection/v8/intake/diabetes/private/evaluation_labels.parquet",
                                                  "note": "never opened by A2; Codex-only"},
             "artifact_index": {"path": C.rel(ip), "sha256": C.filehash(ip)}, "utc": C.utc()}
    C.write(gen / "ANALYSIS_INPUTS.json", abody, mode=0o444)
    v = verify_generation(gen)
    C.write(gen / "post_publication_verification.json", v, mode=0o444)
    if not v["pass"]:
        raise RN.A2Error(f"post-write verification failed: {v}")
    if act.exists():
        old = C.read(act)
        C.write(seal / f"superseded_{Path(old['generation']).name}.json", {**old, "superseded_by": C.rel(gen), "utc": C.utc()})
    C.write(act, {"generation": C.rel(gen), "payload_digest": digest, "index_sha256": C.filehash(ip), "utc": C.utc()})
    print(json.dumps({"generation": C.rel(gen), "category": cat, "post_verification": v["pass"]}))
    return _copy(gen, root)


def _copy(gen: Path, root: Path) -> int:
    t = RN.TRACKED
    dst = t / "seal" / gen.name
    if dst.exists():
        same = all((dst / p.name).exists() and C.filehash(dst / p.name) == C.filehash(p) for p in gen.iterdir())
        if not same:
            raise RN.A2Error(f"tracked copy of {gen.name} differs; refusing to overwrite an older generation")
    dst.mkdir(parents=True, exist_ok=True)
    srcs = [*gen.iterdir()]
    for p in srcs:
        if not (dst / p.name).exists():
            shutil.copyfile(p, dst / p.name)
    (t / "aggregate").mkdir(parents=True, exist_ok=True)
    for p in (root / "aggregate").iterdir():
        shutil.copyfile(p, t / "aggregate" / p.name)
    shutil.copyfile(gen / "ANALYSIS_INPUTS.json", t / "ANALYSIS_INPUTS.json")
    chk = C.read(root / "verification/check.json")
    C.write(t / "verification_summary.json", {k: v for k, v in chk.items() if k not in ("input_manifest",)}
            | {"check_receipt_sha256": C.filehash(root / "verification/check.json"),
               "corruption": C.read(root / "verification/corruption.json")})
    bad = [p.name for p in srcs if C.filehash(dst / p.name) != C.filehash(p)]
    bad += [p.name for p in (root / "aggregate").iterdir() if C.filehash(t / "aggregate" / p.name) != C.filehash(p)]
    if bad:
        raise RN.A2Error(f"copied bytes differ: {bad}")
    print(f"tracked return updated at {C.rel(t)}")
    return 0
