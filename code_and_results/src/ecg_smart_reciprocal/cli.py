
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as D
from . import models as M
from .aggregate import (GATE_INCOMPLETE, GATE_PASS, build_tables, evaluate_gate, resource_table, write_gate)
from .common import (REPO, SmartError, full_source_identity, now, read_json, rel, sha256_file, write_csv, write_json,
                     write_text)
from .coordinator import (CoordinatorLock, Ctx, cell_inventory, intake, load_intake, lock_holder,
                          profile_and_forecast, run_tasks, write_state)

COMPLETE = "EXECUTION_READY_FOR_CODEX"
TEST_ONLY = "ENGINEERING_TEST_ONLY"
INCOMPLETE = "INCOMPLETE"
BLOCKED = "UNRESOLVED_HARD_BLOCK"


def is_scientific(ctx: Ctx) -> bool:

    return (ctx.cfg["inputs"]["derivation"]["sha256"] == D.REAL_DERIVATION_SHA256
            and ctx.config_path.resolve() == D.DEFAULT_CONFIG.resolve()
            and ctx.out.resolve() == (REPO / ctx.cfg["output_root"]).resolve()
            and ctx.input_root is None)


def cmd_intake(ctx: Ctx) -> int:
    with CoordinatorLock(ctx, "intake"):
        man = intake(ctx)
    print(json.dumps({"scientific_identity": man["scientific_identity"], "groups": man["groups"]["n_groups"],
                      "rows": man["derivation"]["rows"], "events": man["derivation"]["events"]}, indent=2))
    return 0


def development(ctx: Ctx) -> dict:
    cfg = ctx.cfg
    intake(ctx)
    inv = cell_inventory(ctx)
    pending = [r for r in inv if r["state"] in ("pending", "retryable")]
    first_key = (cfg["repeats"][0], 0)
    first = [r for r in pending if (r["repeat"], r["fold"]) == first_key]
    if first:
        write_state(ctx, {"stage": "development_profile_first_fold"})
        res = run_tasks(ctx, [{"arm": r["arm"], "repeat": r["repeat"], "fold": r["fold"]} for r in first],
                        "profile_first_outer_fold")
        remaining = {}
        for r in pending:
            if (r["repeat"], r["fold"]) != first_key:
                remaining[r["arm"]] = remaining.get(r["arm"], 0) + 1
        prof = profile_and_forecast(ctx, res, remaining)
        write_state(ctx, {"profile": {"forecast_remaining_wall_s": prof["forecast_remaining_wall_s_list_scheduling"],
                                      "remaining_cells": prof["remaining_cells"]}})
        ctx.event("profile_written", forecast_remaining_wall_s=prof["forecast_remaining_wall_s_list_scheduling"])
    rest = [r for r in pending if (r["repeat"], r["fold"]) != first_key]
    if rest:

        cost = {a: i for i, a in enumerate(("F_RF", "C_HGB", "F_HGB", "R_GAM", "S_A_GAM", "S_B_GAM", "C_GAM",
                                            "F_LR", "C_LR", "F_PUBLISHED_RF"))}
        rest.sort(key=lambda r: (cost.get(r["arm"], 99), r["repeat"], r["fold"]))
        write_state(ctx, {"stage": "development_remaining_cells"})
        run_tasks(ctx, [{"arm": r["arm"], "repeat": r["repeat"], "fold": r["fold"]} for r in rest], "remaining_cells")
    inv = cell_inventory(ctx, verify_hashes=True)
    y = load_intake(ctx)["data"]["y"].astype(np.int64)
    tables = build_tables(ctx, inv, y)
    res_table = resource_table(inv)
    write_csv(ctx.out / "tables" / "resources.csv", res_table)
    write_json(ctx.out / "fit_inventory.json", inv)
    return {"inventory": inv, "tables": tables}


def evaluate_and_verify(ctx: Ctx, tables: dict, inv: list) -> tuple[dict, dict]:
    from .verify import verify_development
    complete = all(r["completed_dir"] for r in inv)
    pre = verify_development(ctx, deep=True)
    if tables.get("overall") is not None and complete:
        gate = evaluate_gate(tables["overall"], tables["repeat"], complete, pre["development_ok"])
    else:
        gate = {"category": GATE_INCOMPLETE, "complete": complete, "verification_ok": pre["development_ok"],
                "reason": "incomplete development matrix"}
    write_gate(ctx, gate)
    ver = verify_development(ctx, deep=False)
    ver["deep_verification"] = {"n_checks": pre["n_checks"], "n_failed": pre["n_failed"], "checks": pre["checks"]}
    ver["development_ok"] = ver["development_ok"] and pre["development_ok"]
    if not ver["development_ok"] and gate["category"] == GATE_PASS:
        gate = {**gate, "category": GATE_INCOMPLETE, "reason": "verification failed after gate evaluation"}
        write_gate(ctx, gate)
    write_json(ctx.out / "verification.json", {"utc": now(), **ver})
    return gate, ver


def conditional_final(ctx: Ctx, gate: dict) -> dict:
    from .final import export_external, final_inventory, final_task, freeze
    from .verify import verify_final_and_export
    if gate["category"] != GATE_PASS:
        write_state(ctx, {"stage": "stopped_before_external_inference", "gate": gate["category"],
                          "external": {"inference_occurred": False, "exports": 0}})
        ctx.event("stop_before_external_inference", gate=gate["category"])
        return {"external_inference": False, "exports": 0, "reason": f"gate {gate['category']}"}
    write_state(ctx, {"stage": "final_models", "gate": gate["category"]})
    tasks = [{"ctx": ctx.to_dict(), "arm": a, "repeat": r} for r in ctx.cfg["repeats"] for a in M.ARM_ORDER]
    if ctx.max_workers == 1:
        results = [final_task(t) for t in tasks]
    else:
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context
        with ProcessPoolExecutor(max_workers=ctx.max_workers, mp_context=get_context("spawn")) as pool:
            results = list(pool.map(final_task, tasks))
    for r in results:
        ctx.event("final_" + r["status"], arm=r["arm"], repeat=r["repeat"], dir=rel(r["dir"]))
    fr = freeze(ctx, gate)
    write_state(ctx, {"stage": "external_export"})
    idx = export_external(ctx)
    fin = verify_final_and_export(ctx)
    write_json(ctx.out / "verification_final.json", {"utc": now(), **fin})
    write_state(ctx, {"stage": "external_exported", "external": {"inference_occurred": True,
                                                                 "exports": idx["n_exports"],
                                                                 "first_utc": idx["first_external_inference_utc"]}})
    return {"external_inference": True, "exports": idx["n_exports"], "first_utc": idx["first_external_inference_utc"],
            "freeze_digest": fr["freeze_digest"], "final_ok": fin["ok"], "n_final_models": len(final_inventory(ctx))}


def cmd_run(ctx: Ctx) -> int:
    t0 = time.time()
    with CoordinatorLock(ctx, "run"):
        ctx.event("run_start", workers=ctx.max_workers, scientific=is_scientific(ctx))
        try:
            dev = development(ctx)
            gate, ver = evaluate_and_verify(ctx, dev["tables"], dev["inventory"])
            ext = conditional_final(ctx, gate)
            comp = write_package(ctx, gate, ver, ext, time.time() - t0)
        except SmartError as exc:
            ctx.event("run_block", error=str(exc))
            write_state(ctx, {"stage": "blocked", "block": str(exc)})
            print(f"BLOCK: {exc}", file=sys.stderr)
            return 2
        ctx.event("run_end", status=comp["status"], gate=gate["category"])
    print(json.dumps({"status": comp["status"], "gate": gate["category"], "external": ext}, indent=2))
    return 0 if comp["status"] in (COMPLETE, TEST_ONLY) else 1


def cmd_verify(ctx: Ctx) -> int:
    from .verify import verify_development, verify_final_and_export
    ver = verify_development(ctx, deep=True)
    out = {"development_ok": ver["development_ok"], "n_checks": ver["n_checks"], "n_failed": ver["n_failed"],
           "failed": [c for c in ver["checks"] if not c["ok"]]}
    gate = read_json(ctx.out / "gate.json") if (ctx.out / "gate.json").exists() else {}
    if gate.get("category") == GATE_PASS:
        fin = verify_final_and_export(ctx)
        out["final_ok"] = fin["ok"]
        out["failed"] += [c for c in fin["checks"] if not c["ok"]]
    write_json(ctx.out / "verification_standalone.json", {"utc": now(), **out, "checks": ver["checks"]})
    print(json.dumps(out, indent=2))
    return 0 if ver["development_ok"] and out.get("final_ok", True) else 1


def cmd_status(ctx: Ctx) -> int:
    holder = lock_holder(ctx)
    state = read_json(ctx.state_path) if ctx.state_path.exists() else None
    counts = None
    if (ctx.intake_dir / "intake_manifest.json").exists():
        inv = cell_inventory(ctx)
        counts = {}
        for r in inv:
            counts[r["state"]] = counts.get(r["state"], 0) + 1
    gate = read_json(ctx.out / "gate.json").get("category") if (ctx.out / "gate.json").exists() else None
    comp = read_json(ctx.out / "completion.json").get("status") if (ctx.out / "completion.json").exists() else None
    print(json.dumps({"coordinator_lock_holder": holder, "cell_counts_from_disk": counts, "gate": gate,
                      "completion": comp, "stage": (state or {}).get("stage"),
                      "state_updated_utc": (state or {}).get("updated_utc")}, indent=2))
    return 0


def cmd_export_external(ctx: Ctx) -> int:
    from .final import export_external
    with CoordinatorLock(ctx, "export-external"):
        idx = export_external(ctx)
    print(json.dumps({"n_exports": idx["n_exports"], "first_utc": idx["first_external_inference_utc"]}, indent=2))
    return 0




def _fmt(v, d=6):
    return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:+.{d}f}" if isinstance(v, float) and d < 0 else f"{v:.{d}f}"


def write_package(ctx: Ctx, gate: dict, ver: dict, ext: dict, wall_s: float) -> dict:
    inv = cell_inventory(ctx)
    n_done = sum(bool(r["completed_dir"]) for r in inv)
    failed_attempts = [{"arm": r["arm"], "repeat": r["repeat"], "fold": r["fold"], **a}
                       for r in inv for a in r["attempts"] if a["state"] != "completed"]
    exhausted = [r for r in inv if r["state"] == "exhausted"]
    scientific = is_scientific(ctx)
    complete = (n_done == len(inv) and ver["development_ok"] and gate["category"] != GATE_INCOMPLETE
                and (not ext.get("external_inference") or ext.get("final_ok")))
    status = (COMPLETE if scientific else TEST_ONLY) if complete else (BLOCKED if exhausted else INCOMPLETE)
    branch = ("PASS_FINAL_MODELS_FROZEN_EXTERNAL_PREDICTIONS_EXPORTED" if ext.get("external_inference")
              else "DEVELOPMENT_NO_GO_STOPPED_BEFORE_EXTERNAL_INFERENCE" if gate["category"] != GATE_INCOMPLETE
              else "INCOMPLETE")
    comp = {"status": status, "branch": branch, "scientific_record": scientific, "utc": now(),
            "gate_category": gate["category"], "outer_cells_completed": n_done, "outer_cells_expected": len(inv),
            "failed_or_interrupted_attempts": failed_attempts, "exhausted_cells": [(r["arm"], r["repeat"], r["fold"]) for r in exhausted],
            "verification": {"development_ok": ver["development_ok"], "n_checks": ver["n_checks"] + ver["deep_verification"]["n_checks"],
                             "n_failed": ver["n_failed"] + ver["deep_verification"]["n_failed"]},
            "external": ext, "run_wall_s_this_invocation": wall_s,
            "source": full_source_identity(), "config_sha256": sha256_file(ctx.config_path),
            "intake_scientific_identity": read_json(ctx.intake_dir / "intake_manifest.json")["scientific_identity"]}
    write_json(ctx.out / "completion.json", comp)
    write_codex_return(ctx, comp, gate)
    index = artifact_index(ctx)
    write_json(ctx.out / "ARTIFACT_INDEX.json", index)
    write_state(ctx, {"stage": "package_written", "completion": status, "gate": gate["category"]})
    return comp


def artifact_index(ctx: Ctx) -> dict:
    files = []
    for p in sorted(ctx.out.rglob("*")):
        if p.is_file() and p.name not in ("ARTIFACT_INDEX.json", "coordinator.lock", "state.json", "events.jsonl") \
                and not p.name.startswith("."):
            files.append({"path": str(p.relative_to(ctx.out)), "bytes": p.stat().st_size,
                          "sha256": sha256_file(p) if p.stat().st_size < 64 * 1024 * 1024 else None,
                          "private": "private" in p.parts or p.suffix in (".parquet", ".joblib")})
    return {"utc": now(), "root": rel(ctx.out), "n_files": len(files), "files": files}


def write_codex_return(ctx: Ctx, comp: dict, gate: dict) -> None:
    t = ctx.out / "tables"
    lines = [f"# SMART reciprocal development return ({ctx.cfg['study_id']})", "",
             f"Status **{comp['status']}**; branch **{comp['branch']}**; gate **{gate['category']}**.",
             f"Outer cells {comp['outer_cells_completed']}/{comp['outer_cells_expected']}; verification "
             f"{comp['verification']['n_checks']} checks, {comp['verification']['n_failed']} failed.", "",
             "Scope: derivation-only nested development values on 4,026 released rows (210 OMI). Repeats reuse the "
             "same rows; fold/repeat variation is not independent-patient uncertainty. No external outcome was read "
             "and no external metric was computed. Codex owns interpretation.", ""]
    if (t / "overall_means.csv").exists():
        o = pd.read_csv(t / "overall_means.csv")
        lines += ["## Mean of repeat means (5 folds x 3 repeats)", "",
                  "| Arm | pAUC | AP | AUROC | BCE | Brier | Sens@train-thr | Obs. spec | Flagged |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for _, r in o.iterrows():
            lines.append(f"| {r.arm} | {r.pauc:.6f} | {r.ap:.6f} | {r.auroc:.6f} | {r.bce:.6f} | {r.brier:.6f} | "
                         f"{r.sensitivity:.4f} | {r.observed_specificity:.4f} | {r.flagged_fraction:.4f} |")
        lines.append("")
    if (t / "paired_differences_mean.csv").exists():
        d = pd.read_csv(t / "paired_differences_mean.csv")
        lines += ["## R_GAM minus each arm (mean of three repeat differences)", "",
                  "| Baseline | pAUC | AP | AUROC | BCE | Brier | pAUC>0 repeats |", "|---|---:|---:|---:|---:|---:|---:|"]
        for _, r in d.iterrows():
            lines.append(f"| {r.baseline} | {r.pauc:+.6f} | {r.ap:+.6f} | {r.auroc:+.6f} | {r.bce:+.6f} | "
                         f"{r.brier:+.6f} | {int(r.pauc_positive_repeats)}/3 |")
        lines.append("")
    if gate.get("conditions"):
        lines += ["## Gate conditions (unrounded values in gate.json)", "",
                  f"Selected full comparator: {gate['comparator_selection']['selected']} "
                  f"(ranking {', '.join(gate['comparator_selection']['ranking'])}).", "",
                  "| # | Condition | Value | Pass |", "|---|---|---:|---|"]
        for c in gate["conditions"]:
            lines.append(f"| {c['index']} | {c['condition']} | {c['value']:+.6f} | {c['passed']} |")
        lines.append("")
    lines += ["## External state", "", "```json", json.dumps(comp["external"], indent=2), "```", "",
              "## Files", "", "tables/*.csv, gate.json, verification.json, completion.json, ARTIFACT_INDEX.json, "
              "intake/*, profile.json, fit_inventory.json, cells/**, private/oof/*.parquet"
              + (", final/**, freeze/freeze.json, external/**" if comp["external"].get("external_inference") else ""), ""]
    write_text(ctx.out / "CODEX_RETURN.md", "\n".join(lines))


def build_parser():
    ap = argparse.ArgumentParser(prog="smart_reciprocal", description=__doc__)
    ap.add_argument("--config", default=str(D.DEFAULT_CONFIG))
    ap.add_argument("--analysis-config", default=str(D.DEFAULT_ANALYSIS_CONFIG))
    ap.add_argument("--output-root", default=None, help="tests only; default is the config output_root")
    ap.add_argument("--input-root", default=None, help="tests only; default is the config inputs.root")
    ap.add_argument("--workers", type=int, default=None, help="<= operations.max_parallel_jobs")
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("intake", "run", "status", "verify", "export-external"):
        sub.add_parser(name)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    ctx = Ctx(args.config, args.output_root, args.input_root, args.analysis_config, args.workers)
    fn = {"intake": cmd_intake, "run": cmd_run, "status": cmd_status, "verify": cmd_verify,
          "export-external": cmd_export_external}[args.command]
    try:
        return fn(ctx)
    except SmartError as exc:
        print(f"BLOCK: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
