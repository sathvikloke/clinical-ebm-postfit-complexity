from __future__ import annotations

import json
import shutil

from . import common as C
from . import pipeline as P
from .verify import check_seal

EXCLUDED_TOP = ["seal", "lock"]
EXCLUDED_FILES = ["events.jsonl"]
TABLES = ["context_summary.csv", "fit_summary.csv", "alias_references.csv", "source_references.csv",
          "prediction_references.csv", "failures.csv", "runtime_cost.csv", "coverage.json"]


def _events(env):
    p = env.p("events.jsonl")
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def _fmt(v):
    return repr(v) if isinstance(v, float) else v


def build_tables(env):
    reg = P.read_registry(env)
    heads = C.read(env.p("freezes/HEAD_INDEX.json"))["identities"]
    out = env.p("aggregate")
    out.mkdir(parents=True, exist_ok=True)
    fit_rows, fail_rows, ctx_rows, src_rows = [], [], [], []
    for info in reg:
        ctx = info["context_id"]
        trp = P.ctx_dir(env, ctx) / "training.json"
        tr = C.read(trp) if trp.exists() else {}
        erp = P.ctx_dir(env, ctx) / "export_receipt.json"
        er = C.read(erp) if erp.exists() else {}
        comp = er.get("components", {})
        acc = 0
        for prof in C.PROFILE_NAMES:
            e = heads[f"{ctx}::{prof}"]
            r = C.read(env.resolve(e["record_path"])) if e.get("record_path") else {}
            th = r.get("theta") or []
            raw = r.get("theta_raw") or []
            sv = r.get("singular_values") or []
            cut = r.get("cutoff") or {}
            clip = r.get("train_clip") or {}
            acc += e["disposition"] == "ACCEPTED"
            fit_rows.append({
                "identity": f"{ctx}::{prof}", "context_id": ctx, "block": info["block"], "lane": info["lane"],
                "repeat": info["repeat"], "fold": info["fold"], "half": info["half"], "profile": prof,
                "family": C.PROFILE_OF[prof]["family"], "alpha": C.PROFILE_OF[prof]["alpha"],
                "disposition": e["disposition"], "attempts": len(e.get("attempts", [])),
                "termination": r.get("termination"), "iterations": r.get("iterations"),
                "line_search_trials": r.get("line_search_trials"), "roundoff_steps": r.get("roundoff_steps"),
                "max_objective_increase": _fmt(r.get("max_objective_increase")),
                "ginf_sum": _fmt(r.get("ginf_sum")), "decrement_sq_mean": _fmt(r.get("decrement_sq_mean")),
                "mean_objective": _fmt(r.get("mean_objective")), "n": r.get("n"),
                "theta_std": json.dumps(th), "theta_raw": json.dumps(raw),
                "feature_mean": json.dumps(r.get("mean")), "feature_scale": json.dumps(r.get("scale")),
                "sigma_min": _fmt(min(sv)) if sv else None, "sigma_max": _fmt(max(sv)) if sv else None,
                "condition": _fmt(r.get("condition")), "raw_vs_standardized_max_abs":
                _fmt(r.get("raw_vs_standardized_max_abs")), "train_clipped_low": clip.get("n_clipped_low"),
                "train_clipped_high": clip.get("n_clipped_high"),
                "train_max_abs_exact_minus_roundtrip": _fmt(clip.get("max_abs_exact_minus_roundtrip")),
                "cutoff_repr": cut.get("cutoff_repr"), "cutoff_candidate_position": cut.get("candidate_position"),
                "cutoff_train_specificity": _fmt(cut.get("train_specificity")),
                "cutoff_train_sensitivity": _fmt(cut.get("train_sensitivity")),
                "cutoff_is_sentinel": cut.get("is_no_positive_sentinel"),
                "train_p_eq_0": (r.get("train_saturated") or {}).get("p_eq_0"),
                "train_p_eq_1": (r.get("train_saturated") or {}).get("p_eq_1"),
                "seconds": _fmt(r.get("seconds")), "record_sha256": e.get("record_sha256")})
            if e["disposition"] != "ACCEPTED":
                fail_rows.append({"identity": f"{ctx}::{prof}", "context_id": ctx, "block": info["block"],
                                  "lane": info["lane"], "profile": prof, "disposition": e["disposition"],
                                  "termination": r.get("termination"), "detail": r.get("error"),
                                  "attempts": len(e.get("attempts", [])), "last_ginf_sum": _fmt(r.get("ginf_sum")),
                                  "record_sha256": e.get("record_sha256")})
        ic = tr.get("intercept_reference") or {}
        cc = tr.get("class_counts") or {}
        ctx_rows.append({
            "context_id": ctx, "block": info["block"], "dataset": info["dataset"], "cohort_role": info["cohort_role"],
            "lane": info["lane"], "repeat": info["repeat"], "fold": info["fold"], "half": info["half"],
            "n_train": info["n_train"], "n1_train": cc.get("n1"), "n0_train": cc.get("n0"), "n_eval": info["n_eval"],
            "n_opposite_half": info.get("n_opposite_half"), "intercept_mean_objective": _fmt(ic.get("mean_objective")),
            "accepted_heads": acc, "context_status": tr.get("context_status"), "nesting_pass": tr.get("nesting_pass"),
            "eval_kind": info["eval_kind"], "export_status": er.get("status"),
            "eval_reconstruction_max_abs": _fmt(comp.get("score_reconstruction_max_abs")),
            "eval_alpha_one_probability_max_abs": _fmt(comp.get("alpha_one_probability_max_abs",
                                                                comp.get("p_native_vs_expit_z_max_abs"))),
            "parent_model_sha256": info.get("parent_model_sha256"), "train_inputs_sha256": info["train_inputs_sha256"],
            "train_rows_digest": info["train_rows_digest"], "eval_rows_digest": info.get("eval_rows_digest"),
            "eval_keys_digest": info["eval_keys_digest"], "priority_index": info["priority_index"]})
        for ref in info.get("refs", []):
            src_rows.append({"context_id": ctx, **ref, "path_base": "repository root"})
        if info["eval_kind"] == "dev_cache":
            src_rows.append({"context_id": ctx, "role": "eval_components_cache_applied_after_F1",
                             "path": info["eval_cache_path"], "sha256": info["eval_cache_sha256"],
                             "authenticated_by": "v6/v5 sealed index", "path_base": "repository root"})
    P.write_csv(out / "fit_summary.csv", fit_rows)
    P.write_csv(out / "failures.csv", fail_rows, ["identity", "context_id", "block", "lane", "profile", "disposition",
                                                  "termination", "detail", "attempts", "last_ginf_sum",
                                                  "record_sha256"])
    P.write_csv(out / "context_summary.csv", ctx_rows)
    P.write_csv(out / "source_references.csv", src_rows,
                ["context_id", "role", "path", "sha256", "authenticated_by", "path_base"])
    shutil.copyfile(env.p("exports/prediction_references.csv"), out / "prediction_references.csv")
    shutil.copyfile(env.p("exports/alias_references.csv"), out / "alias_references.csv")
    ev = _events(env)
    cov = coverage(env, reg, heads, fit_rows, ev)
    C.write(out / "coverage.json", cov)
    P.write_csv(out / "runtime_cost.csv", runtime_rows(ev))
    return cov


def coverage(env, reg, heads, fit_rows, ev):
    pref = P.read_csv(env.p("exports/prediction_references.csv"))
    cells = {}
    for r, f in zip(pref, fit_rows):
        k = f"{r['block']}|{r['lane']}|{r['family']}"
        c = cells.setdefault(k, {"expected": 0, "accepted": 0, "exported": 0})
        c["expected"] += 1
        c["accepted"] += r["disposition"] == "ACCEPTED"
        c["exported"] += r["export_status"] == "EXPORTED"
    disp = {}
    for e in heads.values():
        disp[e["disposition"]] = disp.get(e["disposition"], 0) + 1
    att = [e for e in ev if e["event"] == "attempt_start"]
    return {"expected_contexts": len(reg), "expected_identities": len(heads), "dispositions": disp,
            "accepted": disp.get("ACCEPTED", 0), "exported": sum(r["export_status"] == "EXPORTED" for r in pref),
            "cutoffs": sum(bool(f["cutoff_repr"]) for f in fit_rows),
            "calibration_attempts": len(att), "second_attempts": sum(e["attempt"] == 2 for e in att),
            "scientific_parent_scoring_attempt_dirs": sum(1 for _ in env.p("private/contexts").glob("*/scoring/attempt_*")),
            "scoring_attempts_crashed_before_model_load": sum(
                1 for d in env.p("private/contexts").glob("*/scoring/attempt_*") if not (d / "receipt.json").exists()),
            "scientific_parent_scoring_started": sum(e["event"] == "parent_scoring_start" for e in ev),
            "export_patches": sorted(x.name for x in env.p("freezes").glob("EXPORT_PATCH_*.json")),
            "scientific_parent_scoring_completed": sum(e["event"] == "parent_scoring_finish" for e in ev),
            "reload_verification_passes": sum(e["event"] == "reload_check_finish" for e in ev),
            "dev_cache_applications": sum(e["event"] == "dev_cache_applied" for e in ev),
            "analytic_intercept_audits": sum(1 for i in reg if (P.ctx_dir(env, i["context_id"]) / "training.json").exists()),
            "new_ebm_fits": 0, "new_hgb_fits": 0, "by_block_lane_family": cells}


def runtime_rows(ev):
    rows = []
    starts = {}
    for e in ev:
        k = e["event"]
        if k.endswith("_start"):
            starts[(k[:-6], e.get("identity") or e.get("context"))] = e["t"]
        elif k.endswith("_finish"):
            key = (k[:-7], e.get("identity") or e.get("context"))
            if key in starts:
                rows.append({"phase": key[0], "seconds": e["t"] - starts.pop(key)})
    agg = {}
    for r in rows:
        a = agg.setdefault(r["phase"], {"phase": r["phase"], "count": 0, "seconds": 0.0})
        a["count"] += 1
        a["seconds"] += r["seconds"]
    out = list(agg.values())
    if ev:
        out.append({"phase": "wall_clock_first_to_last_event", "count": len(ev), "seconds": ev[-1]["t"] - ev[0]["t"]})
    for r in out:
        r["seconds"] = round(r["seconds"], 3)
    return out


def category(env, cov, ver, final=False):
    if not ver["pass"]:
        if not final:
            raise C.IntegrityError("verification failed: diagnose before sealing (or seal --final at the time bound)")
        return "PARTIAL_TIME_BOUND"
    if cov["accepted"] == cov["expected_identities"] == cov["exported"]:
        return "EXECUTION_READY_FOR_CODEX"
    if cov["dispositions"].get("UNFINISHED_TIME_BOUND"):
        return "PARTIAL_TIME_BOUND"
    return "PARTIAL_VERIFIED_FOR_CODEX"


def seal(env, ver_path, analysis_inputs_fn, final=False):
    gens = sorted(int(p.name.split("_")[1]) for p in env.p("seal").glob("gen_*")) if env.p("seal").exists() else []
    n = (gens[-1] + 1) if gens else 1
    category(env, C.read(env.p("aggregate/coverage.json")), C.read(ver_path), final)
    gd = env.p("seal", f"gen_{n}")
    gd.mkdir(parents=True)
    if env.p("events.jsonl").exists():
        env.p("ledger").mkdir(exist_ok=True)
        shutil.copyfile(env.p("events.jsonl"), env.p("ledger", f"events_at_seal_gen_{n}.jsonl"))
    arts = []
    for p in sorted(env.root.rglob("*")):
        if not p.is_file() or p.name.startswith("."):
            continue
        r = str(p.relative_to(env.root))
        if r.split("/")[0] in EXCLUDED_TOP or r in EXCLUDED_FILES:
            continue
        arts.append({"path": r, "sha256": C.filehash(p), "bytes": p.stat().st_size})
    idx = {"kind": "v9_artifact_index", "generation": n, "root": env.relp(env.root) if not env.synthetic else "root:",
           "path_base": "artifact root", "excluded_top": EXCLUDED_TOP, "excluded_files": EXCLUDED_FILES,
           "n": len(arts), "artifacts": arts, "utc": C.utc()}
    ih = C.write(gd / "ARTIFACT_INDEX.json", idx)
    cov = C.read(env.p("aggregate/coverage.json"))
    ver = C.read(ver_path)
    cat = category(env, cov, ver, final)
    comp = {"kind": "v9_completion", "category": cat, "index_sha256": ih, "verification_sha256": C.filehash(ver_path),
            "F0_sha256": C.filehash(env.p("freezes/F0.json")), "F1_sha256": C.filehash(env.p("freezes/F1.json")),
            "coverage": {k: v for k, v in cov.items() if k != "by_block_lane_family"}, "clock": env.deadline,
            "sealed_utc": C.utc(), "outcome_metrics_computed_by_claude": False,
            "verification_pass": bool(ver["pass"]), "verification_codes": ver.get("codes", {}),
            "meaning": "numerical/mechanical completion only; not a claim about predictive performance"}
    ch = C.write(gd / "completion.json", comp)
    ai = analysis_inputs_fn(env, gd, ih, ch, cat)
    ah = C.write(gd / "ANALYSIS_INPUTS.json", ai)
    C.write(env.p("seal/ACTIVE.json"), {"generation": env.relp(gd), "index_sha256": ih, "completion_sha256": ch,
                                        "analysis_inputs_sha256": ah, "category": cat, "utc": C.utc()})
    post = check_seal(gd, env.root)
    C.write(gd / "post_publication_verification.json", post)
    env.event("sealed", generation=n, category=cat, post_pass=post["pass"])
    return {"generation": n, "dir": gd, "category": cat, "index_sha256": ih, "completion_sha256": ch,
            "analysis_inputs_sha256": ah, "post": post}
