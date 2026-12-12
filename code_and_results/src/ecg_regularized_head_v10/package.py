from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as C
from . import pipeline as P

TABLES = ["context_summary.csv", "held_losses.csv", "selected_lambda.csv", "inner_fit_summary.csv",
          "final_heads.csv", "prediction_references.csv", "comparator_references.csv", "failures.csv",
          "runtime_cost.csv", "source_references.csv", "coverage.json"]
PRIMARY_ARM = {"smart_transport": "NEST_CAL_MIN", "smart_development": "NEST_CAL_MIN"}
CONTEXTUAL = {"ADD_FIXED": "additive EBM", "ADD_F": "additive EBM", "HGB4": "ranking-selected HGB",
              "HGB4_F": "ranking-selected HGB", "HGB4_BCE": "BCE-selected HGB"}


def _rec(env, ctx, tag):
    d = P.fit_dir(env, ctx, tag)
    comp = C.read(d / "completion.json")
    if comp["disposition"] == "ACCEPTED":
        return comp, C.read(d / f"attempt_{comp['attempt']}" / "record.json")
    return comp, C.read(d / f"attempt_{comp['attempt']}" / "failure.json")


def build_tables(env):
    f1 = P.require_f1(env)
    reg = P.registry(env)
    agg = env.p("aggregate")
    ctx_rows, held, sel_rows, inner_rows, fin_rows, fails = [], [], [], [], [], []
    refs = pd.read_csv(env.p("exports/prediction_references.csv")) if env.p("exports/prediction_references.csv").exists() \
        else pd.DataFrame(columns=["context_id"])
    refmap = {r["context_id"]: r for r in refs.to_dict("records")}
    for row in reg:
        ctx = row["context_id"]
        ent = f1["contexts"][ctx]
        base = {k: row[k] for k in ("context_id", "block", "lane", "repeat", "fold", "half")}
        if "inner" not in ent:
            ctx_rows.append({**base, "disposition": ent["disposition"]})
            continue
        for j in range(3):
            for lam in C.LAMBDAS:
                tag = P.inner_tag(j, lam)
                comp, r = _rec(env, ctx, tag)
                ir = {**base, "identity": f"{ctx}::{tag}", "fold": j, "penalty": lam, "disposition": comp["disposition"],
                      "attempt": comp["attempt"]}
                if comp["disposition"] == "ACCEPTED":
                    hl = C.read(P.fit_dir(env, ctx, tag) / "held_loss.json")
                    held.append({**base, "cal_fold": j, "penalty": lam, "held_bce": hl["held_bce"],
                                 "n_held": hl["n_held"], "held_events": hl["held_events"], "clipped": hl["clipped"]})
                    ir.update(_fitcols(r))
                else:
                    ir["category"] = r["category"]
                    fails.append({"identity": f"{ctx}::{tag}", "category": r["category"], "detail": r["detail"]})
                inner_rows.append(ir)
        sel = C.read(P.ctx_dir(env, ctx) / "selection.json")
        sr = {**base, "status": sel["status"], "selected_lambda": sel["selected_lambda"],
              "tie_set": "|".join(repr(x) for x in sel.get("tie_set", [])), "minimum_mean_bce": sel.get("minimum"),
              "boundary": sel["selected_lambda"] in (C.LAMBDAS[0], C.LAMBDAS[-1]) if sel["selected_lambda"] is not None
              else None, "reason": sel.get("reason")}
        for lam in C.LAMBDAS:
            sr[f"mean_bce_{C.LAMBDA_TAG[lam]}"] = sel.get("mean_losses", {}).get(repr(lam))
        sel_rows.append(sr)
        cr = {**base, "n_train": row["n_train"], "train_events": row["train_events"], "n_eval": row["n_eval"],
              "nested_n": sum(row["panels"][f"nested_c{j}"]["n"] for j in range(3)),
              "tune_n": sum(row["panels"][f"tune_c{j}"]["n"] for j in range(3)),
              "a2_override": any(p["source"] == "v7_A2_override" for p in row["nested_provenance"]),
              "disposition": ent["disposition"], "selected_lambda": ent["selected_lambda"],
              "final_kind": ent.get("final_kind"), "inner_accepted": sum(v["disposition"] == "ACCEPTED"
                                                                         for v in ent["inner"].values()),
              "exported": ctx in refmap, "file_kind": refmap.get(ctx, {}).get("file_kind")}
        ctx_rows.append(cr)
        if ent.get("disposition") == "ACCEPTED":
            fin = C.read(P.ctx_dir(env, ctx) / "final.json")
            fr = {**base, "selected_lambda": ent["selected_lambda"], "final_kind": ent["final_kind"],
                  "cutoff_repr": ent["cutoff_repr"], "record_sha256": ent["record_sha256"]}
            if ent["final_kind"] == "NEW_FIT":
                comp, r = _rec(env, ctx, "final")
                cut = C.read(P.fit_dir(env, ctx, "final") / "cutoff.json")
                fr.update(_fitcols(r))
            else:
                r = C.read(env.resolve(ent["record_path"]))
                cut = r["cutoff"]
                fr.update({"theta_b": r["theta"][0], "theta_M": r["theta"][1], "theta_I": r["theta"][2],
                           "raw_b": r["theta_raw"][0], "raw_M": r["theta_raw"][1], "raw_I": r["theta_raw"][2],
                           "iterations": r["iterations"], "ginf_sum": r["ginf_sum"],
                           "decrement_sq_mean": r["decrement_sq_mean"], "objective": r["objective"],
                           "reuse_checks_pass": all(v for v in fin["checks"].values() if isinstance(v, bool))})
            fr.update({"train_specificity": cut["train_specificity"], "train_sensitivity": cut["train_sensitivity"],
                       "is_no_positive_sentinel": cut["is_no_positive_sentinel"]})
            fin_rows.append(fr)
    T = {"context_summary.csv": pd.DataFrame(ctx_rows), "held_losses.csv": pd.DataFrame(held),
         "selected_lambda.csv": pd.DataFrame(sel_rows), "inner_fit_summary.csv": pd.DataFrame(inner_rows),
         "final_heads.csv": pd.DataFrame(fin_rows), "prediction_references.csv": refs,
         "comparator_references.csv": comparators(env, reg, f1, refmap),
         "failures.csv": pd.DataFrame(fails, columns=["identity", "category", "detail"]),
         "runtime_cost.csv": runtime(env), "source_references.csv": pd.DataFrame(C.read_jsonl(
             env.p("intake/source_manifest.jsonl")))}
    for name, df in T.items():
        C.write_csv(df, agg / name)
    cov = coverage(env, reg, f1, T)
    C.write(agg / "coverage.json", cov)
    return cov


def _fitcols(r):
    return {"theta_b": r["theta"][0], "theta_M": r["theta"][1], "theta_I": r["theta"][2], "raw_b": r["theta_raw"][0],
            "raw_M": r["theta_raw"][1], "raw_I": r["theta_raw"][2], "mean_M": r["mean"][0], "mean_I": r["mean"][1],
            "scale_M": r["scale"][0], "scale_I": r["scale"][1], "zero_scale_I": r["zero_scale"][1],
            "iterations": r["iterations"], "line_search_trials": r["line_search_trials"],
            "roundoff_steps": r["roundoff_steps"], "max_objective_increase": r["max_objective_increase"],
            "ginf_sum": r["ginf_sum"], "decrement_sq_mean": r["decrement_sq_mean"], "objective": r["objective"],
            "data_loss": r["data_loss"], "penalty_contribution": r["penalty_contribution"],
            "mean_objective": r["mean_objective"], "intercept_mean_objective": r["intercept_reference"]["mean_objective"],
            "design_condition": r["design_condition"], "hessian_condition": r["hessian_condition"],
            "rank_supported_unpenalized": r["rank_supported_unpenalized"], "raw_gap": r["raw_vs_standardized_max_abs"],
            "n": r["n"], "n1": r["class_counts"]["n1"], "n0": r["class_counts"]["n0"]}


def comparators(env, reg, f1, refmap):
    if env.synthetic:
        return pd.DataFrame([{"context_id": r["context_id"], "comparator": "FREE_MI"} for r in reg])
    v9 = C.REPO / "artifacts/two_component_calibration/v9"
    al = pd.read_csv(v9 / "exports/alias_references.csv")
    hi = C.read(v9 / "freezes/HEAD_INDEX.json")["identities"]
    out = []
    for row in reg:
        ctx = row["context_id"]
        er = C.read(v9 / f"private/contexts/{C.slug(ctx)}/export_receipt.json")
        for prof, role in (("FREE_MI", "primary: fixed zero-penalty unrestricted head"),
                           ("EXACT_A100", "contextual: unattenuated exact scalar")):
            p = er["predictions"][prof]
            out.append({"context_id": ctx, "comparator": prof, "role": role, "source_experiment": "v9",
                        "alias_kind": "V9_PROFILE", "historical_arm": None, "v9_profile": prof,
                        "prediction_path": p["path"], "prediction_sha256": p["sha256"],
                        "cutoff_repr": hi[f"{ctx}::{prof}"]["cutoff_repr"], "exposure": "already exposed in v9 analysis"})
        arm = PRIMARY_ARM.get(row["block"], "NEST_CAL_PAIRED")
        sub = al[al.context_id == ctx]
        prim = sub[(sub.arm == arm) & (sub.alias_kind == "INHERITED_SELECTOR_CHOICE")]
        for r in prim.to_dict("records"):
            if not r["primary_arm"]:
                raise C.IntegrityError(f"{ctx}: inherited arm {arm} not marked primary in v9 alias registry")
            out.append({"context_id": ctx, "comparator": f"EXACT_{arm}", "role": "primary: inherited selected exact scalar",
                        "source_experiment": r["source_experiment"], "alias_kind": r["alias_kind"],
                        "historical_arm": arm, "v9_profile": r["v9_profile"], "prediction_path": r["v9_prediction_path"],
                        "prediction_sha256": r["v9_prediction_sha256"],
                        "cutoff_repr": hi[f"{ctx}::{r['v9_profile']}"]["cutoff_repr"],
                        "selector_override": r["selector_override"] if isinstance(r["selector_override"], str) else None,
                        "selector_freeze_sha256": r["selector_freeze_sha256"],
                        "exposure": "already exposed in v9 analysis"})
        for r in sub[(sub.alias_kind == "HISTORICAL_REFERENCE") & sub.arm.isin(list(CONTEXTUAL))].to_dict("records"):
            out.append({"context_id": ctx, "comparator": r["arm"], "role": f"contextual: {CONTEXTUAL[r['arm']]}",
                        "source_experiment": r["source_experiment"], "alias_kind": r["alias_kind"],
                        "historical_arm": r["arm"], "v9_profile": None,
                        "prediction_path": r["historical_prediction_path"],
                        "prediction_sha256": r["historical_prediction_sha256"], "cutoff_repr": repr(float(
                            r["historical_cutoff"])) if pd.notna(r["historical_cutoff"]) else None,
                        "historical_status": r["historical_status"], "exposure": "already exposed in v8/v7 analyses"})
        if ctx in refmap:
            rr = refmap[ctx]
            out.append({"context_id": ctx, "comparator": C.PROFILE, "role": "new: nested training-selected ridge",
                        "source_experiment": "v10", "alias_kind": rr["file_kind"], "v9_profile": None,
                        "prediction_path": rr["prediction_path"], "prediction_sha256": rr["prediction_sha256"],
                        "cutoff_repr": f1["contexts"][ctx]["cutoff_repr"], "selected_lambda": rr["selected_lambda"],
                        "exposure": "new predictions; evaluation outcomes previously exposed for these tasks"})
    return pd.DataFrame(out)


def runtime(env):
    ev = C.read_jsonl(env.p("events.jsonl"))
    rows = []
    starts = {}
    for e in ev:
        if e["event"] == "verb_start":
            starts[e["verb"]] = e["t"]
        if e["event"] == "verb_finish":
            rows.append({"verb": e["verb"], "seconds": e["seconds"], "start_utc": None})
    fits = [e for e in ev if e["event"] == "attempt_start"]
    rows.append({"verb": "scientific_attempt_starts", "seconds": None, "start_utc": None, "count": len(fits)})
    return pd.DataFrame(rows)


def coverage(env, reg, f1, T):
    ent = f1["contexts"].values()
    ev = C.read_jsonl(env.p("events.jsonl"))
    inner = T["inner_fit_summary.csv"]
    acc = [e for e in ent if e.get("disposition") == "ACCEPTED"]
    refs = T["prediction_references.csv"]
    sel = T["selected_lambda.csv"]
    return {
        "contexts_expected": len(reg), "contexts_with_terminal_disposition": len(f1["contexts"]),
        "contexts_accepted": len(acc), "contexts_blocked": sum(e.get("disposition") != "ACCEPTED" for e in ent),
        "inner_identities_expected": 24 * len(reg), "inner_identities_terminal": int(len(inner)),
        "inner_accepted": int((inner.disposition == "ACCEPTED").sum()) if len(inner) else 0,
        "final_new_fits": sum(e.get("final_kind") == "NEW_FIT" for e in acc),
        "final_reuse_v9_free": sum(e.get("final_kind") == "REUSE_V9_FREE_MI" for e in acc),
        "scientific_attempt_starts": sum(e["event"] == "attempt_start" for e in ev),
        "second_attempts": sum(e["event"] == "attempt_start" and e.get("attempt", 1) > 1 for e in ev),
        "adopted_after_interruption": sum(e["event"] == "adopted" for e in ev),
        "exports": int(len(refs)), "exports_new_files": int((refs.file_kind == "NEW").sum()) if len(refs) else 0,
        "exports_alias": int((refs.file_kind == "ALIAS").sum()) if len(refs) else 0,
        "selected_lambda_counts": {repr(k): int((sel.selected_lambda == k).sum()) for k in C.LAMBDAS} if len(sel) else {},
        "boundary_selections": int(sel.boundary.fillna(False).astype(bool).sum()) if len(sel) else 0,
        "selected_lambda_by_block": {b: {repr(k): int(((sel.block == b) & (sel.selected_lambda == k)).sum())
                                         for k in C.LAMBDAS} for b in sorted(sel.block.unique())} if len(sel) else {},
        "parent_inference": 0, "new_parent_fits": 0, "ridge_evaluation_label_joins": 0,
        "evaluation_values_read_before_F1": False,
        "nested_panels": int(sum(len(r["nested_provenance"]) for r in reg)),
        "a2_override_panels": int(sum(p["source"] == "v7_A2_override" for r in reg for p in r["nested_provenance"]))}


def category(env, ver, final):
    f1 = P.require_f1(env)
    acc = sum(e.get("disposition") == "ACCEPTED" for e in f1["contexts"].values())
    if not ver["pass"]:
        if not final:
            raise C.IntegrityError("verification failed; refusing to seal (use --final to seal a failed partial)")
        return "PARTIAL_VERIFICATION_FAILED"
    if acc == len(f1["contexts"]) == 183 or (env.synthetic and acc == len(f1["contexts"])):
        return "EXECUTION_READY_FOR_CODEX"
    return "PARTIAL_TIME_BOUND" if f1.get("time_bound") else "PARTIAL_VERIFIED_FOR_CODEX"


def analysis_inputs(env, gen, ih, cat):
    root = C.rel(env.root)
    ref = lambda p: {"path": p, "sha256": C.filehash(C.REPO / p)}
    lv = C.read(env.p("verification/LATEST.json"))
    return {
        "kind": "v10_ridge_analysis_inputs", "assignment": C.ASSIGNMENT, "category": cat,
        "path_base": "repository root",
        "package": {"active": f"{root}/seal/ACTIVE.json", "generation": C.rel(gen), "index_sha256": ih,
                    "F0": ref(f"{root}/freezes/F0.json"), "F1": ref(f"{root}/freezes/F1.json"),
                    "verification": lv, "intake_registry": ref(f"{root}/intake/context_registry.jsonl"),
                    "source_manifest": ref(f"{root}/intake/source_manifest.jsonl")},
        "new_predictions": {
            "profile": C.PROFILE, "references": ref(f"{root}/exports/prediction_references.csv"),
            "schema": env.cfg.get("prediction_schema"),
            "resolve": "one row per accepted context; prediction_path/sha256 repository-relative; file_kind NEW is a v10 "
                       "parquet, ALIAS is the accepted v9 FREE_MI parquet (lambda zero selected; values verified exactly "
                       "equal); sidecar binds F1, selected lambda, coefficients, cutoff and evaluation source",
            "policy": "policy_positive == (probability >= float(cutoff_repr)); cutoff from training OOF T only",
            "row_keys": "identical to v9 profiles of the same context",
            "inner_vs_final": "inner candidate fits are training-side only (D_j nested OOF -> V_j); only the final "
                              "selected head per context has outer evaluation predictions"},
        "comparators": {"references": ref(f"{root}/aggregate/comparator_references.csv"),
                        "primary": ["FREE_MI (v9)", "EXACT_NEST_CAL_PAIRED (public) / EXACT_NEST_CAL_MIN (SMART)"],
                        "contextual": ["EXACT_A100", "additive EBM", "ranking-selected HGB",
                                       "BCE-selected HGB where available"],
                        "diabetes": "original v8 and A2 companions kept as separate source_experiment rows"},
        "training_side": {t: ref(f"{root}/aggregate/{t}") for t in TABLES if t.endswith(".csv")},
        "coverage": ref(f"{root}/aggregate/coverage.json"),
        "analysis_plan": env.cfg.get("analysis_reserved_for_codex"),
        "label_sources_for_codex_only": {
            "public": "artifacts/public_selection/v8/intake/{dataset}/private/evaluation_labels.parquet",
            "smart_transport": "artifacts/public_readiness/acs/SMART_External_validation_dataset.csv",
            "smart_development": "v6/v5 eval_labels.parquet bound by the v6 manifest",
            "note": "Claude did not join these to v10 ridge predictions"},
        "not_computed_by_claude": ["evaluation BCE of ridge", "Brier", "AUROC", "AP", "pAUROC",
                                   "evaluation policy metrics", "intervals", "contrasts", "interpretation"]}


def seal(env, final=False):
    lv = env.p("verification/LATEST.json")
    if not lv.exists():
        raise C.IntegrityError("seal requires verification")
    ver = C.read(C.REPO / C.read(lv)["path"])
    cat = category(env, ver, final)
    build_tables(env)
    sd = env.p("seal")
    n = len([p for p in sd.glob("gen_*") if p.is_dir()]) + 1 if sd.exists() else 1
    gen = sd / f"gen_{n}"
    gen.mkdir(parents=True)
    C.append_jsonl(env.p("ledger/seal_events.jsonl"), {"utc": C.utc(), "generation": n})
    shutil.copyfile(env.p("events.jsonl"), env.p(f"ledger/events_at_seal_gen_{n}.jsonl"))
    arts = []
    for p in sorted(env.root.rglob("*")):
        r = p.relative_to(env.root)
        if not p.is_file() or r.parts[0] in ("seal", "lock") or str(r) == "events.jsonl" or p.name.startswith("."):
            continue
        arts.append({"path": str(r), "sha256": C.filehash(p), "bytes": p.stat().st_size})
    idx = {"kind": "v10_ridge_artifact_index", "generation": n, "root": C.rel(env.root), "path_base": "root",
           "n": len(arts), "artifacts": arts, "excluded": ["seal/", "lock/", "events.jsonl (snapshot indexed)"],
           "utc": C.utc()}
    ih = C.write_new(gen / "ARTIFACT_INDEX.json", idx)
    ai = analysis_inputs(env, gen, ih, cat)
    ah = C.write_new(gen / "ANALYSIS_INPUTS.json", ai)
    comp = {"kind": "v10_ridge_completion", "category": cat, "index_sha256": ih, "analysis_inputs_sha256": ah,
            "F0_sha256": C.filehash(env.p("freezes/F0.json")), "F1_sha256": C.filehash(env.p("freezes/F1.json")),
            "verification": C.read(lv), "code": P.code_hashes(env), "utc": C.utc()}
    ch = C.write_new(gen / "completion.json", comp)
    post = post_check(env, gen)
    C.write_new(gen / "post_seal_check.json", post)
    if not post["pass"]:
        raise C.IntegrityError("post-seal check failed")
    prev = C.read(sd / "ACTIVE.json") if (sd / "ACTIVE.json").exists() else None
    C.write(sd / "ACTIVE.json", {"generation": C.rel(gen), "category": cat, "index_sha256": ih,
                                 "completion_sha256": ch, "analysis_inputs_sha256": ah, "supersedes": prev,
                                 "utc": C.utc()})
    env.event("sealed", generation=n, category=cat)
    return {"dir": gen, "category": cat, "index_sha256": ih, "completion_sha256": ch, "analysis_inputs_sha256": ah}


def post_check(env, gen):
    idx = C.read(gen / "ARTIFACT_INDEX.json")
    bad = [a["path"] for a in idx["artifacts"] if C.filehash(env.root / a["path"]) != a["sha256"]]
    comp = C.read(gen / "completion.json")
    ok = comp["index_sha256"] == C.filehash(gen / "ARTIFACT_INDEX.json") and \
        comp["analysis_inputs_sha256"] == C.filehash(gen / "ANALYSIS_INPUTS.json")
    return {"pass": ok and not bad, "files_rechecked": len(idx["artifacts"]), "mismatches": bad[:20], "utc": C.utc()}


def seal_real(env, final=False):
    s = seal(env, final)
    t = env.tracked
    t.mkdir(parents=True, exist_ok=True)
    for name in TABLES:
        shutil.copyfile(env.p("aggregate", name), t / name)
    shutil.copyfile(s["dir"] / "ANALYSIS_INPUTS.json", t / "ANALYSIS_INPUTS.json")
    return {k: v for k, v in s.items() if k != "dir"}
