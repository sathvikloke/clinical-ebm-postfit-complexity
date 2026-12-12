from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from ecg_two_component_v9.solver import Unsupported

from . import common as C
from . import selection as SEL
from . import solver as S

PRODUCER_MODULES = ("__init__.py", "common.py", "solver.py", "selection.py", "sources.py", "pipeline.py")
ALL_MODULES = PRODUCER_MODULES + ("verify.py", "package.py", "synthetic.py", "cli.py")


class Env:
    def __init__(self, root, cfg, sources_factory, synthetic=False, deadline=None, tracked=None, code_files=None,
                 docs=None, reviewer=None):
        self.root = Path(root)
        self.cfg = cfg
        self.sources_factory = sources_factory
        self._sources = None
        self.synthetic = synthetic
        self.deadline = deadline
        self.tracked = Path(tracked) if tracked else None
        self.code_files = code_files or {}
        self.docs = docs or {}
        self.reviewer = reviewer

    @property
    def sources(self):
        if self._sources is None:
            self._sources = self.sources_factory()
        return self._sources

    def p(self, *parts):
        return self.root.joinpath(*parts)

    def relp(self, path):
        path = Path(path).resolve()
        try:
            return str(path.relative_to(C.REPO))
        except ValueError:
            return "root:" + str(path.relative_to(self.root.resolve()))

    def resolve(self, s):
        return self.root / s[5:] if s.startswith("root:") else C.REPO / s

    def event(self, kind, **kw):
        C.append_jsonl(self.p("events.jsonl"), {"utc": C.utc(), "t": time.time(), "event": kind, **kw})

    def time_left(self):
        return float("inf") if not self.deadline else self.deadline["deadline_epoch"] - time.time()

    def in_cleanup(self):
        return bool(self.deadline) and time.time() >= self.deadline["cleanup_start_epoch"]


def real_code_files():
    base = C.REPO / "src/ecg_regularized_head_v10"
    out = {f"src/ecg_regularized_head_v10/{m}": base / m for m in ALL_MODULES}
    out["scripts/regularized_head_v10.py"] = C.REPO / "scripts/regularized_head_v10.py"
    for t in sorted((C.REPO / "tests").glob("test_regularized_head_v10_*.py")):
        out[f"tests/{t.name}"] = t
    return out


def code_hashes(env):
    return {k: C.filehash(v) for k, v in sorted(env.code_files.items()) if Path(v).exists()}


def take_lock(env):
    lp = env.p("lock/OWNER.json")
    if lp.exists():
        o = C.read(lp)
        alive = False
        try:
            os.kill(int(o["pid"]), 0)
            alive = True
        except PermissionError:
            alive = True
        except (OSError, ProcessLookupError):
            alive = False
        if alive and int(o["pid"]) != os.getpid():
            raise C.IntegrityError(f"live coordinator pid {o['pid']} holds the lock; refusing duplicate submission")
        C.append_jsonl(env.p("lock/history.jsonl"), {"utc": C.utc(), "previous": o, "adopted_by": os.getpid(),
                                                    "previous_alive": alive})
    rec = {"assignment": C.ASSIGNMENT, "pid": os.getpid(), "start_utc": C.utc(), "checkout": str(C.REPO),
           "deadline": env.deadline, "F0_sha256": C.filehash(env.p("freezes/F0.json"))
           if env.p("freezes/F0.json").exists() else None}
    C.write(lp, rec)
    return rec


def ctx_dir(env, ctx):
    return env.p("private/contexts", C.slug(ctx))


def fit_dir(env, ctx, tag):
    return env.p("private/fits", C.slug(ctx), tag)


def inner_tag(j, lam):
    return f"inner_c{j}_{C.LAMBDA_TAG[lam]}"


def intake(env):
    if env.p("intake/intake_receipt.json").exists():
        return C.read(env.p("intake/intake_receipt.json"))
    t0 = time.time()
    src = env.sources
    rows, counts = [], {"contexts": 0, "nested_panels": 0, "v8_nested_panels": 0, "smart_nested_panels": 0,
                        "a2_override_panels": 0, "tuning_panels": 0}
    for info in src.contexts():
        ctx = info["context_id"]
        tr = src.training(info)
        cd = ctx_dir(env, ctx)
        panels = {}
        for f in tr["folds"]:
            j = f["j"]
            panels[f"nested_c{j}"] = {"path": env.relp(cd / f"nested_c{j}.parquet"),
                                      "sha256": C.write_parquet(f["nested"], cd / f"nested_c{j}.parquet"),
                                      "n": f["n_D"], "rows_digest": C.digest(f["nested"].row.tolist()),
                                      "events": int(f["nested"].label.sum())}
            panels[f"tune_c{j}"] = {"path": env.relp(cd / f"tune_c{j}.parquet"),
                                    "sha256": C.write_parquet(f["tune"], cd / f"tune_c{j}.parquet"),
                                    "n": f["n_V"], "rows_digest": C.digest(f["tune"].row.tolist()),
                                    "events": int(f["tune"].label.sum())}
            counts["tuning_panels"] += 1
        for p in tr["nested_provenance"]:
            counts["nested_panels"] += 1
            key = {"v8_main_nested": "v8_nested_panels", "v7_inner": "smart_nested_panels",
                   "v7_A2_override": "smart_nested_panels"}[p["source"]]
            counts[key] += 1
            counts["a2_override_panels"] += p["source"] == "v7_A2_override"
        free_rec, free_head = src.v9_free(info)
        eh = src.evaluation_hashes(info)
        t = tr["train"]
        rows.append({"context_id": ctx, "block": info["block"], "lane": info["lane"], "repeat": info["repeat"],
                     "fold": info["fold"], "half": info["half"], "n_train": int(len(t)),
                     "train_events": int(t.label.sum()), "n_eval": info["n_eval"],
                     "train_inputs_path": info["train_inputs_path"], "train_inputs_sha256": info["train_inputs_sha256"],
                     "train_rows_digest": C.digest(t.row.tolist()), "panels": panels,
                     "nested_provenance": tr["nested_provenance"], "routing": tr["routing"],
                     "v9_free": {"record_path": free_head["record_path"], "record_sha256": free_head["record_sha256"],
                                 "cutoff_repr": free_head["cutoff_repr"]},
                     "evaluation_source": eh})
        counts["contexts"] += 1
    reg = env.p("intake/context_registry.jsonl")
    if reg.exists():
        raise C.IntegrityError("intake registry already exists")
    for r in rows:
        C.append_jsonl(reg, r)
    man = env.p("intake/source_manifest.jsonl")
    man.parent.mkdir(parents=True, exist_ok=True)
    man.touch(exist_ok=False)
    for r in src.rec.refs:
        C.append_jsonl(man, r)
    rec = {"kind": "v10_ridge_intake", "utc": C.utc(), "seconds": time.time() - t0, "counts": counts,
           "registry_sha256": C.filehash(reg), "source_manifest_sha256": C.filehash(man),
           "source_files": len(src.rec.files), "evaluation_values_read": False, "optimization_performed": False,
           "parent_inference": 0, "label_source": "v9 train_inputs training panels only"}
    C.write_new(env.p("intake/intake_receipt.json"), rec)
    env.event("intake_complete", **counts)
    return rec


def registry(env):
    return C.read_jsonl(env.p("intake/context_registry.jsonl"))


def load_panel(env, ref, ctx):
    p = env.resolve(ref["path"])
    if C.filehash(p) != ref["sha256"]:
        raise C.IntegrityError(f"{ctx}: private panel {ref['path']} changed")
    return pd.read_parquet(p)


def freeze(env, tests_receipt):
    fp = env.p("freezes/F0.json")
    if fp.exists():
        return C.read(fp)
    ir = env.p("intake/intake_receipt.json")
    if not ir.exists():
        raise C.IntegrityError("F0 requires intake")
    if env.p("private/fits").exists() and any(env.p("private/fits").iterdir()):
        raise C.IntegrityError("fits exist before F0")
    reg = registry(env)
    src_mod = env.code_files.get("src/ecg_regularized_head_v10/sources.py")
    intake_binding = None
    if src_mod is not None and Path(src_mod).exists():
        intake_binding = {"sources_py_sha256": C.filehash(src_mod), "sources_py_mtime": Path(src_mod).stat().st_mtime,
                          "intake_receipt_mtime": ir.stat().st_mtime,
                          "sources_unchanged_since_intake": Path(src_mod).stat().st_mtime < ir.stat().st_mtime,
                          "note": "intake receipt carries no code hashes; binding is by modification-time order"}
        if not intake_binding["sources_unchanged_since_intake"]:
            raise C.IntegrityError("sources.py modified after intake; regenerate intake before F0")
    rec = {"kind": "v10_ridge_F0", "intake_code_binding": intake_binding, "assignment": C.ASSIGNMENT, "utc": C.utc(),
           "intake_receipt_sha256": C.filehash(ir), "registry_sha256": C.filehash(env.p("intake/context_registry.jsonl")),
           "source_manifest_sha256": C.filehash(env.p("intake/source_manifest.jsonl")),
           "code": code_hashes(env), "docs": env.docs, "config_sha256": C.CONFIG_SHA256 if not env.synthetic else None,
           "synthetic_tests": tests_receipt, "reviewer": env.reviewer,
           "context_matrix": [r["context_id"] for r in reg], "context_matrix_digest": C.digest([r["context_id"] for r in reg]),
           "lambdas": list(C.LAMBDAS), "lambda_tags": {repr(k): v for k, v in C.LAMBDA_TAG.items()},
           "selection": {"folds": 3, "metric": "hard-label probability BCE clipped 1e-15", "aggregation": "equal mean",
                         "tie_atol": C.TIE_ATOL, "tie_choice": "largest lambda",
                         "incomplete_grid": "BLOCKED_INCOMPLETE_GRID; no selected export"},
           "solver": {"gtol": S.GTOL, "dtol": S.DTOL, "max_iter": S.MAX_ITER, "max_trials": S.MAX_TRIALS,
                      "rank_rel_lambda_zero": S.RANK_REL, "intercept_mean_slack": S.INTERCEPT_MEAN_SLACK},
           "diagnostic_definitions": "docs/superpowers/plans/2026-12-06-v10-diagnostics-and-packaging.md (hash in docs)",
           "access_boundary": {"ridge_parent_inference": 0, "ridge_evaluation_label_joins": 0,
                               "evaluation_values_before_F1": False,
                               "labels": "v9 training panels; tuning labels are V_j within T"},
           "counters": {"inner_identities": len(reg) * 24, "final_identities_max": len(reg),
                        "attempts_per_identity_max": C.MAX_ATTEMPTS},
           "deadline": env.deadline, "versions": C.versions(), "threads": C.thread_env(),
           "real_optimization_before_F0": 0}
    C.write_new(fp, rec)
    env.event("F0_written", sha256=C.filehash(fp))
    return rec


def require_f0(env):
    fp = env.p("freezes/F0.json")
    if not fp.exists():
        raise C.IntegrityError("F0 missing")
    f0 = C.read(fp)
    cur = code_hashes(env)
    amend = sorted(env.p("freezes").glob("F0_AMENDMENT_*.json"))
    allowed = dict(f0["code"])
    for a in amend:
        allowed.update(C.read(a)["new_code"])
    bound = {k: v for k, v in cur.items() if k.startswith(("src/", "scripts/"))}
    for k, v in bound.items():
        if allowed.get(k) != v:
            raise C.IntegrityError(f"code {k} changed after F0 without an amendment")
    return f0


def attempts_of(d):
    return sorted(int(p.name.split("_")[1]) for p in Path(d).glob("attempt_*") if p.is_dir())


def run_identity(env, ctx, tag, F, y, lam, extra=None, max_iter=S.MAX_ITER, max_trials=S.MAX_TRIALS):
    d = fit_dir(env, ctx, tag)
    cp = d / "completion.json"
    if cp.exists():
        return C.read(cp)
    prior = attempts_of(d)
    if prior:
        last = d / f"attempt_{prior[-1]}"
        if (last / "record.json").exists() and not (last / "failure.json").exists():
            r = C.read(last / "record.json")
            adopt_check(env, r, F, y, lam, f"{ctx}::{tag}", extra)
            comp = {"identity": f"{ctx}::{tag}", "attempt": prior[-1], "disposition": "ACCEPTED",
                    "record_sha256": C.filehash(last / "record.json"), "adopted_after_interruption": True}
            C.write(cp, comp)
            env.event("adopted", identity=f"{ctx}::{tag}", attempt=prior[-1])
            return comp
        fail = C.read(last / "failure.json") if (last / "failure.json").exists() else None
        if fail is not None:
            comp = {"identity": f"{ctx}::{tag}", "attempt": prior[-1], "disposition": "FAILED",
                    "category": fail["category"], "failure_sha256": C.filehash(last / "failure.json")}
            C.write(cp, comp)
            return comp
        cause = {"identity": f"{ctx}::{tag}", "attempt": prior[-1], "cause": "INTERRUPTED_NO_TERMINAL_RECORD",
                 "detail": "attempt directory exists without record.json or failure.json", "utc": C.utc()}
        if not (last / "interrupted.json").exists():
            C.write(last / "interrupted.json", cause)
        env.event("attempt_interrupted", identity=f"{ctx}::{tag}", attempt=prior[-1])
        if len(prior) >= C.MAX_ATTEMPTS:
            comp = {"identity": f"{ctx}::{tag}", "attempt": prior[-1], "disposition": "FAILED",
                    "category": "ATTEMPT_CEILING_INTERRUPTED", "failure_sha256": C.filehash(last / "interrupted.json")}
            C.write(cp, comp)
            env.event("attempt_ceiling", identity=f"{ctx}::{tag}", attempts=len(prior))
            return comp
    k = (prior[-1] + 1) if prior else 1
    ad = d / f"attempt_{k}"
    env.event("attempt_start", identity=f"{ctx}::{tag}", attempt=k, penalty=lam,
              retry_cause="INTERRUPTED_NO_TERMINAL_RECORD" if k > 1 else None)
    ad.mkdir(parents=True, exist_ok=False)
    t0 = time.time()
    try:
        rec, eta = S.fit_ridge_head(F, y, lam, max_iter, max_trials)
        rec.update({"identity": f"{ctx}::{tag}", "context_id": ctx, "tag": tag, "attempt": k, "seconds":
                    time.time() - t0, "feature_digest": C.float_digest(F), "label_digest": C.digest(
                        np.asarray(y).astype(int).tolist()), **(extra or {})})
        C.write(ad / "record.json", rec)
        comp = {"identity": f"{ctx}::{tag}", "attempt": k, "disposition": "ACCEPTED",
                "record_sha256": C.filehash(ad / "record.json")}
    except Unsupported as e:
        fr = {"identity": f"{ctx}::{tag}", "context_id": ctx, "tag": tag, "attempt": k, "category": e.category,
              "detail": e.detail, "state": e.state, "penalty": lam, "seconds": time.time() - t0, **(extra or {})}
        C.write(ad / "failure.json", fr)
        comp = {"identity": f"{ctx}::{tag}", "attempt": k, "disposition": "FAILED", "category": e.category,
                "failure_sha256": C.filehash(ad / "failure.json")}
    except (np.linalg.LinAlgError, FloatingPointError, ValueError, ArithmeticError) as e:
        fr = {"identity": f"{ctx}::{tag}", "context_id": ctx, "tag": tag, "attempt": k,
              "category": "INFRASTRUCTURE_EXCEPTION", "detail": f"{type(e).__name__}: {e}", "state": None,
              "penalty": lam, "seconds": time.time() - t0, **(extra or {})}
        C.write(ad / "failure.json", fr)
        comp = {"identity": f"{ctx}::{tag}", "attempt": k, "disposition": "FAILED", "category": fr["category"],
                "failure_sha256": C.filehash(ad / "failure.json")}
    C.write(cp, comp)
    env.event("attempt_finish", identity=f"{ctx}::{tag}", attempt=k, disposition=comp["disposition"])
    return comp


def adopt_check(env, r, F, y, lam, identity=None, extra=None):
    T, _ = S.smoothed_targets(y)
    mu, sc, _ = S.transform(F, lam)
    same = {"identity": r.get("identity") == identity, "feature_digest": r.get("feature_digest") == C.float_digest(F),
            "label_digest": r.get("label_digest") == C.digest(np.asarray(y).astype(int).tolist()),
            "fit_panel": r.get("fit_panel_sha256") == (extra or {}).get("fit_panel_sha256")}
    if not all(same.values()):
        raise C.IntegrityError(f"{identity}: interrupted record identity/inputs differ {same}")
    if r["mean"] != mu.tolist() or r["scale"] != sc.tolist() or r["penalty"] != lam:
        raise C.IntegrityError(f"{r['identity']}: interrupted record does not match its inputs")
    X = S.design(F, mu, sc)
    th = np.asarray(r["theta"])
    g = S.gradient(X, T, th, lam)
    H = S.hessian(X, th, lam, len(T))
    dec = float(g @ np.linalg.solve(H, g)) / len(T)
    if not (np.max(np.abs(g)) <= S.GTOL and dec <= S.DTOL):
        raise C.IntegrityError(f"{r['identity']}: interrupted record fails convergence on re-verification")


def features_of(df):
    return S.components(df.z_base.to_numpy(np.float64), df.I_raw.to_numpy(np.float64))


def fit_context(env, row, max_iter=S.MAX_ITER, max_trials=S.MAX_TRIALS):
    ctx = row["context_id"]
    losses = {lam: [None, None, None] for lam in C.LAMBDAS}
    inner = {}
    for j in range(3):
        nd = load_panel(env, row["panels"][f"nested_c{j}"], ctx)
        td = load_panel(env, row["panels"][f"tune_c{j}"], ctx)
        F, y = features_of(nd), nd.label.to_numpy(np.int64)
        Fv, yv = features_of(td), td.label.to_numpy(np.int64)
        for lam in C.LAMBDAS:
            tag = inner_tag(j, lam)
            comp = run_identity(env, ctx, tag, F, y, lam, {"role": "inner", "fold": j,
                                                         "fit_panel_sha256": row["panels"][f"nested_c{j}"]["sha256"],
                                                         "tune_panel_sha256": row["panels"][f"tune_c{j}"]["sha256"]},
                                max_iter, max_trials)
            inner[tag] = comp
            if comp["disposition"] == "ACCEPTED":
                r = C.read(fit_dir(env, ctx, tag) / f"attempt_{comp['attempt']}" / "record.json")
                eta = S.predict_logit(Fv, r["mean"], r["scale"], r["theta"])
                loss, clipped, p = SEL.held_loss(yv, eta)
                losses[lam][j] = loss
                hp = fit_dir(env, ctx, tag) / "held_loss.json"
                if not hp.exists():
                    C.write(hp, {"identity": f"{ctx}::{tag}", "fold": j, "penalty": lam, "held_bce": loss,
                                 "n_held": int(len(yv)), "held_events": int(yv.sum()), "clipped": clipped,
                                 "held_probability_digest": C.float_digest(p),
                                 "record_sha256": comp["record_sha256"]})
    sel = SEL.select(losses)
    sel.update({"context_id": ctx, "inner": {k: v["disposition"] for k, v in inner.items()},
                "missing_identities": [f"{ctx}::{k}" for k, v in inner.items() if v["disposition"] != "ACCEPTED"]})
    C.write(ctx_dir(env, ctx) / "selection.json", sel)
    final = None
    if sel["status"] == "SELECTED":
        final = final_context(env, row, sel["selected_lambda"], max_iter, max_trials)
    return sel, final


def final_context(env, row, lam, max_iter=S.MAX_ITER, max_trials=S.MAX_TRIALS):
    ctx = row["context_id"]
    t = load_panel(env, {"path": row["train_inputs_path"], "sha256": row["train_inputs_sha256"]}, ctx)
    F, y = features_of(t), t.label.to_numpy(np.int64)
    if lam == 0.0:
        return reuse_free(env, row, F, y)
    comp = run_identity(env, ctx, "final", F, y, lam, {"role": "final", "fit_panel_sha256": row["train_inputs_sha256"]},
                        max_iter, max_trials)
    out = {"context_id": ctx, "selected_lambda": lam, "kind": "NEW_FIT", "completion": comp}
    if comp["disposition"] == "ACCEPTED":
        rp = fit_dir(env, ctx, "final") / f"attempt_{comp['attempt']}" / "record.json"
        r = C.read(rp)
        eta = S.predict_logit(F, r["mean"], r["scale"], r["theta"])
        cut = SEL.cutoff_record(y, expit(eta))
        cp = fit_dir(env, ctx, "final") / "cutoff.json"
        if not cp.exists():
            C.write(cp, {**cut, "train_inputs_sha256": row["train_inputs_sha256"], "record_sha256": C.filehash(rp)})
        out.update({"record_path": env.relp(rp), "record_sha256": C.filehash(rp), "cutoff_repr": cut["cutoff_repr"],
                    "cutoff_sha256": C.filehash(cp), "mean": r["mean"], "scale": r["scale"], "theta": r["theta"]})
    C.write(ctx_dir(env, ctx) / "final.json", out)
    return out


def reuse_free(env, row, F, y):
    ctx = row["context_id"]
    v9 = row["v9_free"]
    rp = env.resolve(v9["record_path"])
    if C.filehash(rp) != v9["record_sha256"]:
        raise C.IntegrityError(f"{ctx}: v9 FREE_MI record changed")
    r = C.read(rp)
    T, _ = S.smoothed_targets(y)
    mu, sc, _ = S.transform(F, 0.0)
    X = S.design(F, mu, sc)
    th = np.asarray(r["theta"], dtype=np.float64)
    J, data, pen = S.objective(X, T, th, 0.0)
    g = S.gradient(X, T, th, 0.0)
    H = S.hessian(X, th, 0.0, len(T))
    dec = float(g @ np.linalg.solve(H, g)) / len(T)
    cut = SEL.cutoff_record(y, expit(X @ th))
    checks = {"train_inputs_equal": r["train_inputs_sha256"] == row["train_inputs_sha256"],
              "mean_equal": r["mean"] == mu.tolist(), "scale_equal": r["scale"] == sc.tolist(),
              "objective_equal": J == r["objective"], "objective_abs_diff": abs(J - r["objective"]),
              "penalty_contribution": pen, "ginf": float(np.max(np.abs(g))), "decrement_sq_mean": dec,
              "converged_own_objective": bool(np.max(np.abs(g)) <= S.GTOL and dec <= S.DTOL),
              "cutoff_equal": cut["cutoff_repr"] == v9["cutoff_repr"] == r["cutoff"]["cutoff_repr"],
              "smoothing_equal": r["class_counts"]["t_pos"] == float(T.max()) and r["class_counts"]["t_neg"] == float(T.min())}
    ok = all(v for k, v in checks.items() if isinstance(v, bool))
    out = {"context_id": ctx, "selected_lambda": 0.0, "kind": "REUSE_V9_FREE_MI" if ok else "REUSE_CHECK_FAILED",
           "checks": checks, "record_path": v9["record_path"], "record_sha256": v9["record_sha256"],
           "cutoff_repr": v9["cutoff_repr"], "mean": r["mean"], "scale": r["scale"], "theta": r["theta"],
           "completion": {"disposition": "ACCEPTED" if ok else "FAILED", "attempt": None}}
    C.write(ctx_dir(env, ctx) / "final.json", out)
    return out


def fit(env, max_iter=S.MAX_ITER, max_trials=S.MAX_TRIALS):
    require_f0(env)
    out = {"selected": 0, "blocked": 0, "final_new": 0, "final_reuse": 0, "final_failed": 0}
    for row in registry(env):
        if env.in_cleanup():
            env.event("cleanup_reserve_reached", context=row["context_id"])
            break
        sel, final = fit_context(env, row, max_iter, max_trials)
        if sel["status"] != "SELECTED":
            out["blocked"] += 1
            continue
        out["selected"] += 1
        if final["completion"]["disposition"] != "ACCEPTED":
            out["final_failed"] += 1
        elif final["kind"] == "NEW_FIT":
            out["final_new"] += 1
        else:
            out["final_reuse"] += 1
    env.event("fit_pass_complete", **out)
    return out


def freeze_heads(env, final=False):
    fp = env.p("freezes/F1.json")
    if fp.exists():
        return C.read(fp)
    f0 = require_f0(env)
    ctxs, n_inner, n_inner_acc, fails = {}, 0, 0, []
    for row in registry(env):
        ctx = row["context_id"]
        sp = ctx_dir(env, ctx) / "selection.json"
        if not sp.exists():
            if not final:
                raise C.IntegrityError(f"{ctx}: no terminal training disposition")
            started = env.p("private/fits", C.slug(ctx)).exists()
            ctxs[ctx] = {"disposition": "INCOMPLETE_TIME_BOUND" if started else "NOT_STARTED_TIME_BOUND"}
            continue
        sel = C.read(sp)
        inner = {}
        for j in range(3):
            for lam in C.LAMBDAS:
                tag = inner_tag(j, lam)
                d = fit_dir(env, ctx, tag)
                comp = C.read(d / "completion.json")
                n_inner += 1
                n_inner_acc += comp["disposition"] == "ACCEPTED"
                ent = {"disposition": comp["disposition"], "attempt": comp["attempt"],
                       "completion_sha256": C.filehash(d / "completion.json")}
                if comp["disposition"] == "ACCEPTED":
                    ent["record_sha256"] = comp["record_sha256"]
                    ent["held_loss_sha256"] = C.filehash(d / "held_loss.json")
                else:
                    ent["category"] = comp["category"]
                    fails.append({"identity": f"{ctx}::{tag}", "category": comp["category"]})
                inner[tag] = ent
        ent = {"selection_sha256": C.filehash(sp), "selection_status": sel["status"],
               "selected_lambda": sel["selected_lambda"], "inner": inner}
        if sel["status"] == "SELECTED":
            fpth = ctx_dir(env, ctx) / "final.json"
            fin = C.read(fpth)
            ent.update({"final_sha256": C.filehash(fpth), "final_kind": fin["kind"],
                        "final_disposition": fin["completion"]["disposition"]})
            if fin["completion"]["disposition"] == "ACCEPTED":
                ent.update({"record_path": fin["record_path"], "record_sha256": fin["record_sha256"],
                            "cutoff_repr": fin["cutoff_repr"], "mean": fin["mean"], "scale": fin["scale"],
                            "theta": fin["theta"]})
                if fin["kind"] == "NEW_FIT":
                    ent["cutoff_sha256"] = fin["cutoff_sha256"]
            else:
                fails.append({"identity": f"{ctx}::final", "category": fin["completion"].get("category", fin["kind"])})
            ent["disposition"] = "ACCEPTED" if fin["completion"]["disposition"] == "ACCEPTED" else "FINAL_FAILED"
        else:
            ent["disposition"] = sel["status"]
            ent["missing_identities"] = sel["missing_identities"]
        ctxs[ctx] = ent
    rec = {"kind": "v10_ridge_F1", "utc": C.utc(), "F0_sha256": C.filehash(env.p("freezes/F0.json")),
           "code": code_hashes(env), "contexts": ctxs, "inner_identities": n_inner,
           "inner_accepted": n_inner_acc, "failures": fails,
           "accepted_contexts": sum(v.get("disposition") == "ACCEPTED" for v in ctxs.values()),
           "evaluation_values_read_before_F1": False, "time_bound": bool(final)}
    C.write_new(fp, rec)
    env.event("F1_written", sha256=C.filehash(fp), accepted=rec["accepted_contexts"])
    return rec


def require_f1(env):
    fp = env.p("freezes/F1.json")
    if not fp.exists():
        raise C.IntegrityError("F1 missing; evaluation transformation refused")
    return C.read(fp)


def export_context(env, row, ent):
    ctx = row["context_id"]
    ev = env.sources.evaluation(env.sources.info(ctx))
    F = S.components(ev["z_base"], ev["I_raw"])
    eta = S.predict_logit(F, ent["mean"], ent["scale"], ent["theta"])
    p = expit(eta)
    if not (np.isfinite(eta).all() and np.isfinite(p).all()):
        raise C.IntegrityError(f"{ctx}: nonfinite evaluation logits")
    pol = p >= float(ent["cutoff_repr"])
    df = pd.DataFrame({"row_key": ev["keys"].astype(str), "logit": eta.astype(np.float64),
                       "probability": p.astype(np.float64), "policy_positive": pol.astype(bool)})
    cd = ctx_dir(env, ctx)
    side = {"context_id": ctx, "profile": C.PROFILE, "selected_lambda": ent["selected_lambda"],
            "final_kind": ent["final_kind"], "F1_sha256": C.filehash(env.p("freezes/F1.json")),
            "head_record_sha256": ent["record_sha256"], "cutoff_repr": ent["cutoff_repr"],
            "mean": ent["mean"], "scale": ent["scale"], "theta": ent["theta"],
            "eval_source": ev["source"], "row_order_digest": C.keys_digest(ev["keys"]), "n": int(len(df)),
            "policy_positive": int(pol.sum()), "schema": C.PREDICTION_COLUMNS,
            "saturated": {"p_eq_0": int((p == 0).sum()), "p_eq_1": int((p == 1).sum())},
            "parent_inference": False, "labels_in_file": False}
    if ent["final_kind"] == "REUSE_V9_FREE_MI":
        free = ev["v9_free"]
        same = (np.array_equal(free.row_key.astype(str).to_numpy(), df.row_key.to_numpy()) and
                np.array_equal(free.logit.to_numpy(np.float64), df.logit.to_numpy()) and
                np.array_equal(free.probability.to_numpy(np.float64), df.probability.to_numpy()) and
                np.array_equal(free.policy_positive.to_numpy(bool), df.policy_positive.to_numpy()))
        if not same:
            raise C.IntegrityError(f"{ctx}: lambda-zero recomputation differs from accepted v9 FREE_MI export")
        side.update({"alias_of": ev["v9_free_prediction"], "exact_alias_equality": True, "file_kind": "ALIAS"})
        pred = {"path": ev["v9_free_prediction"]["path"], "sha256": ev["v9_free_prediction"]["sha256"]}
    else:
        pp = cd / f"{C.PROFILE}.parquet"
        h = C.write_parquet(df, pp)
        side["file_kind"] = "NEW"
        pred = {"path": env.relp(pp), "sha256": h}
    side["prediction"] = pred
    sh = C.write(cd / f"{C.PROFILE}.json", side)
    return {"context_id": ctx, "prediction_path": pred["path"], "prediction_sha256": pred["sha256"],
            "sidecar_path": env.relp(cd / f"{C.PROFILE}.json"), "sidecar_sha256": sh, "file_kind": side["file_kind"],
            "n": int(len(df)), "policy_positive": int(pol.sum()), "selected_lambda": ent["selected_lambda"],
            "eval_source_sha256": ev["source"]["sha256"]}


def export(env):
    f1 = require_f1(env)
    refs, fails = [], []
    for row in registry(env):
        ctx = row["context_id"]
        ent = f1["contexts"][ctx]
        if ent.get("disposition") != "ACCEPTED":
            continue
        rp = ctx_dir(env, ctx) / "export_receipt.json"
        if rp.exists():
            refs.append(C.read(rp))
            continue
        k = len(list(ctx_dir(env, ctx).glob("export_attempt_*.json"))) + 1
        env.event("export_attempt_start", context=ctx, attempt=k)
        C.write(ctx_dir(env, ctx) / f"export_attempt_{k}.json", {"context_id": ctx, "attempt": k, "utc": C.utc()})
        try:
            r = export_context(env, row, ent)
        except Exception as e:
            fails.append({"context_id": ctx, "error": f"{type(e).__name__}: {e}"})
            C.write(ctx_dir(env, ctx) / f"export_failure_{k}.json", fails[-1])
            env.event("export_failed", context=ctx, attempt=k)
            continue
        C.write(rp, r)
        refs.append(r)
        env.event("export_finish", context=ctx, attempt=k)
    df = pd.DataFrame(refs)
    C.write_csv(df, env.p("exports/prediction_references.csv"))
    return {"exported": len(refs), "failed": len(fails), "failures": fails}
