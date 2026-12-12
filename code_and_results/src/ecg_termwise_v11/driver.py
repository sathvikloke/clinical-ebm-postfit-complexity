from __future__ import annotations

import time
import traceback

import numpy as np
from scipy.special import expit

from . import common as C
from . import extract as X
from . import fit as F
from . import objective as O
from . import select as S
from . import sources as SRC

ROLES = ("parent", "c0", "c1", "c2")


def context_record(ctx):
    return C.read(C.INTAKE / "context_sources" / f"{C.slug(ctx)}.json")


def f0_sha():
    return C.filehash(C.FREEZE / "F0.json")


def stop_at():
    return C.parse_utc(C.config()["clock"]["scientific_cutoff_utc"])


def load_extraction(d):
    comp = C.read(d / "completion.json")
    a = d / comp["attempt"]
    rec = C.read(a / "receipt.json")
    if C.filehash(a / "receipt.json") != comp["receipt_sha256"]:
        raise C.IntegrityError("extraction receipt hash")
    Z = C.load_npy(a / "Z.npy", rec["outputs"]["files"]["Z.npy"])
    keys = C.load_npy(a / "row_keys.npy", rec["outputs"]["files"]["row_keys.npy"])
    return Z, keys, rec


def extraction(ctx, e, role, preds, panel, purpose="training"):
    base = C.ctx_dir(ctx) / ("extract" if purpose == "training" else purpose) / role
    if (base / "completion.json").exists():
        return load_extraction(base)
    try:
        return _extraction(ctx, e, role, preds, panel, purpose, base)
    except (C.IntegrityError, C.TimeBound, C.BudgetError):
        raise
    except Exception:
        return _extraction(ctx, e, role, preds, panel, purpose, base)


def _extraction(ctx, e, role, preds, panel, purpose, base):
    ident = f"{ctx}::extract::{purpose}::{role}"
    started = C.utc()
    n = C.reserve("bundle_attempt", ident, base, purpose=purpose)
    ad = base / f"attempt_{n}"
    m = e["models"][role]
    calls0 = dict(X.CALLS)
    try:
        t0 = time.perf_counter()
        if purpose == "training":
            Xm, keys, encd, cols, mdig = X.training_matrix(e, role, preds, panel)
        else:
            Xm, keys, encd, cols = X.eval_matrix(e, preds)
            mdig = None
        tprep = time.perf_counter() - t0
        tl = time.perf_counter()
        model = X.load_model(C.REPO / m["model_path"], m["model_sha256"])
        tload = time.perf_counter() - tl
        out, Z, logit = X.extract_terms(model, m["model_sha256"], Xm, keys, encd, ad, stop_at())
        del model
        calls = {k: X.CALLS[k] - calls0[k] for k in X.CALLS}
        out.update({"seconds_prepare": tprep, "seconds_model_load": tload, "matrix_digest": mdig,
                    "predictor_read": cols, "labels_read": False, "evaluation_labels_read": False})
        rec = C.envelope(ident, f"extraction_{purpose}", n, started, "ACCEPTED", f0=f0_sha(), outputs=out,
                         counters_=calls, bindings={"model_sha256": m["model_sha256"],
                                                    "encoder_sha256": m.get("encoder_sha256"),
                                                    "expected_matrix_digest": m.get("expected_matrix_digest")},
                         context_id=ctx, role=role, purpose=purpose)
        h = C.write_json(ad / "receipt.json", rec, exclusive=True)
        C.write_json(base / "completion.json", {"attempt": f"attempt_{n}", "receipt_sha256": h}, exclusive=True)
        C.finish("bundle_attempt", ident, n, "ACCEPTED", calls=calls)
        return Z, keys, rec
    except Exception as exc:
        calls = {k: X.CALLS[k] - calls0[k] for k in X.CALLS}
        msg = f"{type(exc).__name__}: {exc}"
        cat = msg.split(":")[1].strip().split()[0] if isinstance(exc, C.IntegrityError) and ":" in str(exc) else (
            "TIME_BOUND" if isinstance(exc, C.TimeBound) else "EXTRACTION_ERROR")
        C.write_json(ad / "failure.json", {"identity": ident, "attempt": n, "error": msg[:2000], "category": cat,
                                           "traceback": traceback.format_exc()[-4000:], "calls": calls,
                                           "utc": C.utc()}, exclusive=True)
        C.finish("bundle_attempt", ident, n, "FAILED", error=msg[:500], calls=calls)
        raise


def _save_head(ad, b, beta):
    return C.write_npy(ad / "head.npy", np.concatenate([[b], beta]))


def _load_head(path, sha):
    h = C.load_npy(path, sha)
    return float(h[0]), h[1:].copy()


def fit_identity(ctx, ident, d, Z, y, lam, const, start, method="L-BFGS-B", meta=None):
    if (d / "completion.json").exists():
        comp = C.read(d / "completion.json")
        rec = C.read(d / comp["attempt"] / "receipt.json")
        b, beta = _load_head(d / comp["attempt"] / "head.npy", rec["outputs"]["head_sha256"])
        return {"accepted": True, "b": b, "beta": beta, "receipt": rec, "reused": True}
    if (d / "failed.json").exists():
        return {"accepted": False, "failure": C.read(d / "failed.json")}
    prev = sorted(d.glob("attempt_*"), key=lambda p: int(p.name.split("_")[1])) if d.exists() else []
    begin, maxiter = start, (C.config()["primary_solver"]["options"]["maxiter"] if method == "L-BFGS-B"
                             else C.config()["reference_solver"]["options"]["maxiter"])
    for a in prev:
        rp = a / "receipt.json"
        if not rp.exists():
            continue
        r0 = C.read(rp)
        if r0["status"] == "ACCEPTED" and (a / "head.npy").exists() \
                and C.filehash(a / "head.npy") == r0["outputs"]["head_sha256"]:
            C.write_json(d / "completion.json", {"attempt": a.name, "receipt_sha256": C.filehash(rp),
                                                 "recovered_on_resume": True}, exclusive=True)
            b, beta = _load_head(a / "head.npy", r0["outputs"]["head_sha256"])
            return {"accepted": True, "b": b, "beta": beta, "receipt": r0, "reused": True}
    if len(prev) >= 2 and (prev[-1] / "receipt.json").exists():
        r0 = C.read(prev[-1] / "receipt.json")
        if r0["failure_category"] != "TIME_BOUND":
            fail = {"identity": ident, "category": r0["failure_category"], "attempts": len(prev), "utc": C.utc(),
                    "recovered_on_resume": True}
            C.write_json(d / "failed.json", fail, exclusive=True)
            return {"accepted": False, "failure": fail}
    if prev:
        last = prev[-1]
        cp = last / "checkpoint.npy"
        if cp.exists():
            h = np.load(cp, allow_pickle=False)
            begin = (float(h[0]), h[1:].copy())
        maxiter = C.config()["primary_solver"]["retry_maxiter"]
    attempts = []
    while True:
        started = C.utc()
        try:
            n = C.reserve("optimizer_start", ident, d, method=method)
        except C.BudgetError as exc:
            fail = {"identity": ident, "category": "ATTEMPT_BOUND", "error": str(exc), "utc": C.utc()}
            if "attempt ceiling" in str(exc):
                C.write_json(d / "failed.json", fail, exclusive=True)
            return {"accepted": False, "failure": fail}
        ad = d / f"attempt_{n}"
        if n == 2:
            maxiter = C.config()["primary_solver"]["retry_maxiter"]
        res = F.solve(method, Z, y, lam, const, begin[0], begin[1], maxiter, stop_at())
        hh = _save_head(ad, res["b"], res["beta"])
        C.write_npy(ad / "checkpoint.npy", np.concatenate([[res["checkpoint"]["b"]], res["checkpoint"]["beta"]]))
        out = {"b": res["b"], "head_sha256": hh, "objective": res["objective"],
               "objective_start": res["objective_start"], "kkt": res["kkt"], "finite": res["finite"],
               "max_abs_eta": res["max_abs_eta"], "solver": res["solver"], "seconds": res["seconds"],
               "n_active": int((res["beta"] > 0).sum()), "start_sha256": C.digest([begin[0], begin[1].tolist()]),
               "lambda": lam}
        st = "ACCEPTED" if res["accepted"] else "FAILED"
        rec = C.envelope(ident, "fit_attempt", n, started, st, failure=res["failure_category"], f0=f0_sha(),
                         outputs=out, counters_={"optimizer_starts": 1}, context_id=ctx, **(meta or {}))
        h = C.write_json(ad / "receipt.json", rec, exclusive=True)
        C.finish("optimizer_start", ident, n, st, failure=res["failure_category"], seconds=res["seconds"],
                 nit=res["solver"]["nit"])
        attempts.append(rec)
        if res["accepted"]:
            C.write_json(d / "completion.json", {"attempt": f"attempt_{n}", "receipt_sha256": h}, exclusive=True)
            return {"accepted": True, "b": res["b"], "beta": res["beta"], "receipt": rec, "reused": False}
        if res["failure_category"] == "TIME_BOUND":
            return {"accepted": False, "failure": {"category": "TIME_BOUND", "identity": ident, "attempt": n}}
        if n >= 2:
            fail = {"identity": ident, "category": res["failure_category"], "attempts": 2, "utc": C.utc()}
            C.write_json(d / "failed.json", fail, exclusive=True)
            return {"accepted": False, "failure": fail, "last": {"b": res["b"], "beta": res["beta"],
                                                                 "finite": res["finite"]}}
        begin = (res["checkpoint"]["b"], res["checkpoint"]["beta"])


def alias_record(ident, Z, y, lam, const, lmax, k, reason):
    b = O.b0_of(y)
    beta = np.zeros(Z.shape[1])
    kk = O.kkt(b, beta, Z, y, lam, const)
    ok = kk["feasible"] and kk["max_violation"] <= F.KKT_MAX
    return {"identity": ident, "kind": "analytic_alias", "k": k if k >= 0 else None,
            "tau": float(O.TAU[k]) if k >= 0 else None, "lambda": lam,
            "lambda_max": lmax, "alias_target": "intercept_only_b0_zero_slopes", "reason": reason, "b0": b,
            "n1": int(y.sum()), "n0": int(len(y) - y.sum()), "constants": np.flatnonzero(const).tolist(),
            "kkt": kk, "kkt_pass": bool(ok), "optimizer_starts": 0}, b, beta


def clone_path(ctx, j, Z, y, Zv, yv, base):
    const = O.constant_mask(Z)
    lmax = O.lambda_max(Z, y, const)
    lams = (O.TAU * lmax).tolist()
    info = {"j": j, "n_fit": int(len(y)), "n_held": int(len(yv)), "fit_n1": int(y.sum()),
            "lambda_max": lmax, "lambdas": lams, "constant_indices": np.flatnonzero(const).tolist(),
            "b0": O.b0_of(y), "terms": int(Z.shape[1])}
    C.write_json(base / "path.json", info)
    sums, status, fits = [], [], []
    prev = (O.b0_of(y), np.zeros(Z.shape[1]))
    for k in range(33):
        ident = f"{ctx}::c{j}::k{k:02d}"
        d = base / f"k{k:02d}"
        if k == 0 or lmax == 0.0:
            rec, b, beta = alias_record(ident, Z, y, lams[k], const, lmax, k,
                                        "k0_analytic" if k == 0 else "lambda_max_zero")
            if not rec["kkt_pass"]:
                return None, {"category": "KKT_FAILED", "identity": ident, "alias": True}, info
            p = d / "alias.json"
            if not p.exists():
                C.write_json(p, rec, exclusive=True)
            status.append("ALIAS")
        else:
            r = fit_identity(ctx, ident, d, Z, y, lams[k], const, prev,
                             meta={"role": f"clone_c{j}", "j": j, "k": k, "tau": float(O.TAU[k]),
                                   "lambda_max": lmax, "warm_start_from": f"k{k - 1:02d}"})
            if not r["accepted"]:
                return None, r["failure"], info
            b, beta = r["b"], r["beta"]
            status.append("FIT")
        prev = (b, beta)
        sums.append(O.held_sum(b, beta, Zv, yv))
        fits.append((b, beta))
    return {"sums": sums, "status": status, "heads": fits, "lambda_max": lmax, "const": const}, None, info


def reference_slot(ctx, slot, Z, y, lam, const, primary, Zout, base):
    d = base / "refs" / slot
    p = d / "reference.json"
    if p.exists():
        return C.read(p)
    ident = f"{ctx}::ref::{slot}"
    b0 = O.b0_of(y)
    if lam >= O.lambda_max(Z, y, const) or not (~const).any():
        rec, b, beta = alias_record(ident, Z, y, lam, const, O.lambda_max(Z, y, const), -1, "reference_alias")
        out = {"slot": slot, "kind": "analytic", "kkt_pass": rec["kkt_pass"], "alias": rec,
               "primary_is_alias": bool(np.all(primary[1] == 0) and primary[0] == b0), "optimizer_starts": 0}
        C.write_json(p, out, exclusive=True)
        return out
    r = fit_identity(ctx, ident, d, Z, y, lam, const, (b0, np.zeros(Z.shape[1])), method="SLSQP",
                     meta={"role": "reference", "slot": slot})
    out = {"slot": slot, "kind": "SLSQP", "accepted": r["accepted"]}
    if r["accepted"]:
        pb, pbeta = primary
        jp, jr = O.objective(pb, pbeta, Z, y, lam), O.objective(r["b"], r["beta"], Z, y, lam)
        ap, ar = pbeta > 0, r["beta"] > 0
        out.update({"objective_primary": jp, "objective_reference": jr, "objective_abs_diff": abs(jp - jr),
                    "objective_agree": abs(jp - jr) <= C.config()["reference_solver"]["objective_agreement_abs"],
                    "kkt_primary": O.kkt(pb, pbeta, Z, y, lam, const)["max_violation"],
                    "kkt_reference": O.kkt(r["b"], r["beta"], Z, y, lam, const)["max_violation"],
                    "coef_max_abs_diff": float(np.max(np.abs(pbeta - r["beta"]))),
                    "intercept_abs_diff": abs(pb - r["b"]),
                    "train_logit_max_abs_diff": float(np.max(np.abs((pb + Z @ pbeta) - (r["b"] + Z @ r["beta"])))),
                    "train_prob_max_abs_diff": float(np.max(np.abs(expit(pb + Z @ pbeta) - expit(r["b"] + Z @ r["beta"])))),
                    "n_active_primary": int(ap.sum()), "n_active_reference": int(ar.sum()),
                    "active_overlap": int((ap & ar).sum()), "reference_head_sha256": r["receipt"]["outputs"]["head_sha256"]})
        if Zout is not None:
            dv = float(np.max(np.abs(expit(pb + Zout @ pbeta) - expit(r["b"] + Zout @ r["beta"]))))
            out.update({"heldout_prob_max_abs_diff": dv, "heldout_panel": "V0",
                        "implementation_dependence": bool(dv > C.config()["reference_solver"]["probability_dependence_threshold"])})
        out["disagreement"] = not out["objective_agree"]
    else:
        out["failure"] = r["failure"]
        out["disagreement"] = r["failure"].get("category") != "TIME_BOUND"
        last = r.get("last")
        if last is None and (d / "attempt_2" / "head.npy").exists():
            h = np.load(d / "attempt_2" / "head.npy", allow_pickle=False)
            last = {"b": float(h[0]), "beta": h[1:], "finite": bool(np.isfinite(h).all())}
        if last is not None and last["finite"]:
            pb, pbeta = primary
            rb, rbeta = last["b"], last["beta"]
            jp, jr = O.objective(pb, pbeta, Z, y, lam), O.objective(rb, rbeta, Z, y, lam)
            gb, g = O.gradient(rb, rbeta, Z, y, lam)
            free = ~const
            tiny = free & (rbeta > 0) & (rbeta <= 1e-12)
            rest = free & ~tiny
            act = rest & (rbeta > 0)
            ina = rest & (rbeta == 0)
            kk_rest = max(abs(gb), float(np.max(np.abs(g[act]))) if act.any() else 0.0,
                          float(np.max(np.maximum(0.0, -g[ina]))) if ina.any() else 0.0)
            out["nongating_diagnostic"] = {
                "label": "NOT A GATE: describes the failed reference certificate; no tolerance is applied",
                "objective_primary": jp, "objective_reference_last": jr, "objective_abs_diff": abs(jp - jr),
                "kkt_reference_last": O.kkt(rb, rbeta, Z, y, lam, const)["max_violation"],
                "n_reference_coef_in_0_1e-12": int(tiny.sum()),
                "max_reference_coef_in_0_1e-12": float(rbeta[tiny].max()) if tiny.any() else 0.0,
                "primary_zero_at_those": int((pbeta[tiny] == 0).sum()),
                "kkt_reference_excluding_those": kk_rest,
                "coef_max_abs_diff": float(np.max(np.abs(pbeta - rbeta))),
                "train_prob_max_abs_diff": float(np.max(np.abs(expit(pb + Z @ pbeta) - expit(rb + Z @ rbeta))))}
            if Zout is not None:
                out["nongating_diagnostic"]["heldout_prob_max_abs_diff"] = float(
                    np.max(np.abs(expit(pb + Zout @ pbeta) - expit(rb + Zout @ rbeta))))
    if r["accepted"] or (r.get("failure") or {}).get("category") != "TIME_BOUND":
        C.write_json(p, out, exclusive=True)
    return out


def final_head(ctx, Zp, y, k, fd):
    const = O.constant_mask(Zp)
    lmax = O.lambda_max(Zp, y, const)
    lam = float(O.TAU[k] * lmax)
    final = {"k": k, "tau": float(O.TAU[k]), "lambda_max": lmax, "lambda": lam, "n_fit": int(len(y)),
             "constant_indices": np.flatnonzero(const).tolist(), "terms": int(Zp.shape[1]), "b0": O.b0_of(y),
             "fit_matrix_role": "final_parent_T"}
    if k == 0 or lmax == 0.0:
        rec, b, beta = alias_record(f"{ctx}::final", Zp, y, lam, const, lmax, k,
                                    "selected_k0" if k == 0 else "lambda_max_zero")
        if not rec["kkt_pass"]:
            return final, None, None, lam, const, {"category": "KKT_FAILED", "identity": "final", "alias": True}
        hp = fd / "alias_head.npy"
        head_sha = C.filehash(hp) if hp.exists() else C.write_npy(hp, np.concatenate([[b], beta]))
        final.update({"kind": "ANALYTIC_ALIAS", "alias": rec, "head_path": C.rel(hp), "head_sha256": head_sha})
    else:
        r = fit_identity(ctx, f"{ctx}::final", fd, Zp, y, lam, const, (O.b0_of(y), np.zeros(Zp.shape[1])),
                         meta={"role": "final", "k": k, "tau": float(O.TAU[k]), "lambda_max": lmax,
                               "warm_start_from": "analytic_intercept_only"})
        if not r["accepted"]:
            return final, None, None, lam, const, r["failure"]
        b, beta = r["b"], r["beta"]
        comp = C.read(fd / "completion.json")
        final.update({"kind": "NEW_FIT", "head_path": C.rel(fd / comp["attempt"] / "head.npy"),
                      "head_sha256": r["receipt"]["outputs"]["head_sha256"], "attempt": comp["attempt"]})
    kk = O.kkt(b, beta, Zp, y, lam, const)
    final.update({"b": b, "n_active": int((beta > 0).sum()), "kkt": kk, "objective": O.objective(b, beta, Zp, y, lam)})
    return final, b, beta, lam, const, None


def run_context(ctx):
    t_all = time.perf_counter()
    e = context_record(ctx)
    cd = C.ctx_dir(ctx)
    result = {"context_id": ctx, "block": e["block"], "lane": e["lane"], "started_utc": C.utc(), "timings": {}}
    if e["blocked"]:
        result.update({"status": "BLOCKED", "reasons": e["blocked"]})
        C.write_json(cd / "context_result.json", result)
        return result
    try:
        panel = SRC.train_panel(e)
        T, cal, y = panel["T"], panel["cal"], panel["y"].astype(np.float64)
        O.check_labels(y)
        for j in range(3):
            O.check_labels(y[cal != j])
        preds = SRC.Predictors()
        Zs = {}
        t0 = time.perf_counter()
        for role in ROLES:
            Z, keys, rec = extraction(ctx, e, role, preds, panel)
            if list(map(str, keys)) != list(map(str, panel["row_key"])):
                raise C.IntegrityError("MEMBERSHIP_MISMATCH: extraction keys differ from training panel keys")
            Zs[role] = Z
        result["timings"]["extraction_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        S_, N_, paths = [], [], {}
        for j in range(3):
            D, V = cal != j, cal == j
            res, fail, info = clone_path(ctx, j, Zs[f"c{j}"][D], y[D], Zs[f"c{j}"][V], y[V], cd / "fits" / f"c{j}")
            if fail is not None:
                result.update({"status": "INCOMPLETE", "failure": fail, "failed_clone": j})
                C.write_json(cd / "context_result.json", result)
                return result
            S_.append(res["sums"])
            N_.append(int(V.sum()))
            paths[j] = res
        result["timings"]["clone_paths_s"] = time.perf_counter() - t0
        sel = S.select_ratio(S_, N_)
        sel.update({"context_id": ctx, "lambda_max_by_clone": [paths[j]["lambda_max"] for j in range(3)],
                    "status_grid": [paths[j]["status"] for j in range(3)], "evaluation_access": False})
        C.write_json(cd / "selection.json", sel)
        k = sel["selected_k"]
        Zp = Zs["parent"]
        t0 = time.perf_counter()
        final, b, beta, lam, const, fail = final_head(ctx, Zp, y, k, cd / "fits" / "final")
        if fail is not None:
            result.update({"status": "INCOMPLETE", "failure": fail, "failed_identity": "final"})
            C.write_json(cd / "context_result.json", result)
            return result
        C.write_json(cd / "final.json", final)
        result["timings"]["final_s"] = time.perf_counter() - t0
        refs = {}
        if ctx in C.config()["timing_contexts"]:
            t0 = time.perf_counter()
            D0, V0 = cal != 0, cal == 0
            c0 = paths[0]
            for kk_ in (16, 32):
                refs[f"c0_k{kk_}"] = reference_slot(ctx, f"c0_k{kk_}", Zs["c0"][D0], y[D0],
                                                    float(O.TAU[kk_] * c0["lambda_max"]), c0["const"],
                                                    c0["heads"][kk_], Zs["c0"][V0], cd)
            refs["final"] = reference_slot(ctx, "final", Zp, y, lam, const, (b, beta), None, cd)
            result["timings"]["references_s"] = time.perf_counter() - t0
        ref_incomplete = [s_ for s_, v in refs.items() if not (cd / "refs" / s_ / "reference.json").exists()]
        result.update({"status": "INCOMPLETE" if ref_incomplete else "COMPLETE", "selected_k": k,
                       "final_kind": final["kind"], "references": refs,
                       "reference_disagreement": any(v.get("disagreement") for v in refs.values())})
        if ref_incomplete:
            result["failure"] = {"category": "REFERENCE_INCOMPLETE", "slots": ref_incomplete}
    except C.TimeBound as exc:
        result.update({"status": "INCOMPLETE", "failure": {"category": "TIME_BOUND", "error": str(exc)}})
    except Exception as exc:
        result.update({"status": "INCOMPLETE", "failure": {"category": "ERROR", "error": f"{type(exc).__name__}: {exc}"[:1500],
                                                           "traceback": traceback.format_exc()[-3000:]}})
    result["timings"]["total_s"] = time.perf_counter() - t_all
    result["finished_utc"] = C.utc()
    C.write_json(cd / "context_result.json", result)
    return result
