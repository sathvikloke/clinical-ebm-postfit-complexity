from __future__ import annotations

import time
import traceback

import numpy as np
from scipy.special import expit

from ecg_termwise_v11 import sources as SRC

from . import base as B
from . import inputs as I
from . import tnc as T


def f0r1_sha():
    return B.filehash(B.FREEZE / "F0_R1.json")


def identity(ctx, slot):
    return f"{B.NAMESPACE}::{ctx}::ref::{slot}"


def _compare(pb, pbeta, rb, rbeta, Z, Zv):
    ap, ar = pbeta > 0, rbeta > 0
    out = {"coef_max_abs_diff": float(np.max(np.abs(pbeta - rbeta))) if pbeta.size else 0.0,
           "intercept_abs_diff": abs(pb - rb), "n_active_primary": int(ap.sum()), "n_active_reference": int(ar.sum()),
           "active_overlap": int((ap & ar).sum()), "active_symmetric_difference": int((ap ^ ar).sum()),
           "train_prob_max_abs_diff": float(np.max(np.abs(expit(pb + Z @ pbeta) - expit(rb + Z @ rbeta))))}
    if Zv is not None:
        out["v0_prob_max_abs_diff"] = float(np.max(np.abs(expit(pb + Zv @ pbeta) - expit(rb + Zv @ rbeta))))
    return out


def run_slot(ctx, slot, panel, stop_at):
    d = B.ref_dir(ctx, slot)
    if (d / "reference.json").exists():
        return B.read(d / "reference.json")
    cfg = B.config()["reference_solver"]
    inp = I.slot_inputs(ctx, slot, panel)
    Z, y, lam, Zv = inp["Z"], inp["y"], inp["lambda"], inp["Zv"]
    const = T.const_columns(Z)
    if np.flatnonzero(const).tolist() != sorted(inp["constant_indices_recorded"]):
        raise B.IntegrityError(f"{ctx} {slot} constant mask differs from original record")
    pb, pbeta = inp["primary"]
    jp = T.value(pb, pbeta, Z, y, lam)
    b0 = T.intercept_start(y)
    x_an = np.concatenate([[b0], np.zeros(int((~const).sum()))])
    begin, begin_kind = x_an, "analytic"
    ident = identity(ctx, slot)
    prev = sorted(d.glob("attempt_*"), key=lambda p: int(p.name.split("_")[1])) if d.exists() else []
    for a in prev:
        r0 = B.read(a / "receipt.json") if (a / "receipt.json").exists() else None
        if r0 is None:
            continue
        if r0["status"] == "ACCEPTED":
            raise B.IntegrityError(f"{ident} accepted attempt without reference.json; manual review required")
        if a.name == "attempt_1" and (a / "checkpoint.npy").exists():
            cp = np.load(a / "checkpoint.npy", allow_pickle=False)
            begin, begin_kind = T.pack(cp[0], cp[1:], const), "attempt_1_checkpoint"
    attempts, final = [], None
    while True:
        started = B.utc()
        try:
            n = B.reserve("optimizer_start", ident, d, method="TNC")
        except B.BudgetError as exc:
            final = {"category": "ATTEMPT_BOUND", "error": str(exc)}
            break
        except B.TimeBound as exc:
            final = {"category": "TIME_BOUND", "error": str(exc)}
            break
        ad = d / f"attempt_{n}"
        j_start = T.value(begin[0], _expand(begin, const), Z, y, lam)
        b, beta, cp, info, secs, intr = T.solve(Z, y, lam, const, begin, cfg, n, stop_at)
        g = T.gates(b, beta, Z, y, lam, const, j_start, jp)
        cat = "TIME_BOUND" if intr else g["failure_category"]
        ok = (not intr) and g["passes"]
        hh = B.write_npy(ad / "head.npy", np.concatenate([[b], beta]))
        ch = B.write_npy(ad / "checkpoint.npy", cp) if cp is not None else None
        out = {"b": b, "head_sha256": hh, "checkpoint_sha256": ch, "start_kind": begin_kind,
               "start_sha256": B.digest(begin.tolist()), "lambda": lam, "seconds": secs, "solver": info,
               "interrupted": intr, **g}
        rec = B.envelope(ident, "reference_attempt", n, started, "ACCEPTED" if ok else "FAILED",
                         failure=None if ok else cat, f0=f0r1_sha(), outputs=out, context_id=ctx, slot=slot)
        B.write_json(ad / "receipt.json", rec, exclusive=True)
        B.finish("optimizer_start", ident, n, "ACCEPTED" if ok else "FAILED", failure=None if ok else cat,
                 seconds=secs, nfev=info["nfev"], tnc_status=info["status"])
        attempts.append({"attempt": n, "status": rec["status"], "failure_category": rec["failure_category"],
                         "receipt_sha256": B.filehash(ad / "receipt.json"), "head_sha256": hh})
        if ok:
            final = {"accepted_attempt": n, "b": b, "beta": beta, "gates": g, "head_path": B.rel(ad / "head.npy"),
                     "head_sha256": hh}
            break
        if intr or n >= 2:
            final = {"category": cat, "attempts": n, "last": (b, beta, g)}
            break
        if cp is not None:
            begin, begin_kind = T.pack(cp[0], cp[1:], const), "attempt_1_checkpoint"
        else:
            begin, begin_kind = x_an, "analytic"
    res = {"record_version": B.RECORD_VERSION, "identity_id": ident, "context_id": ctx, "slot": slot,
           "k": inp["k"], "lambda": lam, "fit_rows": inp["fit_rows"], "n_fit": inp["n_fit"],
           "fit_rows_digest": inp["fit_rows_digest"], "fit_matrix_path": inp["matrix"]["path"],
           "fit_matrix_sha256": inp["matrix"]["sha256"], "train_inputs_sha256": inp["train_inputs_sha256"],
           "constant_indices": np.flatnonzero(const).tolist(), "primary_head_path": inp["primary_binding"]["path"],
           "primary_head_sha256": inp["primary_binding"]["sha256"], "objective_primary": jp,
           "primary_certificate": T.certificate(pb, pbeta, Z, y, lam, const), "attempts": attempts,
           "f0_r1_sha256": f0r1_sha(), "utc": B.utc()}
    if "accepted_attempt" in final:
        g = final["gates"]
        res.update({"accepted": True, "passes": True, "accepted_attempt": final["accepted_attempt"],
                    "head_path": final["head_path"], "head_sha256": final["head_sha256"],
                    "objective_reference": g["objective"], "objective_abs_diff": g["objective_abs_diff"],
                    "objective_agree": g["objective_agree"], "objective_start": g["objective_start"],
                    "certificate": g["certificate"], "primary_optimality_flag": g["primary_optimality_flag"],
                    **_compare(pb, pbeta, final["b"], final["beta"], Z, Zv)})
        res["implementation_dependence"] = bool(res.get("v0_prob_max_abs_diff", 0.0) > T.PROB_DEP)
    else:
        res.update({"accepted": False, "passes": False, "failure_category": final["category"]})
        if "last" in final:
            b, beta, g = final["last"]
            res["failed_last_iterate_not_a_gate"] = {
                "objective_reference": g["objective"], "objective_abs_diff": g["objective_abs_diff"],
                "certificate": g["certificate"], "gate_failure": g["failure_category"],
                **(_compare(pb, pbeta, b, beta, Z, Zv) if g["certificate"].get("finite") else {})}
        res["implementation_dependence"] = None
    if res.get("failure_category") == "TIME_BOUND" and not res["attempts"]:
        return res
    B.write_json(d / "reference.json", res, exclusive=True)
    return res


def _expand(x, const):
    beta = np.zeros(const.size)
    beta[~const] = x[1:]
    return beta


def run_context(ctx):
    stop_at = B.scientific_deadline()
    t0 = time.perf_counter()
    out = {"context_id": ctx, "slots": {}}
    try:
        panel = SRC.train_panel(I.context_record(ctx))
        for s in B.config()["slots"]:
            try:
                r = run_slot(ctx, s, panel, stop_at)
                out["slots"][s] = {"passes": r["passes"], "failure_category": r.get("failure_category")}
            except Exception as exc:
                out["slots"][s] = {"passes": False, "failure_category": "ERROR",
                                   "error": f"{type(exc).__name__}: {exc}"[:1500],
                                   "traceback": traceback.format_exc()[-3000:]}
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"[:1500]
    out["seconds"] = time.perf_counter() - t0
    B.event("context_refs_done", context=ctx, slots=out["slots"], seconds=out["seconds"])
    return out
