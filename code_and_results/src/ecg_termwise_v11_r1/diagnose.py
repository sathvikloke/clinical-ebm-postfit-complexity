from __future__ import annotations

import numpy as np
from scipy.special import expit

from ecg_termwise_v11 import sources as SRC

from . import base as B
from . import inputs as I
from . import tnc as T


def slot(ctx, s, panel):
    d = I.slot_inputs(ctx, s, panel)
    Z, y, lam = d["Z"], d["y"], d["lambda"]
    const = T.const_columns(Z)
    rec_const = sorted(d["constant_indices_recorded"])
    pb, pbeta = d["primary"]
    jp = T.value(pb, pbeta, Z, y, lam)
    out = {"context_id": ctx, "slot": s, "lambda": lam, "n_fit": d["n_fit"], "terms": int(Z.shape[1]),
           "constant_mask_matches_record": np.flatnonzero(const).tolist() == rec_const,
           "primary": {"head_sha256": d["primary_binding"]["sha256"], "objective": jp,
                       "objective_recorded": d["primary_binding"]["objective_recorded"],
                       "certificate": T.certificate(pb, pbeta, Z, y, lam, const)}}
    atts, ref, refh = I.failed_slsqp(ctx, s)
    out["original_reference_json_sha256"] = refh
    out["attempts"] = []
    for a in atts:
        b, beta = a["b"], a["beta"]
        cert = T.certificate(b, beta, Z, y, lam, const)
        J = T.value(b, beta, Z, y, lam)
        free = ~const
        tiny = free & (beta > 0) & (beta <= 1e-12)
        gb, g = T.grad(b, beta, Z, y, lam)
        rest = free & ~tiny
        ex = max(abs(gb), float(np.max(np.abs(g[rest & (beta > 0)]))) if (rest & (beta > 0)).any() else 0.0,
                 float(np.max(np.maximum(0.0, -g[rest & (beta == 0)]))) if (rest & (beta == 0)).any() else 0.0)
        r = a["receipt"]
        out["attempts"].append({
            "attempt": a["attempt"], "head_sha256": a["head_sha256"], "receipt_sha256": a["receipt_sha256"],
            "solver_status": r["outputs"]["solver"]["status"], "solver_message": r["outputs"]["solver"]["message"],
            "solver_success_flag": r["outputs"]["solver"]["success_flag"], "nit": r["outputs"]["solver"]["nit"],
            "nfev": r["outputs"]["solver"]["nfev"], "recorded_failure": r["failure_category"],
            "recorded_kkt": r["outputs"]["kkt"]["max_violation"], "recomputed_certificate": cert,
            "recomputed_kkt_matches_recorded": abs(cert["max_violation"] - r["outputs"]["kkt"]["max_violation"])
            <= 1e-12 * max(1.0, cert["max_violation"]),
            "mathematical_acceptance": bool(cert["feasible"] and cert["constants_zero"] and cert["max_violation"] <= T.KKT_MAX),
            "objective": J, "objective_abs_diff_vs_primary": abs(J - jp), "objective_above_primary": J > jp,
            "objective_gap_exceeds_1e-8": abs(J - jp) > T.OBJ_AGREE,
            "diagnostic_not_a_gate": {"n_positive_le_1e-12": int(tiny.sum()),
                                      "max_positive_le_1e-12": float(beta[tiny].max()) if tiny.any() else 0.0,
                                      "primary_coef_at_those_max": float(pbeta[tiny].max()) if tiny.any() else 0.0,
                                      "kkt_excluding_those": ex, "still_above_1e-7": ex > T.KKT_MAX},
            "train_prob_max_abs_diff": float(np.max(np.abs(expit(pb + Z @ pbeta) - expit(b + Z @ beta))))})
    out["attempt2_bitwise_equals_attempt1"] = bool(
        atts[0]["b"] == atts[1]["b"] and np.array_equal(atts[0]["beta"], atts[1]["beta"]))
    return out


def run():
    ctxs = B.config()["timing_contexts"]
    seal = I.original_seal()
    res = []
    for ctx in ctxs:
        panel = SRC.train_panel(I.context_record(ctx))
        for s in B.config()["slots"]:
            res.append(slot(ctx, s, panel))
    a2 = [r["attempts"][1] for r in res]
    summ = {"slots": len(res),
            "all_attempts_finite_feasible_constants_zero": all(
                a["recomputed_certificate"]["finite"] and a["recomputed_certificate"]["feasible"]
                and a["recomputed_certificate"]["constants_zero"] for r in res for a in r["attempts"]),
            "attempts_mathematically_accepted": sum(a["mathematical_acceptance"] for r in res for a in r["attempts"]),
            "attempt2_bitwise_equal_attempt1": sum(r["attempt2_bitwise_equals_attempt1"] for r in res),
            "attempt2_nit_eq_1": sum(a["nit"] == 1 for a in a2),
            "solver_success_flag_true_attempts": sum(a["solver_success_flag"] for r in res for a in r["attempts"]),
            "recomputed_kkt_matches_recorded_all": all(a["recomputed_kkt_matches_recorded"] for r in res for a in r["attempts"]),
            "kkt_range_attempt2": [min(a["recomputed_certificate"]["max_violation"] for a in a2),
                                   max(a["recomputed_certificate"]["max_violation"] for a in a2)],
            "tiny_positive_total_attempt2": sum(a["diagnostic_not_a_gate"]["n_positive_le_1e-12"] for a in a2),
            "still_above_1e-7_excluding_tiny_attempt2": sum(a["diagnostic_not_a_gate"]["still_above_1e-7"] for a in a2),
            "objective_gap_gt_1e-8_attempt2": sorted(f"{r['context_id']}::{r['slot']}" for r in res
                                                     if r["attempts"][1]["objective_gap_exceeds_1e-8"]),
            "all_reference_objectives_above_primary": all(a["objective_above_primary"] for a in a2),
            "objective_gap_range_attempt2": [min(a["objective_abs_diff_vs_primary"] for a in a2),
                                             max(a["objective_abs_diff_vs_primary"] for a in a2)],
            "primary_kkt_max": max(r["primary"]["certificate"]["max_violation"] for r in res),
            "primary_objective_recorded_max_abs_diff": max(abs(r["primary"]["objective"] - r["primary"]["objective_recorded"]) for r in res),
            "constant_masks_match": all(r["constant_mask_matches_record"] for r in res)}
    summ["n_objective_gap_gt_1e-8_attempt2"] = len(summ["objective_gap_gt_1e-8_attempt2"])
    out = {"record_version": B.RECORD_VERSION, "kind": "diagnosis_replay", "utc": B.utc(), "optimizer_calls": 0,
           "original_seal": {k: seal[k] for k in ("generation", "index", "F2", "completion")},
           "summary": summ, "slots": res}
    h = B.write_json(B.RECEIPTS / "diagnosis_replay.json", out, exclusive=True)
    return summ, h
