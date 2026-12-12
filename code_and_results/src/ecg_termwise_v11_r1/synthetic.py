from __future__ import annotations

import time
import traceback

import numpy as np

from ecg_termwise_v11 import common as VC
from ecg_termwise_v11 import fit as VF
from ecg_termwise_v11 import synthetic as VS

from . import base as B
from . import tnc as T

_real_tnc = T.solve
_CASE = ["none"]


def counted_tnc(*a, **k):
    B.reserve_synthetic(_CASE[0], "TNC")
    return _real_tnc(*a, **k)


def counted_lbfgsb(method, *a, **k):
    B.reserve_synthetic(_CASE[0], method)
    return VS._real_solve(method, *a, **k)


def cfg(maxfun1=100000):
    c = B.config()["reference_solver"]
    c = dict(c)
    c["maxfun_by_attempt"] = {"1": maxfun1, "2": 200000}
    return c


def design(n, q, seed, sep=1.0, imbalance=0.5):
    r = np.random.default_rng(seed)
    Z = r.normal(size=(n, q))
    w = r.normal(size=q) * sep
    p = 1 / (1 + np.exp(-(Z @ w + np.log(imbalance / (1 - imbalance)))))
    y = (r.random(n) < p).astype(np.float64)
    if y.min() == y.max():
        y[0] = 1.0 - y[0]
    return Z, y


def lmax(Z, y, const):
    r = y - y.mean()
    c = Z[:, ~const].T @ r / len(y)
    return float(max(0.0, c.max())) if c.size else 0.0


def tnc_fit(Z, y, lam, const, c=None, attempt=1, stop_at=None):
    x0 = np.concatenate([[T.intercept_start(y)], np.zeros(int((~const).sum()))])
    b, beta, cp, info, secs, intr = counted_tnc(Z, y, lam, const, x0, c or cfg(), attempt,
                                                stop_at or time.time() + 600)
    j0 = T.value(x0[0], np.zeros(Z.shape[1]), Z, y, lam)
    return b, beta, cp, info, intr, j0


def lbfgsb_ref(Z, y, lam, const):
    r = counted_lbfgsb("L-BFGS-B", Z, y, lam, const, T.intercept_start(y), np.zeros(Z.shape[1]), 20000,
                       time.time() + 600)
    return r["b"], r["beta"], r["accepted"]


def case_bound_optimum():
    Z, y = design(80, 6, 1)
    const = T.const_columns(Z)
    lam = 1.5 * lmax(Z, y, const)
    b, beta, cp, info, intr, j0 = tnc_fit(Z, y, lam, const)
    g = T.gates(b, beta, Z, y, lam, const, j0, j0)
    assert g["passes"], g
    assert np.all(beta == 0.0) and abs(b - T.intercept_start(y)) < 1e-9
    return {"exact_zero_slopes": True, "kkt": g["certificate"]["max_violation"], "tnc_status": info["status"]}


def case_interior_agreement():
    Z, y = design(120, 8, 2)
    const = T.const_columns(Z)
    lam = 0.05 * lmax(Z, y, const)
    pb, pbeta, ok = lbfgsb_ref(Z, y, lam, const)
    assert ok
    jp = T.value(pb, pbeta, Z, y, lam)
    b, beta, cp, info, intr, j0 = tnc_fit(Z, y, lam, const)
    g = T.gates(b, beta, Z, y, lam, const, j0, jp)
    assert g["passes"], g
    return {"kkt": g["certificate"]["max_violation"], "objective_abs_diff": g["objective_abs_diff"],
            "n_positive": g["certificate"]["n_positive"], "n_exact_zero": int((beta == 0).sum())}


def case_constants():
    Z, y = design(90, 6, 3)
    Z[:, 2] = 3.0
    Z[:, 4] = 0.0
    const = T.const_columns(Z)
    assert const.tolist() == [False, False, True, False, True, False]
    lam = 0.1 * lmax(Z, y, const)
    b, beta, cp, info, intr, j0 = tnc_fit(Z, y, lam, const)
    g = T.gates(b, beta, Z, y, lam, const, j0, T.value(b, beta, Z, y, lam))
    assert g["passes"], g
    assert beta[2] == 0.0 and beta[4] == 0.0
    return {"constants_exact_zero": True, "kkt": g["certificate"]["max_violation"]}


def case_duplicate_pn():
    Z, y = design(20, 15, 4)
    Z = np.hstack([Z, Z[:, :10]])
    const = T.const_columns(Z)
    lam = 0.2 * lmax(Z, y, const)
    pb, pbeta, ok = lbfgsb_ref(Z, y, lam, const)
    jp = T.value(pb, pbeta, Z, y, lam)
    b, beta, cp, info, intr, j0 = tnc_fit(Z, y, lam, const)
    g = T.gates(b, beta, Z, y, lam, const, j0, jp)
    assert g["passes"], g
    return {"p": Z.shape[1], "n": Z.shape[0], "kkt": g["certificate"]["max_violation"],
            "objective_abs_diff": g["objective_abs_diff"], "primary_accepted": ok}


def case_hard_label_extremes():
    Z, y = design(150, 7, 5, sep=3.0, imbalance=0.03)
    Z[:, 0] *= 40.0
    const = T.const_columns(Z)
    lam = 0.02 * lmax(Z, y, const)
    b, beta, cp, info, intr, j0 = tnc_fit(Z, y, lam, const)
    g = T.gates(b, beta, Z, y, lam, const, j0, T.value(b, beta, Z, y, lam))
    return {"n_positive_labels": int(y.sum()), "passes": g["passes"], "failure": g["failure_category"],
            "kkt": g["certificate"]["max_violation"], "finite": g["certificate"]["finite"],
            "tnc_status": info["status"], "message": info["message"]}


def case_deadline_and_retry():
    Z, y = design(200, 30, 6)
    const = T.const_columns(Z)
    lam = 0.01 * lmax(Z, y, const)
    b, beta, cp, info, intr, j0 = tnc_fit(Z, y, lam, const, stop_at=time.time() - 1)
    assert intr and info["status"] == 99
    assert cp is not None and np.array_equal(cp[1:], np.zeros(Z.shape[1])) and cp[0] == T.intercept_start(y)
    b1, beta1, cp1, info1, intr1, _ = tnc_fit(Z, y, lam, const, c=cfg(maxfun1=8))
    g1 = T.gates(b1, beta1, Z, y, lam, const, j0, j0)
    assert not intr1 and cp1 is not None
    x2 = T.pack(cp1[0], cp1[1:], const)
    B.reserve_synthetic(_CASE[0], "TNC")
    b2, beta2, cp2, info2, secs, intr2 = _real_tnc(Z, y, lam, const, x2, cfg(), 2, time.time() + 600)
    j2 = T.value(cp1[0], cp1[1:], Z, y, lam)
    g2 = T.gates(b2, beta2, Z, y, lam, const, j2, T.value(b2, beta2, Z, y, lam))
    assert g2["passes"], g2
    return {"deadline_interrupt_status": info["status"], "attempt1_maxfun8_failure": g1["failure_category"],
            "attempt1_success_flag": info1["success_flag"], "attempt2_from_checkpoint_passes": True,
            "attempt2_maxfun": info2["options"]["maxfun"]}


def case_ancestry_rerun_original_code():
    f0 = B.read(B.V11 / "freeze/F0.json")
    want = f0.get("code_sha256") or {}
    have = VC.code_hashes()
    mism = sorted(k for k in have if k in want and want[k] != have[k])
    if mism:
        raise AssertionError(f"original producer code differs from F0: {mism}")
    saved = VC.SYN_LEDGER, VS.counted_solve
    VC.SYN_LEDGER = B.RECEIPTS / "ancestry_original_ledger_unused.jsonl"
    VS.counted_solve = counted_lbfgsb
    try:
        with VS.sandbox("ancestry_mutation_decreasing_path") as tmp:
            VF.solve = counted_lbfgsb
            res = VS.case_ancestry_mutation(tmp)
    finally:
        VC.SYN_LEDGER, VS.counted_solve = saved
        VF.solve = VS._real_solve
    return {**res, "original_producer_code_matches_F0": True, "original_code_hashes_checked": len(have),
            "note": "dated amendment evidence; not a rerun before the original F0"}


CASES = [("tnc_bound_optimum_exact_zero", case_bound_optimum),
         ("tnc_interior_agreement_vs_lbfgsb", case_interior_agreement),
         ("tnc_exact_constants", case_constants),
         ("tnc_duplicate_columns_p_gt_n", case_duplicate_pn),
         ("tnc_hard_label_extremes", case_hard_label_extremes),
         ("tnc_deadline_and_checkpoint_retry", case_deadline_and_retry),
         ("ancestry_mutation_decreasing_path_original_code", case_ancestry_rerun_original_code)]


def run(only=None, run_no=1):
    p = B.RECEIPTS / ("synthetic_results.json" if run_no == 1 else f"synthetic_results_{run_no}.json")
    if p.exists():
        raise B.IntegrityError("synthetic results exist")
    before = B.synthetic_starts()
    out = []
    for name, fn in CASES:
        if only is not None and name not in only:
            continue
        _CASE[0] = name
        s0, t0 = B.synthetic_starts(), time.perf_counter()
        try:
            out.append({"case": name, "status": "PASS", "detail": fn(), "starts": B.synthetic_starts() - s0,
                        "seconds": time.perf_counter() - t0})
        except Exception as exc:
            out.append({"case": name, "status": "FAIL", "error": f"{type(exc).__name__}: {exc}"[:1500],
                        "traceback": traceback.format_exc()[-2500:], "starts": B.synthetic_starts() - s0})
    res = {"utc": B.utc(), "cases": out, "passed": sum(c["status"] == "PASS" for c in out),
           "failed": sum(c["status"] == "FAIL" for c in out), "synthetic_starts_this_run": B.synthetic_starts() - before,
           "synthetic_starts_total_amendment": B.synthetic_starts(),
           "ceiling": B.config()["counts"]["max_synthetic_optimizer_starts"],
           "original_v11_synthetic_record": "86/100, unchanged and separately counted", "clinical_arrays_used": False,
           "code_sha256": B.code_hashes()}
    B.write_json(p, res, exclusive=True)
    return res
