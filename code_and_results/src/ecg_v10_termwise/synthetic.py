from __future__ import annotations

import numpy as np

from . import common as C
from . import termwise as W


def _data(rng, n, p, beta_true, b_true=-1.0, scale=1.0):
    Z = rng.normal(0.0, scale, (n, p))
    eta = b_true + Z @ beta_true
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-eta))).astype(np.float64)
    return Z, y


def _ok(name, passed, detail, starts):
    return {"check": name, "passed": bool(passed), "optimizer_starts": int(starts), "detail": detail}


def run() -> dict:
    rng = np.random.default_rng(20261206)
    out = []
    s0 = W.starts_used()

    def used():
        return W.starts_used()

    a = used()
    Z, y = _data(rng, 400, 5, np.array([1.0, 0.6, 0.0, -0.8, 0.3]))
    lm = W.lambda_max(Z, y)
    above = W.fit(Z, y, lm * (1 + 1e-6), "s1", "kkt_threshold_above", force_optimizer=True)
    below = W.fit(Z, y, lm * 0.9, "s1", "kkt_threshold_below", force_optimizer=True)
    ka, kb = W.kkt(above.b, above.beta, Z, y, above.lam), W.kkt(below.b, below.beta, Z, y, below.lam)
    out.append(_ok("lambda_max_kkt_threshold",
                   np.max(above.beta) < 1e-8 and np.max(below.beta) > 1e-6 and ka["max_violation"] < W.KKT_TOL_SYNTHETIC
                   and kb["max_violation"] < W.KKT_TOL_SYNTHETIC and abs(above.b - np.log(y.mean() / (1 - y.mean()))) < 1e-6,
                   {"lambda_max": lm, "max_beta_above": float(np.max(above.beta)),
                    "max_beta_below": float(np.max(below.beta)), "kkt_above": ka, "kkt_below": kb},
                   used() - a))

    a = used()
    h = W.fit(Z, y, lm * 0.05, "s1", "nonnegativity")
    k = W.kkt(h.b, h.beta, Z, y, h.lam)
    out.append(_ok("nonnegativity_and_exact_zero",
                   h.beta.min() >= 0.0 and h.beta[3] == 0.0 and k["max_violation"] < W.KKT_TOL_SYNTHETIC,
                   {"beta": h.beta.tolist(), "negative_association_column_beta": float(h.beta[3]), "kkt": k},
                   used() - a))

    a = used()
    Zc = np.column_stack([Z[:, :3], np.full(len(y), 2.5), Z[:, 0]])
    hc = W.fit(Zc, y, lm * 0.05, "s2", "constant_duplicate")
    h3 = W.fit(Z[:, :3], y, lm * 0.05, "s3", "constant_duplicate_reference")
    obj_c = W.objective(hc.b, hc.beta, Zc, y, hc.lam)
    obj_3 = W.objective(h3.b, h3.beta, Z[:, :3], y, h3.lam)
    kc = W.kkt(hc.b, hc.beta, Zc, y, hc.lam)
    out.append(_ok("constant_and_duplicate_columns",
                   hc.dropped_constant == [3] and hc.beta[3] == 0.0 and abs(obj_c - obj_3) < 1e-9
                   and abs(hc.beta[0] + hc.beta[4] - h3.beta[0]) < 1e-5 and kc["max_violation"] < W.KKT_TOL_SYNTHETIC
                   and abs(W.lambda_max(Zc[:, [0, 1, 2, 4]], y) - W.lambda_max(Z[:, :3], y)) < 1e-15,
                   {"dropped_constant_indices": hc.dropped_constant, "objective_with": obj_c, "objective_without": obj_3,
                    "duplicate_weight_sum": float(hc.beta[0] + hc.beta[4]), "single_weight": float(h3.beta[0]),
                    "note": "duplicate split is not unique; only the sum and objective are identified"},
                   used() - a))

    a = used()
    perm = np.array([4, 2, 0, 3, 1])
    hp = W.fit(Z[:, perm], y, lm * 0.05, "s1p", "permutation")
    out.append(_ok("column_permutation_equivariance",
                   np.max(np.abs(hp.beta - h.beta[perm])) < 1e-6 and abs(hp.b - h.b) < 1e-6
                   and abs(W.lambda_max(Z[:, perm], y) - lm) < 1e-15,
                   {"max_abs_beta_diff": float(np.max(np.abs(hp.beta - h.beta[perm]))),
                    "intercept_diff": float(abs(hp.b - h.b))}, used() - a))

    b_orig = -2.3
    Zt = rng.normal(0, 1, (300, 6))
    native = b_orig + Zt.sum(axis=1)
    unit = W.Head(b_orig, np.ones(6), 0.0, "t")
    recon = float(np.max(np.abs(unit.logit(Zt, "t") - native)))
    fresh_shift = float(np.max(np.abs((b_orig + Zt @ np.ones(6)) - (b_orig + b_orig + Zt @ np.ones(6)))))
    out.append(_ok("parent_intercept_reconstruction",
                   recon <= 1e-12 and abs(fresh_shift - abs(b_orig)) < 1e-12,
                   {"unit_weight_original_intercept_max_abs": recon,
                    "double_counted_intercept_error_if_added_twice": fresh_shift,
                    "rule": "head logit is b + Z beta with fresh b; original intercept is never added again"}, 0))

    a = used()
    Zs = np.concatenate([rng.normal(-2, 0.3, (100, 2)), rng.normal(2, 0.3, (100, 2))])
    ys = np.concatenate([np.zeros(100), np.ones(100)])
    lms = W.lambda_max(Zs, ys)
    hs = W.fit(Zs, ys, lms * W.ratios()[32], "sep", "separation_smallest_ratio")
    ks = W.kkt(hs.b, hs.beta, Zs, ys, hs.lam)
    try:
        W.fit(Zs, np.ones(200), 0.1, "sep", "single_class")
        single = False
    except W.StructuralBlock:
        single = True
    out.append(_ok("separation_finite_and_single_class_rejected",
                   np.all(np.isfinite(hs.beta)) and ks["max_violation"] < W.KKT_TOL_SYNTHETIC and single,
                   {"ratio_min": float(W.ratios()[32]), "beta": hs.beta.tolist(), "kkt": ks,
                    "single_class_raised_structural_block": single}, used() - a))

    a = used()
    Ze = np.column_stack([rng.normal(0, 400, 300), rng.normal(0, 1, 300)])
    ye = (Ze[:, 0] + rng.normal(0, 50, 300) > 0).astype(float)
    he = W.fit(Ze, ye, W.lambda_max(Ze, ye) * 0.01, "ext", "extreme_logits")
    ke = W.kkt(he.b, he.beta, Ze, ye, he.lam)
    loss = W.mean_nll(np.array([800.0, -800.0, 800.0]), np.array([0.0, 1.0, 1.0]))
    out.append(_ok("stable_extreme_logits",
                   np.isfinite(loss) and abs(loss - 1600.0 / 3) < 1e-9 and np.all(np.isfinite(he.beta))
                   and ke["max_violation"] < W.KKT_TOL_SYNTHETIC,
                   {"loss_at_pm800": loss, "kkt": ke}, used() - a))

    a = used()
    Z2, y2 = np.vstack([Z, Z]), np.concatenate([y, y])
    lam = lm * 0.2
    h1 = W.fit(Z, y, lam, "s1", "mean_vs_sum_n")
    h2 = W.fit(Z2, y2, lam, "s1", "mean_vs_sum_2n")
    out.append(_ok("mean_versus_sum_normalization",
                   abs(W.lambda_max(Z2, y2) - lm) < 1e-15 and np.max(np.abs(h1.beta - h2.beta)) < 1e-6
                   and abs(W.lambda_max_sum_normalized(Z2, y2) - 2 * W.lambda_max_sum_normalized(Z, y)) < 1e-9,
                   {"lambda_max_mean_n": lm, "lambda_max_mean_2n": W.lambda_max(Z2, y2),
                    "lambda_max_sum_n": W.lambda_max_sum_normalized(Z, y),
                    "lambda_max_sum_2n": W.lambda_max_sum_normalized(Z2, y2),
                    "max_abs_beta_diff_mean_normalized": float(np.max(np.abs(h1.beta - h2.beta))),
                    "note": "mean-normalized path is invariant to row duplication; sum-normalized threshold doubles"},
                   used() - a))

    a = used()
    Zall, yall = _data(rng, 600, 4, np.array([0.9, 0.4, 0.0, 0.2]))
    fold = np.arange(600) % 3
    ks = [0, 8, 16]

    def folds_for(yv):
        fs = []
        for j in range(3):
            D, V = fold != j, fold == j
            fs.append({"Z_fit": Zall[D] * (1 + 0.01 * j), "y_fit": yv[D], "Z_held": Zall[V] * (1 + 0.01 * j),
                       "y_held": yv[V], "schema": f"clone_c{j}"})
        return fs

    yalt = yall.copy()
    yalt[fold == 0] = 1 - yalt[fold == 0]
    selA = W.select_clone_local(folds_for(yall), ks, "ancestry_original")
    selB_fold0 = W.select_clone_local([folds_for(yalt)[0]], ks, "ancestry_flipped_V0")
    fa, fb = selA["fold_fits"][0], selB_fold0["fold_fits"][0]
    same_path = np.array_equal(fa["lambdas"], fb["lambdas"])
    same_params = all(np.array_equal(x.beta, z.beta) and x.b == z.b for x, z in zip(fa["heads"], fb["heads"]))
    heldA = [W.mean_nll(hh.logit(folds_for(yall)[0]["Z_held"], "clone_c0"), folds_for(yall)[0]["y_held"])
             for hh in fa["heads"]]
    heldB = [W.mean_nll(hh.logit(folds_for(yalt)[0]["Z_held"], "clone_c0"), folds_for(yalt)[0]["y_held"])
             for hh in fb["heads"]]
    out.append(_ok("adversarial_Vj_label_ancestry",
                   same_path and same_params and not np.allclose(heldA, heldB),
                   {"D0_extraction_identical": True, "D0_lambda_path_identical": bool(same_path),
                    "D0_fitted_parameters_identical": bool(same_params), "V0_held_losses_changed":
                    bool(not np.allclose(heldA, heldB)), "ratio_ks": ks,
                    "selected_k_original": selA["selected_k"]}, used() - a))

    try:
        selA["fold_fits"][0]["heads"][1].logit(folds_for(yall)[1]["Z_held"], "clone_c1")
        swap = False
    except W.SchemaMismatch:
        swap = True
    try:
        selA["fold_fits"][0]["heads"][1].logit(np.zeros((5, 3)), "clone_c0")
        width = False
    except W.SchemaMismatch:
        width = True
    out.append(_ok("cross_clone_schema_swap_rejected", swap and width,
                   {"foreign_schema_raised": swap, "wrong_width_raised": width}, 0))

    a = used()
    path_ks = [0, 4, 8, 12, 16, 20, 24, 28, 32]
    lams = W.path_lambdas(Z, y, path_ks)
    l1 = []
    worst = 0.0
    for lam_ in lams[1:]:
        hh = W.fit(Z, y, lam_, "s1", "path_monotone_l1")
        l1.append(float(hh.beta.sum()))
        worst = max(worst, W.kkt(hh.b, hh.beta, Z, y, hh.lam)["max_violation"])
    mono = all(l1[i] <= l1[i + 1] + 1e-7 for i in range(len(l1) - 1))
    out.append(_ok("path_l1_monotone_and_kkt", mono and worst < W.KKT_TOL_SYNTHETIC,
                   {"ks": path_ks, "l1_norms_k4_to_k32": l1, "worst_kkt": worst,
                    "k0_alias": "kkt_intercept_only (no optimizer)"}, used() - a))

    total_here = W.starts_used() - s0
    return {"checks": out, "all_passed": all(c["passed"] for c in out), "optimizer_starts_this_run": total_here,
            "cumulative_synthetic_starts": W.starts_used(), "ceiling": C.MAX_SYNTHETIC_STARTS,
            "clinical_inputs_used": False, "seed": 20261206, "kkt_tolerance": W.KKT_TOL_SYNTHETIC,
            "optimizer": {"method": "scipy.optimize.minimize L-BFGS-B", "options": W.OPTIONS}}
