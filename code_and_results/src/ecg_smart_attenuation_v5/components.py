










from __future__ import annotations

import copy
import hashlib
import io

import numpy as np
from scipy.special import expit

from .core import TOL, BlockedIdentity, IntegrityError

TENSOR_REL = TOL["tensor_relative"]


def pair_terms(model) -> list:

    return [(i, tuple(int(v) for v in t)) for i, t in enumerate(model.term_features_) if len(t) == 2]


def arr_hash(a) -> str:
    a = np.ascontiguousarray(np.asarray(a))
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def purify_tensor(H, W) -> dict:


    H = np.asarray(H, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    if H.ndim != 2 or W.shape != H.shape:
        raise BlockedIdentity(f"pair tensor/weight shape mismatch {H.shape} vs {W.shape}")
    if not np.isfinite(W).all() or (W < 0).any():
        raise BlockedIdentity("bin weights must be finite and nonnegative")
    total = float(W.sum())
    if not (np.isfinite(total) and total > 0):
        raise BlockedIdentity("bin weights must have a positive finite total")
    rs, cs = W.sum(axis=1), W.sum(axis=0)
    A, B = np.flatnonzero(rs > 0), np.flatnonzero(cs > 0)
    u, v = rs[A] / total, cs[B] / total
    Hact = H[np.ix_(A, B)]
    if not np.isfinite(Hact).all():
        raise BlockedIdentity("nonfinite score in active product support")
    a = Hact @ v
    b = u @ Hact
    c = float(u @ Hact @ v)
    Pact = Hact - a[:, None] - b[None, :] + c
    P = np.zeros_like(H, dtype=float)
    P[np.ix_(A, B)] = Pact
    scale = 1.0 + float(np.max(np.abs(Hact))) if Hact.size else 1.0
    bound = TENSOR_REL * scale
    row_purity = float(np.max(np.abs(Pact @ v))) if Pact.size else 0.0
    col_purity = float(np.max(np.abs(u @ Pact))) if Pact.size else 0.0
    recon = float(np.max(np.abs(Hact - (Pact + a[:, None] + b[None, :] - c)))) if Pact.size else 0.0
    Wact = W[np.ix_(A, B)]
    active_mask = np.zeros(H.shape, dtype=bool)
    active_mask[np.ix_(A, B)] = True
    out = {"P": P, "A": A, "B": B, "u": u, "v": v, "a": a, "b": b, "c": c, "Hact": Hact, "Pact": Pact,
           "bound": bound, "row_purity": row_purity, "col_purity": col_purity, "reconstruction": recon,
           "n_active_rows": int(len(A)), "n_active_cols": int(len(B)), "active_cells": int(Hact.size),
           "joint_empty_active_cells": int((Wact == 0).sum()), "total_weight": total,
           "nonfinite_outside_support": int((~np.isfinite(H) & ~active_mask).sum()),
           "unsupported_cells": int((~active_mask).sum()), "shape": list(H.shape)}
    if max(row_purity, col_purity) > bound or recon > bound:
        raise BlockedIdentity(f"purity/reconstruction residual exceeds {bound}: {row_purity},{col_purity},{recon}")
    return out


def reference_purify(Hact, u, v) -> dict:

    from interpret.utils import purify
    Wp = np.outer(u, v)
    pure, impurities, intercept = purify(np.array(Hact, dtype=np.float64), Wp, tolerance=TOL["purify_tolerance"],
                                         is_randomized=False)
    recon = np.array(pure, dtype=np.float64) + float(np.asarray(intercept).sum())
    dims = []
    for key, imp in impurities:
        key = tuple(int(k) for k in key)
        imp = np.asarray(imp, dtype=np.float64)
        dims.append({"dims": list(key), "shape": list(imp.shape)})
        if key == (0,):
            recon = recon + imp[:, None]
        elif key == (1,):
            recon = recon + imp[None, :]
        else:
            raise IntegrityError(f"unexpected impurity dims {key}")
    return {"pure": np.asarray(pure, dtype=np.float64), "impurity_dims": dims,
            "reconstruction": float(np.max(np.abs(recon - Hact))) if Hact.size else 0.0,
            "row_purity": float(np.max(np.abs(np.asarray(pure) @ v))) if Hact.size else 0.0,
            "col_purity": float(np.max(np.abs(u @ np.asarray(pure)))) if Hact.size else 0.0}


def build_sidecar(model) -> tuple[dict, dict]:


    arrays, terms = {}, []
    for ti, axes in pair_terms(model):
        H = np.asarray(model.term_scores_[ti], dtype=np.float64)
        W = np.asarray(model.bin_weights_[ti], dtype=np.float64)
        pr = purify_tensor(H, W)
        ref = reference_purify(pr["Hact"], pr["u"], pr["v"])
        ref_diff = float(np.max(np.abs(ref["pure"] - pr["Pact"]))) if pr["Pact"].size else 0.0
        ok = ref_diff <= pr["bound"] and ref["reconstruction"] <= pr["bound"] and \
            max(ref["row_purity"], ref["col_purity"]) <= pr["bound"]
        if not ok:
            raise BlockedIdentity(f"reference purify disagrees on term {ti}: diff={ref_diff} "
                                  f"recon={ref['reconstruction']}")
        amask = np.zeros(H.shape[0], dtype=bool)
        amask[pr["A"]] = True
        bmask = np.zeros(H.shape[1], dtype=bool)
        bmask[pr["B"]] = True
        arrays[f"H_{ti}"], arrays[f"W_{ti}"], arrays[f"P_{ti}"] = H, W, pr["P"]
        arrays[f"A_{ti}"], arrays[f"B_{ti}"] = amask, bmask
        arrays[f"u_{ti}"], arrays[f"v_{ti}"] = pr["u"], pr["v"]
        terms.append({"term_index": ti, "features": list(axes), "unordered": sorted(axes), "shape": pr["shape"],
                      "H_sha256": arr_hash(H), "W_sha256": arr_hash(W), "P_sha256": arr_hash(pr["P"]),
                      "A_sha256": arr_hash(amask), "B_sha256": arr_hash(bmask), "u_sha256": arr_hash(pr["u"]),
                      "v_sha256": arr_hash(pr["v"]), "n_active_rows": pr["n_active_rows"],
                      "n_active_cols": pr["n_active_cols"], "active_cells": pr["active_cells"],
                      "joint_empty_active_cells": pr["joint_empty_active_cells"], "total_weight": pr["total_weight"],
                      "nonfinite_outside_support": pr["nonfinite_outside_support"],
                      "unsupported_cells": pr["unsupported_cells"], "bound": pr["bound"],
                      "row_purity": pr["row_purity"], "col_purity": pr["col_purity"],
                      "reconstruction": pr["reconstruction"], "reference_pure_max_abs_diff": ref_diff,
                      "reference_reconstruction": ref["reconstruction"],
                      "reference_row_purity": ref["row_purity"], "reference_col_purity": ref["col_purity"],
                      "reference_impurity_dims": ref["impurity_dims"], "reference_ok": bool(ok),
                      "raw_pair_rms_tensor": float(np.sqrt(np.mean(H[np.isfinite(H)] ** 2))) if H.size else 0.0})
    manifest = {"n_pair_terms": len(terms), "terms": terms,
                "options": {"reference": "interpret.utils.purify(Hact, outer(u,v), tolerance=1e-12, "
                                         "is_randomized=False)", "support": "positive marginal fitted bin weights",
                            "extension": "zero outside A x B", "purify_result_flag": "not used"}}
    return arrays, manifest


def sidecar_bytes(arrays: dict) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **{k: arrays[k] for k in sorted(arrays)})
    return buf.getvalue()


def _replaced_copy(model, tensors: dict):
    m = copy.deepcopy(model)
    ts = list(m.term_scores_)
    for ti, T in tensors.items():
        if np.asarray(ts[ti]).shape != np.asarray(T).shape:
            raise IntegrityError("replacement tensor shape differs")
        ts[ti] = np.asarray(T, dtype=np.float64)
    m.term_scores_ = ts
    return m


def evaluators(model, arrays: dict) -> dict:

    pt = pair_terms(model)
    pure = {ti: arrays[f"P_{ti}"] for ti, _ in pt}
    ind = {}
    for ti, _ in pt:
        A, B = arrays[f"A_{ti}"], arrays[f"B_{ti}"]
        ind[ti] = (~(A[:, None] & B[None, :])).astype(np.float64)
    return {"pure": _replaced_copy(model, pure), "support": _replaced_copy(model, ind),
            "pair_cols": [ti for ti, _ in pt]}


def components(model, arrays: dict, X, ev=None) -> dict:

    ev = ev or evaluators(model, arrays)
    cols = ev["pair_cols"]
    terms = model.eval_terms(X)
    z = np.asarray(model.decision_function(X), dtype=np.float64)
    icpt = float(np.asarray(model.intercept_, dtype=float).reshape(-1)[0])
    recon = float(np.max(np.abs(icpt + terms.sum(axis=1) - z))) if len(z) else 0.0
    i_raw = terms[:, cols].sum(axis=1) if cols else np.zeros(len(z))
    pterms = ev["pure"].eval_terms(X)
    main_cols = [i for i in range(terms.shape[1]) if i not in set(cols)]
    copy_main_diff = float(np.max(np.abs(pterms[:, main_cols] - terms[:, main_cols]))) if len(z) else 0.0
    i_pure = pterms[:, cols].sum(axis=1) if cols else np.zeros(len(z))
    sterms = ev["support"].eval_terms(X)
    off = sterms[:, cols] > 0.5 if cols else np.zeros((len(z), 0), dtype=bool)
    p_native = np.asarray(model.predict_proba(X)[:, 1], dtype=np.float64)
    for name, arr in (("z_base", z), ("I_raw", i_raw), ("I_pure", i_pure), ("terms", terms)):
        if not np.isfinite(arr).all():
            raise BlockedIdentity(f"nonfinite evaluated {name}")
    prob_diff = float(np.max(np.abs(expit(z) - p_native))) if len(z) else 0.0
    if recon > TOL["score_reconstruction_abs"]:
        raise BlockedIdentity(f"native score reconstruction {recon} > 1e-9")
    if prob_diff > TOL["alpha_one_probability_abs"]:
        raise BlockedIdentity(f"alpha-one probability vs predict_proba {prob_diff} > 1e-12")
    if copy_main_diff != 0.0:
        raise BlockedIdentity("pure-copy evaluator altered a main-effect column")
    return {"z_base": z, "I_raw": i_raw, "I_pure": i_pure, "off_support_any": off.any(axis=1),
            "off_support_count": off.sum(axis=1).astype(np.int64), "off_support_by_pair": off,
            "raw_pair_terms": terms[:, cols], "pure_pair_terms": pterms[:, cols], "p_native": p_native,
            "score_reconstruction_max_abs": recon, "alpha_one_probability_max_abs": prob_diff}


def profile_score(z_base, I_raw, I_pure, basis: str, alpha: float) -> np.ndarray:

    a = float(alpha)
    if a == 1.0:
        out = np.array(z_base, dtype=np.float64, copy=True)
    elif basis == "RAW":
        out = z_base + (a - 1.0) * I_raw
    elif basis == "PURE":
        out = z_base + (a - 1.0) * I_pure
    else:
        raise ValueError(basis)
    if not np.isfinite(out).all():
        raise BlockedIdentity("nonfinite attenuated score")
    return out


def magnitudes(I, alpha=1.0) -> dict:
    x = float(alpha) * np.asarray(I, dtype=np.float64)
    return {"rms": float(np.sqrt(np.mean(x ** 2))) if x.size else None,
            "mean_abs": float(np.mean(np.abs(x))) if x.size else None}
