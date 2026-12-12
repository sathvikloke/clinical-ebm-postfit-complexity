
from __future__ import annotations

import warnings

import numpy as np
from scipy.special import expit, logit
from sklearn.calibration import _SigmoidCalibration
from sklearn.ensemble import HistGradientBoostingClassifier

CLIP = 1e-15
_EBM_VIS_WARNING = "Missing values detected"


def ebm_common(cfg, n_features: int) -> dict:
    e = cfg["ebm"]
    return dict(feature_types=["continuous"] * n_features, max_bins=e["max_bins"],
                max_interaction_bins=e["max_interaction_bins"], learning_rate=e["learning_rate"],
                min_samples_leaf=e["min_samples_leaf"], outer_bags=e["outer_bags"], inner_bags=e["inner_bags"],
                validation_size=e["validation_size"], early_stopping_rounds=e["early_stopping_rounds"],
                greedy_ratio=e["greedy_ratio"], cyclic_progress=e["cyclic_progress"],
                smoothing_rounds=e["smoothing_rounds"], interaction_smoothing_rounds=e["interaction_smoothing_rounds"],
                missing=e["missing"], n_jobs=e["n_jobs"], objective=e["objective"])


def build_ebm(cfg, n_features: int, pairs, max_rounds: int, max_leaves: int, seed: int):
    from interpret.glassbox import ExplainableBoostingClassifier
    inter = [tuple(p) for p in pairs] if pairs else 0
    return ExplainableBoostingClassifier(interactions=inter, max_rounds=int(max_rounds), max_leaves=int(max_leaves),
                                         random_state=int(seed), **ebm_common(cfg, n_features))


def build_hgb(cfg, max_leaf_nodes: int, l2: float, seed: int):
    h = cfg["hgb"]
    return HistGradientBoostingClassifier(max_iter=h["max_iter"], learning_rate=h["learning_rate"],
                                          early_stopping=h["early_stopping"], min_samples_leaf=h["min_samples_leaf"],
                                          max_leaf_nodes=int(max_leaf_nodes), l2_regularization=float(l2),
                                          class_weight=None, random_state=int(seed))


def fit_quiet(model, X, y) -> list:

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        model.fit(X, y)
    out = []
    for item in w:
        msg = str(item.message)
        out.append({"category": item.category.__name__,
                    "message": "EBM_MISSING_VALUE_VISUALISATION_NOTICE" if msg.startswith(_EBM_VIS_WARNING) else msg[:300]})
    return out


def positive_proba(model, X) -> np.ndarray:
    classes = list(model.classes_)
    if classes != [0, 1]:
        raise ValueError(f"unexpected classes {classes}")
    p = model.predict_proba(X)[:, classes.index(1)]
    p = np.asarray(p, dtype=np.float64)
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("non-finite or out-of-range probabilities")
    return p


def ebm_structure(model, n_features: int, pairs) -> dict:
    terms = [tuple(int(v) for v in t) for t in model.term_features_]
    mains = sorted(t for t in terms if len(t) == 1)
    inter = sorted(tuple(sorted(t)) for t in terms if len(t) == 2)
    higher = [t for t in terms if len(t) > 2]
    expect = sorted(tuple(sorted(p)) for p in pairs)
    ok = (mains == [(i,) for i in range(n_features)] and inter == expect and not higher
          and len(set(inter)) == len(inter))
    return {"ok": bool(ok), "n_main": len(mains), "n_pairs": len(inter), "fitted_pairs": inter,
            "n_terms": len(terms)}


def ebm_reconstruct_check(model, X, tol: float = 1e-9) -> float:

    contrib = model.eval_terms(X)
    score = model.intercept_ + contrib.sum(axis=1)
    p = expit(score)
    return float(max(np.max(np.abs(score - model.decision_function(X))), np.max(np.abs(p - positive_proba(model, X)))))


def clipped_logit(p) -> tuple[np.ndarray, int]:
    p = np.asarray(p, dtype=np.float64)
    n_clip = int(((p < CLIP) | (p > 1 - CLIP)).sum())
    return logit(np.clip(p, CLIP, 1 - CLIP)), n_clip


def fit_sigmoid(raw_oof, y) -> dict:
    z, n_clip = clipped_logit(raw_oof)
    cal = _SigmoidCalibration().fit(z, np.asarray(y))
    a, b = float(cal.a_), float(cal.b_)
    formula = expit(-(a * z + b))
    own = cal.predict(z)
    agree = float(np.max(np.abs(formula - own)))
    eff = -a
    return {"a_": a, "b_": b, "effective_slope": eff, "oof_clipped": n_clip, "formula_vs_sklearn_max_abs": agree,
            "orientation_flag": bool(eff <= 0), "degenerate_flag": bool(abs(eff) < 1e-8),
            "formula": "calibrated = expit(-(a_*logit(clip(p,1e-15,1-1e-15)) + b_))"}


def apply_sigmoid(params: dict, raw) -> tuple[np.ndarray, int]:
    z, n_clip = clipped_logit(raw)
    return expit(-(params["a_"] * z + params["b_"])), n_clip
