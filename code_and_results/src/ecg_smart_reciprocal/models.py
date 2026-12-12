
from __future__ import annotations

import itertools

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .common import SmartError
from .data import FULL_PREDICTORS
from .features import PublishedPreprocessor, ResearchPreprocessor

ARM_ORDER = ("F_LR", "F_RF", "F_HGB", "F_PUBLISHED_RF", "C_LR", "C_GAM", "C_HGB", "R_GAM", "S_A_GAM", "S_B_GAM")
FULL_ARMS = ("F_LR", "F_RF", "F_HGB", "F_PUBLISHED_RF")
PUBLISHED_RF_SEED = 42
RETRY_MAX_ITER = 10000


def arms(cfg) -> list:
    out = [dict(m) for m in cfg["models"]]
    if tuple(m["id"] for m in out) != ARM_ORDER:
        raise SmartError(f"configured arm order {[m['id'] for m in out]} != declared {list(ARM_ORDER)}")
    return out


def arm_columns(cfg, arm) -> list:
    return list(FULL_PREDICTORS) if arm["input"] == "full" else list(cfg["features"]["compact"])


def arm_geometry(cfg, arm):
    name = arm.get("geometry")
    if name is None:
        return None
    g = cfg["features"]["geometries"][name]
    return (tuple(g[0]), tuple(g[1]))


def candidates(cfg, arm) -> list:

    grids = cfg["grids"]
    family = arm["family"]
    if family in ("logistic", "spline_logistic"):
        return [{"C": float(c)} for c in grids["lr"]["C"]]
    if family == "random_forest":
        g = grids["rf"]
        return [{"max_features": mf, "min_samples_leaf": int(msl)}
                for mf, msl in itertools.product(g["max_features"], g["min_samples_leaf"])]
    if family == "hist_gradient_boosting":
        g = grids["hgb"]
        return [{"max_leaf_nodes": int(m), "l2_regularization": float(l2)}
                for m, l2 in itertools.product(g["max_leaf_nodes"], g["l2_regularization"])]
    if family == "published_rf":
        return [{}]
    raise SmartError(f"unknown family {family}")


def build_pipeline(cfg, arm, candidate, seed: int, max_iter: int | None = None) -> Pipeline:

    columns = tuple(arm_columns(cfg, arm))
    family = arm["family"]
    grids = cfg["grids"]
    if family == "logistic":
        pre = ResearchPreprocessor(columns=columns, mode="raw_scaled")
    elif family == "spline_logistic":
        pre = ResearchPreprocessor(columns=columns, mode="spline", geometry=arm_geometry(cfg, arm))
    elif family in ("random_forest", "hist_gradient_boosting"):
        pre = ResearchPreprocessor(columns=columns, mode="raw")
    elif family == "published_rf":
        pre = PublishedPreprocessor(columns=columns)
    else:
        raise SmartError(f"unknown family {family}")

    if family in ("logistic", "spline_logistic"):
        g = grids["lr"]
        if g["penalty"] != "l2" or g["solver"] != "lbfgs" or g["class_weight"] is not None:
            raise SmartError("logistic grid departs from the declared L2/lbfgs/no-class-weight recipe")
        est = LogisticRegression(penalty="l2", C=candidate["C"], solver="lbfgs",
                                 max_iter=int(max_iter or g["max_iter"]), tol=float(g["tol"]), class_weight=None)
    elif family == "random_forest":
        g = grids["rf"]
        est = RandomForestClassifier(n_estimators=int(g["n_estimators"]), criterion=g["criterion"],
                                     class_weight=g["class_weight"], bootstrap=bool(g["bootstrap"]),
                                     max_features=candidate["max_features"],
                                     min_samples_leaf=candidate["min_samples_leaf"], n_jobs=int(g["n_jobs"]),
                                     random_state=int(seed))
    elif family == "hist_gradient_boosting":
        g = grids["hgb"]
        if g["early_stopping"] is not False:
            raise SmartError("HGB early stopping must be disabled")
        est = HistGradientBoostingClassifier(max_iter=int(g["max_iter"]), learning_rate=float(g["learning_rate"]),
                                             early_stopping=False, min_samples_leaf=int(g["min_samples_leaf"]),
                                             max_leaf_nodes=candidate["max_leaf_nodes"],
                                             l2_regularization=candidate["l2_regularization"],
                                             class_weight=g["class_weight"], random_state=int(seed))
    else:
        g = grids["published"]
        est = RandomForestClassifier(n_estimators=int(g["n_estimators"]), criterion=g["criterion"],
                                     class_weight=g["class_weight"], random_state=int(g["random_state"]),
                                     max_features=g["max_features"], min_samples_split=g["min_samples_split"],
                                     min_samples_leaf=g["min_samples_leaf"],
                                     min_impurity_decrease=g["min_impurity_decrease"], bootstrap=bool(g["bootstrap"]),
                                     ccp_alpha=g["ccp_alpha"], max_samples=g["max_samples"],
                                     oob_score=bool(g["oob_score"]), n_jobs=int(g["n_jobs"]))
    return Pipeline([("features", pre), ("model", est)])


def calibration_spec(cfg, arm) -> dict:
    key = "published_calibration" if arm["family"] == "published_rf" else "research_calibration"
    spec = dict(cfg["evaluation"][key])
    spec["context"] = key
    return spec


def build_calibrated(cfg, arm, candidate, seed: int, cal_splits, max_iter: int | None = None):

    spec = calibration_spec(cfg, arm)
    if len(cal_splits) != spec["folds"]:
        raise SmartError(f"{arm['id']}: {len(cal_splits)} calibration splits != declared {spec['folds']}")
    return CalibratedClassifierCV(estimator=build_pipeline(cfg, arm, candidate, seed, max_iter),
                                  method=spec["method"], cv=[(np.asarray(a), np.asarray(b)) for a, b in cal_splits],
                                  ensemble=bool(spec["ensemble"]), n_jobs=1)


def positive_column(estimator) -> int:
    classes = list(getattr(estimator, "classes_"))
    if sorted(classes) != [0, 1]:
        raise SmartError(f"estimator classes_ {classes} are not exactly [0, 1]")
    return classes.index(1)


def predict_positive(estimator, X) -> np.ndarray:
    p = estimator.predict_proba(X)[:, positive_column(estimator)]
    return np.asarray(p, dtype=np.float64)


def fitted_dimensions(calibrated) -> dict:

    dims, names = set(), None
    for cc in calibrated.calibrated_classifiers_:
        pre = cc.estimator.named_steps["features"]
        dims.add(int(pre.n_features_out_))
        names = pre.feature_names()
    if len(dims) != 1:
        raise SmartError(f"inconsistent transformed dims across calibration estimators: {dims}")
    return {"transformed_dim": dims.pop(), "feature_names": names}


def all_missing_logs(calibrated) -> list:
    out = []
    for cc in calibrated.calibrated_classifiers_:
        out.extend(getattr(cc.estimator.named_steps["features"], "all_missing_columns_", []))
    return sorted(set(out))


def knot_rules(calibrated) -> dict:
    counts = {}
    for cc in calibrated.calibrated_classifiers_:
        for rule in getattr(cc.estimator.named_steps["features"], "knot_rules_", []):
            counts[rule] = counts.get(rule, 0) + 1
    return counts
