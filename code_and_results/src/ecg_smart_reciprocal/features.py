




from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import SplineTransformer, StandardScaler

PREFIXES = ("st80", "tamp")
TERM_NAMES = ("st80_forward", "st80_reverse", "tamp_forward", "tamp_reverse")
SPLINE_N_KNOTS = 4
SPLINE_DEGREE = 2
SPLINE_WIDTH = SPLINE_N_KNOTS + SPLINE_DEGREE - 1 - 1


def reciprocal_terms(X, columns, geometry) -> np.ndarray:







    X = np.asarray(X, dtype=np.float64)
    index = {c: i for i, c in enumerate(columns)}
    (g1a, g1b), (g2a, g2b) = geometry
    out = np.zeros((X.shape[0], 4), dtype=np.float64)
    for k, prefix in enumerate(PREFIXES):
        cols = [index[f"{prefix}_{lead}"] for lead in (g1a, g1b, g2a, g2b)]
        block = X[:, cols]
        ok = ~np.isnan(block).any(axis=1)
        a = 0.5 * (block[:, 0] + block[:, 1])
        b = 0.5 * (block[:, 2] + block[:, 3])
        fwd = np.minimum(np.maximum(a, 0.0), np.maximum(-b, 0.0))
        rev = np.minimum(np.maximum(b, 0.0), np.maximum(-a, 0.0))
        out[:, 2 * k] = np.where(ok, fwd, 0.0)
        out[:, 2 * k + 1] = np.where(ok, rev, 0.0)
    return out


def spline_knots(x: np.ndarray):

    x = np.asarray(x, dtype=np.float64)
    if np.unique(x).size < 2:
        return None, "constant_zero_block"
    knots = np.percentile(x, np.linspace(0, 100, SPLINE_N_KNOTS))
    if np.unique(knots).size < SPLINE_N_KNOTS:
        return np.linspace(x.min(), x.max(), SPLINE_N_KNOTS).reshape(-1, 1), "equally_spaced_fallback"
    return knots.reshape(-1, 1), "quantile"


class ResearchPreprocessor(BaseEstimator, TransformerMixin):








    def __init__(self, columns=(), mode="raw_scaled", geometry=None):
        self.columns = columns
        self.mode = mode
        self.geometry = geometry

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        if X.shape[1] != len(self.columns):
            raise ValueError("column count mismatch")
        if self.mode not in ("raw_scaled", "raw", "spline"):
            raise ValueError(f"unknown mode {self.mode}")
        miss = np.isnan(X)
        all_missing = miss.all(axis=0)
        with np.errstate(all="ignore"):
            med = np.nanmedian(np.where(all_missing[None, :], 0.0, X), axis=0)
        self.medians_ = np.where(all_missing, 0.0, med)
        self.all_missing_columns_ = [self.columns[j] for j in np.flatnonzero(all_missing)]
        imputed = np.where(miss, self.medians_[None, :], X)
        if self.mode == "raw_scaled":
            self.scaler_ = StandardScaler().fit(imputed)
        elif self.mode == "spline":
            self.splines_, self.knot_rules_ = [], []
            for j in range(X.shape[1]):
                knots, rule = spline_knots(imputed[:, j])
                self.knot_rules_.append(rule)
                if knots is None:
                    self.splines_.append(None)
                else:
                    st = SplineTransformer(n_knots=SPLINE_N_KNOTS, degree=SPLINE_DEGREE, knots=knots,
                                           include_bias=False, extrapolation="linear")
                    self.splines_.append(st.fit(imputed[:, [j]]))
            self.scaler_ = StandardScaler().fit(self._basis(imputed))
        if self.geometry is not None:
            self.term_scaler_ = StandardScaler().fit(reciprocal_terms(X, self.columns, self.geometry))
        self.n_features_in_ = X.shape[1]
        self.n_features_out_ = self._transform(X).shape[1]
        return self

    def _basis(self, imputed):
        blocks = []
        for j, st in enumerate(self.splines_):
            if st is None:
                blocks.append(np.zeros((imputed.shape[0], SPLINE_WIDTH)))
            else:
                b = st.transform(imputed[:, [j]])
                if b.shape[1] != SPLINE_WIDTH:
                    raise ValueError(f"unexpected spline width {b.shape[1]}")
                blocks.append(b)
        return np.hstack(blocks)

    def _transform(self, X):
        miss = np.isnan(X)
        imputed = np.where(miss, self.medians_[None, :], X)
        if self.mode == "raw_scaled":
            main = self.scaler_.transform(imputed)
        elif self.mode == "raw":
            main = imputed
        else:
            main = self.scaler_.transform(self._basis(imputed))
        parts = [main, miss.astype(np.float64)]
        if self.geometry is not None:
            parts.append(self.term_scaler_.transform(reciprocal_terms(X, self.columns, self.geometry)))
        return np.hstack(parts)

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("column count mismatch")
        return self._transform(X)

    def feature_names(self):
        names = []
        if self.mode == "spline":
            names += [f"{c}__bs{k}" for c in self.columns for k in range(SPLINE_WIDTH)]
        else:
            names += list(self.columns)
        names += [f"{c}__missing" for c in self.columns]
        if self.geometry is not None:
            names += list(TERM_NAMES)
        return names


def training_mode(x: np.ndarray) -> float:

    x = x[~np.isnan(x)]
    if x.size == 0:
        return np.nan
    values, counts = np.unique(x, return_counts=True)
    return float(values[np.argmax(counts)])


class PublishedPreprocessor(BaseEstimator, TransformerMixin):




    def __init__(self, columns=()):
        self.columns = columns

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        modes = np.array([training_mode(X[:, j]) for j in range(X.shape[1])])
        all_missing = np.isnan(modes)
        self.modes_ = np.where(all_missing, 0.0, modes)
        self.all_missing_columns_ = [self.columns[j] for j in np.flatnonzero(all_missing)]
        self.scaler_ = StandardScaler().fit(np.where(np.isnan(X), self.modes_[None, :], X))
        self.n_features_in_ = X.shape[1]
        self.n_features_out_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        return self.scaler_.transform(np.where(np.isnan(X), self.modes_[None, :], X))

    def feature_names(self):
        return list(self.columns)
