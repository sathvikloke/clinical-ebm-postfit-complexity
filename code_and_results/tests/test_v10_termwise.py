import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecg_v10_termwise import common as C
from ecg_v10_termwise import extract as E
from ecg_v10_termwise import termwise as W


class MockEBM:
    def __init__(self, k=5, p=3, seed=0):
        rng = np.random.default_rng(seed)
        self.term_features_ = [(j,) for j in range(p)] + [(0, 1), (1, 2)][: k - p]
        self.intercept_ = np.array([-1.7])
        self.W = rng.normal(size=(p, k))
        self.n_features_in_ = p
        self.calls = {"eval_terms": 0, "decision_function": 0}

    def eval_terms(self, X):
        self.calls["eval_terms"] += 1
        return np.tanh(X @ self.W)

    def decision_function(self, X):
        self.calls["decision_function"] += 1
        return self.intercept_[0] + np.tanh(X @ self.W).sum(axis=1)


def test_traverse_chunks_and_reconstruction():
    X = np.random.default_rng(1).normal(size=(5000, 3))
    m = MockEBM()
    b, Z, logit, chunks, _, _ = E.traverse(m, X)
    assert chunks == 3 and m.calls == {"eval_terms": 3, "decision_function": 3}
    assert Z.shape == (5000, 5)
    assert np.max(np.abs(b[0] + Z.sum(axis=1) - logit)) <= 1e-12


def test_traverse_rejects_wrong_dimensions():
    m = MockEBM()
    m.eval_terms = lambda X: np.zeros((len(X), 4))
    with pytest.raises(C.IntegrityError):
        E.traverse(m, np.zeros((10, 3)))


def test_lambda_max_and_ratios():
    rng = np.random.default_rng(2)
    Z = rng.normal(size=(200, 4))
    y = (rng.random(200) < 0.3).astype(float)
    g = np.mean(Z * (y - y.mean())[:, None], axis=0)
    assert W.lambda_max(Z, y) == max(0.0, g.max())
    assert W.lambda_max(-np.abs(Z) * 0, y) == 0.0
    r = W.ratios()
    assert len(r) == 33 and r[0] == 1.0 and abs(r[-1] - 1e-4) < 1e-18


def test_single_class_and_schema_swap():
    with pytest.raises(W.StructuralBlock):
        W.require_two_classes(np.zeros(10))
    h = W.Head(0.0, np.ones(3), 0.1, "clone_c0")
    with pytest.raises(W.SchemaMismatch):
        h.logit(np.zeros((4, 3)), "clone_c1")


def test_intercept_only_alias_needs_no_optimizer():
    rng = np.random.default_rng(3)
    Z = rng.normal(size=(100, 3))
    y = (rng.random(100) < 0.4).astype(float)
    before = W.starts_used()
    h = W.fit(Z, y, W.lambda_max(Z, y), "s", "test_alias")
    assert W.starts_used() == before and h.alias == "kkt_intercept_only" and np.all(h.beta == 0)


def test_one_optimizer_fit_satisfies_kkt():
    rng = np.random.default_rng(4)
    Z = rng.normal(size=(300, 3))
    y = (rng.random(300) < 1 / (1 + np.exp(-(Z[:, 0] - 0.5)))).astype(float)
    lam = 0.1 * W.lambda_max(Z, y)
    h = W.fit(Z, y, lam, "s", "pytest_kkt")
    assert W.kkt(h.b, h.beta, Z, y, lam)["max_violation"] < W.KKT_TOL_SYNTHETIC
    assert h.beta.min() >= 0
