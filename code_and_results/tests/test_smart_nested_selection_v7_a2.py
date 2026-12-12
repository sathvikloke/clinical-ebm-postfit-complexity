
from __future__ import annotations

import inspect

import numpy as np
import pytest

from ecg_smart_nested_v7_a2 import bags as B


def data(n=600, rate=0.1, seed=0):
    r = np.random.default_rng(seed)
    y = (r.random(n) < rate).astype(int)
    g = np.arange(n)
    g[1::5] = g[0::5][: len(g[1::5])]
    return y, g


def historical(y, g, seeds):

    from sklearn.model_selection import StratifiedGroupKFold
    bags = np.ones((len(y), 4), dtype=np.int8)
    for b, s in enumerate(seeds):
        _, va = next(StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=s).split(np.zeros(len(y)), y, g))
        bags[va, b] = -1
    return bags


def test_valid_first_fold_is_byte_identical_to_historical():
    y, g = data()
    seeds = [11, 22, 33, 44]
    bags, rec = B.support_bags(y, g, seeds)
    assert all(r["chosen_index"] == 0 and r["first_fold_qualifies"] for r in rec)
    assert bags.tobytes() == historical(y, g, seeds).tobytes() and bags.dtype == np.int8


def test_invalid_first_fold_picks_first_valid_deterministically():

    y, g = data(n=180, rate=0.035, seed=3)
    for s in range(500):
        c = B.candidates(y, g, s)
        if not c[0]["qualifies"] and any(x["qualifies"] for x in c):
            break
    else:
        pytest.skip("no fixture seed found")
    bags1, rec1 = B.support_bags(y, g, [s, s, s, s])
    bags2, rec2 = B.support_bags(y, g, [s, s, s, s])
    first_valid = next(x["index"] for x in c if x["qualifies"])
    assert rec1[0]["chosen_index"] == first_valid and np.array_equal(bags1, bags2)
    stop = np.where(bags1[:, 0] == -1)[0]
    assert len(np.unique(y[stop])) == 2 and len(np.unique(y[bags1[:, 0] == 1])) == 2
    assert not set(g[stop].tolist()) & set(g[bags1[:, 0] == 1].tolist())


def test_all_six_invalid_blocks():
    y, g = data(n=120, rate=0.0, seed=1)
    y[:2] = 1
    g[:2] = 999
    with pytest.raises(B.BagSupportBlocked):
        B.support_bags(y, g, [1, 2, 3, 4])


def test_four_bags_and_signs_kept():
    y, g = data()
    bags, rec = B.support_bags(y, g, [5, 6, 7, 8])
    assert bags.shape == (600, 4) and set(np.unique(bags).tolist()) == {-1, 1} and len(rec) == 4
    with pytest.raises(ValueError):
        B.support_bags(y, g, [1, 2, 3])


def test_rule_inspects_only_labels_groups_and_seeds():
    params = list(inspect.signature(B.support_bags).parameters)
    assert params == ["y", "groups", "bag_seeds"]
    src = inspect.getsource(B)
    for banned in ("loss", "predict", "calibrat", "alpha", "outer", "metric"):
        code = [ln for ln in src.splitlines() if not ln.strip().startswith(("#", '"', "-", "For", "walk", "predict"))]
        assert not any(banned in ln for ln in code if "never" not in ln), banned
