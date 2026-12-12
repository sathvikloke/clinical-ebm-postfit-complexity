
from __future__ import annotations

import numpy as np

N_COMPACT = 25


def pair_universe(n: int = N_COMPACT) -> list:
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    assert len(pairs) == n * (n - 1) // 2
    return pairs


PAIRS = pair_universe()
PAIR_INDEX = {p: k for k, p in enumerate(PAIRS)}


def validate_pairs(pairs, k=None) -> list:
    out = [tuple(int(v) for v in p) for p in pairs]
    for i, j in out:
        if not (0 <= i < j < N_COMPACT):
            raise ValueError(f"invalid pair {(i, j)}")
    if len(set(out)) != len(out):
        raise ValueError("duplicate pairs")
    if k is not None and len(out) != k:
        raise ValueError(f"expected {k} pairs, got {len(out)}")
    return out


def normalize_fast(result) -> np.ndarray:

    strength = np.full(len(PAIRS), np.nan)
    seen = set()
    for term, value in result:
        p = tuple(sorted(int(v) for v in term))
        if p not in PAIR_INDEX or p in seen:
            raise ValueError(f"unexpected or duplicate FAST term {term}")
        seen.add(p)
        strength[PAIR_INDEX[p]] = float(value)
    if len(seen) != len(PAIRS) or not np.isfinite(strength).all():
        raise ValueError("FAST ranking incomplete or non-finite")
    return strength


def ranking_from_strength(strength: np.ndarray) -> np.ndarray:

    strength = np.asarray(strength, dtype=np.float64)
    return np.lexsort((np.arange(len(strength)), -strength))


def ordinal_ranks(order: np.ndarray) -> np.ndarray:

    r = np.empty(len(order), dtype=np.int64)
    r[order] = np.arange(1, len(order) + 1)
    return r


def fast_select(order: np.ndarray, k: int) -> list:
    return validate_pairs([PAIRS[p] for p in order[:k]], k)


def frequency_select(orders: list, k: int) -> tuple[list, dict]:

    orders = [np.asarray(o) for o in orders]
    counts = np.zeros(len(PAIRS), dtype=np.int64)
    for o in orders:
        counts[o[:k]] += 1
    mean_rank = np.mean([ordinal_ranks(o) for o in orders], axis=0)
    sel = np.lexsort((np.arange(len(PAIRS)), mean_rank, -counts))[:k]
    pairs = validate_pairs([PAIRS[p] for p in sel], k)
    return pairs, {"counts": counts[sel].tolist(), "mean_rank": mean_rank[sel].tolist()}


def mean_rank_select(orders: list, k: int) -> tuple[list, dict]:
    mean_rank = np.mean([ordinal_ranks(np.asarray(o)) for o in orders], axis=0)
    sel = np.lexsort((np.arange(len(PAIRS)), mean_rank))[:k]
    return validate_pairs([PAIRS[p] for p in sel], k), {"mean_rank": mean_rank[sel].tolist()}


def random_pairs(seed: int, k: int = 10) -> list:
    perm = np.random.default_rng(int(seed)).permutation(len(PAIRS))
    return validate_pairs([PAIRS[p] for p in perm[:k]], k)


def group_subsample(groups: np.ndarray, y: np.ndarray, seed: int, fraction: float = 0.8) -> np.ndarray:


    groups = np.asarray(groups)
    y = np.asarray(y)
    ug, inv = np.unique(groups, return_inverse=True)
    frac = np.bincount(inv, weights=y.astype(np.float64)) / np.bincount(inv)
    strata = {"positive": ug[frac == 1.0].tolist(), "negative": ug[frac == 0.0].tolist(),
              "mixed": ug[(frac > 0.0) & (frac < 1.0)].tolist()}
    rng = np.random.default_rng(int(seed))
    chosen = []
    for name in ("positive", "negative", "mixed"):
        members = np.array(sorted(strata[name]))
        if members.size == 0:
            continue
        m = max(1, int(np.floor(fraction * members.size)))
        chosen.extend(rng.choice(members, size=m, replace=False).tolist())
    return np.isin(groups, np.array(chosen))
