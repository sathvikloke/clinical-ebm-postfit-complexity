









from __future__ import annotations

import hashlib

import numpy as np

from ecg_smart_analysis_v4.metrics import evaluate_many, prepare_scores
from ecg_smart_attenuation_analysis_v5 import statistics as v5

REPEATS = frozenset((2027, 2028, 2029))
PUBLIC_LANES = frozenset(("ctg", "diabetes", "arrhythmia"))


def _repeat_registry(cells):
    repeats = {v5._integer(c["repeat"], "repeat") for c in cells}
    if repeats != REPEATS:
        raise ValueError("v8 requires exactly repeats 2027, 2028 and 2029")


def _smart_cells(cells, n_rows):
    required = {"context", "family", "repeat", "fold", "half", "arm", "rows", "y",
                "raw", "calibrated", "decisions"}
    normalized = []
    seen = set()
    reference_rows = reference_y = None
    for cell in cells:
        if not isinstance(cell, dict) or not required.issubset(cell):
            raise ValueError("SMART cell is missing required fields")
        repeat = v5._integer(cell["repeat"], "repeat")
        fold = v5._integer(cell["fold"], "fold")
        arm = cell["arm"]
        if cell["family"] != "full" or fold != 0 or cell["half"] is not None:
            raise ValueError("SMART transport cells require full, fold 0 and half None")
        if not isinstance(arm, str) or not arm:
            raise ValueError("SMART arm must be a nonempty string")
        key = (repeat, arm)
        if key in seen:
            raise ValueError("duplicate SMART repeat/arm cell")
        seen.add(key)
        rows = np.asarray(cell["rows"])
        if (rows.ndim != 1 or rows.dtype.kind not in "iu" or len(rows) != n_rows
                or not np.array_equal(np.sort(rows), np.arange(n_rows))):
            raise ValueError("SMART rows must cover the complete supplied cohort once")
        rows = rows.astype(np.int64, copy=False)
        y = np.asarray(cell["y"])
        if y.shape != rows.shape or not np.isin(y, (0, 1)).all():
            raise ValueError("SMART outcomes must be aligned binary values")
        y = y.astype(np.int8, copy=False)
        if reference_rows is None:
            reference_rows, reference_y = rows, y
        elif not np.array_equal(rows, reference_rows) or not np.array_equal(y, reference_y):
            raise ValueError("SMART rows/outcomes must match across every repeat and arm")
        record = {"context": cell["context"], "family": "full", "repeat": repeat,
                  "fold": 0, "half": None, "arm": arm, "rows": rows, "y": y}
        for view in ("raw", "calibrated"):
            values = np.asarray(cell[view], dtype=np.float64)
            if (values.shape != rows.shape or not np.isfinite(values).all()
                    or np.any((values < 0) | (values > 1))):
                raise ValueError("SMART probabilities must be finite, aligned and within [0, 1]")
            record[view] = values
        decisions = np.asarray(cell["decisions"])
        if decisions.shape != rows.shape or decisions.dtype != np.dtype(bool):
            raise ValueError("SMART decisions must be an aligned Boolean array")
        record["decisions"] = decisions
        normalized.append(record)
    if not normalized:
        raise ValueError("SMART cells must be nonempty")
    _repeat_registry(normalized)
    arms = {c["arm"] for c in normalized}
    if seen != {(repeat, arm) for repeat in REPEATS for arm in arms}:
        raise ValueError("SMART arm coverage must match in all three repeats")
    return sorted(normalized, key=lambda c: (c["repeat"], c["arm"]))


def compute(cells, groups, *, lane, draws=10000, seed=2026120401, chunk_size=128,
            progress=None):









    cells = list(cells)
    if not cells:
        raise ValueError("cells must be nonempty")
    if lane in PUBLIC_LANES:
        _repeat_registry(cells)
        if {c["family"] for c in cells} != {"full", "half"}:
            raise ValueError("public v8 analysis requires both full and half families")
        for family in ("full", "half"):
            _repeat_registry([c for c in cells if c["family"] == family])
        return v5.compute(cells, groups, draws=draws, seed=seed,
                          chunk_size=chunk_size, progress=progress)
    if lane != "smart_transport":
        raise ValueError(f"unknown v8 analysis lane: {lane!r}")

    draws = v5._integer(draws, "draws", minimum=1)
    chunk_size = v5._integer(chunk_size, "chunk_size", minimum=1)
    seed = v5._integer(seed, "seed")
    if progress is not None and not callable(progress):
        raise ValueError("progress must be callable or None")
    inverse, n_groups = v5._group_inverse(groups)
    cells = _smart_cells(cells, len(inverse))


    scores, policies, metric_members, policy_members = v5._prepared(cells)
    metric_keys = {key: positions[0, None] for key, positions in metric_members.items()}
    policy_keys = {key: positions[0, None] for key, positions in policy_members.items()}
    metric_values, policy_values = v5._evaluate_chunk(
        scores, policies, np.ones((1, len(inverse)), dtype="<i4"))
    metric_point = {key: metric_values[source][0].copy() for key, source in metric_keys.items()}
    policy_point = {key: policy_values[source][0].copy() for key, source in policy_keys.items()}
    metric_draws = {key: np.empty((draws, 5)) for key in metric_keys}
    policy_draws = {key: np.empty((draws, 5)) for key in policy_keys}
    rng = np.random.default_rng(seed)
    checksum = hashlib.sha256()
    total_chunks = (draws + chunk_size - 1) // chunk_size
    for chunk, offset in enumerate(range(0, draws, chunk_size), start=1):
        size = min(chunk_size, draws - offset)
        cluster_weights = np.empty((size, n_groups), dtype="<i4")
        for j in range(size):
            sampled = rng.integers(0, n_groups, size=n_groups)
            cluster_weights[j] = np.bincount(sampled, minlength=n_groups)
        weights = np.ascontiguousarray(cluster_weights[:, inverse], dtype="<i4")
        checksum.update(weights.tobytes(order="C"))
        values, rates = v5._evaluate_chunk(scores, policies, weights)
        for key, source in metric_keys.items():
            metric_draws[key][offset:offset + size] = values[source]
        for key, source in policy_keys.items():
            policy_draws[key][offset:offset + size] = rates[source]
        if progress is not None:
            progress(chunk, total_chunks)
    return {"metric_point": metric_point, "metric_draws": metric_draws,
            "policy_point": policy_point, "policy_draws": policy_draws,
            "weight_sha256": checksum.hexdigest()}


def cell_points(cells):






    output = []
    for cell in cells:
        y = np.asarray(cell["y"])
        decisions = np.asarray(cell["decisions"])
        if (y.ndim != 1 or not len(y) or not np.isin(y, (0, 1)).all()
                or decisions.shape != y.shape or decisions.dtype != np.dtype(bool)):
            raise ValueError("cell outcomes and Boolean decisions must be aligned")
        record = {name: cell[name] for name in ("context", "family", "repeat", "fold", "half", "arm")}
        for view in ("raw", "calibrated"):
            record[f"metric_{view}"] = evaluate_many(
                prepare_scores(y, cell[view]), np.ones((1, len(y))))[0]
        positive = y == 1
        tp = np.sum(decisions & positive)
        fp = np.sum(decisions & ~positive)
        tn = np.sum(~decisions & ~positive)
        fn = np.sum(~decisions & positive)
        num = np.array([tp, tn, tp, tn, tp + fp], dtype=float)
        den = np.array([tp + fn, tn + fp, tp + fp, tn + fn, len(y)], dtype=float)
        record["policy"] = np.divide(num, den, out=np.full(5, np.nan), where=den > 0)
        output.append(record)
    return output
