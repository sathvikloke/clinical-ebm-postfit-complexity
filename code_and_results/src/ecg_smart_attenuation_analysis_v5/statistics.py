






from __future__ import annotations

import hashlib
import operator

import numpy as np

from ecg_smart_analysis_v4.metrics import evaluate_many, prepare_scores


def _integer(value, name, *, minimum=0):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer")
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if result < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return result


def _group_inverse(groups):
    values = np.asarray(groups)
    if values.ndim != 1 or not len(values):
        raise ValueError("groups must be a nonempty one-dimensional array")
    for value in values:
        try:
            missing = value is None or bool(value != value)
        except (TypeError, ValueError) as exc:
            raise ValueError("group IDs must be nonmissing sortable scalars") from exc
        if missing:
            raise ValueError("group IDs cannot be missing")
    try:
        unique, inverse = np.unique(values, return_inverse=True)
    except (TypeError, ValueError) as exc:
        raise ValueError("group IDs must have a stable sorted order") from exc
    if len(unique) > np.iinfo(np.int32).max:
        raise ValueError("too many groups for int32 multiplicities")
    return inverse, len(unique)


def _validated_cells(cells, n_rows):
    cells = list(cells)
    if not cells:
        raise ValueError("cells must contain a complete context matrix")
    seen = set()
    context_rows = {}
    global_labels = np.full(n_rows, -1, dtype=np.int8)
    normalized = []
    coverage = {}
    required = {"context", "family", "repeat", "fold", "half", "arm", "rows", "y", "raw", "calibrated", "decisions"}
    for cell in cells:
        if not isinstance(cell, dict) or not required.issubset(cell):
            raise ValueError("cell is missing required fields")
        family, arm = cell["family"], cell["arm"]
        if family not in ("full", "half") or not isinstance(arm, str) or not arm:
            raise ValueError("cell family must be full/half and arm must be nonempty")
        repeat = _integer(cell["repeat"], "repeat")
        fold = _integer(cell["fold"], "fold")
        if fold not in range(5):
            raise ValueError("fold must be in 0..4")
        half = cell["half"]
        if family == "full":
            if half is not None:
                raise ValueError("full cells must have half=None")
        else:
            half = _integer(half, "half")
            if half not in (0, 1):
                raise ValueError("half cells must have half=0 or half=1")
        key = (family, repeat, fold, half, arm)
        if key in seen:
            raise ValueError(f"duplicate cell key: {key}")
        seen.add(key)
        rows = np.asarray(cell["rows"])
        if rows.ndim != 1 or not len(rows) or rows.dtype.kind not in "iu":
            raise ValueError("rows must be a nonempty one-dimensional integer array")
        if np.any(rows < 0) or np.any(rows >= n_rows):
            raise ValueError("cell contains foreign row indices")
        rows = rows.astype(np.int64, copy=False)
        if len(np.unique(rows)) != len(rows):
            raise ValueError("cell contains repeated row indices")
        y = np.asarray(cell["y"])
        if y.shape != rows.shape or not np.isin(y, (0, 1)).all():
            raise ValueError("cell outcomes must be aligned binary values")
        y = y.astype(np.int8, copy=False)
        previous = global_labels[rows]
        if np.any((previous != -1) & (previous != y)):
            raise ValueError("outcomes disagree for an original row index")
        global_labels[rows] = y
        context = (repeat, fold)
        if context in context_rows:
            expected_rows, expected_y = context_rows[context]
            if not np.array_equal(rows, expected_rows) or not np.array_equal(y, expected_y):
                raise ValueError("evaluation rows/outcomes do not match across arms or halves")
        else:
            context_rows[context] = (rows, y)
        probabilities = {}
        for view in ("raw", "calibrated"):
            p = np.asarray(cell[view], dtype=np.float64)
            if p.shape != rows.shape or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
                raise ValueError("probabilities must be aligned, finite and within [0, 1]")
            probabilities[view] = p
        decisions = np.asarray(cell["decisions"])
        if decisions.shape != rows.shape or decisions.dtype != np.dtype(bool):
            raise ValueError("decisions must be an aligned Boolean array")
        normalized.append({"family": family, "repeat": repeat, "fold": fold, "half": half,
                           "arm": arm, "rows": rows, "y": y, "decisions": decisions, **probabilities})
        coverage.setdefault((family, repeat, arm), set()).add((fold, half))
    for family in {key[0] for key in coverage}:
        repeats = {key[1] for key in coverage if key[0] == family}
        arms = {key[2] for key in coverage if key[0] == family}
        expected = {(fold, half) for fold in range(5) for half in ([None] if family == "full" else [0, 1])}
        for repeat in repeats:
            for arm in arms:
                if coverage.get((family, repeat, arm), set()) != expected:
                    raise ValueError(f"incomplete or missing fold/half contexts for {(family, repeat, arm)}")
    return sorted(normalized, key=lambda c: (c["family"], c["repeat"], c["arm"], c["fold"],
                                            -1 if c["half"] is None else c["half"]))


def _prepared(cells):
    scores, policies, metric_members, policy_members = {}, {}, {}, {}
    for cell in cells:
        context = (cell["repeat"], cell["fold"])
        mean_key = (cell["family"], cell["repeat"], cell["arm"])
        position = (cell["fold"], cell["half"])
        for view in ("raw", "calibrated"):
            score_key = (*context, hashlib.sha256(cell[view].tobytes(order="C")).digest())
            if score_key not in scores:
                scores[score_key] = (cell["rows"], prepare_scores(cell["y"], cell[view]))
            metric_members.setdefault((*mean_key, view), {})[position] = score_key
        policy_key = (*context, hashlib.sha256(cell["decisions"].tobytes(order="C")).digest())
        if policy_key not in policies:
            positive = cell["y"] == 1
            decision = cell["decisions"]
            indicators = np.column_stack((decision & positive, decision & ~positive,
                                          ~decision & ~positive, ~decision & positive)).astype(np.float64)
            policies[policy_key] = (cell["rows"], indicators)
        policy_members.setdefault(mean_key, {})[position] = policy_key
    return scores, policies, metric_members, policy_members


def _evaluate_chunk(scores, policies, weights):
    metric_values = {key: evaluate_many(prepared, weights[:, rows])
                     for key, (rows, prepared) in scores.items()}
    policy_values = {}
    for key, (rows, indicators) in policies.items():
        counts = weights[:, rows] @ indicators
        tp, fp, tn, fn = counts.T
        numerators = np.column_stack((tp, tn, tp, tn, tp + fp))
        denominators = np.column_stack((tp + fn, tn + fp, tp + fp, tn + fn, tp + fp + tn + fn))
        policy_values[key] = np.divide(numerators, denominators, out=np.full_like(numerators, np.nan),
                                       where=denominators > 0)
    return metric_values, policy_values


def _aggregate(members, values):
    result = {}
    for key, positions in members.items():
        if key[0] == "full":
            folds = [values[positions[fold, None]] for fold in range(5)]
        else:
            folds = [np.mean([values[positions[fold, 0]], values[positions[fold, 1]]], axis=0)
                     for fold in range(5)]
        result[key] = np.mean(folds, axis=0)
    return result


def compute(cells, groups, *, draws=10000, seed=2026112905, chunk_size=128, progress=None):













    draws = _integer(draws, "draws", minimum=1)
    chunk_size = _integer(chunk_size, "chunk_size", minimum=1)
    seed = _integer(seed, "seed")
    if progress is not None and not callable(progress):
        raise ValueError("progress must be callable or None")
    inverse, n_groups = _group_inverse(groups)
    cells = _validated_cells(cells, len(inverse))
    scores, policies, metric_members, policy_members = _prepared(cells)
    point_metrics, point_policy = _evaluate_chunk(scores, policies, np.ones((1, len(inverse)), dtype="<i4"))
    metric_point = {key: value[0] for key, value in _aggregate(metric_members, point_metrics).items()}
    policy_point = {key: value[0] for key, value in _aggregate(policy_members, point_policy).items()}
    metric_draws = {key: np.empty((draws, 5), dtype=np.float64) for key in metric_members}
    policy_draws = {key: np.empty((draws, 5), dtype=np.float64) for key in policy_members}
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
        metric_chunk, policy_chunk = _evaluate_chunk(scores, policies, weights)
        for key, values in _aggregate(metric_members, metric_chunk).items():
            metric_draws[key][offset:offset + size] = values
        for key, values in _aggregate(policy_members, policy_chunk).items():
            policy_draws[key][offset:offset + size] = values
        if progress is not None:
            progress(chunk, total_chunks)
    return {"metric_point": metric_point, "metric_draws": metric_draws,
            "policy_point": policy_point, "policy_draws": policy_draws,
            "weight_sha256": checksum.hexdigest()}
