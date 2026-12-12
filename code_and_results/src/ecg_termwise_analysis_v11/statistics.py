from __future__ import annotations

import hashlib

import numpy as np

from ecg_smart_analysis_v4.metrics import evaluate_many, prepare_scores
from ecg_smart_attenuation_analysis_v5.statistics import _group_inverse, _integer


REPEATS = frozenset((2027, 2028, 2029))
FOLD_LANES = frozenset(('ctg', 'diabetes', 'arrhythmia', 'smart_development'))


def _validated_cells(cells, n_rows, lane):
    transport = lane == 'smart_transport'
    required = {'context', 'family', 'repeat', 'fold', 'half', 'arm', 'rows', 'y', 'calibrated'}
    seen, coverage = set(), {}
    context_rows, context_names, named_contexts = {}, {}, {}
    labels = np.full(n_rows, -1, dtype=np.int8)
    normalized = []
    for cell in cells:
        if not isinstance(cell, dict) or not required.issubset(cell):
            raise ValueError('cell is missing required fields')
        family, arm, name = cell['family'], cell['arm'], cell['context']
        if family not in ('full', 'half') or not isinstance(arm, str) or not arm:
            raise ValueError('cell family must be full/half and arm must be nonempty')
        if not isinstance(name, str) or not name:
            raise ValueError('context must be a nonempty string')
        repeat = _integer(cell['repeat'], 'repeat')
        fold = _integer(cell['fold'], 'fold')
        if repeat not in REPEATS or fold not in range(5):
            raise ValueError('requires repeats 2027..2029 and folds 0..4')
        half = cell['half']
        if family == 'full':
            if half is not None:
                raise ValueError('full cells must have half=None')
        else:
            half = _integer(half, 'half')
            if half not in (0, 1):
                raise ValueError('half cells require half 0 or 1')
        if transport and (family != 'full' or fold != 0):
            raise ValueError('SMART transport requires full, fold 0 and half None')
        position = (family, repeat, fold, half)
        if name in named_contexts and named_contexts[name] != position:
            raise ValueError('context name has inconsistent metadata')
        if position in context_names and context_names[position] != name:
            raise ValueError('context names disagree across arms')
        named_contexts[name], context_names[position] = position, name
        key = (*position, arm)
        if key in seen:
            raise ValueError('duplicate cell key')
        seen.add(key)
        rows = np.asarray(cell['rows'])
        if rows.ndim != 1 or not len(rows) or rows.dtype.kind not in 'iu':
            raise ValueError('rows must be a nonempty one-dimensional integer array')
        if np.any(rows < 0) or np.any(rows >= n_rows):
            raise ValueError('cell contains foreign row indices')
        rows = rows.astype(np.int64, copy=False)
        if len(np.unique(rows)) != len(rows):
            raise ValueError('cell contains repeated row indices')
        if transport and not np.array_equal(np.sort(rows), np.arange(n_rows)):
            raise ValueError('SMART rows must cover the complete supplied cohort once')
        y = np.asarray(cell['y'])
        if y.shape != rows.shape or y.dtype.kind not in 'biuf' or not np.isin(y, (0, 1)).all():
            raise ValueError('cell outcomes must be aligned binary values')
        y = y.astype(np.int8, copy=False)
        previous = labels[rows]
        if np.any((previous != -1) & (previous != y)):
            raise ValueError('outcomes disagree for an original row index')
        labels[rows] = y
        context = 'transport' if transport else (repeat, fold)
        if context in context_rows:
            expected_rows, expected_y = context_rows[context]
            if not np.array_equal(rows, expected_rows) or not np.array_equal(y, expected_y):
                raise ValueError('evaluation rows/outcomes do not match across arms or halves')
        else:
            context_rows[context] = (rows, y)
        values = np.asarray(cell['calibrated'])
        if np.iscomplexobj(values):
            raise ValueError('probabilities must be real')
        p = np.asarray(values, dtype=np.float64)
        if p.shape != rows.shape or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise ValueError('probabilities must be aligned, finite and within [0, 1]')
        normalized.append(dict(context=name, family=family, repeat=repeat, fold=fold,
                               half=half, arm=arm, rows=rows, y=y, calibrated=p))
        coverage.setdefault((family, repeat, arm), set()).add((fold, half))
    families = {'full'} if transport else {'full', 'half'}
    if {c['family'] for c in normalized} != families:
        raise ValueError('incomplete required family coverage')
    arms = {c['arm'] for c in normalized}
    for family in families:
        folds = (0,) if transport else range(5)
        expected = {(fold, half) for fold in folds
                    for half in ([None] if family == 'full' else [0, 1])}
        for repeat in REPEATS:
            for arm in arms:
                if coverage.get((family, repeat, arm), set()) != expected:
                    raise ValueError(f'incomplete fold/half/repeat contexts for {(family, repeat, arm)}')
    return sorted(normalized, key=lambda c: (c['family'], c['repeat'], c['arm'], c['fold'],
                                            -1 if c['half'] is None else c['half']))


def _prepared(cells):
    scores, members = {}, {}
    for cell in cells:
        score_key = (cell['repeat'], cell['fold'],
                     hashlib.sha256(cell['calibrated'].tobytes(order='C')).digest())
        if score_key not in scores:
            scores[score_key] = (cell['rows'], prepare_scores(cell['y'], cell['calibrated']))
        mean_key = (cell['family'], cell['repeat'], cell['arm'], 'calibrated')
        members.setdefault(mean_key, {})[cell['fold'], cell['half']] = score_key
    return scores, members


def _aggregate(members, values, transport):
    result = {}
    for key, positions in members.items():
        if transport:
            result[key] = values[positions[0, None]]
        elif key[0] == 'full':
            result[key] = np.mean([values[positions[fold, None]] for fold in range(5)], axis=0)
        else:
            folds = [np.mean([values[positions[fold, 0]], values[positions[fold, 1]]], axis=0)
                     for fold in range(5)]
            result[key] = np.mean(folds, axis=0)
    return result


def _evaluate(scores, weights):
    return {key: evaluate_many(prepared, weights[:, rows])
            for key, (rows, prepared) in scores.items()}


def compute(cells, groups, *, lane, draws=10000, seed=20261205, chunk_size=128, progress=None):
    if lane not in FOLD_LANES and lane != 'smart_transport':
        raise ValueError(f'unknown v11 analysis lane: {lane!r}')
    draws = _integer(draws, 'draws', minimum=1)
    chunk_size = _integer(chunk_size, 'chunk_size', minimum=1)
    seed = _integer(seed, 'seed')
    if progress is not None and not callable(progress):
        raise ValueError('progress must be callable or None')
    inverse, n_groups = _group_inverse(groups)
    cells = _validated_cells(list(cells), len(inverse), lane)
    scores, members = _prepared(cells)
    transport = lane == 'smart_transport'
    point = _aggregate(members, _evaluate(scores, np.ones((1, len(inverse)), dtype='<i4')), transport)
    metric_point = {key: values[0].copy() for key, values in point.items()}
    metric_draws = {key: np.empty((draws, 5), dtype=np.float64) for key in members}
    rng = np.random.default_rng(seed)
    checksum = hashlib.sha256()
    total_chunks = (draws + chunk_size - 1) // chunk_size
    for chunk, offset in enumerate(range(0, draws, chunk_size), start=1):
        size = min(chunk_size, draws - offset)
        cluster_weights = np.empty((size, n_groups), dtype='<i4')
        for j in range(size):
            sampled = rng.integers(0, n_groups, size=n_groups)
            cluster_weights[j] = np.bincount(sampled, minlength=n_groups)
        weights = np.ascontiguousarray(cluster_weights[:, inverse], dtype='<i4')
        checksum.update(weights.tobytes(order='C'))
        values = _aggregate(members, _evaluate(scores, weights), transport)
        for key, result in values.items():
            metric_draws[key][offset:offset + size] = result
        if progress is not None:
            progress(chunk, total_chunks)
    return {'metric_point': metric_point, 'metric_draws': metric_draws,
            'weight_sha256': checksum.hexdigest()}
