from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_smart_analysis_v4.metrics import prepare_scores, evaluate_many
from ecg_two_component_analysis_v9 import analysis as v9
from ecg_two_component_analysis_v9.analysis import (
    METRICS, REPEATS, _number, _band, _contrast_band, _direction, _pairs,
    _relative, _primary, _interaction_direction, _interaction_interval)
from .statistics import compute

TABLES = ("cell_metrics", "arm_summary", "contrasts", "relative_bce", "primary",
          "repeat_metrics", "half_minus_full")


def make_summaries(result, blockcfg, config):
    repeats = tuple(config.get("repeats", REPEATS))
    if repeats != REPEATS:
        raise ValueError("analysis requires ordered repeats 2027, 2028, 2029")
    families = blockcfg.get("families", sorted({k[0] for k in result["metric_point"]}))
    arms = blockcfg.get("arms", sorted({k[2] for k in result["metric_point"]}))
    base = {"dataset": blockcfg.get("dataset", blockcfg.get("name")),
            "evidence_status": blockcfg.get("evidence_status", "exploratory_post_analysis")}
    tables = {name: [] for name in TABLES if name != "cell_metrics"}
    means, draws = {}, {}
    pairs = _pairs(blockcfg)
    for family in families:
        for kind, names in (("metric", METRICS),):
            points, bootstraps = {}, {}
            for arm in arms:
                keys = [(family, repeat, arm, "calibrated") if kind == "metric" else
                        (family, repeat, arm) for repeat in repeats]
                points[arm] = np.stack([result[kind + "_point"][key] for key in keys])
                bootstraps[arm] = np.stack([result[kind + "_draws"][key] for key in keys])
                means[family, arm, kind] = points[arm].mean(axis=0)
                draws[family, arm, kind] = bootstraps[arm].mean(axis=0)
                for i, metric in enumerate(names):
                    metadata = {**base, "family": family, "arm": arm, "view": "calibrated",
                                "metric": metric, "kind": kind, "favorable_direction": _direction(metric)}
                    tables["arm_summary" if kind == "metric" else "policy_summary"].append({
                        **metadata, **_band(means[family, arm, kind][i], draws[family, arm, kind][:, i], config)})
                    for j, repeat in enumerate(repeats):
                        tables["repeat_metrics"].append({**metadata, "repeat": repeat,
                            **_band(points[arm][j, i], bootstraps[arm][j, :, i], config)})
            for candidate, reference, extra in pairs:
                metadata = {**base, **extra, "family": family, "candidate": candidate,
                            "reference": reference, "comparator": reference, "view": "calibrated"}
                difference = points[candidate] - points[reference]
                difference_draws = (bootstraps[candidate] - bootstraps[reference]).mean(axis=0)
                for i, metric in enumerate(names):
                    row = {**metadata, "metric": metric, "kind": kind,
                        "candidate_mean": _number(points[candidate][:, i].mean()),
                        "reference_mean": _number(points[reference][:, i].mean()),
                        **{f"diff_r{repeat}": _number(difference[j, i]) for j, repeat in enumerate(repeats)},
                        "favorable_repeats": int(np.sum(difference[:, i] < 0 if _direction(metric) == "lower"
                                                       else difference[:, i] > 0)) if metric != "flagged" else None,
                        **_contrast_band(difference[:, i].mean(), difference_draws[:, i], metric, config)}
                    tables["contrasts" if kind == "metric" else "policy_contrasts"].append(row)
                    if kind == "metric" and metric == "bce" and _primary(blockcfg, candidate, reference, extra, family):
                        tables["primary"].append({**row, "scale": "absolute"})
                if kind == "metric":
                    a, b = means[family, candidate, kind][3], means[family, reference, kind][3]
                    da, db = draws[family, candidate, kind][:, 3], draws[family, reference, kind][:, 3]
                    row = {**metadata, "metric": "bce", "scale": "relative_percent",
                           "unit": "percent_candidate_minus_reference", "candidate_mean": _number(a),
                           "reference_mean": _number(b),
                           **_contrast_band(_relative(a, b), _relative(da, db), "relative_bce", config)}
                    tables["relative_bce"].append(row)
                    if _primary(blockcfg, candidate, reference, extra, family):
                        tables["primary"].append(row)
    if "half" in families and "full" in families:
        for candidate, reference, extra in pairs:
            metadata = {**base, **extra, "candidate": candidate, "reference": reference,
                        "comparator": reference, "view": "calibrated",
                        "estimand": "half_candidate_minus_reference_minus_full_candidate_minus_reference"}
            effect = {}
            for family in ("half", "full"):
                a, b = means[family, candidate, "metric"], means[family, reference, "metric"]
                da, db = draws[family, candidate, "metric"], draws[family, reference, "metric"]
                effect[family] = (a - b, da - db, _relative(a[3], b[3]), _relative(da[:, 3], db[:, 3]))
            for i, metric in enumerate(METRICS):
                row = {**metadata, "metric": metric, "scale": "absolute",
                       "half_effect": _number(effect["half"][0][i]), "full_effect": _number(effect["full"][0][i]),
                       **_contrast_band(effect["half"][0][i] - effect["full"][0][i],
                                        effect["half"][1][:, i] - effect["full"][1][:, i], metric, config)}
                row["point_direction"] = _interaction_direction(row["point"], metric)
                row["interval_direction"] = _interaction_interval(row)
                tables["half_minus_full"].append(row)
            row = {**metadata, "metric": "bce", "scale": "relative_percent",
                   "half_effect": _number(effect["half"][2]), "full_effect": _number(effect["full"][2]),
                   **_contrast_band(effect["half"][2] - effect["full"][2],
                                    effect["half"][3] - effect["full"][3], "relative_bce", config)}
            row["point_direction"] = _interaction_direction(row["point"], "bce")
            row["interval_direction"] = _interaction_interval(row)
            tables["half_minus_full"].append(row)
    return tables


def merge_saved(result, directory, arms):
    directory = Path(directory)
    keys = json.loads((directory / 'draw_keys.json').read_text())
    if keys['weight_sha256'] != result['weight_sha256']:
        raise ValueError('Historical bootstrap multiplicities differ')
    if tuple(keys['metric_names']) != METRICS:
        raise ValueError('Historical metric order differs')
    records = [tuple(key) for key in keys['metrics']]
    if len(records) != len(set(records)):
        raise ValueError('Duplicate historical metric keys')
    with np.load(directory / 'draws.npz', allow_pickle=False) as saved:
        points, draws = saved['metric_point'], saved['metrics']
    n_draws = len(next(iter(result['metric_draws'].values())))
    if points.shape != (len(records), 5) or draws.shape != (len(records), n_draws, 5):
        raise ValueError('Historical metric dimensions differ')
    for i, key in enumerate(records):
        if key[2] not in arms:
            continue
        if key in result['metric_point']:
            raise ValueError('Historical and new metric identities collide')
        result['metric_point'][key] = points[i].copy()
        result['metric_draws'][key] = draws[i].copy()
    if {key[2] for key in result['metric_point']} != set(arms):
        raise ValueError('Incomplete merged arm coverage')
    return result


def descriptives(cells, block):
    rows, profiles, errors = [], [], []
    for cell in cells:
        y, p = cell['y'], cell['calibrated']
        actual = evaluate_many(prepare_scores(y, p), np.ones((1, len(y))))[0]
        expected = v9._reference_metrics(y, p, np.ones(len(y)))
        errors.append(v9._compare(actual, expected))
        meta = {key: cell[key] for key in ('context', 'family', 'repeat', 'fold', 'half', 'arm')}
        meta.update(dataset=block['dataset'], evidence_status=block['evidence_status'],
                    n=len(y), events=int(y.sum()))
        rows.extend({**meta, 'view': 'calibrated', 'metric': metric, 'point': _number(actual[i])}
                    for i, metric in enumerate(METRICS))
        profiles.append({**meta, 'unique_probabilities': len(np.unique(p)),
            'probability_zero': int(np.sum(p == 0)), 'probability_one': int(np.sum(p == 1)),
            'below_bce_clip': int(np.sum(p < 1e-15)), 'above_bce_clip': int(np.sum(p > 1 - 1e-15))})
    return {'cell_metrics': rows, 'profile_counts': profiles}, {
        'passed': True, 'cells': len(cells), 'checks': len(cells) * 5,
        'max_abs_error': max(errors, default=0.)}


def independent_reference(cells, groups, result, seed):
    unique, inverse = np.unique(groups, return_inverse=True)
    rng, errors, checks = np.random.default_rng(seed), [], 0
    n_draws = min(3, len(next(iter(result['metric_draws'].values()))))
    for draw in range(-1, n_draws):
        if draw == -1:
            weights = np.ones(len(groups), dtype=int)
        else:
            frequencies = Counter(rng.integers(0, len(unique), size=len(unique)).tolist())
            weights = np.array([frequencies[int(i)] for i in inverse])
        records = {}
        for cell in cells:
            key = (cell['family'], cell['repeat'], cell['arm'], 'calibrated')
            value = v9._reference_metrics(cell['y'], cell['calibrated'], weights[cell['rows']])
            records.setdefault(key, {}).setdefault(cell['fold'], []).append(value)
        for key, folds in records.items():
            expected = np.mean([np.mean(values, axis=0) for _, values in sorted(folds.items())], axis=0)
            actual = result['metric_point'][key] if draw == -1 else result['metric_draws'][key][draw]
            errors.append(v9._compare(actual, expected))
            checks += 5
    return {'passed': True, 'checks': checks, 'weighted_draws': n_draws,
        'original_points': True, 'max_abs_error': max(errors, default=0.),
        'reference': 'sklearn metrics; independent group-frequency replay; half then fold means'}


def analyze(cells, groups, block, config, out_dir, extras):
    started = time.monotonic()
    out, arms = Path(out_dir), set(block['arms'])
    if {c['arm'] for c in cells} != arms or {c['family'] for c in cells} != set(block['families']):
        raise ValueError('Input arm/family registry differs')
    for family in block['families']:
        for repeat in config['repeats']:
            if {c['arm'] for c in cells if c['family'] == family and c['repeat'] == repeat} != arms:
                raise ValueError('Incomplete family/repeat arm registry')
    new_cells = [c for c in cells if c['arm'] == config['new_arm']]
    last = started
    def progress(done, total):
        nonlocal last
        if time.monotonic() - last > 15 or done == total:
            print(block['dataset'], 'termwise bootstrap', done, '/', total,
                  'elapsed', round(time.monotonic() - started, 1), flush=True)
            last = time.monotonic()
    settings = {k: config['bootstrap'][k] for k in ('draws', 'seed', 'chunk_size')}
    result = compute(new_cells, groups, lane=block['dataset'], progress=progress, **settings)
    historical = json.loads(Path(config['historical_config']).read_text())
    result = merge_saved(result, Path(historical['output_root']) / block['dataset'] / 'private', arms)
    expected_keys = {(family, repeat, arm, 'calibrated') for family in block['families']
                     for repeat in config['repeats'] for arm in arms}
    if set(result['metric_point']) != expected_keys or set(result['metric_draws']) != expected_keys:
        raise ValueError('Incomplete or extra merged metric keys')
    tables, point_check = descriptives(cells, block)
    tables.update(make_summaries(result, block, config))
    tables.update(v9._eta_sensitivity(cells, extras, block))
    reference = independent_reference(cells, groups, result, settings['seed'])
    (out / 'tables').mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(out / 'tables' / (name + '.csv'), index=False)
    (out / 'private').mkdir(parents=True, exist_ok=True)
    keys = sorted(result['metric_point'])
    np.savez_compressed(out / 'private/draws.npz',
        metrics=np.stack([result['metric_draws'][key] for key in keys]),
        metric_point=np.stack([result['metric_point'][key] for key in keys]))
    v9._write_json(out / 'private/draw_keys.json', {'metrics': keys,
        'metric_names': METRICS, 'weight_sha256': result['weight_sha256']})
    v9._write_json(out / 'verification/point_reference.json', point_check)
    v9._write_json(out / 'verification/weighted_reference.json', reference)
    return {'dataset': block['dataset'], 'cells': len(cells), 'termwise_cells': len(new_cells),
        'counts': {name: len(rows) for name, rows in tables.items()},
        'weight_sha256': result['weight_sha256'], 'historical_draws_reused': True,
        'point_reference': point_check, 'weighted_reference': reference,
        'reference_pass': True, 'elapsed_seconds': time.monotonic() - started,
        'new_fits': 0, 'new_inference': 0, 'policy_analysis': False}


