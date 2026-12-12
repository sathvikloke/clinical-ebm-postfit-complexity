from __future__ import annotations

import math

import numpy as np
import pandas as pd


def _clip_loss(y, p):
    out = []
    for yi, pi in zip(np.asarray(y).tolist(), np.asarray(p, dtype=float).tolist()):
        q = min(max(pi, 1e-15), 1 - 1e-15)
        out.append(-math.log(q) if yi == 1 else -math.log1p(-q))
    return np.asarray(out, dtype=float)


def nested_mean(values):
    by_repeat = {}
    for (repeat, fold, half), v in values.items():
        by_repeat.setdefault(repeat, {}).setdefault(fold, []).append(v)
    repeat_means = {r: float(np.mean([np.mean(h) for _, h in sorted(f.items())])) for r, f in by_repeat.items()}
    return repeat_means, float(np.mean([repeat_means[r] for r in sorted(repeat_means)]))


def context_values(pairs):
    out = {}
    for pair in pairs:
        lc = _clip_loss(pair['y'], pair['p_candidate'])
        lr = _clip_loss(pair['y'], pair['p_reference'])
        out[pair['context']] = {'family': pair['family'], 'repeat': int(pair['repeat']), 'fold': int(pair['fold']),
                                'half': pair['half'], 'n': len(lc), 'candidate': float(lc.mean()),
                                'reference': float(lr.mean()), 'd': lc - lr, 'keys': [str(k) for k in pair['keys']],
                                'y': np.asarray(pair['y'])}
    return out


def family_values(cv, family):
    sel = {(v['repeat'], v['fold'], v['half']): v for v in cv.values() if v['family'] == family}
    cand = nested_mean({k: v['candidate'] for k, v in sel.items()})
    ref = nested_mean({k: v['reference'] for k, v in sel.items()})
    d = nested_mean({k: v['candidate'] - v['reference'] for k, v in sel.items()})
    e = {}
    for cls in (0, 1):
        e[cls] = nested_mean({k: float(v['d'][v['y'] == cls].sum() / v['n']) for k, v in sel.items()})[1]
    return {'candidate': cand, 'reference': ref, 'd': d, 'E': e}


def concentration_values(cv, family, repeat, weight_fn, qs):
    P, N = {}, {}
    for v in cv.values():
        if v['family'] != family or (repeat is not None and v['repeat'] != repeat):
            continue
        scale = weight_fn(family, repeat) / v['n']
        for key, di in zip(v['keys'], v['d'].tolist()):
            P[key] = P.get(key, 0.0) + scale * max(di, 0.0)
            N[key] = N.get(key, 0.0) + scale * max(-di, 0.0)
    ranked = sorted(P, key=lambda k: (-P[k], k))
    total = sum(P.values())
    n = len(ranked)
    out = {}
    for q in qs:
        k = min(n, math.ceil(round(q * n, 9)))
        top = ranked[:k]
        out[q] = {'k': k, 'share': (sum(P[x] for x in top) / total) if total > 0 else None,
                  'top_signed_D': sum(P[x] - N[x] for x in top), 'P': total, 'N': sum(N.values())}
    return out


def synthetic_selfcheck():
    one = {'c': {'family': 'full', 'repeat': 1, 'fold': 0, 'half': None, 'n': 2, 'candidate': 0.0, 'reference': 0.0,
                 'd': np.array([2.0, -1.0]), 'keys': ['a', 'b'], 'y': np.array([0, 1])}}
    c = concentration_values(one, 'full', None, lambda f, r: 1.0, (0.5,))[0.5]
    assert c['P'] == 1.0 and c['N'] == 0.5 and c['share'] == 1.0
    two = {'f0': {'family': 'full', 'repeat': 1, 'fold': 0, 'half': None, 'n': 1, 'candidate': 2.0, 'reference': 0.0,
                  'd': np.array([2.0]), 'keys': ['a'], 'y': np.array([1])},
           'f1': {'family': 'full', 'repeat': 1, 'fold': 1, 'half': None, 'n': 3, 'candidate': 0.0, 'reference': 0.0,
                  'd': np.zeros(3), 'keys': ['b', 'c', 'd'], 'y': np.array([0, 0, 1])}}
    assert family_values(two, 'full')['d'][1] == 1.0
    return True


def check_block(cfg, block, pairs, tables, tol):
    bc = cfg['blocks'][block]
    cv = context_values(pairs)
    errs = {'context': 0.0, 'repeat': 0.0, 'family': 0.0, 'class': 0.0, 'concentration': 0.0}
    checks = 0
    lc = tables['loss_context']
    lc = lc[lc.block == block].set_index('context')
    for ctx, v in cv.items():
        r = lc.loc[ctx]
        errs['context'] = max(errs['context'], abs(r.candidate_bce - v['candidate']), abs(r.reference_bce - v['reference']))
        checks += 2
    R = len(cfg['repeats'])

    def weight(family, repeat):
        return 1.0 / ((1 if repeat is not None else R) * bc['folds'] * bc['halves'][family])

    fam = tables['loss_family']
    rep = tables['loss_repeat']
    cls = tables['loss_by_class']
    conc = tables['loss_concentration']
    for family in bc['families']:
        fv = family_values(cv, family)
        f = fam[(fam.block == block) & (fam.family == family)].iloc[0]
        errs['family'] = max(errs['family'], abs(f.candidate_bce - fv['candidate'][1]), abs(f.reference_bce - fv['reference'][1]),
                             abs(f.contrast_D - fv['d'][1]),
                             abs(f.relative_percent - 100 * fv['d'][1] / fv['reference'][1]))
        checks += 4
        for year, val in fv['d'][0].items():
            rr = rep[(rep.block == block) & (rep.family == family) & (pd.to_numeric(rep['repeat'], errors='coerce') == year)].iloc[0]
            errs['repeat'] = max(errs['repeat'], abs(rr.contrast_D - val))
            checks += 1
        for c in (0, 1):
            row = cls[(cls.block == block) & (cls.family == family) & (cls.scope == 'pooled_repeats') & (cls['class'] == c)].iloc[0]
            errs['class'] = max(errs['class'], abs(row.E_y - fv['E'][c]))
            checks += 1
        scopes = [(None, 'pooled_repeats')] + [(int(y), 'repeat') for y in cfg['repeats']]
        qs = tuple(cfg['definitions']['concentration_q'])
        for year, scope in scopes:
            cvals = concentration_values(cv, family, year, weight, qs)
            sub = conc[(conc.block == block) & (conc.family == family) & (conc.scope == scope)]
            if year is not None:
                sub = sub[pd.to_numeric(sub['repeat'], errors='coerce') == year]
            for q, v in cvals.items():
                row = sub[np.isclose(sub.q.astype(float), q)].iloc[0]
                if int(row.k) != v['k']:
                    raise ValueError('concentration k mismatch')
                if v['share'] is None:
                    if not (row.concentration_share is None or (isinstance(row.concentration_share, float) and math.isnan(row.concentration_share))):
                        raise ValueError('zero positive mass share must be missing')
                else:
                    errs['concentration'] = max(errs['concentration'], abs(row.concentration_share - v['share']))
                errs['concentration'] = max(errs['concentration'], abs(row.top_signed_D - v['top_signed_D']),
                                            abs(row.P - v['P']), abs(row.N - v['N']))
                checks += 4
    passed = all(e <= tol for e in errs.values())
    return {'block': block, 'max_abs_discrepancy': errs, 'checks': checks, 'passed': passed}


def check_v9_cells(cfg, block, pairs, cell_metrics, tol):
    cv = context_values(pairs)
    cm = cell_metrics[cell_metrics.metric == 'bce'].set_index(['context', 'arm'])
    err = 0.0
    for ctx, v in cv.items():
        err = max(err, abs(cm.loc[(ctx, cfg['candidate'])].point - v['candidate']),
                  abs(cm.loc[(ctx, cfg['blocks'][block]['reference'])].point - v['reference']))
    return {'block': block, 'max_abs_discrepancy': err, 'cells': 2 * len(cv), 'passed': err <= tol}


def check_components(block, pairs, train_loader, tables, tol):
    cd = tables['component_distributions']
    cd = cd[(cd.block == block) & (cd['class'].astype(str) == 'all')]
    err, checks = 0.0, 0
    for pair in pairs:
        train, evaluation = train_loader(block, pair)
        for panel, comp in (('train_oof', train), ('evaluation_final_parent', evaluation)):
            M = comp['z'] - comp['I']
            sub = cd[(cd.context == pair['context']) & (cd.panel == panel) & (cd.component == 'M')].iloc[0]
            mean = float(np.sum(M) / len(M))
            sd = math.sqrt(float(np.sum((M - mean) ** 2) / len(M)))
            srt = np.sort(M)
            pos = 0.5 * (len(M) - 1)
            lo = int(math.floor(pos))
            med = srt[lo] + (pos - lo) * (srt[min(lo + 1, len(M) - 1)] - srt[lo])
            err = max(err, abs(sub['mean'] - mean), abs(sub['sd'] - sd), abs(sub['q50'] - med))
            checks += 3
    return {'block': block, 'max_abs_discrepancy': err, 'checks': checks, 'passed': err <= tol}
