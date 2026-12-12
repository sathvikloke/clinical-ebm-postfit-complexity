from __future__ import annotations

import math

import numpy as np
import pandas as pd

CLIP = 1e-15
QS = (0.01, 0.05, 0.10, 0.20)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def bce_terms(y, p):
    y = np.asarray(y)
    require(np.isin(y, [0, 1]).all(), 'labels must be binary')
    p = np.asarray(p, dtype=np.float64)
    require(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), 'probabilities must be finite in [0,1]')
    q = np.clip(p, CLIP, 1 - CLIP)
    yf = y.astype(np.float64)
    return -yf * np.log(q) - (1 - yf) * np.log1p(-q)


def context_weight(block_cfg, family, repeats):
    folds = int(block_cfg['folds'])
    halves = int(block_cfg['halves'][family])
    return 1.0 / (repeats * folds * halves)


def expected_cells(block, block_cfg, repeats):
    cells = []
    for family in block_cfg['families']:
        for r in repeats:
            for f in range(int(block_cfg['folds'])):
                halves = int(block_cfg['halves'][family])
                for h in range(halves):
                    cells.append((family, int(r), f, h if family == 'half' else None))
    return cells


def context_records(pairs):
    out = []
    seen = set()
    for pair in pairs:
        key = pair['context']
        require(key not in seen, 'duplicate context pair: ' + key)
        seen.add(key)
        y = np.asarray(pair['y'])
        keys = np.asarray(pair['keys']).astype(str)
        require(len(keys) == len(y) == len(pair['p_candidate']) == len(pair['p_reference']), 'pair alignment')
        require(len(np.unique(keys)) == len(keys), 'duplicate evaluation keys in context ' + key)
        require(len(y) > 0, 'empty evaluation context')
        lc = bce_terms(y, pair['p_candidate'])
        lr = bce_terms(y, pair['p_reference'])
        d = lc - lr
        n = len(y)
        rec = {k: pair[k] for k in ('block', 'context', 'family', 'repeat', 'fold', 'half')}
        rec.update(n=n, n0=int((y == 0).sum()), n1=int((y == 1).sum()),
                   candidate_sum=float(lc.sum()), reference_sum=float(lr.sum()), d_sum=float(d.sum()),
                   d_sum_y0=float(d[y == 0].sum()), d_sum_y1=float(d[y == 1].sum()),
                   candidate_sum_y0=float(lc[y == 0].sum()), candidate_sum_y1=float(lc[y == 1].sum()),
                   reference_sum_y0=float(lr[y == 0].sum()), reference_sum_y1=float(lr[y == 1].sum()),
                   candidate_bce=float(lc.mean()), reference_bce=float(lr.mean()), d_mean=float(d.mean()),
                   positive_d=int((d > 0).sum()), negative_d=int((d < 0).sum()), zero_d=int((d == 0).sum()))
        out.append((rec, keys, d))
    return out


def check_coverage(records, block, block_cfg, repeats):
    have = {(r['family'], int(r['repeat']), int(r['fold']), None if r['half'] is None else int(r['half'])) for r in records}
    expected = set(expected_cells(block, block_cfg, repeats))
    missing = sorted(map(str, expected - have))
    foreign = sorted(map(str, have - expected))
    require(not missing, 'missing comparison cells for ' + block + ': ' + ', '.join(missing))
    require(not foreign, 'foreign comparison cells for ' + block + ': ' + ', '.join(foreign))


def _aggregate(records, block_cfg, family, repeat=None, n_repeats=3):
    sel = [r for r in records if r['family'] == family and (repeat is None or int(r['repeat']) == repeat)]
    R = 1 if repeat is not None else n_repeats
    w = context_weight(block_cfg, family, R)
    total = {k: 0.0 for k in ('L_candidate', 'L_reference', 'D', 'W_0', 'W_1', 'E_0', 'E_1',
                              'L_candidate_y0', 'L_candidate_y1', 'L_reference_y0', 'L_reference_y1')}
    for r in sel:
        n = r['n']
        total['L_candidate'] += w * r['candidate_sum'] / n
        total['L_reference'] += w * r['reference_sum'] / n
        total['D'] += w * r['d_sum'] / n
        total['W_0'] += w * r['n0'] / n
        total['W_1'] += w * r['n1'] / n
        total['E_0'] += w * r['d_sum_y0'] / n
        total['E_1'] += w * r['d_sum_y1'] / n
        total['L_candidate_y0'] += w * r['candidate_sum_y0'] / n
        total['L_candidate_y1'] += w * r['candidate_sum_y1'] / n
        total['L_reference_y0'] += w * r['reference_sum_y0'] / n
        total['L_reference_y1'] += w * r['reference_sum_y1'] / n
    total['contexts'] = len(sel)
    total['weight_per_context'] = w
    total['weight_sum'] = w * len(sel)
    total['records_evaluated'] = int(sum(r['n'] for r in sel))
    return total


def relative_percent(d, reference):
    require(reference > 0, 'reference loss must be positive for relative contrast')
    return 100.0 * d / reference


def summaries(records, block, block_cfg, repeats, comparison):
    base = {'block': block, 'comparison': comparison}
    repeat_rows, family_rows, class_rows = [], [], []
    families = list(block_cfg['families'])
    for family in families:
        scopes = [('repeat', r) for r in repeats] + [('pooled_repeats', None)]
        for scope, r in scopes:
            agg = _aggregate(records, block_cfg, family, r, len(repeats))
            row = {**base, 'family': family, 'scope': scope, 'repeat': r if r is not None else '',
                   'contexts': agg['contexts'], 'records_evaluated': agg['records_evaluated'],
                   'weight_per_context': agg['weight_per_context'], 'weight_sum': agg['weight_sum'],
                   'candidate_bce': agg['L_candidate'], 'reference_bce': agg['L_reference'],
                   'contrast_D': agg['D'], 'relative_percent': relative_percent(agg['D'], agg['L_reference']),
                   'relative_numerator': agg['D'], 'relative_denominator': agg['L_reference']}
            (repeat_rows if scope == 'repeat' else family_rows).append(row)
            for y in (0, 1):
                W, E = agg[f'W_{y}'], agg[f'E_{y}']
                class_rows.append({**base, 'family': family, 'scope': scope, 'repeat': r if r is not None else '',
                                   'class': y, 'W_y': W, 'E_y': E,
                                   'conditional_contrast': E / W if W > 0 else None,
                                   'conditional_status': 'defined' if W > 0 else 'empty_class',
                                   'candidate_contribution': agg[f'L_candidate_y{y}'],
                                   'reference_contribution': agg[f'L_reference_y{y}'],
                                   'D_total': agg['D'], 'W_total': agg['W_0'] + agg['W_1'],
                                   'E_sum_minus_D': agg['E_0'] + agg['E_1'] - agg['D']})
    hmf = []
    if 'half' in families and 'full' in families:
        fam = {r['family']: r for r in family_rows}
        a, b = fam['half'], fam['full']
        hmf.append({**base, 'scale': 'absolute', 'half_effect': a['contrast_D'], 'full_effect': b['contrast_D'],
                    'half_minus_full': a['contrast_D'] - b['contrast_D']})
        hmf.append({**base, 'scale': 'relative_percent', 'half_effect': a['relative_percent'],
                    'full_effect': b['relative_percent'],
                    'half_minus_full': a['relative_percent'] - b['relative_percent']})
    return repeat_rows, family_rows, class_rows, hmf


def record_masses(entries):
    keys = np.concatenate([e[0] for e in entries])
    pos = np.concatenate([e[1] for e in entries])
    neg = np.concatenate([e[2] for e in entries])
    frame = pd.DataFrame({'key': keys, 'P': pos, 'N': neg}).groupby('key', sort=True).sum()
    return frame.index.to_numpy().astype(str), frame['P'].to_numpy(), frame['N'].to_numpy()


def concentration(keys, P, N, qs=QS):
    keys = np.asarray(keys).astype(str)
    P = np.asarray(P, dtype=np.float64)
    N = np.asarray(N, dtype=np.float64)
    require(len(np.unique(keys)) == len(keys), 'concentration keys must be unique')
    require((P >= 0).all() and (N >= 0).all(), 'masses must be nonnegative')
    n = len(keys)
    order = np.lexsort((keys, -P))
    Ptot, Ntot = float(P.sum()), float(N.sum())
    D = P - N
    base = {'n_records': n, 'P': Ptot, 'N': Ntot, 'D': Ptot - Ntot,
            'records_positive': int((P > 0).sum()), 'records_negative': int((N > 0).sum()),
            'records_both': int(((P > 0) & (N > 0)).sum())}
    rows = []
    for q in qs:
        k = min(n, int(math.ceil(q * n - 1e-12)))
        top = order[:k]
        top_p = float(P[top].sum())
        share = top_p / Ptot if Ptot > 0 else None
        rows.append({**base, 'q': q, 'k': k, 'k_fraction': k / n if n else None, 'top_P': top_p,
                     'share_denominator_P': Ptot, 'concentration_share': share,
                     'share_status': 'defined' if Ptot > 0 else 'zero_positive_mass',
                     'top_signed_D': float(D[top].sum())})
    return rows


def concentration_tables(triples, block, block_cfg, repeats, comparison, qs=QS):
    rows = []
    for family in block_cfg['families']:
        scopes = [('repeat', r) for r in repeats] + [('pooled_repeats', None)]
        for scope, r in scopes:
            R = 1 if r is not None else len(repeats)
            w = context_weight(block_cfg, family, R)
            entries = []
            for rec, keys, d in triples:
                if rec['family'] != family or (r is not None and int(rec['repeat']) != r):
                    continue
                scale = w / rec['n']
                entries.append((keys, scale * np.maximum(d, 0), scale * np.maximum(-d, 0)))
            require(entries, 'no entries for concentration')
            k, P, N = record_masses(entries)
            for item in concentration(k, P, N, qs):
                rows.append({'block': block, 'comparison': comparison, 'family': family, 'scope': scope,
                             'repeat': r if r is not None else '', **item})
    return rows
