from __future__ import annotations

import numpy as np

QUANTILES = (0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99)
EDGES = (-np.inf, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, np.inf)
TAUS = (0.90, 0.99)
CLIP = 1e-15


def qname(q):
    return 'q%02d' % int(round(q * 100))


def summary(x, quantiles=QUANTILES):
    x = np.asarray(x, dtype=np.float64)
    finite = np.isfinite(x)
    v = x[finite]
    row = {'count': int(len(x)), 'finite': int(finite.sum())}
    if len(v) == 0:
        row.update(mean=None, sd=None, minimum=None, maximum=None, **{qname(q): None for q in quantiles},
                   summary_status='empty')
        return row
    qv = np.quantile(v, quantiles, method='linear')
    row.update(mean=float(v.mean()), sd=float(np.sqrt(np.mean((v - v.mean()) ** 2))),
               minimum=float(v.min()), maximum=float(v.max()),
               **{qname(q): float(val) for q, val in zip(quantiles, qv)}, summary_status='defined')
    return row


def pearson(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) < 2:
        return None, 'insufficient_records'
    sa = np.sqrt(np.mean((a - a.mean()) ** 2))
    sb = np.sqrt(np.mean((b - b.mean()) ** 2))
    if sa == 0 or sb == 0:
        return None, 'constant_component'
    return float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb)), 'defined'


def components(z, I):
    z = np.asarray(z, dtype=np.float64)
    I = np.asarray(I, dtype=np.float64)
    return {'M': z - I, 'I': I, 'z': z}


def component_rows(meta, panel, z, I, y):
    comp = components(z, I)
    y = np.asarray(y)
    rows = []
    for cls, mask in (('all', np.ones(len(y), dtype=bool)), ('0', y == 0), ('1', y == 1)):
        r, status = pearson(comp['M'][mask], comp['I'][mask])
        for name in ('M', 'I', 'z'):
            rows.append({**meta, 'panel': panel, 'class': cls, 'component': name,
                         **summary(comp[name][mask]), 'pearson_M_I': r, 'pearson_status': status})
    return rows


def transfer_rows(meta, train, evaluation):
    rows = []
    edges = np.asarray(EDGES)
    for name in ('M', 'I', 'z'):
        t = np.asarray(train[name], dtype=np.float64)
        e = np.asarray(evaluation[name], dtype=np.float64)
        mu = float(t.mean())
        sigma = float(np.sqrt(np.mean((t - mu) ** 2)))
        q01, q99 = np.quantile(t, [0.01, 0.99], method='linear')
        row = {**meta, 'component': name, 'n_train': len(t), 'n_evaluation': len(e),
               'train_mean': mu, 'train_sd': sigma, 'train_q01': float(q01), 'train_q99': float(q99),
               'evaluation_mean': float(e.mean()),
               'evaluation_sd': float(np.sqrt(np.mean((e - e.mean()) ** 2))),
               'evaluation_below_train_q01': int((e < q01).sum()),
               'evaluation_above_train_q99': int((e > q99).sum()),
               'fraction_below_train_q01': float((e < q01).mean()),
               'fraction_above_train_q99': float((e > q99).mean())}
        if sigma > 0:
            s = (e - mu) / sigma
            row.update(mean_shift_train_sd=(row['evaluation_mean'] - mu) / sigma,
                       sd_ratio=row['evaluation_sd'] / sigma, standardized_status='defined')
            counts = bin_counts(s)
        else:
            row.update(mean_shift_train_sd=None, sd_ratio=None, standardized_status='zero_train_scale')
            counts = [None] * (len(edges) - 1)
        for i, c in enumerate(counts):
            row[f'bin{i}_count'] = c
            row[f'bin{i}_fraction'] = None if c is None else c / len(e)
        rows.append(row)
    return rows


def bin_counts(s):
    s = np.asarray(s, dtype=np.float64)
    edges = np.asarray(EDGES)
    idx = np.searchsorted(edges, s, side='right') - 1
    idx = np.clip(idx, 0, len(edges) - 2)
    return [int((idx == i).sum()) for i in range(len(edges) - 1)]


def probability_rows(meta, arm, y, p):
    y = np.asarray(y)
    p = np.asarray(p, dtype=np.float64)
    rows = []
    for cls, mask in (('all', np.ones(len(y), dtype=bool)), ('0', y == 0), ('1', y == 1)):
        v = p[mask]
        rows.append({**meta, 'arm': arm, 'class': cls, **summary(v),
                     'exact_zero': int((v == 0).sum()), 'exact_one': int((v == 1).sum()),
                     'below_clip': int((v < CLIP).sum()), 'above_clip': int((v > 1 - CLIP).sum())})
    return rows


def confident_rows(meta, arm, y, p, taus=TAUS):
    y = np.asarray(y)
    p = np.asarray(p, dtype=np.float64)
    n, n0, n1 = len(y), int((y == 0).sum()), int((y == 1).sum())
    rows = []
    for tau in taus:
        e0 = int(((y == 0) & (p >= tau)).sum())
        e1 = int(((y == 1) & (p <= 1 - tau)).sum())
        rows.append({**meta, 'arm': arm, 'tau': tau, 'n': n, 'n_class0': n0, 'n_class1': n1,
                     'confident_errors_class0': e0, 'confident_errors_class1': e1,
                     'confident_errors_total': e0 + e1,
                     'rate_all_records': (e0 + e1) / n if n else None,
                     'rate_class0': e0 / n0 if n0 else None, 'rate_class1': e1 / n1 if n1 else None,
                     'class0_status': 'defined' if n0 else 'empty_class',
                     'class1_status': 'defined' if n1 else 'empty_class'})
    return rows
