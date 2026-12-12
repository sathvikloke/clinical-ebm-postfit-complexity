from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import distributions as dist
from . import losses
from .inputs import guard, read_bytes, require, root, sha_bytes

D1_TABLES = ('loss_context', 'loss_repeat', 'loss_family', 'loss_by_class', 'loss_concentration',
             'loss_half_minus_full', 'component_distributions', 'component_transfer',
             'probability_distributions', 'confident_errors')
P1_TABLES = ('existing_bce_full_half', 'existing_repeat_bce', 'existing_secondary_metrics',
             'existing_policy_metrics', 'existing_contrasts', 'existing_relative_bce', 'existing_policy_contrasts',
             'existing_primary', 'existing_half_minus_full', 'comparator_matrix', 'arm_catalog',
             'dataset_inventory', 'coefficient_summary', 'profile_count_totals', 'selected_alpha_frequency')
COPY_VERBATIM = ('conditioning_summary.csv',)


def write_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator='\n')
    return path


def read_csv_bytes(data):
    return pd.read_csv(io.BytesIO(data), keep_default_na=True)


def arm_role(arm):
    if arm == 'FREE_MI':
        return 'v9_free_two_component_head', 'v9'
    if arm.startswith('EXACT_A') and arm[7:].isdigit():
        return 'v9_exact_scalar_alpha_grid', 'v9'
    if arm.startswith('CLIPPED_A') and arm[9:].isdigit():
        return 'v9_clipped_scalar_alpha_grid', 'v9'
    if arm.startswith('EXACT_'):
        return 'v9_exact_recalibrated_inherited_selector_choice', 'v9_alias'
    if arm.startswith('CLIPPED_'):
        return 'v9_clipped_recalibrated_inherited_selector_choice', 'v9_alias'
    prefix, _, rest = arm.partition('_')
    source = 'historical_original' if prefix == 'HIST' else 'diabetes_a2_calibration_sensitivity'
    if rest.startswith('A') and rest[1:].isdigit():
        return 'scalar_alpha_grid', source
    if rest.startswith('ADD'):
        return 'additive_ebm_control', source
    if rest in ('HGB4', 'HGB4_F'):
        return 'hgb_ranking_selected_control', source
    if rest == 'HGB4_BCE':
        return 'hgb_selected_by_raw_bce_before_calibration', source
    if rest == 'GLOBAL':
        return 'global_alpha_selected_scalar', source
    return 'selected_scalar_' + rest.lower(), source


def authenticated_v9_tables(cfg, names, counter):
    src = cfg['sources']['portable_index']
    index = json.loads(read_bytes(cfg, src['path'], src['sha256'], counter)[0])
    out = {}
    for name in names:
        key = 'tables/' + name
        require(key in index['files'], 'v9 table absent from portable index: ' + name)
        data, _ = read_bytes(cfg, cfg['v9_tables_root'] + '/' + key, index['files'][key]['sha256'], counter)
        out[name] = data
    return out


def _tag(frame, table, digest):
    frame = frame.copy()
    frame.insert(0, 'source_table', 'docs/results/two_component_analysis_v9/tables/' + table)
    frame.insert(1, 'source_sha256', digest)
    return frame


def _with_roles(frame, column='arm', prefix=''):
    roles = frame[column].map(lambda a: arm_role(a)[0])
    sources = frame[column].map(lambda a: arm_role(a)[1])
    frame = frame.copy()
    frame[prefix + 'arm_role'] = roles
    frame[prefix + 'arm_source'] = sources
    return frame


def primary_arm(dataset):
    return 'NEST_CAL_MIN' if dataset.startswith('smart') else 'NEST_CAL_PAIRED'


def comparator_slots(dataset):
    p = primary_arm(dataset)
    smart = dataset.startswith('smart')
    slots = [('free_head', 'FREE_MI'), ('exact_selected_scalar', 'EXACT_' + p),
             ('original_historical_selected_scalar', 'HIST_' + p), ('exact_unattenuated', 'EXACT_A100'),
             ('historical_global', 'HIST_GLOBAL'),
             ('additive_ebm', 'HIST_ADD_F' if smart else 'HIST_ADD_FIXED'),
             ('hgb_ranking_selected', 'HIST_HGB4_F' if smart else 'HIST_HGB4'),
             ('hgb_raw_bce_selected', None if smart else 'HIST_HGB4_BCE')]
    if dataset == 'diabetes':
        slots += [('a2_selected_scalar', 'A2_' + p), ('a2_additive_ebm', 'A2_ADD_FIXED'),
                  ('a2_hgb_ranking_selected', 'A2_HGB4'), ('a2_hgb_raw_bce_selected', 'A2_HGB4_BCE')]
    return slots


def package_existing(cfg, counter, verify_aliases=True):
    names = list(cfg['packaged_tables']) + ['cell_metrics.csv']
    raw = authenticated_v9_tables(cfg, sorted(set(names) | set(COPY_VERBATIM)), counter)
    digest = {k: sha_bytes(v) for k, v in raw.items()}
    t = {k: read_csv_bytes(v) for k, v in raw.items() if k not in COPY_VERBATIM}
    out = {}
    arm = t['arm_summary.csv']
    out['existing_bce_full_half'] = _with_roles(_tag(arm[arm.metric == 'bce'], 'arm_summary.csv', digest['arm_summary.csv']))
    out['existing_secondary_metrics'] = _with_roles(_tag(arm[arm.metric != 'bce'], 'arm_summary.csv', digest['arm_summary.csv']))
    pol = t['policy_summary.csv']
    out['existing_policy_metrics'] = _with_roles(_tag(pol, 'policy_summary.csv', digest['policy_summary.csv']))
    rep = t['repeat_metrics.csv']
    out['existing_repeat_bce'] = _with_roles(_tag(rep[rep.metric == 'bce'], 'repeat_metrics.csv', digest['repeat_metrics.csv']))
    for key, name in (('existing_contrasts', 'contrasts.csv'), ('existing_relative_bce', 'relative_bce.csv'),
                      ('existing_policy_contrasts', 'policy_contrasts.csv'), ('existing_primary', 'primary.csv'),
                      ('existing_half_minus_full', 'half_minus_full.csv')):
        f = _tag(t[name], name, digest[name])
        f = _with_roles(_with_roles(f, 'candidate', 'candidate_'), 'reference', 'reference_')
        out[key] = f
    out['dataset_inventory'] = _tag(t['dataset_inventory.csv'], 'dataset_inventory.csv', digest['dataset_inventory.csv'])
    out['coefficient_summary'] = _tag(t['coefficient_summary.csv'], 'coefficient_summary.csv', digest['coefficient_summary.csv'])
    pc = t['profile_counts.csv']
    cols = ['n', 'events', 'tp', 'fp', 'tn', 'fn', 'probability_zero', 'probability_one', 'below_bce_clip', 'above_bce_clip', 'flagged']
    agg = pc.groupby(['dataset', 'family', 'arm'], sort=True).agg(contexts=('context', 'nunique'), **{c: (c, 'sum') for c in cols}).reset_index()
    out['profile_count_totals'] = _with_roles(_tag(agg, 'profile_counts.csv', digest['profile_counts.csv']))
    rows, catalog = [], []
    datasets = list(dict.fromkeys(arm.dataset))
    for ds in datasets:
        arms_here = set(arm.loc[arm.dataset == ds, 'arm'])
        for a in sorted(arms_here):
            role, source = arm_role(a)
            catalog.append({'dataset': ds, 'arm': a, 'arm_role': role, 'arm_source': source})
        for family in sorted(set(arm.loc[arm.dataset == ds, 'family'])):
            for slot, a in comparator_slots(ds):
                for kind, frame in (('metric', arm), ('policy', pol)):
                    sub = frame[(frame.dataset == ds) & (frame.family == family) & (frame.arm == a)] if a else frame.iloc[0:0]
                    metrics = (['pauc', 'ap', 'auroc', 'bce', 'brier'] if kind == 'metric'
                               else ['sensitivity', 'specificity', 'ppv', 'npv', 'flagged'])
                    for m in metrics:
                        hit = sub[sub.metric == m]
                        base = {'dataset': ds, 'family': family, 'slot': slot, 'arm': a or '', 'kind': kind, 'metric': m}
                        if len(hit) == 1:
                            h = hit.iloc[0]
                            rows.append({**base, 'availability': 'available', 'point': h.point, 'ci_lower': h.ci_lower,
                                         'ci_upper': h.ci_upper, 'n_valid': h.n_valid, 'status': h.status,
                                         'interval_label': h.interval_label})
                        else:
                            require(len(hit) == 0, 'duplicate comparator row')
                            rows.append({**base, 'availability': 'unavailable_no_companion' if a is None else 'unavailable_absent_arm',
                                         'point': None, 'ci_lower': None, 'ci_upper': None, 'n_valid': None,
                                         'status': 'unavailable', 'interval_label': cfg['interval_label']})
    out['comparator_matrix'] = pd.DataFrame(rows)
    out['arm_catalog'] = pd.DataFrame(catalog)
    out['selected_alpha_frequency'], alias_checks = selected_alpha_frequency(cfg, counter, verify_aliases)
    digest['alias_verification'] = alias_checks
    verbatim = {name: raw[name] for name in COPY_VERBATIM}
    return out, verbatim, digest


def selected_alpha_frequency(cfg, counter, verify=True):
    s8 = cfg['sources']['selector_frequency_v8']
    s7 = cfg['sources']['selected_alpha_v7']
    f8 = read_csv_bytes(read_bytes(cfg, s8['path'], s8['sha256'], counter)[0])
    f7 = read_csv_bytes(read_bytes(cfg, s7['path'], s7['sha256'], counter)[0])
    alphas = [float(a) for a in cfg['alpha_values']]
    rows = []
    for (ds, fam, rule), g in f8.groupby(['dataset', 'family', 'rule'], sort=True):
        denom = int(g.contexts.sum())
        counts = {float(a): int(c) for a, c in zip(g.selected_alpha, g.contexts)}
        require(set(counts) <= set(alphas), 'unexpected alpha')
        for a in alphas:
            rows.append({'source': s8['path'], 'source_sha256': s8['sha256'], 'dataset': ds, 'family': fam, 'selector': rule,
                         'alpha': a, 'contexts_selected': counts.get(a, 0), 'contexts_denominator': denom})
    f7 = f7.assign(family=f7.context.str.split('/').str[0])
    for (fam, rule), g in f7.groupby(['family', 'selector'], sort=True):
        denom = int(len(g))
        require(g.context.nunique() == denom, 'duplicate v7 context selections')
        counts = g.selected_alpha.astype(float).value_counts().to_dict()
        for a in alphas:
            rows.append({'source': s7['path'], 'source_sha256': s7['sha256'], 'dataset': 'smart_development', 'family': fam,
                         'selector': rule, 'alpha': a, 'contexts_selected': int(counts.get(a, 0)), 'contexts_denominator': denom})
    frame = pd.DataFrame(rows)
    checks = verify_primary_alpha(cfg, frame, counter) if verify else 'not_performed_in_aggregate_only_replay'
    return frame, checks


def verify_primary_alpha(cfg, frame, counter):
    manifest = json.loads(read_bytes(cfg, cfg['sources']['analysis_inputs']['path'], cfg['sources']['analysis_inputs']['sha256'], counter)[0])
    ref = manifest['aliases']['references']
    aliases = read_csv_bytes(read_bytes(cfg, ref['path'], ref['sha256'], counter)[0])
    sel = aliases[(aliases.alias_kind == 'INHERITED_SELECTOR_CHOICE') & (aliases.primary_arm.astype(str) == 'True')
                  & aliases.v9_profile.str.startswith('EXACT_')]
    sel = sel.assign(dataset=sel.context_id.str.split('/').str[0], family=sel.lane)
    checks = []
    for (exp, ds, fam, arm), g in sel.groupby(['source_experiment', 'dataset', 'family', 'arm'], sort=True):
        counts = g.historical_alpha.astype(float).value_counts().to_dict()
        target = frame[(frame.dataset == ds) & (frame.family == fam) & (frame.selector == arm)]
        require(len(target) == len(cfg['alpha_values']), 'primary alpha frequency coverage: ' + ds)
        for _, row in target.iterrows():
            require(int(counts.get(float(row.alpha), 0)) == int(row.contexts_selected),
                    f'primary alpha frequency disagrees with v9 alias registry: {exp} {ds} {fam} {row.alpha}')
        checks.append((exp, ds, fam, arm, int(len(g))))
    require(len(checks) >= 9, 'primary alpha verification incomplete')
    return checks


def build_d1(cfg, f0_sha, pair_loader, component_loader, v9_tables):
    tables = {name: [] for name in D1_TABLES}
    extra = {'definition_version': cfg['definition_version'], 'd1_f0_sha256': f0_sha}
    repeats = [int(r) for r in cfg['repeats']]
    contexts_done = []
    primary = v9_tables['primary.csv']
    for block, bc in cfg['blocks'].items():
        pairs = pair_loader(block)
        triples = losses.context_records(pairs)
        records = [t[0] for t in triples]
        losses.check_coverage(records, block, bc, repeats)
        comparison = cfg['candidate'] + '_minus_' + bc['reference']
        for rec in records:
            R = len(repeats)
            w = losses.context_weight(bc, rec['family'], R)
            tables['loss_context'].append({'comparison': comparison, **rec, 'half': '' if rec['half'] is None else rec['half'],
                                           'pooled_context_weight': w, **extra})
        rep, fam, cls, hmf = losses.summaries(records, block, bc, repeats, comparison)
        for row in fam:
            p = primary[(primary.dataset == block) & (primary.family == row['family']) & (primary.id == 'C01')]
            a = p[p.scale == 'absolute']
            r = p[p.scale == 'relative_percent']
            row.update(v9_ci_lower_absolute=float(a.ci_lower.iloc[0]), v9_ci_upper_absolute=float(a.ci_upper.iloc[0]),
                       v9_ci_lower_relative=float(r.ci_lower.iloc[0]), v9_ci_upper_relative=float(r.ci_upper.iloc[0]),
                       interval_label=cfg['interval_label'], ranges_source='copied_from_v9_primary_csv')
        for name, rows in (('loss_repeat', rep), ('loss_family', fam), ('loss_by_class', cls), ('loss_half_minus_full', hmf)):
            tables[name].extend({**x, **extra} for x in rows)
        for x in losses.concentration_tables(triples, block, bc, repeats, comparison, tuple(cfg['definitions']['concentration_q'])):
            tables['loss_concentration'].append({**x, **extra})
        for pair in pairs:
            meta = {'block': block, 'context': pair['context'], 'family': pair['family'], 'repeat': pair['repeat'],
                    'fold': pair['fold'], 'half': '' if pair['half'] is None else pair['half']}
            train, evaluation = component_loader(block, pair)
            tables['component_distributions'] += [{**x, **extra} for x in dist.component_rows(meta, 'train_oof', train['z'], train['I'], train['y'])]
            tables['component_distributions'] += [{**x, **extra} for x in dist.component_rows(meta, 'evaluation_final_parent', evaluation['z'], evaluation['I'], pair['y'])]
            tables['component_transfer'] += [{**x, **extra} for x in dist.transfer_rows(meta, dist.components(train['z'], train['I']), dist.components(evaluation['z'], evaluation['I']))]
            for arm_name, key in ((cfg['candidate'], 'p_candidate'), (bc['reference'], 'p_reference')):
                tables['probability_distributions'] += [{**x, **extra} for x in dist.probability_rows(meta, arm_name, pair['y'], pair[key])]
                tables['confident_errors'] += [{**x, **extra} for x in dist.confident_rows(meta, arm_name, pair['y'], pair[key], tuple(cfg['definitions']['confidence_tau']))]
            contexts_done.append(pair['context'])
    require(len(contexts_done) == cfg['expected_contexts'] and len(set(contexts_done)) == len(contexts_done), 'D1 context coverage')
    return {k: pd.DataFrame(v) for k, v in tables.items()}, contexts_done


def _err(a, b):
    a, b = float(a), float(b)
    require(np.isfinite(a) == np.isfinite(b), 'finite pattern mismatch')
    return abs(a - b) if np.isfinite(a) else 0.0


def reconcile(cfg, tables, v9):
    tol = float(cfg['definitions']['reconciliation_tolerance'])
    cand = cfg['candidate']
    out = {'cell_metrics': [0.0, 0], 'repeat_metrics': [0.0, 0], 'primary': [0.0, 0], 'half_minus_full': [0.0, 0]}
    cm = v9['cell_metrics.csv']
    cm = cm[cm.metric == 'bce'].set_index(['context', 'arm'])
    for _, r in tables['loss_context'].iterrows():
        ref = cfg['blocks'][r.block]['reference']
        for arm, col in ((cand, 'candidate_bce'), (ref, 'reference_bce')):
            h = cm.loc[(r.context, arm)]
            require(int(h.n) == int(r.n) and int(h.events) == int(r.n1), 'cell count mismatch: ' + r.context)
            out['cell_metrics'][0] = max(out['cell_metrics'][0], _err(h.point, r[col]))
            out['cell_metrics'][1] += 1
    rm = v9['repeat_metrics.csv']
    rm = rm[(rm.metric == 'bce') & (rm.kind == 'metric')].set_index(['dataset', 'family', 'arm', 'repeat'])
    for _, r in tables['loss_repeat'].iterrows():
        ref = cfg['blocks'][r.block]['reference']
        for arm, col in ((cand, 'candidate_bce'), (ref, 'reference_bce')):
            h = rm.loc[(r['block'], r['family'], arm, int(r['repeat']))]
            out['repeat_metrics'][0] = max(out['repeat_metrics'][0], _err(h.point, r[col]))
            out['repeat_metrics'][1] += 1
    pm = v9['primary.csv']
    rep = tables['loss_repeat']
    for _, r in tables['loss_family'].iterrows():
        p = pm[(pm.dataset == r.block) & (pm.family == r.family) & (pm.id == 'C01')]
        require(len(p) == 2 and p.reference.iloc[0] == cfg['blocks'][r.block]['reference'], 'primary row coverage')
        a = p[p.scale == 'absolute'].iloc[0]
        rel = p[p.scale == 'relative_percent'].iloc[0]
        errs = [_err(a.point, r.contrast_D), _err(a.candidate_mean, r.candidate_bce), _err(a.reference_mean, r.reference_bce),
                _err(rel.point, r.relative_percent)]
        for year in cfg['repeats']:
            rr = rep[(rep['block'] == r['block']) & (rep['family'] == r['family']) & (rep['repeat'].astype(str) == str(year))].iloc[0]
            errs.append(_err(a['diff_r%d' % year], rr.contrast_D))
        out['primary'][0] = max(out['primary'][0], *errs)
        out['primary'][1] += len(errs)
    hm = v9['half_minus_full.csv']
    for _, r in tables['loss_half_minus_full'].iterrows():
        h = hm[(hm.dataset == r.block) & (hm.id == 'C01') & (hm.metric == 'bce') & (hm.scale == r.scale)]
        require(len(h) == 1, 'half_minus_full row coverage')
        h = h.iloc[0]
        errs = [_err(h.point, r.half_minus_full), _err(h.half_effect, r.half_effect), _err(h.full_effect, r.full_effect)]
        out['half_minus_full'][0] = max(out['half_minus_full'][0], *errs)
        out['half_minus_full'][1] += len(errs)
    result = {k: {'max_abs_discrepancy': v[0], 'comparisons': v[1], 'tolerance': tol} for k, v in out.items()}
    result['passed'] = all(v[0] <= tol for v in out.values()) and all(v[1] > 0 for v in out.values())
    return result


P1_MAP = {
    'existing_bce_full_half': ('arm_summary.csv', 'metric == bce; all arms, families', 'copy with arm role labels'),
    'existing_secondary_metrics': ('arm_summary.csv', 'metric in pauc, ap, auroc, brier', 'copy with arm role labels'),
    'existing_policy_metrics': ('policy_summary.csv', 'all rows', 'copy with arm role labels'),
    'existing_repeat_bce': ('repeat_metrics.csv', 'metric == bce', 'copy with arm role labels'),
    'existing_contrasts': ('contrasts.csv', 'all rows', 'copy with candidate/reference role labels'),
    'existing_relative_bce': ('relative_bce.csv', 'all rows', 'copy with candidate/reference role labels'),
    'existing_policy_contrasts': ('policy_contrasts.csv', 'all rows', 'copy with candidate/reference role labels'),
    'existing_primary': ('primary.csv', 'all rows', 'copy with candidate/reference role labels'),
    'existing_half_minus_full': ('half_minus_full.csv', 'all rows', 'copy with candidate/reference role labels'),
    'comparator_matrix': ('arm_summary.csv;policy_summary.csv', 'dataset/family/slot arms', 'reshape; absent companions marked unavailable'),
    'arm_catalog': ('arm_summary.csv', 'distinct dataset/arm', 'role classification'),
    'dataset_inventory': ('dataset_inventory.csv', 'all rows', 'copy'),
    'coefficient_summary': ('coefficient_summary.csv', 'all rows', 'copy'),
    'profile_count_totals': ('profile_counts.csv', 'group by dataset/family/arm', 'sum of counts, distinct contexts'),
}

D1_MAP = {
    'loss_context': 'per-context candidate/reference BCE sums and contrast',
    'loss_repeat': 'w_c=1/(F*H) weighted per-repeat totals',
    'loss_family': 'w_c=1/(3*F*H) weighted totals; ranges copied from v9 primary.csv',
    'loss_by_class': 'class weights W_y and contributions E_y',
    'loss_concentration': 'record-level P_i/N_i collapsed then top-q shares',
    'loss_half_minus_full': 'half contrast minus full contrast',
    'component_distributions': 'M=z-I, I, z summaries by panel and class',
    'component_transfer': 'evaluation components standardized by training OOF location/scale',
    'probability_distributions': 'FREE_MI and selected exact probability summaries by class',
    'confident_errors': 'confident error counts at tau 0.90 and 0.99',
}


def source_map(cfg, report_receipt, export_receipt, f0_sha):
    rows = []
    digests = report_receipt['source_table_sha256']
    for name, (src, filt, transform) in P1_MAP.items():
        srcs = src.split(';')
        rows.append({'output': 'existing/' + name + '.csv',
                     'source_path': ';'.join(cfg['v9_tables_root'] + '/tables/' + s for s in srcs),
                     'source_sha256': ';'.join(digests[s] for s in srcs), 'filter_keys': filt,
                     'transformation': transform, 'evidence_level': 'aggregate_only_replay'})
    rows.append({'output': 'existing/conditioning_summary.csv', 'source_path': cfg['v9_tables_root'] + '/tables/conditioning_summary.csv',
                 'source_sha256': digests['conditioning_summary.csv'], 'filter_keys': 'all rows',
                 'transformation': 'byte-identical copy', 'evidence_level': 'aggregate_only_replay'})
    for item, key in (('selector_frequency_v8', 'public selectors'), ('selected_alpha_v7', 'SMART development selectors')):
        s = cfg['sources'][item]
        rows.append({'output': 'existing/selected_alpha_frequency.csv', 'source_path': s['path'], 'source_sha256': s['sha256'],
                     'filter_keys': key + '; all five alpha values with explicit zeros',
                     'transformation': 'count by dataset/family/selector/alpha; primary rows checked against v9 alias registry at report time',
                     'evidence_level': 'aggregate_only_replay'})
    if export_receipt is not None:
        freeze = cfg['sources']['analysis_freeze']
        reg = cfg['sources']['context_registry']
        for name, transform in D1_MAP.items():
            comp = name.startswith('component')
            rows.append({'output': name + '.csv',
                         'source_path': reg['path'] + ' (train_inputs and evaluation components per context)' if comp
                         else freeze['path'] + ' (FREE_MI and selected exact v9 predictions; v9 evaluation labels)',
                         'source_sha256': reg['sha256'] if comp else freeze['sha256'],
                         'filter_keys': 'all 183 contexts; ' + ('both panels' if comp else 'FREE_MI and EXACT_NEST_CAL_MIN (SMART) or EXACT_NEST_CAL_PAIRED (public)'),
                         'transformation': transform + '; D1 F0 ' + f0_sha,
                         'evidence_level': 'private_record_level_reproduction_required'})
        rows.append({'output': 'loss_repeat.csv;loss_family.csv;loss_half_minus_full.csv', 'source_path': cfg['portable_root'] + '/loss_context.csv',
                     'source_sha256': export_receipt['tables']['loss_context.csv']['sha256'], 'filter_keys': 'all rows',
                     'transformation': 'aggregate-only rebuild from context sums', 'evidence_level': 'aggregate_only_replay'})
    return pd.DataFrame(rows)
