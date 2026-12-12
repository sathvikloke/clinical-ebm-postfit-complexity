import hashlib
import json
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] / 'ecg-as-study'
ROOTS = {v: REPO / 'docs/results' / name for v, name in {
    'v9': 'two_component_analysis_v9',
    'v10': 'regularized_head_analysis_v10',
    'v11': 'termwise_analysis_v11'}.items()}
SOURCE_MAP = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def row(version, table, **criteria):
    path = ROOTS[version] / 'tables' / (table + '.csv')
    df = pd.read_csv(path)
    selected = df.loc[pd.concat([df[k].eq(v) for k, v in criteria.items()], axis=1).all(axis=1)]
    if len(selected) != 1:
        raise ValueError((version, table, criteria, len(selected)))
    result = selected.iloc[0]
    identity = json.dumps([version, table, criteria], sort_keys=True)
    SOURCE_MAP[identity] = {'path': str(path.relative_to(REPO)), 'sha256': sha(path),
                            'row': json.loads(result.to_json())}
    return result


def relative(version, block, candidate, reference, family='full'):
    return row(version, 'relative_bce', dataset=block, family=family,
               candidate=candidate, reference=reference)


def mean(block, arm, family='full'):
    return row('v11', 'arm_summary', dataset=block, family=family, arm=arm, metric='bce')['point']


def band(item):
    return f"${item.point:+.2f}\\%$ (range $[{item.ci_lower:+.2f},{item.ci_upper:+.2f}]\\%$)"


def main():
    receipt = json.loads((ROOTS['v11'] / 'ANALYSIS_RECEIPT.json').read_text())
    if receipt['status'] != 'COMPLETE_INDEPENDENTLY_REVIEWED':
        raise RuntimeError('Complete independent review is required')
    for v in ROOTS.values():
        if not (v / 'INDEPENDENT_NUMERICAL_REVIEW.md').is_file():
            raise RuntimeError('Missing numerical review: ' + str(v))
    sm = relative('v9', 'smart_transport', 'HIST_NEST_CAL_MIN', 'HIST_GLOBAL')
    ar = relative('v9', 'arrhythmia', 'HIST_NEST_CAL_PAIRED', 'HIST_GLOBAL')
    rf = relative('v10', 'smart_transport', 'RIDGE_MI_NESTED', 'EXACT_NEST_CAL_MIN')
    ah = relative('v10', 'arrhythmia', 'RIDGE_MI_NESTED', 'EXACT_NEST_CAL_PAIRED', 'half')
    af = relative('v10', 'arrhythmia', 'RIDGE_MI_NESTED', 'EXACT_NEST_CAL_PAIRED')
    fv = relative('v10', 'arrhythmia', 'RIDGE_MI_NESTED', 'FREE_MI', 'half')
    sf = relative('v9', 'smart_transport', 'FREE_MI', 'EXACT_NEST_CAL_MIN')
    sh = relative('v9', 'smart_development', 'HIST_NEST_CAL_MIN', 'HIST_LEGACY_CAL_MIN', 'half')
    sg = relative('v9', 'smart_development', 'HIST_NEST_CAL_MIN', 'HIST_GLOBAL', 'half')
    bt = row('v10', 'contrasts', dataset='smart_transport', family='full', candidate='RIDGE_MI_NESTED',
             reference='EXACT_NEST_CAL_MIN', metric='brier')
    tw = relative('v11', 'smart_transport', 'TERMWISE_NNL1_LOCAL', 'EXACT_NEST_CAL_MIN')
    ta = relative('v11', 'arrhythmia', 'TERMWISE_NNL1_LOCAL', 'EXACT_NEST_CAL_PAIRED')
    tc = relative('v11', 'ctg', 'TERMWISE_NNL1_LOCAL', 'HIST_ADD_FIXED')
    td = relative('v11', 'diabetes', 'TERMWISE_NNL1_LOCAL', 'HIST_HGB4')
    matrix = []
    for block in ('smart_transport', 'smart_development', 'ctg', 'arrhythmia', 'diabetes'):
        for family in (('full',) if block == 'smart_transport' else ('full', 'half')):
            reference = 'EXACT_NEST_CAL_MIN' if block.startswith('smart') else 'EXACT_NEST_CAL_PAIRED'
            matrix.append(relative('v11', block, 'TERMWISE_NNL1_LOCAL', reference, family))
    if len(matrix) != 9 or not all(r.point > 0 and r.ci_lower > 0 for r in matrix):
        raise RuntimeError('Termwise headline does not match all nine primary rows')
    names = {'smart_transport': 'SMART geographic', 'ctg': 'CTG', 'arrhythmia': 'Arrhythmia',
             'diabetes': 'Diabetes', 'smart_development': 'SMART development'}
    table, table_values = [], []
    for block, label in names.items():
        smart = block.startswith('smart')
        arms = ['HIST_GLOBAL', 'EXACT_NEST_CAL_MIN' if smart else 'EXACT_NEST_CAL_PAIRED',
                'FREE_MI', 'RIDGE_MI_NESTED', 'TERMWISE_NNL1_LOCAL',
                'HIST_ADD_F' if smart else 'HIST_ADD_FIXED', 'HIST_HGB4_F' if smart else 'HIST_HGB4']
        values = [mean(block, arm) for arm in arms]
        table.append(label + ' & ' + ' & '.join(f'{v:.6f}' for v in values) + r'\\')
        table_values.append([label, *values])
    replacements = {
        'SMART_SCALAR_GAIN': f'{-sm.point:.2f}', 'ARR_SCALAR_GAIN': f'{-ar.point:.2f}',
        'SMART_RIDGE_GAIN': f'{-rf.point:.2f}', 'ARR_HALF_RIDGE_LOSS': f'{ah.point:.2f}',
        'SMART_GLOBAL': f'{sm.reference_mean:.6f}', 'SMART_SELECTED': f'{sm.candidate_mean:.6f}',
        'ARR_GLOBAL': f'{ar.reference_mean:.6f}', 'ARR_SELECTED': f'{ar.candidate_mean:.6f}',
        'SMART_SCALAR_RANGE': band(sm), 'ARR_SCALAR_RANGE': band(ar), 'RESULT_ROWS': '\n'.join(table),
        'SMART_HALF_NEST_GAIN': f'{-sh.point:.2f}', 'SMART_HALF_GLOBAL_LOSS': f'{sg.point:.2f}',
        'SMART_FREE_GAIN': f'{-sf.point:.2f}', 'SMART_RIDGE_RANGE': band(rf),
        'SMART_RIDGE_BCE': f'{rf.candidate_mean:.6f}', 'SMART_RIDGE_BRIER': f'{-bt.point:.6f}',
        'ARR_HALF_FREE_BCE': f'{mean("arrhythmia", "FREE_MI", "half"):.6f}',
        'ARR_HALF_SCALAR_BCE': f'{mean("arrhythmia", "EXACT_NEST_CAL_PAIRED", "half"):.6f}',
        'ARR_HALF_RIDGE_BCE': f'{ah.candidate_mean:.6f}', 'ARR_HALF_RIDGE_VS_FREE_GAIN': f'{-fv.point:.2f}',
        'ARR_HALF_RIDGE_RANGE': band(ah), 'ARR_FULL_RIDGE_RANGE': band(af),
        'TERMWISE_MIN_LOSS': f'{min(r.point for r in matrix):.2f}',
        'TERMWISE_MAX_LOSS': f'{max(r.point for r in matrix):.2f}',
        'SMART_TERMWISE_RANGE': band(tw), 'ARR_TERMWISE_RANGE': band(ta),
        'CTG_TERMWISE_ADD_GAIN': f'{-tc.point:.2f}', 'DIAB_TERMWISE_HGB_GAIN': f'{-td.point:.2f}'}
    template = (HERE / 'manuscript.template.tex').read_text()
    prior = (HERE.parent / 'draft_v2/manuscript.tex').read_text()
    entries = {m.group(1): m.group(2).strip() for m in re.finditer(
        r'\\bibitem\{([^}]+)\}(.*?)(?=\\bibitem\{|\\end\{thebibliography\})', prior, re.S)}
    order = list(dict.fromkeys(k for m in re.finditer(r'\\cite\{([^}]+)\}', template)
                              for k in m.group(1).split(',')))
    if not set(order).issubset(entries) or len(order) > 20:
        raise RuntimeError('Reference coverage or limit fails')
    replacements['BIBLIOGRAPHY'] = r'\begin{thebibliography}{' + str(len(order)) + '}\n' + '\n'.join(
        r'\bibitem{' + k + '} ' + entries[k] for k in order) + '\n' + r'\end{thebibliography}'
    output = template
    for key, value in replacements.items():
        output = output.replace('@@' + key + '@@', value)
    if '@@' in output or '\u2014' in output or ';' in output:
        raise RuntimeError('Unresolved placeholder or disallowed prose punctuation')
    for figure in ('operation_print', 'comparison_print', 'arrhythmia_print'):
        if not (HERE / 'assets' / (figure + '.pdf')).is_file():
            raise RuntimeError('Missing figure ' + figure)
    (HERE / 'manuscript.tex').write_text(output)
    evidence = {str(p.relative_to(REPO)): sha(p) for p in [
        REPO / 'configs/regularized_head_v10.json', REPO / 'configs/termwise_v11.json',
        ROOTS['v10'] / 'DIAGNOSTIC_INTERPRETATION.md', ROOTS['v11'] / 'CODEX_ANALYSIS.md',
        ROOTS['v11'] / 'ANALYSIS_RECEIPT.json']}
    (HERE / 'SOURCE_MAP.json').write_text(json.dumps({'rows': SOURCE_MAP, 'substitutions': replacements,
        'principal_table': table_values, 'script_sha256': sha(__file__),
        'template_sha256': sha(HERE / 'manuscript.template.tex'), 'manuscript_sha256': sha(HERE / 'manuscript.tex'),
        'figure_map_sha256': sha(HERE / 'FIGURE_SOURCE_MAP.json'), 'methods_and_diagnostics': evidence,
        'bibliography_source_sha256': sha(HERE.parent / 'draft_v2/manuscript.tex')}, indent=2, allow_nan=False) + '\n')
    print(f'Built v3 from {len(SOURCE_MAP)} authenticated aggregate rows with {len(order)} references')


if __name__ == '__main__':
    main()
