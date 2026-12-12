from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] / 'ecg-as-study'
OUT = HERE / 'assets'
OUT.mkdir(parents=True, exist_ok=True)
SOURCES = {}
RECORDS = []
NAVY = '#163e63'
TEAL = '#147d83'
GRAY = '#6b6b6b'
SETTINGS = [
    ('smart_transport', 'full', 'SMART geog. F'),
    ('smart_development', 'full', 'SMART dev. F'),
    ('smart_development', 'half', 'SMART dev. H'),
    ('ctg', 'full', 'CTG F'),
    ('ctg', 'half', 'CTG H'),
    ('arrhythmia', 'full', 'Arrhythmia F'),
    ('arrhythmia', 'half', 'Arrhythmia H'),
    ('diabetes', 'full', 'Diabetes F'),
    ('diabetes', 'half', 'Diabetes H'),
]

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8.5,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 8,
    'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6,
    'xtick.major.size': 2.5, 'ytick.major.size': 0,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 300,
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
})


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def table(path):
    path = REPO / path
    SOURCES[str(path.relative_to(REPO))] = digest(path)
    return pd.read_csv(path)


def select(frame, source, figure, **criteria):
    mask = pd.Series(True, index=frame.index)
    for key, value in criteria.items():
        mask &= frame[key].eq(value)
    found = frame.loc[mask]
    if len(found) != 1:
        raise ValueError((figure, criteria, len(found)))
    row = found.iloc[0]
    for field in ('point', 'ci_lower', 'ci_upper'):
        if not np.isfinite(row[field]):
            raise ValueError((figure, criteria, field))
    if row['ci_lower'] > row['ci_upper'] or int(row['n_draws']) != 10000:
        raise ValueError((figure, criteria, 'range'))
    RECORDS.append({'figure': figure, 'source': source, 'selection': criteria,
                    'row': json.loads(row.to_json(double_precision=15))})
    return row


def save(fig, stem):
    fig.savefig(OUT / f'{stem}.pdf')
    fig.savefig(OUT / f'{stem}.png', dpi=300)
    plt.close(fig)


def operation():
    fig = plt.figure(figsize=(175 / 25.4, 44 / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    ax.text(.5, .93, 'Post-fit score combinations with fixed EBM functions',
            ha='center', va='center', fontsize=9, fontweight='bold')
    for x in (.333, .666):
        ax.plot([x, x], [.23, .82], color='#b8b8b8', lw=.6)
    columns = [
        (.164, 'Scalar attenuation', r'$q=\sigma\{c+t(M+\alpha I)\}$',
         ['Five fixed attenuation levels', 'OOF scores, smoothed targets', 'Training-only scalar selection']),
        (.5, 'Free and ridge heads', r'$q=\sigma(b+\beta_M M+\beta_I I)$',
         ['Two separately fitted score weights', 'OOF scores, smoothed targets', 'Ridge penalizes both standardized slopes']),
        (.835, 'Termwise L1', r'$q=\sigma\{b+\sum_j w_j f_j\},\quad w_j\geq0$',
         ['Individual native term contributions', 'In-sample term scores, hard labels', 'Penalty ratio selected across clones']),
    ]
    for x, title, formula, lines in columns:
        ax.text(x, .77, title, ha='center', va='center', fontsize=8.5, fontweight='bold')
        ax.text(x, .60, formula, ha='center', va='center', fontsize=9)
        for y, text in zip((.45, .34, .23), lines):
            ax.text(x, y, text, ha='center', va='center', fontsize=7.4)
    ax.plot([.04, .96], [.15, .15], color='#b8b8b8', lw=.6)
    ax.text(.5, .07, 'Shared evaluation records and splits, with separate additive EBM and boosted-tree controls',
            ha='center', va='center', fontsize=7.8)
    save(fig, 'operation_print')


def comparison():
    paths = {
        'v9': 'docs/results/two_component_analysis_v9/tables/relative_bce.csv',
        'v10': 'docs/results/regularized_head_analysis_v10/tables/relative_bce.csv',
        'v11': 'docs/results/termwise_analysis_v11/tables/relative_bce.csv',
    }
    frames = {name: table(path) for name, path in paths.items()}
    fig, axes = plt.subplots(1, 4, figsize=(175 / 25.4, 72 / 25.4), sharey=True)
    fig.subplots_adjust(left=.20, right=.987, bottom=.20, top=.80, wspace=.24)
    y = np.arange(8, -1, -1, dtype=float)
    specs = [
        ('a  Scalar', 'vs calibrated parent', 'v9', None, (-9, 2), [-8, -4, 0]),
        ('b  Free head', 'vs selected scalar', 'v9', 'FREE_MI', (-5, 25), [0, 10, 20]),
        ('c  Ridge head', 'vs selected scalar', 'v10', 'RIDGE_MI_NESTED', (-5, 20), [0, 10, 20]),
        ('d  Termwise', 'vs selected scalar', 'v11', 'TERMWISE_NNL1_LOCAL', (-5, 40), [0, 20, 40]),
    ]
    for ax, (title, subtitle, version, candidate, limits, ticks) in zip(axes, specs):
        ax.text(0, 1.21, title, transform=ax.transAxes, fontweight='bold', fontsize=8.3)
        ax.text(0, 1.10, subtitle, transform=ax.transAxes, fontsize=7.3)
        for i, (dataset, family, label) in enumerate(SETTINGS):
            suffix = 'NEST_CAL_MIN' if dataset.startswith('smart') else 'NEST_CAL_PAIRED'
            a = 'HIST_' + suffix if candidate is None else candidate
            b = 'HIST_GLOBAL' if candidate is None else 'EXACT_' + suffix
            row = select(frames[version], paths[version], 'comparison_print',
                         dataset=dataset, family=family, candidate=a, reference=b)
            marker = 'o' if family == 'full' else '^'
            ax.plot([row.ci_lower, row.ci_upper], [y[i], y[i]], color=NAVY, lw=.85)
            ax.plot([row.ci_lower, row.ci_lower], [y[i] - .10, y[i] + .10], color=NAVY, lw=.75)
            ax.plot([row.ci_upper, row.ci_upper], [y[i] - .10, y[i] + .10], color=NAVY, lw=.75)
            ax.plot(row.point, y[i], marker=marker, markersize=3.8,
                    markerfacecolor=NAVY if family == 'full' else 'white',
                    markeredgecolor=NAVY, markeredgewidth=.85, linestyle='none')
            if row.ci_lower < limits[0] or row.ci_upper > limits[1]:
                raise ValueError((title, dataset, family, 'interval would be clipped'))
        ax.axvline(0, color='#666666', lw=.7, linestyle=(0, (3, 2)), zorder=0)
        for position in (7.5, 5.5, 3.5, 1.5):
            ax.axhline(position, color='#dddddd', lw=.5, zorder=0)
        ax.set_xlim(*limits)
        ax.set_xticks(ticks)
        ax.set_ylim(-.5, 8.5)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.tick_params(axis='y', pad=5)
    axes[0].set_yticks(y, [item[2] for item in SETTINGS])
    fig.text(.59, .063, 'Relative BCE change (%)     Lower favors the first method', ha='center', fontsize=8)
    save(fig, 'comparison_print')


def arrhythmia():
    path = 'docs/results/termwise_analysis_v11/tables/arm_summary.csv'
    frame = table(path)
    arms = [
        ('HIST_GLOBAL', 'Parent'),
        ('EXACT_NEST_CAL_PAIRED', 'Scalar'),
        ('FREE_MI', 'Free'),
        ('RIDGE_MI_NESTED', 'Ridge'),
        ('TERMWISE_NNL1_LOCAL', 'Termwise'),
        ('HIST_ADD_FIXED', 'Additive'),
    ]
    fig, ax = plt.subplots(figsize=(85 / 25.4, 50 / 25.4))
    fig.subplots_adjust(left=.23, right=.985, bottom=.23, top=.82)
    for family, offset, color, marker, label in [
        ('full', .13, NAVY, 'o', 'Full training'),
        ('half', -.13, TEAL, '^', 'Half training'),
    ]:
        for i, (arm, display) in enumerate(arms):
            row = select(frame, path, 'arrhythmia_print', dataset='arrhythmia',
                         family=family, arm=arm, metric='bce')
            pos = 5 - i + offset
            ax.plot([row.ci_lower, row.ci_upper], [pos, pos], color=color, lw=.8)
            ax.plot(row.point, pos, marker=marker, color=color, markersize=3.6,
                    markerfacecolor=color if family == 'full' else 'white',
                    markeredgewidth=.8, linestyle='none', label=label if i == 0 else None)
    ax.set_yticks(range(5, -1, -1), [a[1] for a in arms])
    ax.set_ylim(-.5, 5.5)
    ax.set_xlim(.33, .70)
    ax.set_xticks([.35, .45, .55, .65])
    ax.set_xlabel('Arrhythmia BCE (lower is better)', labelpad=3)
    ax.tick_params(axis='y', pad=4)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.grid(axis='x', color='#dddddd', lw=.5)
    ax.set_axisbelow(True)
    fig.legend(loc='upper center', bbox_to_anchor=(.6, 1.005), ncol=2, frameon=False,
               fontsize=7.4, handlelength=1.1, columnspacing=.8, handletextpad=.4)
    save(fig, 'arrhythmia_print')


def main():
    for path in ['configs/regularized_head_v10.json', 'configs/termwise_v11.json',
                 'docs/superpowers/plans/2026-12-06-claude-termwise-v11.md']:
        SOURCES[path] = digest(REPO / path)
    operation()
    comparison()
    arrhythmia()
    expected = {'comparison_print': 36, 'arrhythmia_print': 12}
    counts = {name: sum(row['figure'] == name for row in RECORDS) for name in expected}
    if counts != expected:
        raise ValueError(counts)
    for record in RECORDS:
        current = pd.read_csv(REPO / record['source'])
        mask = pd.Series(True, index=current.index)
        for key, value in record['selection'].items():
            mask &= current[key].eq(value)
        found = current.loc[mask]
        if len(found) != 1:
            raise ValueError(record['selection'])
        for field in ('point', 'ci_lower', 'ci_upper'):
            if abs(float(found.iloc[0][field]) - record['row'][field]) > 1e-13:
                raise ValueError((record['selection'], field))
    content = {
        'source_files_sha256': SOURCES, 'figure_records': RECORDS,
        'quantitative_record_counts': counts,
        'figure_dimensions_mm': {'operation_print': [175, 44], 'comparison_print': [175, 72],
                                 'arrhythmia_print': [85, 50]},
        'interpretation': 'Pointwise conditional ranges from saved models, splits and selections; no new analyses.',
        'comparison_note': 'Panel a uses historical selected scalar versus GLOBAL. Panels b-d use exact-score selected scalar. F=full and H=half. Panel x-axis scales differ.',
        'diabetes_qualification': 'Original numerical-gate status retained; A2 sensitivity remains separate in complete tables.',
        'outputs_sha256': {str(p.relative_to(HERE)): digest(p) for p in sorted(OUT.glob('*')) if p.suffix in ('.pdf', '.png')},
        'value_recheck_passed': True,
    }
    (HERE / 'FIGURE_SOURCE_MAP.json').write_text(json.dumps(content, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'status': 'rendered_and_values_rechecked', 'record_counts': counts,
                      'outputs': list(content['outputs_sha256'])}))


if __name__ == '__main__':
    main()
