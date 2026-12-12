from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SETTINGS = (
    ('smart_transport', 'full', 'SMART geographic, full'),
    ('smart_development', 'full', 'SMART development, full'),
    ('smart_development', 'half', 'SMART development, half'),
    ('ctg', 'full', 'CTG, full'),
    ('ctg', 'half', 'CTG, half'),
    ('arrhythmia', 'full', 'Arrhythmia, full'),
    ('arrhythmia', 'half', 'Arrhythmia, half'),
    ('diabetes', 'full', 'Diabetes*, full'),
    ('diabetes', 'half', 'Diabetes*, half'),
)
METRICS = ('bce', 'brier', 'ap', 'auroc', 'pauc')
FIELDS = ('point', 'ci_lower', 'ci_upper', 'n_valid', 'status')


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_tables(config):
    root = REPO / config['output_root']
    receipt = root / 'FIRST_PASS_COMPLETE.json'
    require(receipt.is_file(), 'Collect all five blocks before rendering this figure')
    complete = json.loads(receipt.read_text())
    require(set(complete['blocks']) == set(config['blocks']), 'Collected block coverage mismatch')
    freeze = root / 'ANALYSIS_FREEZE.json'
    require(complete['analysis_freeze_sha256'] == sha(freeze), 'Analysis freeze linkage mismatch')
    require(json.loads(freeze.read_text())['config'] == config, 'Analysis configuration differs from freeze')
    summary = pd.read_csv(root / 'tables/arm_summary.csv', float_precision='round_trip')
    primary = pd.read_csv(root / 'tables/primary.csv', float_precision='round_trip')
    require(len(primary) == config['expected_primary_rows'], 'Primary comparison coverage mismatch')
    expected = {(block, family, arm, metric)
                for block, detail in config['blocks'].items()
                for family in detail['families'] for arm in detail['arms'] for metric in METRICS}
    key = ['dataset', 'family', 'arm', 'metric']
    require(not summary.duplicated(key).any(), 'Duplicate arm-summary rows')
    require(set(summary[key].itertuples(index=False, name=None)) == expected, 'Arm-summary coverage mismatch')
    require((summary['view'] == 'calibrated').all() and (summary['kind'] == 'metric').all(), 'Unexpected metric view')
    return summary, primary


def principal_table(summary, config):
    rows = []
    index = summary.set_index(['dataset', 'family', 'arm', 'metric'])
    for block, family, _ in SETTINGS:
        for arm in config['blocks'][block]['arms']:
            row = {'dataset': block, 'training': family, 'arm': arm,
                   'source_variant': 'diabetes_A2' if arm.startswith('A2_') else 'original',
                   'evidence_status': 'exploratory_after_historical_outcome_exposure'}
            for metric in METRICS:
                value = index.loc[(block, family, arm, metric)]
                for field in FIELDS:
                    row[f'{metric}_{field}'] = value[field]
            rows.append(row)
    output = pd.DataFrame(rows)
    expected = sum(len(v['families']) * len(v['arms']) for v in config['blocks'].values())
    require(len(output) == expected and len(output) * len(METRICS) == len(summary), 'Wide-table coverage mismatch')
    return output


def primary_panels(primary, config):
    relative = primary.loc[primary['scale'] == 'relative_percent']
    require(len(relative) == 2 * len(SETTINGS), 'Expected 18 relative primary contrasts')
    panels = []
    for kind in ('scalar', 'ridge'):
        rows = []
        for block, family, _ in SETTINGS:
            reference = 'RIDGE_MI_NESTED' if kind == 'ridge' else (
                'EXACT_NEST_CAL_MIN' if block.startswith('smart_') else 'EXACT_NEST_CAL_PAIRED')
            match = relative.loc[(relative.dataset == block) & (relative.family == family) &
                                 (relative.candidate == config['new_arm']) & (relative.reference == reference)]
            require(len(match) == 1, 'Missing or duplicated primary comparison')
            row = match.iloc[0]
            require(row['status'] == 'available' and bool(row['descriptive_range_available']), 'Primary range unavailable')
            require(int(row['n_valid']) >= config['bootstrap']['minimum_valid_draws'], 'Primary valid-draw count insufficient')
            require(row['metric'] == 'bce', 'Unexpected primary metric')
            values = row[['point', 'ci_lower', 'ci_upper']].to_numpy(dtype=float)
            require(np.isfinite(values).all() and values[1] <= values[2], 'Invalid primary range')
            expected = 100 * (row['candidate_mean'] - row['reference_mean']) / row['reference_mean']
            require(np.isclose(row['point'], expected, rtol=1e-11, atol=1e-10), 'Relative difference arithmetic mismatch')
            rows.append(row)
        panels.append(pd.DataFrame(rows))
    return panels


def plot(panels, out):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5,
        'axes.titlesize': 9, 'axes.labelsize': 8.5, 'xtick.labelsize': 8,
        'ytick.labelsize': 8.5, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'axes.linewidth': .6, 'savefig.facecolor': 'white'})
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 4.75), sharey=True)
    fig.subplots_adjust(left=.255, right=.98, top=.87, bottom=.265, wspace=.23)
    titles = ('a  Compared with selected scalar', 'b  Compared with ridge')
    ypos = np.arange(len(SETTINGS))[::-1]
    color = '#173a5e'
    all_bounds = np.concatenate([frame[['ci_lower', 'ci_upper', 'point']].to_numpy(float).ravel() for frame in panels])
    shared_lower = 10 * np.floor(min(float(all_bounds.min()), -1.) / 10)
    shared_upper = 10 * np.ceil(max(float(all_bounds.max()), 1.) / 10)
    for ax, frame, title in zip(axes, panels, titles):
        point = frame.point.to_numpy(float)
        low = frame.ci_lower.to_numpy(float)
        high = frame.ci_upper.to_numpy(float)
        ax.hlines(ypos, low, high, colors=color, linewidth=1.25, zorder=3)
        ax.vlines(low, ypos - .09, ypos + .09, colors=color, linewidth=.8, zorder=3)
        ax.vlines(high, ypos - .09, ypos + .09, colors=color, linewidth=.8, zorder=3)
        ax.scatter(point, ypos, s=20, color=color, edgecolors='none', zorder=4)
        ax.axvline(0, color='#333333', linestyle=(0, (3, 3)), linewidth=.8, zorder=2)
        ax.set_xlim(shared_lower, shared_upper)
        ax.set_ylim(-.55, len(SETTINGS) - .45)
        ax.set_title(title, loc='left', pad=12, fontweight='semibold')
        ax.set_xlabel('Relative BCE difference (%)', labelpad=8)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
        ax.grid(axis='x', color='#e5e5e5', linewidth=.5, zorder=0)
        ax.set_axisbelow(True)
        for position in (7.5, 5.5, 3.5, 1.5):
            ax.axhline(position, color='#efefef', linewidth=.6, zorder=0)
        for spine in ('top', 'right', 'left'):
            ax.spines[spine].set_visible(False)
        ax.spines['bottom'].set_color('#777777')
        ax.tick_params(axis='y', length=0, pad=8)
        ax.tick_params(axis='x', width=.6, length=3)
    axes[0].set_yticks(ypos, [label for _, _, label in SETTINGS])
    fig.text(.255, .985, 'Termwise reweighting across the prespecified comparisons',
             ha='left', va='top', fontsize=10, fontweight='semibold')
    fig.text(.255, .165, 'Negative values favor termwise reweighting. Both panels use the same x-axis scale.',
             fontsize=7.5, va='top')
    fig.text(.055, .105,
             'Points and pointwise 95% ranges are conditional on saved models, splits and selections;\n'
             'they do not include retraining uncertainty. * Diabetes retains the original gate-failed execution;\n'
             'A2 controls remain separate in the complete results table.',
             fontsize=7.1, va='top', linespacing=1.45, color='#333333')
    fig.savefig(out / 'primary_comparison.pdf', metadata={'Title': 'Termwise reweighting: primary comparisons',
                'Creator': 'Matplotlib', 'CreationDate': None, 'ModDate': None})
    fig.savefig(out / 'primary_comparison.png', dpi=240, metadata={'Title': 'Termwise reweighting: primary comparisons'})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/termwise_analysis_v11.json')
    args = parser.parse_args()
    config = json.loads((REPO / args.config).read_text())
    summary, primary = read_tables(config)
    table = principal_table(summary, config)
    panels = primary_panels(primary, config)
    out = REPO / config['tracked_root']
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'principal_results.csv'
    table.to_csv(path, index=False, float_format='%.17g')
    reread = pd.read_csv(path, float_precision='round_trip')
    for metric in METRICS:
        for field in ('point', 'ci_lower', 'ci_upper'):
            column = f'{metric}_{field}'
            require(np.array_equal(table[column].to_numpy(), reread[column].to_numpy(), equal_nan=True),
                    'Saved presentation CSV changes source values')
    plot(panels, out)
    print(json.dumps({'rows': len(table), 'metrics_per_row': len(METRICS),
        'primary_points': sum(len(x) for x in panels), 'new_statistics': False,
        'source_sha256': {name: sha(REPO / config['output_root'] / 'tables' / name)
                          for name in ('arm_summary.csv', 'primary.csv')},
        'outputs_sha256': {name: sha(out / name) for name in ('principal_results.csv', 'primary_comparison.pdf', 'primary_comparison.png')}}, indent=2))


if __name__ == '__main__':
    main()
