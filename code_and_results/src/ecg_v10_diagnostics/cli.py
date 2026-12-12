from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

VERBS = ('intake', 'test', 'freeze', 'export', 'verify', 'report', 'package', 'reproduce-aggregates', 'status')
PACKAGES = ('numpy', 'pandas', 'pyarrow', 'pytest', 'scipy', 'scikit-learn')


def utc():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def write_json(path, data, overwrite=False):
    path = Path(path)
    if path.exists() and not overwrite:
        raise RuntimeError('refusing to overwrite existing record: ' + path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False, default=str) + '\n')
    tmp.replace(path)
    return path


def versions():
    out = {}
    for p in PACKAGES:
        try:
            out[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            out[p] = None
    return out


def parser():
    ap = argparse.ArgumentParser(prog='v10_diagnostics', description='v10 historical-v9 diagnostics and aggregate packaging (D1/P1)')
    ap.add_argument('verb', help='one of: ' + ', '.join(VERBS))
    ap.add_argument('--config', help='explicit configuration path')
    ap.add_argument('--output', help='explicit output directory')
    ap.add_argument('--r1-f0-sha256', help='coordinator-supplied SHA-256 of the R1 F0 record (not read by this lane)')
    return ap


def _code_files(base):
    files = sorted((base / 'src/ecg_v10_diagnostics').glob('*.py'))
    files += [base / 'scripts/v10_diagnostics.py', base / 'tests/test_v10_diagnostics.py',
              base / 'src/ecg_two_component_analysis_v9/inputs.py']
    return files


def _deadline_ok(cfg):
    now = datetime.now(timezone.utc)
    reserve = datetime.strptime(cfg['timing']['cleanup_reserve_utc'], '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=timezone.utc)
    return now < reserve


def _private(cfg, inputs):
    return inputs.root(cfg) / cfg['private_root']


def _portable(cfg, inputs):
    return inputs.root(cfg) / cfg['portable_root']


def _require_output(args, expected):
    if not args.output:
        raise SystemExit('--output is required for this verb')
    out = Path(args.output)
    out = out if out.is_absolute() else Path.cwd() / out
    if expected is not None and out.resolve() != Path(expected).resolve():
        raise SystemExit('--output must be ' + str(expected))
    return out.resolve()


def _f0(cfg, inputs):
    from .package import sha
    p = _private(cfg, inputs) / 'freezes/F0.json'
    if not p.is_file():
        raise SystemExit('D1 F0 is required before this verb')
    f0 = json.loads(p.read_text())
    base = inputs.root(cfg)
    for name, digest in f0['code_sha256'].items():
        if sha(base / name) != digest:
            raise SystemExit('code changed after D1 F0: ' + name)
    if sha(base / f0['config_path']) != f0['config_sha256']:
        raise SystemExit('configuration changed after D1 F0')
    return f0, sha(p)


def cmd_intake(cfg, args, inputs):
    out = _require_output(args, _private(cfg, inputs))
    t0 = time.monotonic()
    receipt = inputs.intake(cfg)
    receipt.update(utc=utc(), seconds=time.monotonic() - t0, verb='intake')
    write_json(out / 'intake/intake_receipt.json', receipt)
    summary = {k: receipt[k] for k in ('authenticated_files', 'v9_analysis_files', 'contexts', 'contexts_by_block',
                                       'training_panels', 'evaluation_component_files', 'v9_generation',
                                       'outcome_payloads_opened', 'load_block_called')}
    print(json.dumps(summary, sort_keys=True))
    return 0


def cmd_test(cfg, args, inputs):
    from .package import sha
    out = _require_output(args, _private(cfg, inputs))
    base = inputs.root(cfg)
    log = out / 'verification/tests.txt'
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', 'tests/test_v10_diagnostics.py']
    proc = subprocess.run(command, cwd=base, capture_output=True, text=True)
    log.write_text(proc.stdout + proc.stderr)
    receipt = {'utc': utc(), 'command': ' '.join(command[1:]), 'interpreter': sys.executable, 'exit_code': proc.returncode,
               'log_sha256': sha(log), 'summary': (proc.stdout.strip().splitlines() or [''])[-1],
               'code_sha256': {p.relative_to(base).as_posix(): sha(p) for p in _code_files(base)}}
    write_json(out / 'verification/tests.json', receipt, overwrite=True)
    print(json.dumps({k: receipt[k] for k in ('exit_code', 'summary')}))
    return proc.returncode


def cmd_freeze(cfg, args, inputs, config_path):
    from .package import sha
    out = _require_output(args, _private(cfg, inputs))
    base = inputs.root(cfg)
    r1 = base / cfg['r1_f0_path']
    if not r1.exists():
        raise SystemExit('R1 F0 does not exist; D1 F0 must follow it')
    if not args.r1_f0_sha256:
        raise SystemExit('--r1-f0-sha256 (coordinator-supplied) is required')
    tests = json.loads((out / 'verification/tests.json').read_text())
    code = {p.relative_to(base).as_posix(): sha(p) for p in _code_files(base)}
    if tests['exit_code'] != 0 or tests['code_sha256'] != code or sha(out / 'verification/tests.txt') != tests['log_sha256']:
        raise SystemExit('passing test receipt for the current code is required')
    intake_path = out / 'intake/intake_receipt.json'
    intake = json.loads(intake_path.read_text())
    counter = {}
    for name, digest in intake['inventory'].items():
        inputs.hash_file(cfg, name, digest, counter)
    record = {'study_id': cfg['study_id'], 'kind': 'D1_F0', 'utc': utc(), 'config_path': inputs.rel(cfg, config_path),
              'config_sha256': sha(config_path), 'config': cfg, 'code_sha256': code,
              'intake_receipt_sha256': sha(intake_path), 'source_inventory': intake['inventory'],
              'source_files_reauthenticated': len(counter), 'test_receipt': tests,
              'dependencies': versions(), 'python': sys.version, 'platform': platform.platform(),
              'git_commit': subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=base, capture_output=True, text=True).stdout.strip(),
              'definitions': cfg['definitions'], 'r1_f0': {'path': cfg['r1_f0_path'], 'exists': True,
              'sha256_supplied_by_coordinator': args.r1_f0_sha256, 'read_by_this_lane': False},
              'exposure': cfg['exposure'], 'timing': cfg['timing'], 'outcome_payloads_opened_before_freeze': 0,
              'counters': {'model_fits': 0, 'model_inference': 0, 'new_ridge_outcome_joins': 0, 'new_resampling': 0}}
    p = write_json(out / 'freezes/F0.json', record)
    print(json.dumps({'F0': inputs.rel(cfg, p), 'sha256': sha(p), 'sources': len(counter)}))
    return 0


def cmd_export(cfg, args, inputs):
    from . import reporting
    from .package import sha
    out = _require_output(args, _portable(cfg, inputs))
    if not _deadline_ok(cfg):
        raise SystemExit('cleanup reserve has begun; no new export operations')
    f0, f0_sha = _f0(cfg, inputs)
    private = _private(cfg, inputs)
    receipt_path = private / 'export/export_receipt.json'
    if receipt_path.exists():
        raise SystemExit('accepted export generation exists; refusing overwrite')
    write_json(private / 'export/OUTCOME_OPENING.json', {'utc': utc(), 'd1_f0_sha256': f0_sha, 'historical_outcome_exposure': True})
    counter, opened = {}, set()
    sources = {s['context_id']: s for s in json.loads((private / 'intake/intake_receipt.json').read_text())['context_sources']}
    t0 = time.monotonic()
    v9 = {k: reporting.read_csv_bytes(v) for k, v in reporting.authenticated_v9_tables(cfg, cfg['reconciliation_tables'], counter).items()}
    blocks_info = {}

    def pair_loader(block):
        pairs, info = inputs.load_block_pairs(cfg, block, counter, opened)
        blocks_info[block] = info
        return pairs

    def component_loader(block, pair):
        s = sources[pair['context']]
        opened.add(s['train_path'])
        opened.add(s['eval_path'])
        return inputs.load_training(cfg, s, counter), inputs.load_evaluation_components(cfg, s, pair['keys'], counter)

    tables, contexts = reporting.build_d1(cfg, f0_sha, pair_loader, component_loader, v9)
    rec = reporting.reconcile(cfg, tables, v9)
    written = {}
    for name, frame in tables.items():
        p = reporting.write_csv(frame, out / (name + '.csv'))
        written[name + '.csv'] = {'sha256': sha(p), 'rows': len(frame)}
    receipt = {'utc': utc(), 'd1_f0_sha256': f0_sha, 'contexts': len(contexts), 'blocks': blocks_info,
               'reconciliation': rec, 'tables': written, 'sources_read': len(counter),
               'outcome_payloads_opened': len(opened), 'seconds': time.monotonic() - t0,
               'counters': {'model_fits': 0, 'model_inference': 0, 'new_ridge_outcome_joins': 0, 'new_resampling': 0}}
    write_json(private / 'export/source_reads.json', dict(sorted(counter.items())))
    write_json(receipt_path, receipt)
    print(json.dumps({'contexts': len(contexts), 'reconciliation_passed': rec['passed'],
                      'max': {k: v['max_abs_discrepancy'] for k, v in rec.items() if k != 'passed'},
                      'outcome_payloads_opened': len(opened)}))
    return 0 if rec['passed'] else 3


def cmd_verify(cfg, args, inputs):
    from . import check, reporting
    from .package import privacy_scan, sha
    out = _require_output(args, _private(cfg, inputs))
    f0, f0_sha = _f0(cfg, inputs)
    portable = _portable(cfg, inputs)
    exp = json.loads((out / 'export/export_receipt.json').read_text())
    for name, item in exp['tables'].items():
        if sha(portable / name) != item['sha256']:
            raise SystemExit('exported table changed: ' + name)
    import pandas as pd
    tables = {n: pd.read_csv(portable / (n + '.csv')) for n in ('loss_context', 'loss_repeat', 'loss_family', 'loss_by_class', 'loss_concentration', 'component_distributions')}
    counter, opened = {}, set()
    v9 = {k: reporting.read_csv_bytes(v) for k, v in reporting.authenticated_v9_tables(cfg, ['cell_metrics.csv'], counter).items()}
    sources = {s['context_id']: s for s in json.loads((out / 'intake/intake_receipt.json').read_text())['context_sources']}
    tol = float(cfg['definitions']['reconciliation_tolerance'])

    def loader(block, pair):
        s = sources[pair['context']]
        return inputs.load_training(cfg, s, counter), inputs.load_evaluation_components(cfg, s, pair['keys'], counter)

    results = {'synthetic_selfcheck': check.synthetic_selfcheck(), 'blocks': [], 'v9_cells': [], 'components': []}
    for block in cfg['blocks']:
        pairs, _ = inputs.load_block_pairs(cfg, block, counter, opened)
        results['blocks'].append(check.check_block(cfg, block, pairs, tables, tol))
        results['v9_cells'].append(check.check_v9_cells(cfg, block, pairs, v9['cell_metrics.csv'], tol))
        results['components'].append(check.check_components(block, pairs, loader, tables, tol))
    privacy = privacy_scan(sorted(p for p in portable.rglob('*') if p.is_file()))
    passed = all(r['passed'] for k in ('blocks', 'v9_cells', 'components') for r in results[k]) and privacy['passed'] and exp['reconciliation']['passed']
    receipt = {'utc': utc(), 'd1_f0_sha256': f0_sha, 'checker': 'src/ecg_v10_diagnostics/check.py',
               'shared_dependencies': ['ecg_v10_diagnostics.inputs (source authentication and loading)',
                                       'ecg_two_component_analysis_v9.inputs (historical plan/label/prediction readers)', 'numpy', 'pandas'],
               'independence': 'Checker does not import ecg_v10_diagnostics.losses, distributions or reporting aggregation; not wholly independent validation.',
               'results': results, 'privacy': privacy, 'export_reconciliation': exp['reconciliation'], 'passed': passed}
    write_json(out / 'verification/verify_receipt.json', receipt, overwrite=True)
    print(json.dumps({'passed': passed, 'privacy_findings': len(privacy['findings']),
                      'block_max': {r['block']: max(r['max_abs_discrepancy'].values()) for r in results['blocks']}}))
    return 0 if passed else 4


def cmd_report(cfg, args, inputs):
    from . import reporting
    from .package import sha
    out = _require_output(args, _portable(cfg, inputs))
    private = _private(cfg, inputs)
    receipt_path = private / 'report/report_receipt.json'
    if receipt_path.exists():
        raise SystemExit('accepted P1 report generation exists; refusing overwrite')
    counter = {}
    tables, verbatim, digests = reporting.package_existing(cfg, counter)
    written = {}
    for name, frame in tables.items():
        p = reporting.write_csv(frame, out / 'existing' / (name + '.csv'))
        written['existing/' + name + '.csv'] = {'sha256': sha(p), 'rows': len(frame)}
    for name, data in verbatim.items():
        p = out / 'existing' / name
        p.write_bytes(data)
        written['existing/' + name] = {'sha256': sha(p), 'bytes_identical_to_source': True}
    write_json(receipt_path, {'utc': utc(), 'tables': written, 'source_reads': dict(sorted(counter.items())),
                              'source_table_sha256': digests, 'outcome_payloads_opened': 0})
    print(json.dumps({'tables': len(written), 'sources': len(counter)}))
    return 0


def cmd_reproduce(cfg, args, inputs):
    from . import losses, reporting
    from .package import compare_dirs, sha
    import pandas as pd
    out = _require_output(args, None)
    if out.exists() and any(out.iterdir()):
        raise SystemExit('replay output directory must be new or empty')
    portable = _portable(cfg, inputs)
    counter = {}
    tables, verbatim, _ = reporting.package_existing(cfg, counter, verify_aliases=False)
    names = []
    for name, frame in tables.items():
        reporting.write_csv(frame, out / 'existing' / (name + '.csv'))
        names.append('existing/' + name + '.csv')
    for name, data in verbatim.items():
        (out / 'existing' / name).write_bytes(data)
        names.append('existing/' + name)
    if (portable / 'loss_context.csv').is_file():
        lc = pd.read_csv(portable / 'loss_context.csv')
        rebuilt = {'loss_repeat': [], 'loss_family': [], 'loss_half_minus_full': []}
        for block, bc in cfg['blocks'].items():
            sub = lc[lc.block == block]
            records = [{**r, 'half': None if pd.isna(r['half']) else int(r['half'])} for r in sub.to_dict('records')]
            comparison = sub.comparison.iloc[0]
            rep, fam, _, hmf = losses.summaries(records, block, bc, [int(x) for x in cfg['repeats']], comparison)
            rebuilt['loss_repeat'] += rep
            rebuilt['loss_family'] += fam
            rebuilt['loss_half_minus_full'] += hmf
        err = 0.0
        for name, rows in rebuilt.items():
            frame = pd.DataFrame(rows)
            reporting.write_csv(frame, out / (name + '_from_context.csv'))
            ref = pd.read_csv(portable / (name + '.csv'))
            num = [c for c in frame.columns if c in ref.columns and pd.api.types.is_numeric_dtype(frame[c]) and c not in ('repeat',)]
            if len(frame) != len(ref):
                raise SystemExit('aggregate replay row mismatch: ' + name)
            for c in num:
                err = max(err, float((frame[c].astype(float).to_numpy() - ref[c].astype(float).to_numpy()).__abs__().max()))
        aggregate_replay = {'rebuilt_from': 'loss_context.csv', 'max_abs_discrepancy': err,
                            'tolerance': cfg['definitions']['reconciliation_tolerance'],
                            'passed': err <= float(cfg['definitions']['reconciliation_tolerance'])}
    else:
        aggregate_replay = {'status': 'loss_context.csv not yet exported; D1 aggregate replay not exercised'}
    comparison = compare_dirs(out, portable, names)
    receipt = {'utc': utc(), 'interpreter': sys.executable, 'python': sys.version, 'platform': platform.platform(),
               'dependencies': versions(), 'private_caches_read': 0, 'source_reads': dict(sorted(counter.items())),
               'p1_tables_compared': comparison, 'd1_aggregate_replay': aggregate_replay,
               'passed': all(v.get('canonical_equal', v.get('bytes_equal')) for v in comparison.values()) and aggregate_replay.get('passed', True)}
    write_json(out / 'replay_receipt.json', receipt)
    print(json.dumps({'passed': receipt['passed'], 'tables': len(comparison), 'd1_aggregate_replay': aggregate_replay}))
    return 0 if receipt['passed'] else 5


def cmd_package(cfg, args, inputs):
    from .package import manifest, privacy_scan, sha, stage
    out = _require_output(args, _private(cfg, inputs) / 'release_staging')
    from . import reporting
    portable = _portable(cfg, inputs)
    base = inputs.root(cfg)
    private = _private(cfg, inputs)
    report_receipt = json.loads((private / 'report/report_receipt.json').read_text())
    export_path = private / 'export/export_receipt.json'
    export_receipt = json.loads(export_path.read_text()) if export_path.is_file() else None
    f0_path = private / 'freezes/F0.json'
    f0_sha = sha(f0_path) if f0_path.is_file() else 'absent'
    reporting.write_csv(reporting.source_map(cfg, report_receipt, export_receipt, f0_sha), portable / 'SOURCE_MAP.csv')
    files = sorted(p for p in portable.rglob('*') if p.is_file() and p.name != 'PACKAGE_MANIFEST.json')
    privacy = privacy_scan(files)
    if not privacy['passed']:
        raise SystemExit('privacy scan failed: ' + json.dumps(privacy['findings'][:5]))
    allow = [p.relative_to(base).as_posix() for p in files]
    allow += [p.relative_to(base).as_posix() for p in _code_files(base)] + ['src/ecg_two_component_analysis_v9/__init__.py']
    allow += ['configs/v10_diagnostics.json', 'docs/superpowers/plans/2026-12-06-v10-diagnostics-and-packaging.md']
    generation = out / ('gen_' + utc().replace(':', '').replace('-', ''))
    copied = stage(cfg, allow, generation)
    write_json(generation / 'STAGING_RECEIPT.json', {'utc': utc(), 'allowlist': allow, 'copied': copied, 'privacy': privacy,
                                                    'public_checkout_modified': False, 'pushed': False})
    m = {'kind': 'v10_diagnostics_portable_manifest', 'utc': utc(), 'files': manifest(portable),
         'privacy': privacy, 'staging_generation': inputs.rel(cfg, generation),
         'staging_receipt_sha256': sha(generation / 'STAGING_RECEIPT.json')}
    for name in ('freezes/F0.json', 'export/export_receipt.json', 'verification/verify_receipt.json', 'report/report_receipt.json', 'intake/intake_receipt.json'):
        p = _private(cfg, inputs) / name
        m.setdefault('private_receipts', {})[name] = sha(p) if p.is_file() else None
    m['clean_environment'] = {}
    for p in sorted(private.glob('clean_replay*/replay_receipt.json')):
        r = json.loads(p.read_text())
        m['clean_environment'][inputs.rel(cfg, p)] = {'sha256': sha(p), 'passed': r['passed'], 'python': r['python'].split()[0],
                                                      'dependencies': r['dependencies'], 'private_caches_read': r['private_caches_read'],
                                                      'd1_aggregate_replay': r['d1_aggregate_replay']}
    for p in sorted(private.glob('logs/repro_env_tests*.txt')):
        m['clean_environment'][inputs.rel(cfg, p)] = {'sha256': sha(p), 'summary': (p.read_text().strip().splitlines() or [''])[-1]}
    write_json(portable / 'PACKAGE_MANIFEST.json', m, overwrite=True)
    print(json.dumps({'portable_files': len(m['files']), 'staged': len(copied), 'privacy_passed': privacy['passed']}))
    return 0


def cmd_status(cfg, args, inputs):
    private = _private(cfg, inputs)
    portable = _portable(cfg, inputs)
    names = ('intake/intake_receipt.json', 'verification/tests.json', 'freezes/F0.json', 'export/export_receipt.json',
             'verification/verify_receipt.json', 'report/report_receipt.json')
    state = {n: (private / n).is_file() for n in names}
    state['r1_f0_exists'] = (inputs.root(cfg) / cfg['r1_f0_path']).exists()
    state['portable_files'] = sorted(p.relative_to(portable).as_posix() for p in portable.rglob('*') if p.is_file()) if portable.exists() else []
    print(json.dumps(state, indent=2))
    return 0


def main(argv=None):
    args = parser().parse_args(argv)
    if args.verb not in VERBS:
        parser().error('unknown verb: ' + args.verb)
    if not args.config:
        parser().error('--config is required')
    from . import inputs
    config_path, cfg = inputs.load_config(args.config)
    if args.verb == 'freeze':
        return cmd_freeze(cfg, args, inputs, config_path)
    handlers = {'intake': cmd_intake, 'test': cmd_test, 'export': cmd_export, 'verify': cmd_verify,
                'report': cmd_report, 'package': cmd_package, 'reproduce-aggregates': cmd_reproduce, 'status': cmd_status}
    return handlers[args.verb](cfg, args, inputs)
