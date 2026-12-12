from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
from pathlib import Path

import pandas as pd

from .inputs import REPO, require, root

PRIVACY_PATTERNS = {
    'row_key': re.compile(r'\b(ctg|arrhythmia|diabetes|smart_derivation|smart_external):\d+'),
    'absolute_user_path': re.compile(r'/(Users|home|private/var|private/tmp|var/folders)/'),
    'private_key': re.compile(r'BEGIN [A-Z ]*PRIVATE KEY'),
    'token_like': re.compile(r'(api[_-]?key|secret|password)\s*[:=]', re.IGNORECASE),
}
FORBIDDEN_COLUMNS = {'row_key', 'row_index', 'external_row', 'label', 'y', 'probability', 'logit', 'p_native', 'z_base', 'I_raw'}
TEXT_SUFFIXES = {'.csv', '.md', '.json', '.txt'}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def privacy_scan(paths):
    findings = []
    checked = 0
    for p in sorted(Path(x) for x in paths):
        require(p.suffix in TEXT_SUFFIXES, 'portable output must be a text aggregate: ' + p.name)
        raw = p.read_bytes()
        checked += 1
        require(b'\r' not in raw, 'portable output must use LF line endings: ' + p.name)
        text = raw.decode()
        for name, pattern in PRIVACY_PATTERNS.items():
            if pattern.search(text):
                findings.append({'file': p.name, 'pattern': name})
        if p.suffix == '.csv' and text.strip():
            header = set(pd.read_csv(io.StringIO(text), nrows=0).columns)
            bad = sorted(header & FORBIDDEN_COLUMNS)
            if bad:
                findings.append({'file': p.name, 'pattern': 'forbidden_columns:' + ','.join(bad)})
    return {'files_checked': checked, 'findings': findings, 'passed': not findings}


def manifest(directory, exclude=('PACKAGE_MANIFEST.json',)):
    directory = Path(directory)
    files = {}
    for p in sorted(directory.rglob('*')):
        if p.is_file() and p.name not in exclude:
            files[p.relative_to(directory).as_posix()] = {'sha256': sha(p), 'bytes': p.stat().st_size}
    return files


def canonical(path):
    text = Path(path).read_text()
    if not text.strip():
        return []
    frame = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    rows = sorted(tuple(r) for r in frame.itertuples(index=False, name=None))
    return [tuple(frame.columns)] + rows


def compare_dirs(produced, reference, names):
    out = {}
    for name in names:
        a, b = Path(produced) / name, Path(reference) / name
        require(a.is_file(), 'replay did not produce ' + name)
        require(b.is_file(), 'reference missing ' + name)
        if name.endswith('.csv'):
            ca, cb = canonical(a), canonical(b)
            same = ca == cb
            out[name] = {'canonical_equal': same, 'rows': max(len(ca) - 1, 0), 'columns': len(ca[0]) if ca else 0}
        else:
            same = a.read_bytes() == b.read_bytes()
            out[name] = {'bytes_equal': same}
        require(same, 'replayed table differs from staged portable table: ' + name)
    return out


def stage(cfg, allowlist, destination):
    destination = Path(destination)
    require(not destination.exists(), 'release staging generation already exists; refusing overwrite')
    base = root(cfg)
    copied = {}
    for item in allowlist:
        src = (base / item).resolve()
        require(src.is_file() and src.is_relative_to(base), 'allowlisted item must be a repository file: ' + item)
        require(not item.startswith('artifacts/'), 'private artifacts cannot be staged: ' + item)
        dst = destination / item
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied[item] = sha(dst)
        require(copied[item] == sha(src), 'staged copy differs: ' + item)
    return copied
