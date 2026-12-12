
from __future__ import annotations

import os
from pathlib import Path

from .common import REPO, digest_json, sha256_file

PROTECTED_ROOTS = ("artifacts/public_omi", "artifacts/public_omi_analysis/v1", "artifacts/public_omi_aux_pair_dev/v1")
SMALL_FILE_BYTES = 2 * 1024 * 1024


def snapshot(roots=PROTECTED_ROOTS, base=REPO) -> dict:

    out = {}
    for root in roots:
        root_path = Path(base) / root
        files = {}
        if root_path.exists():
            for dirpath, _, names in os.walk(root_path):
                for name in names:
                    p = Path(dirpath) / name
                    try:
                        st = p.stat()
                    except FileNotFoundError:
                        continue
                    rec = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
                    if st.st_size <= SMALL_FILE_BYTES:
                        rec["sha256"] = sha256_file(p)
                    files[str(p.relative_to(base))] = rec
        out[root] = {"exists": root_path.exists(), "n_files": len(files), "digest": digest_json(files),
                     "content_hashed_files": sum("sha256" in r for r in files.values())}
    return out


def compare(before: dict, after: dict) -> list:
    problems = []
    for root, rec in before.items():
        other = after.get(root)
        if other is None or other["digest"] != rec["digest"] or other["n_files"] != rec["n_files"]:
            problems.append(f"{root}: snapshot changed ({rec['n_files']} -> {None if other is None else other['n_files']} files)")
    return problems
