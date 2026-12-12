
from __future__ import annotations

import csv
import io
import json
import os
import socket
import sys
import time
from pathlib import Path

from ecg_smart_reciprocal.common import (REPO, append_jsonl, digest_json, now, read_json, sha256_file,
                                         write_json, write_text)

AUDIT_ID = "ecg_contribution_audit_2026_11_26"
CONFIG = REPO / "configs" / "contribution_audit_2026_11_26.json"
MASTER = REPO / "docs" / "superpowers" / "plans" / "2026-11-26-claude-contribution-audit.md"
MASTER_SHA256 = "428b1ae4890a0cbe0f9745b05755f2bafd2297585f03a329d99d4e85d5409557"
OUT = REPO / "artifacts" / "contribution_audit" / "2026-11-26" / "v1"
SMART = REPO / "artifacts" / "smart_reciprocal" / "v1"
REVIEW = REPO / "artifacts" / "smart_reciprocal_review" / "2026-11-26"
DERIVATION = REPO / "artifacts" / "public_readiness" / "acs" / "SMART_Derivation_dataset.csv"
DERIVATION_SHA256 = "f0f0ee9906af1c5c70ef2195d1ff5f68f26ff7e302aad28a3251ef66efba0e91"
EXTERNAL_SHA256 = "dc35bc719624b16487e9a0863eaf13e162f3e2eceeae1640c2999b46b516071d"
SMART_CONFIG = REPO / "configs" / "smart_reciprocal_v1.json"

PROTECTED_ROOTS = ("artifacts/public_omi", "artifacts/public_omi_analysis/v1", "artifacts/public_omi_aux_pair_dev/v1",
                   "artifacts/smart_reciprocal/v1", "artifacts/public_readiness/acs")


ALLOWED_PREFIXES = (
    DERIVATION,
    SMART / "intake" / "private" / "derivation_labels.parquet",
    SMART / "intake" / "private" / "groups.parquet",
    SMART / "intake" / "private" / "splits.parquet",
    SMART / "private" / "oof",
    SMART / "cells",
    SMART / "intake",
    SMART / "tables",
    SMART / "diagnostics",
    SMART / "fit_inventory.json",
    SMART / "completion.json",
    SMART / "verification.json",
    SMART / "verification_standalone.json",
    SMART / "gate.json",
    REVIEW,
    SMART_CONFIG,
    OUT,
)
REFUSED_SUBSTRINGS = ("SMART_External_validation_dataset", "external_predictions", "/final/", "locked",
                      "public_omi_analysis/v1/private", "physionet")


class AuditError(RuntimeError):
    pass


def guard(path) -> Path:

    p = Path(path).resolve()
    s = str(p)
    for bad in REFUSED_SUBSTRINGS:
        if bad.lower() in s.lower():
            raise AuditError(f"refused input outside the audit boundary: {p}")
    for allowed in ALLOWED_PREFIXES:
        a = Path(allowed).resolve()
        if p == a or a in p.parents:
            return p
    raise AuditError(f"input not on the audit allowlist: {p}")


def log_access(path, purpose: str, digest: str | None = None) -> None:
    p = guard(path)
    append_jsonl(OUT / "logs" / "access_log.jsonl",
                 {"utc": now(), "path": str(p.relative_to(REPO)), "purpose": purpose, "sha256": digest,
                  "pid": os.getpid()})


def event(kind: str, **fields) -> None:
    append_jsonl(OUT / "EVENTS.jsonl", {"utc": now(), "event": kind, **fields})


def rel(path) -> str:
    return str(Path(path).resolve().relative_to(REPO))


def write_csv_rows(path, rows: list, columns: list) -> None:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=columns, extrasaction="raise", lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({c: _fmt(r.get(c)) for c in columns})
    write_text(path, buf.getvalue())


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return repr(v) if v == v else "NaN"
    if isinstance(v, (list, dict)):
        return json.dumps(v, sort_keys=True)
    return v


def invocation() -> dict:
    return {"argv": sys.argv, "python": sys.executable, "pid": os.getpid(), "host": socket.gethostname(),
            "cwd": os.getcwd(), "utc": now(), "monotonic": time.monotonic()}


__all__ = ["REPO", "OUT", "SMART", "REVIEW", "DERIVATION", "AuditError", "guard", "log_access", "event", "rel",
           "write_json", "write_text", "read_json", "sha256_file", "digest_json", "now", "write_csv_rows",
           "append_jsonl", "invocation"]
