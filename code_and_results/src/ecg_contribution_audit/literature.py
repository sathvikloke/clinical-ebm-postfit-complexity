
from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from .common import OUT, now, write_json

LIT = OUT / "literature"
COUNTED = ("FULLTEXT_EXTRACTED", "FULLTEXT_EXTRACTION_CHECKED")
STATES = ("DISCOVERED", "SCREENED_EXCLUDED", "ABSTRACT_ONLY", "FULLTEXT_RETRIEVED_NOT_EXTRACTED", "FULLTEXT_EXTRACTED",
          "FULLTEXT_EXTRACTION_CHECKED")
PAPER_COLS = ["paper_id", "work_id", "title", "authors", "doi", "pmid", "pmcid", "arxiv_id", "publication_date",
              "version_date", "retrieval_date", "primary_url", "local_relative_path", "file_hash", "topic_family",
              "eligibility", "exclusion_reason", "reading_state", "sections_inspected", "supplement_access",
              "figures_inspected", "code_inspected", "reproduced", "code_url_version", "dataset_names", "endpoint",
              "intended_population", "closest_candidate_ids", "reader_id", "screening_round", "has_card",
              "check_status"]


def _norm(s):
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def _ndoi(d):
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", (d or "").strip().lower())


def _has_pointer(items) -> bool:
    if not items:
        return False
    if isinstance(items, str):
        return bool(items.strip())
    if isinstance(items, list):
        return any(isinstance(x, dict) and str(x.get("pointer") or "").strip() for x in items) or any(
            isinstance(x, str) and x.strip() for x in items)
    if isinstance(items, dict):
        return bool(str(items.get("pointer") or "").strip()) or bool(items)
    return False


def merge() -> dict:
    reg = {r["paper_id"]: r for r in csv.DictReader(open(LIT / "registry_assignments.csv"))}
    rows, ext, sources = {}, {}, {}
    for f in sorted((LIT / "extractions").glob("E*_papers.csv")):
        reader = f.name.split("_")[0]
        for r in csv.DictReader(open(f)):
            pid = r["paper_id"].strip()
            if pid in rows:
                raise ValueError(f"{pid} appears in {sources[pid]} and {reader}")
            rows[pid], sources[pid] = r, reader
    for f in sorted((LIT / "extractions").glob("E*.jsonl")):
        for line in open(f):
            if line.strip():
                d = json.loads(line)
                ext.setdefault(d["paper_id"].strip(), d)
    cards = {p.stem for p in (LIT / "cards").glob("P*.md")}
    out, problems = [], []
    seen_work = {}
    for pid in sorted(rows):
        r = rows[pid]
        g = reg.get(pid, {})
        rec = {c: (r.get(c) or "").strip() for c in PAPER_COLS}
        rec["paper_id"] = pid
        rec["reader_id"] = sources[pid]
        rec["screening_round"] = g.get("round", "seed")
        rec["has_card"] = "y" if pid in cards else "n"
        if not rec["topic_family"]:
            rec["topic_family"] = g.get("family", "")
        if rec["reading_state"] not in STATES:
            problems.append(f"{pid}: invalid reading_state {rec['reading_state']!r}")
        key = _ndoi(rec["doi"]) or _norm(rec["title"])
        rec["work_id"] = "W-" + hashlib.sha256(key.encode()).hexdigest()[:12]
        seen_work.setdefault(key, []).append(rec)
        out.append(rec)

    rank = {s: i for i, s in enumerate(reversed(STATES))}
    for key, recs in seen_work.items():
        if len(recs) < 2:
            continue
        best = sorted(recs, key=lambda r: (rank.get(r["reading_state"], 99), r["paper_id"]))[0]
        for r in recs:
            if r is not best:
                r["check_status"] = f"DUPLICATE_VERSION_OF_{best['paper_id']}"
                problems.append(f"{r['paper_id']}: same work as {best['paper_id']} ({key[:60]}); counted once")
    missing_from_readers = sorted(set(reg) | {f"P{i:04d}" for i in range(1, 11)})
    missing_from_readers = [p for p in missing_from_readers if p not in rows]

    checks = {}
    for f in sorted((LIT / "checks").glob("K*.jsonl")):
        for line in open(f):
            if line.strip():
                c = json.loads(line)
                checks[c["paper_id"].strip()] = c
    for rec in out:
        c = checks.get(rec["paper_id"])
        if c is None:
            continue
        verdict = c.get("overall", "")
        rec["check_status"] = (rec["check_status"] + ";" if rec["check_status"] else "") + f"{verdict}:{c.get('checker_id')}"
        if verdict in ("CHECK_PASS", "CHECK_PASS_WITH_CORRECTIONS") and rec["reading_state"] == "FULLTEXT_EXTRACTED":
            rec["reading_state"] = "FULLTEXT_EXTRACTION_CHECKED"

    counted, incomplete = [], []
    for rec in out:
        if rec["eligibility"] == "PRIMARY_ELIGIBLE" and rec["reading_state"] in COUNTED and not rec["check_status"].startswith("DUPLICATE"):
            e = ext.get(rec["paper_id"], {})
            ok = (bool(str(e.get("question") or "").strip())
                  and bool(str(e.get("split_and_tuning") or e.get("intervention_or_algorithm") or "").strip())
                  and _has_pointer(e.get("principal_results")) and _has_pointer(e.get("author_limitations")))
            src_ok = bool(rec["primary_url"] or rec["local_relative_path"])
            if ok and src_ok:
                counted.append(rec["paper_id"])
            else:
                incomplete.append(rec["paper_id"])
                rec["check_status"] = rec["check_status"] or "INCOMPLETE_FIELDS"
    with open(LIT / "papers.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=PAPER_COLS)
        w.writeheader()
        w.writerows(out)
    with open(LIT / "extractions.jsonl", "w") as fh:
        for pid in sorted(ext):
            fh.write(json.dumps(ext[pid]) + "\n")
    summary = {"utc": now(), "rows": len(out), "registry_rows": len(reg) + 10,
               "missing_from_readers": missing_from_readers,
               "reading_states": dict(Counter(r["reading_state"] for r in out)),
               "eligibility": dict(Counter(r["eligibility"] for r in out)),
               "counted_primary_fulltext": len(counted), "incomplete_counted_candidates": incomplete,
               "cards": len(cards), "cards_for_counted": sum(1 for c in cards if c in counted),
               "checked_records": len(checks),
               "check_verdicts": dict(Counter(c.get("overall") for c in checks.values())),
               "counted_checked": sum(1 for r in out if r["paper_id"] in counted and r["reading_state"] == "FULLTEXT_EXTRACTION_CHECKED"),
               "problems": problems, "counted_ids": counted}
    write_json(LIT / "merge_summary.json", summary)
    return summary


def sample_for_check(counted: list, k: int = 20, exclude=()) -> list:

    pool = [p for p in counted if p not in set(exclude)]
    return sorted(pool, key=lambda p: hashlib.sha256(f"audit-2026-11-26|{p}".encode()).hexdigest())[:k]


if __name__ == "__main__":
    s = merge()
    print(json.dumps({k: v for k, v in s.items() if k != "counted_ids"}, indent=1))
