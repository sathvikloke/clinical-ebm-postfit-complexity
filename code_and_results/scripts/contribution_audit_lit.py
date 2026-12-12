#!/usr/bin/env python













from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.parse
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parents[1]
LIT = REPO / "artifacts" / "contribution_audit" / "2026-11-26" / "v1" / "literature"
UA = {"User-Agent": "ecg-contribution-audit/1.0 (academic literature review; python-requests)"}
EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"


def norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


def norm_doi(d: str) -> str:
    d = (d or "").strip().lower()
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", d)


def get(url, params=None, timeout=60, tries=4):
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=timeout)
            if r.status_code == 200:
                return r
            last = f"HTTP {r.status_code}"
            if r.status_code in (403, 404, 410):
                break
        except requests.RequestException as e:
            last = repr(e)
        time.sleep(2 + 3 * i)
    raise RuntimeError(f"{url}: {last}")


def harvest_r1():
    plan = json.loads((LIT / "search_plan.json").read_text())
    per_q = plan["rounds"]["round_1"]["per_query_records_pulled"]
    raw_path = LIT / "round1_raw.jsonl"
    rows, log = [], []
    for fam, spec in plan["families"].items():
        for qi, q in enumerate(spec["queries"]):
            query = f"({q}) AND (PUB_YEAR:[2015 TO 2026])"
            try:
                r = get(f"{EPMC}/search", {"query": query, "format": "json", "pageSize": per_q, "resultType": "core"})
                data = r.json()
            except RuntimeError as e:
                log.append({"family": fam, "query_index": qi, "query": query, "error": str(e)})
                continue
            hits = data.get("resultList", {}).get("result", [])
            log.append({"family": fam, "query_index": qi, "query": query, "hit_count": data.get("hitCount"),
                        "returned": len(hits), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
            for rank, h in enumerate(hits):
                rows.append({"family": fam, "query_index": qi, "rank": rank, "source": h.get("source"),
                             "epmc_id": h.get("id"), "pmid": h.get("pmid"), "pmcid": h.get("pmcid"),
                             "doi": h.get("doi"), "title": h.get("title"), "authors": h.get("authorString"),
                             "pub_year": h.get("pubYear"), "first_pub_date": h.get("firstPublicationDate"),
                             "journal": (h.get("journalInfo") or {}).get("journal", {}).get("title")
                             or h.get("bookOrReportDetails", {}).get("publisher"),
                             "pub_type": ";".join((h.get("pubTypeList") or {}).get("pubType", [])),
                             "is_open_access": h.get("isOpenAccess"), "in_pmc": h.get("inPMC"),
                             "abstract": (h.get("abstractText") or "")[:4000]})
            time.sleep(0.4)
    with open(raw_path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    (LIT / "round1_query_log.json").write_text(json.dumps(log, indent=1))

    pool, keys = [], {}
    for r in rows:
        cand = []
        if r["doi"]:
            cand.append("doi:" + norm_doi(r["doi"]))
        if r["pmid"]:
            cand.append("pmid:" + r["pmid"])
        if r["pmcid"]:
            cand.append("pmcid:" + r["pmcid"])
        first = (r["authors"] or "").split(",")[0].strip().lower()
        cand.append(f"t:{norm_title(r['title'])}|{first}|{r['pub_year']}")
        hit = next((keys[k] for k in cand if k in keys), None)
        if hit is None:
            hit = len(pool)
            pool.append({**r, "families": [r["family"]], "hits": 1})
        else:
            p = pool[hit]
            if r["family"] not in p["families"]:
                p["families"].append(r["family"])
            p["hits"] += 1
        for k in cand:
            keys.setdefault(k, hit)
    cols = ["pool_id", "families", "hits", "best_rank", "source", "epmc_id", "pmid", "pmcid", "doi", "title",
            "authors", "pub_year", "first_pub_date", "journal", "pub_type", "is_open_access", "in_pmc"]
    with open(LIT / "round1_pool.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for i, p in enumerate(pool):
            w.writerow({**p, "pool_id": f"R1-{i:04d}", "families": ";".join(p["families"]), "best_rank": p["rank"]})
    with open(LIT / "round1_pool_abstracts.jsonl", "w") as fh:
        for i, p in enumerate(pool):
            fh.write(json.dumps({"pool_id": f"R1-{i:04d}", "title": p["title"], "families": p["families"],
                                 "pub_year": p["pub_year"], "pub_type": p["pub_type"], "abstract": p["abstract"]}) + "\n")
    print(json.dumps({"raw_records": len(rows), "distinct": len(pool), "queries": len(log)}))



def _xml_to_text(xml: str) -> str:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(xml, "lxml-xml")
    out = []
    title = soup.find("article-title")
    if title:
        out.append("# " + title.get_text(" ", strip=True))
    ab = soup.find("abstract")
    if ab:
        out.append("\n## ABSTRACT\n" + ab.get_text(" ", strip=True))
    body = soup.find("body")
    if body:
        for sec in body.find_all("sec", recursive=False):
            out.append(_sec_text(sec, 2))
    for tag in ("table-wrap", "fig"):
        for t in soup.find_all(tag):
            lab = t.find("label")
            cap = t.find("caption")
            txt = (lab.get_text(" ", strip=True) + ": " if lab else "") + (cap.get_text(" ", strip=True) if cap else "")
            if tag == "table-wrap":
                tb = t.find("table")
                if tb:
                    rows = [" | ".join(c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"]))
                            for tr in tb.find_all("tr")]
                    txt += "\n" + "\n".join(rows[:60])
            out.append(f"\n## [{tag.upper()}] {txt}")
    back = soup.find("back")
    if back:
        for sec in back.find_all("sec", recursive=False):
            out.append(_sec_text(sec, 2))
        sup = back.find_all("supplementary-material")
        if sup:
            out.append("\n## [SUPPLEMENTARY-MATERIAL LIST]\n" + "\n".join(
                s.get_text(" ", strip=True)[:300] for s in sup))
    return "\n".join(out)


def _sec_text(sec, level):
    t = sec.find("title", recursive=False)
    head = "\n" + "#" * level + " " + (t.get_text(" ", strip=True) if t else "(untitled section)")
    parts = [head]
    for child in sec.children:
        name = getattr(child, "name", None)
        if name == "sec":
            parts.append(_sec_text(child, level + 1))
        elif name in ("p", "list", "disp-quote", "statement"):
            parts.append(child.get_text(" ", strip=True))
    return "\n".join(parts)


def _html_to_text(html: str) -> str:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "lxml")
    for t in soup(["script", "style", "nav", "header", "footer"]):
        t.decompose()
    out = []
    for el in soup.find_all(["h1", "h2", "h3", "h4", "p", "li", "figcaption", "caption", "table"]):
        if el.name in ("h1", "h2", "h3", "h4"):
            out.append("\n" + "#" * int(el.name[1]) + " " + el.get_text(" ", strip=True))
        elif el.name == "table":
            rows = [" | ".join(c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])) for tr in el.find_all("tr")]
            out.append("\n## [TABLE]\n" + "\n".join(rows[:60]))
        elif el.name == "li" and el.find_parent(["table"]):
            continue
        else:
            txt = el.get_text(" ", strip=True)
            if txt:
                out.append(txt)
    return "\n".join(out)


def _pdf_to_text(content: bytes) -> str:
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.pdf"
        p.write_bytes(content)
        res = subprocess.run(["pdftotext", "-layout", str(p), "-"], capture_output=True, text=True, timeout=120)
        return res.stdout


def fetch(paper_id: str, url: str | None = None, pmcid: str | None = None, arxiv: str | None = None) -> dict:

    dest = LIT / "fulltext" / f"{paper_id}.txt"
    attempts = []
    text, src = None, None
    routes = []
    if url:
        routes.append(("url", url))
    if pmcid:
        routes.append(("epmc_xml", f"{EPMC}/{pmcid}/fullTextXML"))
    if arxiv:
        routes.append(("arxiv_html", f"https://arxiv.org/html/{arxiv}"))
        routes.append(("arxiv_pdf", f"https://arxiv.org/pdf/{arxiv}"))
    for kind, u in routes:
        try:
            r = get(u, timeout=90)
            ctype = r.headers.get("content-type", "")
            if kind == "epmc_xml":
                text = _xml_to_text(r.text)
            elif "pdf" in ctype or u.endswith(".pdf") or kind == "arxiv_pdf":
                text = _pdf_to_text(r.content)
            else:
                text = _html_to_text(r.text)
            if text and len(text) > 3000:
                src = u
                attempts.append({"route": kind, "url": u, "ok": True, "chars": len(text)})
                break
            attempts.append({"route": kind, "url": u, "ok": False, "reason": f"too short ({len(text or '')} chars)"})
            text = None
        except Exception as e:  # noqa: BLE001
            attempts.append({"route": kind, "url": u, "ok": False, "reason": str(e)[:200]})
    rec = {"paper_id": paper_id, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "attempts": attempts}
    if text:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text)
        rec.update({"ok": True, "source_url": src, "path": str(dest.relative_to(LIT)),
                    "sha256": hashlib.sha256(text.encode()).hexdigest(), "chars": len(text)})
    else:
        rec["ok"] = False
    with open(LIT / "fulltext" / "index.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    return rec


def sections(paper_id: str):
    text = (LIT / "fulltext" / f"{paper_id}.txt").read_text()
    for i, line in enumerate(text.splitlines()):
        if line.startswith("#"):
            print(f"{i:5d} {line[:120]}")
    print(f"total_chars={len(text)}")


def show(paper_id: str, heading: str, max_chars: int = 8000):
    lines = (LIT / "fulltext" / f"{paper_id}.txt").read_text().splitlines()
    out, on, lvl = [], False, 0
    for line in lines:
        if line.startswith("#"):
            l = len(line) - len(line.lstrip("#"))
            if on and l <= lvl:
                on = False
            if heading.lower() in line.lower() and not on:
                on, lvl = True, l
        if on:
            out.append(line)
    s = "\n".join(out)
    print(s[:max_chars] + (f"\n...[truncated {len(s) - max_chars} chars]" if len(s) > max_chars else ""))


def main(argv):
    cmd = argv[1] if len(argv) > 1 else "-h"
    if cmd == "harvest-r1":
        harvest_r1()
    elif cmd == "harvest-r2":
        harvest_r2()
    elif cmd == "fetch":

        pid = argv[2]
        kw = {}
        it = iter(argv[3:])
        for a in it:
            kw[a.lstrip("-")] = next(it)
        print(json.dumps(fetch(pid, **kw)))
    elif cmd == "sections":
        sections(argv[2])
    elif cmd == "show":
        show(argv[2], argv[3], int(argv[4]) if len(argv) > 4 else 8000)
    else:
        print(__doc__)



OA = "https://api.openalex.org"


def _oa_abstract(inv):
    if not inv:
        return ""
    pos = sorted((i, w) for w, idx in inv.items() for i in idx)
    return " ".join(w for _, w in pos)[:4000]


def _oa_rec(w):
    ids = w.get("ids") or {}
    oa = w.get("open_access") or {}
    loc = w.get("primary_location") or {}
    src = (loc.get("source") or {}).get("display_name")
    return {"openalex": w["id"].rsplit("/", 1)[-1], "doi": norm_doi(w.get("doi") or ""), "title": w.get("title"),
            "pub_year": w.get("publication_year"), "pub_date": w.get("publication_date"), "type": w.get("type"),
            "venue": src, "cited_by_count": w.get("cited_by_count"), "pmid": (ids.get("pmid") or "").rsplit("/", 1)[-1],
            "pmcid": (ids.get("pmcid") or "").rsplit("/", 1)[-1], "is_oa": oa.get("is_oa"), "oa_url": oa.get("oa_url"),
            "first_author": ((w.get("authorships") or [{}])[0].get("author") or {}).get("display_name"),
            "abstract": _oa_abstract(w.get("abstract_inverted_index"))}


def harvest_r2():
    seeds = json.loads((LIT / "round2_seed_works.json").read_text())
    pool1 = list(csv.DictReader(open(LIT / "round1_pool.csv")))
    known_doi = {norm_doi(p["doi"]) for p in pool1 if p["doi"]}
    known_t = {norm_title(p["title"]) for p in pool1}
    log, cand = [], {}
    sel = "id,doi,title,publication_year,publication_date,type,primary_location,cited_by_count,ids,open_access,authorships,abstract_inverted_index,referenced_works"
    for s in seeds:
        w = None
        try:
            if s.get("doi"):
                w = get(f"{OA}/works/doi:{s['doi']}", {"select": sel}).json()
            elif s.get("title"):
                w = get(f"{OA}/works", {"search": s["title"], "per-page": 1, "select": sel}).json()["results"][0]
        except Exception as e:  # noqa: BLE001
            log.append({"seed": s["paper_id"], "error": str(e)[:200]})
            continue
        if not w:
            log.append({"seed": s["paper_id"], "error": "unresolved (no doi/title)"})
            continue
        sid = w["id"].rsplit("/", 1)[-1]
        known_doi.add(norm_doi(w.get("doi") or ""))
        refs = [r.rsplit("/", 1)[-1] for r in (w.get("referenced_works") or [])]
        back = []
        for i in range(0, len(refs), 50):
            chunk = "|".join(refs[i:i + 50])
            back += get(f"{OA}/works", {"filter": f"openalex_id:{chunk}", "per-page": 50, "select": sel}).json()["results"]
            time.sleep(0.2)
        fwd = get(f"{OA}/works", {"filter": f"cites:{sid}", "per-page": 50, "sort": "cited_by_count:desc",
                                  "select": sel}).json()["results"]
        log.append({"seed": s["paper_id"], "openalex": sid, "backward": len(back), "forward": len(fwd)})
        for direction, works in (("backward", back), ("forward", fwd)):
            for x in works:
                r = _oa_rec(x)
                if (r["doi"] and r["doi"] in known_doi) or norm_title(r["title"]) in known_t:
                    continue
                c = cand.setdefault(r["openalex"], {**r, "linked_seeds": [], "directions": []})
                if s["paper_id"] not in c["linked_seeds"]:
                    c["linked_seeds"].append(s["paper_id"])
                if direction not in c["directions"]:
                    c["directions"].append(direction)
        time.sleep(0.3)

    seen, uniq = set(), []
    for c in cand.values():
        k = c["doi"] or norm_title(c["title"])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(c)
    uniq.sort(key=lambda c: (-len(c["linked_seeds"]), -(c["pub_year"] or 0), -(c["cited_by_count"] or 0), c["openalex"]))
    cap = json.loads((LIT / "search_plan.json").read_text())["rounds"]["round_2"]["screened_distinct_max"]
    with open(LIT / "round2_candidates.jsonl", "w") as fh:
        for c in uniq:
            fh.write(json.dumps(c) + "\n")
    with open(LIT / "round2_screen_set.jsonl", "w") as fh:
        for i, c in enumerate(uniq[:cap]):
            fh.write(json.dumps({"pool_id": f"R2-{i:04d}", **c}) + "\n")
    (LIT / "round2_log.json").write_text(json.dumps({"seeds": log, "distinct_new_candidates": len(uniq),
                                                     "screen_set": min(cap, len(uniq)),
                                                     "rule": "rank by linked seeds desc, year desc, cited_by desc, id"},
                                                    indent=1))
    print(json.dumps({"distinct_new": len(uniq), "screen_set": min(cap, len(uniq))}))


if __name__ == "__main__":
    main(sys.argv)
