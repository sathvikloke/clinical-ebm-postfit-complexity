
from __future__ import annotations

import fcntl
import json
import multiprocessing as mp
import os
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

from .core import (ARMS, CONFIG_PATH, ROOT, append_jsonl, array_digest, digest_json, load_config, now, read_json,
                   runtime_identity, runtime_key, scientific_code_digest, sha256_file, write_json)
from .plan import (cell_screening_specs, cell_specs, final_specs, screening_specs, spec_id)

STATE = ROOT / "state"
CAP_SECONDS = 96 * 3600
MAX_ATTEMPTS = 2
_W = {}



def screening_code_digest() -> str:
    base = Path(__file__).resolve().parent
    return digest_json({m: sha256_file(base / f"{m}.py") for m in ("core", "data", "selectors", "screening",
                                                                    "estimators")})


def ident() -> dict:
    rt = runtime_identity()
    return {"runtime_key": runtime_key(rt), "screening_code": screening_code_digest(),
            "config_sha256": sha256_file(CONFIG_PATH), "scientific_code": scientific_code_digest()}



def _ctx():
    if "cfg" not in _W:
        from .data import load_dataset, load_splits
        from .plan import Manifests
        cfg = load_config()
        ds = load_dataset(cfg)
        splits = load_splits(cfg, ds)
        _W.update(cfg=cfg, ds=ds, man=Manifests(ds, splits), ident=ident())
    return _W


def build_cell_task(c: dict, w: dict) -> dict:
    cfg, man = w["cfg"], w["man"]
    exp, r, f, arm = c["experiment"], c["repeat"], c["fold"], c["arm"]
    t = {"experiment": exp, "arm": arm, "repeat": r, "fold": f, "half": c.get("half"), "ident": w["ident"]}
    fam = ARMS[arm]["family"]
    if exp in ("E1", "E2"):
        op = man.outer(r, f)
        t.update(fit_rows=op.train, eval_rows=op.eval, inner=op.inner, cal=op.cal, fixed_recipe=None)
    elif exp == "E3":
        op = man.outer(r, f)
        rows, cal = man.half_rows(r, f, c["half"])
        t.update(fit_rows=rows, eval_rows=op.eval, cal=cal,
                 fixed_recipe=cfg["ebm" if fam == "ebm" else "hgb"]["half_sample_recipe"])
    elif exp == "E4":
        op = man.outer(r, f)
        parent = c["parent_result"]
        t.update(fit_rows=op.train, eval_rows=op.eval, cal=op.cal,
                 fixed_recipe={"max_rounds": 16000, "max_leaves": parent["selected_candidate"]["max_leaves"]},
                 parent={"identity": parent["identity"], "selected_candidate": parent["selected_candidate"],
                         "changed": "max_rounds 16000"})
    elif exp == "E7":
        fs = man.final_sets(r)
        t.update(fit_rows=fs["rows"], eval_rows=None, inner=fs["inner"], cal=fs["cal"], fixed_recipe=None)
    recipe = t["fixed_recipe"] if t["fixed_recipe"] is not None else {"candidates": cfg[
        "ebm" if fam == "ebm" else "hgb"]["grid_order"]}
    payload = {"experiment": exp, "arm": arm, "repeat": r, "fold": f, "half": c.get("half"), "recipe": recipe,
               "fit_rows": array_digest(np.sort(t["fit_rows"])),
               "eval_rows": None if t["eval_rows"] is None else array_digest(np.sort(t["eval_rows"])),
               "cal": [array_digest(tr) for tr, _ in t["cal"]],
               "inner": [array_digest(tr) for tr, _ in t.get("inner") or []],
               "ident": w["ident"], "source": w["ds"].source_sha256, "parent": t.get("parent")}
    t["identity"] = digest_json(payload)
    return t


def worker(task: dict) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    w = _ctx()
    t0 = time.perf_counter()
    if task["kind"] == "screen":
        from .screening import build_context
        spec = tuple(task["spec"])
        rows = w["man"].rows(spec)
        res = build_context(w["ds"], w["cfg"], spec[1], rows, w["ident"]["runtime_key"], w["ident"]["screening_code"],
                            w["ident"]["config_sha256"], producer=task["task_id"])
        return {"task_id": task["task_id"], "ok": True, "key": res["key"], "built": res["built"],
                "seconds": time.perf_counter() - t0, "pid": os.getpid()}
    from .cells import run_cell
    c = task["cell"]
    t = build_cell_task(c, w)
    out = cell_dir(c, t["identity"]) / f"attempt_{task['attempt']:03d}"
    res = run_cell(w["ds"], w["cfg"], t, out)
    return {"task_id": task["task_id"], "ok": True, "identity": t["identity"], "dir": str(out.relative_to(ROOT)),
            "seconds": time.perf_counter() - t0, "pid": os.getpid(), "n_fits": res["n_fits"]}


def cell_dir(c: dict, identity: str) -> Path:
    h = "" if c.get("half") is None else f"/h{c['half']}"
    fold = "full" if c.get("fold") is None else f"f{c['fold']}"
    return ROOT / "cells" / c["experiment"] / f"r{c['repeat']}" / fold / f"{c['arm']}{h}" / identity[:16]



class Coordinator:
    def __init__(self, workers: int):
        self.workers = max(1, min(4, workers))
        STATE.mkdir(parents=True, exist_ok=True)
        self.state = read_json(STATE / "state.json") if (STATE / "state.json").exists() else {
            "active_seconds": 0.0, "tasks": {}, "sessions": []}

    def event(self, kind, **kw):
        append_jsonl(STATE / "events.jsonl", {"utc": now(), "event": kind, **kw})

    def save(self):
        write_json(STATE / "state.json", self.state)

    def lock(self):
        self._lf = open(STATE / "coordinator.lock", "a+")
        try:
            fcntl.flock(self._lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("another coordinator holds the lock")
        self._lf.seek(0)
        self._lf.truncate()
        self._lf.write(json.dumps({"pid": os.getpid(), "start": now(), "fingerprint": scientific_code_digest()}))
        self._lf.flush()

    def run_graph(self, tasks: list, deps: dict, stage: str):

        st = self.state["tasks"]
        session_start = time.time()
        base_active = self.state["active_seconds"]
        pending = [t for t in tasks if st.get(t["task_id"], {}).get("state") != "completed"]
        self.event("stage_start", stage=stage, pending=len(pending), total=len(tasks), workers=self.workers)
        ctx = mp.get_context("spawn")
        running = {}
        with ProcessPoolExecutor(max_workers=self.workers, mp_context=ctx) as ex:
            while pending or running:
                if base_active + (time.time() - session_start) > CAP_SECONDS:
                    self.event("resource_cap_reached", stage=stage)
                    for t in pending:
                        st.setdefault(t["task_id"], {})["state"] = "resource_capped"
                    pending = []
                    break
                launched = True
                while launched and len(running) < self.workers:
                    launched = False
                    for t in list(pending):
                        rec = st.setdefault(t["task_id"], {"state": "pending", "attempts": 0})
                        if rec["state"] == "failed":
                            pending.remove(t)
                            continue
                        dstates = [st.get(d, {}).get("state") for d in deps.get(t["task_id"], ())]
                        if any(s in ("failed", "blocked") for s in dstates):
                            rec["state"] = "blocked"
                            pending.remove(t)
                            self.event("blocked", task=t["task_id"])
                            continue
                        if all(s == "completed" for s in dstates):
                            if t.get("prepare"):
                                t["prepare"](t)
                            rec["attempts"] += 1
                            rec["state"] = "running"
                            t["attempt"] = rec["attempts"]
                            fut = ex.submit(worker, {k: v for k, v in t.items() if k != "prepare"})
                            running[fut] = t
                            pending.remove(t)
                            self.event("submit", task=t["task_id"], attempt=rec["attempts"])
                            launched = True
                            break
                if not running:
                    if pending:
                        self.event("stalled", stage=stage, pending=len(pending))
                    break
                done, _ = wait(list(running), return_when=FIRST_COMPLETED, timeout=60)
                for fut in done:
                    t = running.pop(fut)
                    rec = st[t["task_id"]]
                    try:
                        res = fut.result()
                        rec.update(state="completed", result=res, completed_utc=now())
                        self.event("complete", task=t["task_id"], seconds=res.get("seconds"),
                                   attempt=rec["attempts"])
                    except Exception as e:  # noqa: BLE001
                        err = "".join(traceback.format_exception(e))[-3000:]
                        rec.setdefault("errors", []).append({"attempt": rec["attempts"], "error": err})
                        self.event("fail", task=t["task_id"], attempt=rec["attempts"], error=str(e)[:500])
                        if rec["attempts"] < MAX_ATTEMPTS:
                            rec["state"] = "pending"
                            pending.insert(0, t)
                        else:
                            rec["state"] = "failed"
                self.state["active_seconds"] = base_active + (time.time() - session_start)
                self.save()
        self.state["active_seconds"] = base_active + (time.time() - session_start)
        self.state["sessions"].append({"stage": stage, "start": session_start, "end": time.time()})
        self.save()
        self.event("stage_end", stage=stage, counts=self.counts(tasks))
        return self.counts(tasks)

    def counts(self, tasks):
        st = self.state["tasks"]
        out = {}
        for t in tasks:
            s = st.get(t["task_id"], {}).get("state", "pending")
            out[s] = out.get(s, 0) + 1
        return out


def development_graph(cfg) -> tuple[list, dict]:
    tasks, deps = [], {}
    cells = cell_specs(cfg)
    by_partition = {}
    for c in cells:
        by_partition.setdefault((c["experiment"], c["repeat"], c["fold"]), []).append(c)
    screen_done = set()
    order = []
    for c in cells:
        for spec in cell_screening_specs(c):
            sid = spec_id(spec)
            if sid not in screen_done:
                screen_done.add(sid)
                order.append({"task_id": sid, "kind": "screen", "spec": list(spec)})
        order.append({"task_id": c["task_id"], "kind": "cell", "cell": c})
        deps[c["task_id"]] = {spec_id(s) for s in cell_screening_specs(c)}

    for t in order:
        if t["kind"] == "cell" and t["cell"]["experiment"] == "E4":
            c = t["cell"]
            parent = f"C|E1|r{c['repeat']}|f0|{c['arm']}"
            deps[t["task_id"]].add(parent)
            t["prepare"] = _prepare_adequacy
    dev_specs = {spec_id(s) for s in screening_specs() if s[0] != "final"}
    assert screen_done == dev_specs, (len(screen_done), len(dev_specs))
    return order, deps


def _prepare_adequacy(t):
    c = t["cell"]
    st = read_json(STATE / "state.json")["tasks"]
    pr = st[f"C|E1|r{c['repeat']}|f0|{c['arm']}"]["result"]
    c["parent_result"] = read_json(ROOT / pr["dir"] / "result.json")


def final_graph(cfg) -> tuple[list, dict]:
    order, deps, seen = [], {}, set()
    for c in final_specs(cfg):
        for spec in cell_screening_specs(c):
            sid = spec_id(spec)
            if sid not in seen:
                seen.add(sid)
                order.append({"task_id": sid, "kind": "screen", "spec": list(spec)})
        order.append({"task_id": c["task_id"], "kind": "cell", "cell": c})
        deps[c["task_id"]] = {spec_id(s) for s in cell_screening_specs(c)}
    return order, deps
