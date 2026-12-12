





from __future__ import annotations

import fcntl
import json
import os
import socket
import time
import traceback
import uuid
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ecg_smart_interactions.estimators import fit_sigmoid, positive_proba
from ecg_smart_validation_v4 import final as V4F

from . import components as K
from .core import (REPO, S3, BlockedIdentity, BudgetExceeded, IntegrityError, array_digest, digest, filehash,
                   json_safe, read, utc, write)
from .sources import check_model

CLONE_FILES = ("model.joblib", "fit_trace.json", "components.parquet", "sidecar.npz", "sidecar.json",
               "bridge.json")


class Ledger:
    def __init__(self, root: Path, allow: dict, caps: dict, max_attempts: int = 2, session: str = "",
                 deadline: float | None = None):

        self.root = Path(root)
        self.allow, self.caps, self.max_attempts = allow, caps, max_attempts
        self.session = session
        self.deadline = deadline
        self.root.mkdir(parents=True, exist_ok=True)

    @property
    def counter_path(self):
        return self.root / "ledger_counters.json"

    def _locked(self, fn):
        with (self.root / "fit_events.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                return fn()
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def counters(self) -> dict:
        p = self.counter_path
        return read(p) if p.exists() else {k: {"started": 0, "by_identity": {}, "seq": 0} for k in self.caps}

    def _append(self, payload):
        with (self.root / "fit_events.jsonl").open("a") as f:
            f.write(json.dumps(payload, sort_keys=True, default=S3._json_default) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def reserve(self, kind: str, identity: str, rel: dict) -> dict:
        def go():
            if self.deadline is not None and time.time() >= self.deadline:
                raise BudgetExceeded("24-hour active wall cap reached")
            c = self.counters()
            k = c[kind]
            if identity not in self.allow[kind]:
                raise IntegrityError(f"{kind} identity {identity!r} is not in the frozen allowlist")
            n = k["by_identity"].get(identity, 0)
            if n >= self.max_attempts:
                raise BudgetExceeded(f"{kind} {identity}: per-identity attempt limit {self.max_attempts} reached")
            if k["started"] >= self.caps[kind]:
                raise BudgetExceeded(f"{kind} absolute start ceiling {self.caps[kind]} reached")
            k["started"] += 1
            k["seq"] += 1
            k["by_identity"][identity] = n + 1
            write(self.counter_path, c)
            att = {"attempt_id": str(uuid.uuid4()), "ordinal": n + 1, "kind": kind, "identity": identity}
            self._append({"event": "start", "seq": k["seq"], "event_uuid": str(uuid.uuid4()), "kind": kind,
                          "identity": identity, "attempt_id": att["attempt_id"], "attempt_ordinal": n + 1,
                          "utc": utc(), "t": time.time(), "pid": os.getpid(), "host": socket.gethostname(),
                          "session": self.session, "started_total": k["started"], "cap": self.caps[kind], **rel})
            return att
        return self._locked(go)

    def finish(self, att: dict, ok: bool, info: dict):
        def go():
            self._append({"event": "complete" if ok else "failed", "event_uuid": str(uuid.uuid4()),
                          "kind": att["kind"], "identity": att["identity"], "attempt_id": att["attempt_id"],
                          "attempt_ordinal": att["ordinal"], "utc": utc(), "t": time.time(), "pid": os.getpid(),
                          "session": self.session, **info})
        self._locked(go)


def ledger_events(root) -> list:
    p = Path(root) / "fit_events.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


class CloneRuntime:



    def __init__(self, ledger: Ledger, settings, identity: str, rel: dict):
        self.ledger, self.settings, self.identity, self.rel = ledger, settings, identity, rel
        self.attempt = None
        self.calls = 0

    def fit(self, model, X, y, bags, fit_id, kind, meta):
        if self.calls:
            raise IntegrityError("clone runtime admits exactly one learner call")
        self.calls += 1
        self.attempt = self.ledger.reserve("ebm", self.identity, {**self.rel, "fit_id": fit_id})
        t, c = time.perf_counter(), time.process_time()
        try:
            with warnings.catch_warnings(record=True) as ws:
                warnings.simplefilter("always")
                model.fit(X, y, bags=bags)
        except BaseException as exc:
            self.ledger.finish(self.attempt, False, {"error": type(exc).__name__, "wall": time.perf_counter() - t,
                                                     "fit_started": True, "budget_consumed": 1})
            raise
        seconds, cpu = time.perf_counter() - t, time.process_time() - c
        bags_n = int(getattr(model, "outer_bags", 0) or 0)
        self.ledger.finish(self.attempt, True, {"wall": seconds, "cpu": cpu, "native_bags": bags_n,
                                                "n_warnings": len(ws)})
        rec = {"fit_id": fit_id, "kind": kind, "seconds": seconds, "cpu_seconds": cpu, "native_bags": bags_n,
               "n_features_fitted": int(model.n_features_in_),
               "warnings": sorted({str(w.message)[:200] for w in ws}), "n_warnings": len(ws),
               "bags_digest": array_digest(bags),
               "bag_support": [{"bag": b, "train_rows": int((bags[:, b] == 1).sum()),
                                "validation_rows": int((bags[:, b] == -1).sum()),
                                "train_events": int(y[bags[:, b] == 1].sum()),
                                "validation_events": int(y[bags[:, b] == -1].sum())} for b in range(bags.shape[1])]}
        return rec


SCIENTIFIC_TRACE_FIELDS = ("rows_digest", "labels_digest", "groups_digest", "feature_digest", "matrix_digest", "n",
                           "events", "seed", "bags_digest", "bag_seeds", "native_bags", "n_features_fitted")


def weight_membership(model, n_fit: int) -> dict:


    totals = sorted({float(np.asarray(w).sum()) for w in model.bin_weights_})
    if totals != [float(n_fit)]:
        raise BlockedIdentity(f"bin-weight totals {totals[:3]} != fitting rows {n_fit}")
    return {"bin_weight_total": float(n_fit), "n_fit": int(n_fit), "ok": True}


def v3_params_digest(params) -> str:
    return digest(json.loads(json.dumps({k: v for k, v in params.items() if k != "random_state"}, default=str)))


def clone_identity(f0: str, parent: dict, j: int, tr, va, fs) -> dict:
    return {"f0": f0, "parent_id": parent["parent_id"], "parent_model_sha256": parent["model_sha256"],
            "calibration_fold": int(j), "fit_rows": array_digest(tr), "held_rows": array_digest(va),
            "recipe": parent["recipe"], "features": fs.digest, "seed_scheme": "v2 seed(repeat,rows,'learner'); "
            "grouped_bags(y,groups,repeat,rows) bag purpose 'bag' indices 0-3; historical salt smart_repair_dev_v2"}


def clone_key(pid: str, j: int) -> str:
    return f"{pid}/calibration/c{j}"


def _publish(path: Path, attempt: Path, ident: dict, extra: dict):
    files = {f: filehash(attempt / f) for f in CLONE_FILES}
    write(path / "completion.json", {"state": "accepted", "identity": ident, "identity_digest": digest(ident),
                                     "attempt": attempt.name, "files": files, "published_utc": utc(), **extra})


def accepted_clone(path: Path, ident: dict):
    p = path / "completion.json"
    if not p.exists():
        return None
    m = read(p)
    if m["identity"] != ident:
        raise IntegrityError(f"clone resume identity mismatch at {path}")
    d = path / m["attempt"]
    for f, h in m["files"].items():
        if not (d / f).exists() or filehash(d / f) != h:
            raise IntegrityError(f"accepted clone payload missing/changed: {d / f}")
    return m


def run_clone(root: Path, ledger: Ledger, intake, parent: dict, j: int, f0: str, settings) -> dict:


    pid = parent["parent_id"]
    ds, fs = intake.ds, intake.fs
    sets = intake.parent_sets(pid)
    tr, va = sets["cal"][j]
    ident = clone_identity(f0, parent, j, tr, va, fs)
    key = clone_key(pid, j)
    path = root / "private/clones" / pid / f"c{j}"
    path.mkdir(parents=True, exist_ok=True)
    done = accepted_clone(path, ident)
    if done is not None:
        return {"state": "reused_accepted", "key": key, "completion": done}

    for a in sorted(path.glob("attempt_*")):
        r = a / "bridge.json"
        if r.exists() and all((a / f).exists() for f in CLONE_FILES):
            b = read(r)
            if b.get("identity") == ident and b.get("bridge_pass") and b.get("files_written"):
                m = joblib.load(a / "model.joblib")
                Xv = S3.matrix(ds, fs, va)
                if np.array_equal(positive_proba(m, Xv), pd.read_parquet(a / "components.parquet").p_native):
                    _publish(path, a, ident, {"recovered_without_refit": True, "attempt_id": b["attempt_id"]})
                    return {"state": "recovered_unpublished", "key": key, "completion": read(path / "completion.json")}
    n_prev = len(list(path.glob("attempt_*")))
    attempt = path / f"attempt_{n_prev + 1:03d}"
    attempt.mkdir()
    rel = {"parent_id": pid, "relationship": "calibration_clone", "calibration_fold": j, "fit_kind": "ebm_clone"}
    rt = CloneRuntime(ledger, settings, key, rel)
    t0 = time.perf_counter()
    try:
        model, rec = V4F.fit_on_rows(rt, ds, fs, parent["repeat"], tr, parent["recipe"],
                                     f"v5:{key}:{attempt.name}", "clone", {"arm": "V5_CLONE", "input": "F"})
        fit_wall = time.perf_counter() - t0
        rec.update(role=f"cal_{j}", attempt_id=rt.attempt["attempt_id"], attempt_ordinal=rt.attempt["ordinal"])
        guards = check_model(model, parent["recipe"], fs.n)
        guards["weight_membership"] = weight_membership(model, len(tr))
        _, params, _ = V4F.build(settings, fs, parent["recipe"], rec["seed"])
        rec["params_digest_v3_style"] = v3_params_digest(params)
        rec["resolved_params"] = json_safe({k: v for k, v in params.items()})
        write(attempt / "fit_trace.json", rec)
        hist = parent["_traces"][f"cal_{j}"]
        sci = {f: {"historical": hist.get(f), "v5": rec.get(f), "equal": hist.get(f) == rec.get(f)}
               for f in SCIENTIFIC_TRACE_FIELDS}
        hist_pd = hist.get("params_digest")
        sci["params_digest"] = {"historical": hist_pd, "v5_v3_style": rec["params_digest_v3_style"],
                                "v5_v4_style": rec["params_digest"],
                                "equal": hist_pd in (rec["params_digest_v3_style"], rec["params_digest"])}
        sci["pairs"] = {"equal": sorted(map(tuple, hist.get("pairs", []))) == sorted(map(tuple, rec["pairs"]))}
        trace_ok = all(v["equal"] for v in sci.values())
        t1 = time.perf_counter()
        arrays, man = K.build_sidecar(model)
        side_s = time.perf_counter() - t1
        Xv = S3.matrix(ds, fs, va)
        t2 = time.perf_counter()
        comp = K.components(model, arrays, Xv)
        comp_s = time.perf_counter() - t2
        p_native = positive_proba(model, Xv)
        if not np.array_equal(p_native, comp["p_native"]):
            raise IntegrityError("predict_proba path differs between calls")
        src = pd.read_parquet(REPO / parent["oof_path"])
        if filehash(REPO / parent["oof_path"]) != parent["oof_sha256"]:
            raise IntegrityError("source calibration OOF changed")
        sub = src[src.cal_fold == j].sort_values("row_index")
        if not np.array_equal(sub.row_index.to_numpy(), va):
            raise IntegrityError("source OOF fold rows differ from clone held rows")
        bridge_diff = float(np.max(np.abs(sub.raw_oof.to_numpy() - p_native)))
        bridge_pass = bridge_diff <= 1e-10
        pd.DataFrame({"row_index": va, "cal_fold": j, "z_base": comp["z_base"], "I_raw": comp["I_raw"],
                      "I_pure": comp["I_pure"], "off_support_any": comp["off_support_any"],
                      "off_support_count": comp["off_support_count"], "p_native": p_native}
                     ).to_parquet(attempt / "components.parquet", index=False)
        (attempt / "sidecar.npz").write_bytes(K.sidecar_bytes(arrays))
        write(attempt / "sidecar.json", {"model": "clone", "clone_key": key, **man})
        joblib.dump(model, attempt / "model.joblib")
        if not np.array_equal(positive_proba(joblib.load(attempt / "model.joblib"), Xv), p_native):
            raise IntegrityError("clone serialization does not reproduce held predictions")
        bridge = {"identity": ident, "clone_key": key, "attempt_id": rt.attempt["attempt_id"],
                  "attempt_ordinal": rt.attempt["ordinal"], "source_clone": parent["clone_roles"][f"cal_{j}"],
                  "scientific_trace_comparison": sci, "trace_ok": trace_ok,
                  "administrative_fields_differ": ["fit_id", "kind", "seconds", "warnings text", "output root",
                                                   "ledger category"],
                  "guards": guards, "score_reconstruction_max_abs": comp["score_reconstruction_max_abs"],
                  "alpha_one_probability_max_abs": comp["alpha_one_probability_max_abs"],
                  "raw_oof_bridge_max_abs": bridge_diff, "raw_oof_bridge_tolerance": 1e-10,
                  "raw_oof_bridge_exact": bool(bridge_diff == 0.0), "bridge_pass": bool(bridge_pass and trace_ok),
                  "n_held": int(len(va)), "held_off_support_rows": int(comp["off_support_any"].sum()),
                  "timing": {"fit": fit_wall, "sidecar": side_s, "components": comp_s},
                  "files_written": True, "utc": utc()}
        write(attempt / "bridge.json", bridge)
        if not bridge["bridge_pass"]:
            raise BlockedIdentity(f"{key}: historical bridge failed (trace_ok={trace_ok}, raw diff={bridge_diff})")
        _publish(path, attempt, ident, {"attempt_id": rt.attempt["attempt_id"]})
        return {"state": "accepted", "key": key, "completion": read(path / "completion.json"), "bridge": bridge}
    except BaseException as exc:
        write(attempt / "failure.json", {"error": repr(exc), "trace": traceback.format_exc(),
                                         "fit_started": rt.attempt is not None,
                                         "budget_consumed": 1 if rt.attempt is not None else 0,
                                         "integrity": isinstance(exc, (BlockedIdentity, IntegrityError)),
                                         "continuation_eligible": False, "utc": utc()})
        raise



def sigmoid_fit(ledger: Ledger, key: str, rel: dict, raw, y, store: Path, ident: dict) -> dict:

    p = store / (key.replace("/", "__") + ".json")
    if p.exists():
        r = read(p)
        if r["identity"] != ident:
            raise IntegrityError(f"sigmoid resume identity mismatch {key}")
        return {**r, "reused": True}
    att = ledger.reserve("sigmoid", key, rel)
    t = time.perf_counter()
    try:
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            cal = fit_sigmoid(np.asarray(raw, dtype=np.float64), np.asarray(y))
    except BaseException as exc:
        ledger.finish(att, False, {"error": type(exc).__name__, "fit_started": True, "budget_consumed": 1})
        raise
    secs = time.perf_counter() - t
    for k in ("a_", "b_"):
        if not np.isfinite(cal[k]):
            ledger.finish(att, False, {"error": "nonfinite_coefficient"})
            raise BlockedIdentity(f"nonfinite sigmoid coefficient {key}")
    ledger.finish(att, True, {"wall": secs, "n_warnings": len(ws)})
    out = {"identity": ident, "key": key, "attempt_id": att["attempt_id"], "attempt_ordinal": att["ordinal"],
           "calibrator": cal, "solver_status": "unavailable_from_frozen_helper",
           "warnings": sorted({str(w.message)[:200] for w in ws}), "seconds": secs, "utc": utc()}
    write(p, out)
    return {**out, "reused": False}
