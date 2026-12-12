from __future__ import annotations

import csv
import json
import os
import shutil
import socket
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from ecg_smart_reciprocal.metrics import design_threshold

from . import common as C
from . import solver as S

PRODUCER_MODULES = ("common.py", "solver.py", "sources.py", "pipeline.py")
ALL_MODULES = ("__init__.py", "common.py", "solver.py", "sources.py", "pipeline.py", "verify.py", "package.py",
               "synthetic.py", "cli.py")
TERMINAL_FAILURES = ("RANK_UNIDENTIFIED", "SINGLE_CLASS_SUPPORT", "NONFINITE_SOURCE", "NONFINITE_STATE",
                     "NONPOSITIVE_HESSIAN", "FAILED_DESCENT", "LINE_SEARCH_EXHAUSTED", "ITERATION_CAP",
                     "RAW_COEFFICIENT_MISMATCH")


class Env:
    def __init__(self, root, cfg, sources_factory, synthetic=False, deadline=None, tracked=None,
                 code_files=None, docs=None):
        self.root = Path(root)
        self.cfg = cfg
        self.sources_factory = sources_factory
        self.synthetic = synthetic
        self.deadline = deadline
        self.tracked = Path(tracked) if tracked else None
        self.code_files = code_files or {}
        self.docs = docs or {}
        self._sources = None

    def sources(self):
        if self._sources is None:
            self._sources = self.sources_factory()
        return self._sources

    def p(self, *parts):
        return self.root.joinpath(*parts)

    def event(self, kind, **kw):
        C.append_jsonl(self.p("events.jsonl"), {"utc": C.utc(), "t": time.time(), "pid": os.getpid(), "event": kind,
                                                **kw})

    def relp(self, path):
        p = Path(path).resolve()
        if self.synthetic:
            return "root:" + str(p.relative_to(self.root.resolve()))
        return str(p.relative_to(C.REPO))

    def resolve(self, s):
        if s.startswith("root:"):
            return self.root / s[5:]
        p = Path(s)
        return p if p.is_absolute() else C.REPO / p

    def time_left(self):
        return float("inf") if self.deadline is None else self.deadline["cleanup_start_epoch"] - time.time()


def code_hashes(env):
    return {name: C.filehash(path) for name, path in sorted(env.code_files.items())}


def real_code_files():
    pkg = C.REPO / "src/ecg_two_component_v9"
    out = {f"src/ecg_two_component_v9/{m}": pkg / m for m in ALL_MODULES}
    out["scripts/two_component_v9.py"] = C.REPO / "scripts/two_component_v9.py"
    out["tests/test_two_component_v9.py"] = C.REPO / "tests/test_two_component_v9.py"
    return out


def producer_subset(hashes):
    return {k: v for k, v in hashes.items() if k.rsplit("/", 1)[-1] in PRODUCER_MODULES}


def ctx_dir(env, ctx):
    return env.p("private/contexts", C.slug(ctx))


def identity_dir(env, ctx, profile):
    return env.p("private/fits", C.slug(ctx), profile)


def read_registry(env):
    return [json.loads(x) for x in env.p("intake/context_registry.jsonl").read_text().splitlines()]


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, cols=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = cols or (list(rows[0]) if rows else [])
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="raise")
        w.writeheader()
        for r in rows:
            w.writerow({c: ("" if r.get(c) is None else r.get(c)) for c in cols})
    os.replace(tmp, path)
    return C.filehash(path)


def priority(info):
    b, lane = info["block"], info["lane"]
    if b == "smart_transport":
        return 0
    if lane == "full":
        return 1 if b != "smart_development" else 2
    return 3 if b != "smart_development" else 4


def take_lock(env):
    lp = env.p("lock/OWNER.json")
    if lp.exists():
        o = C.read(lp)
        alive = False
        if o.get("host") == socket.gethostname() and o.get("pid") != os.getpid():
            try:
                os.kill(int(o["pid"]), 0)
                alive = True
            except (ProcessLookupError, PermissionError) as exc:
                alive = isinstance(exc, PermissionError)
        if alive:
            raise C.IntegrityError(f"assignment already owned by live pid {o['pid']}")
        if o.get("pid") != os.getpid():
            env.event("stale_lock_released", previous=o)
    C.write(lp, {"assignment": C.ASSIGNMENT, "pid": os.getpid(), "host": socket.gethostname(), "start_utc": C.utc(),
                 "deadline": env.deadline})
    env.event("lock_taken")


def intake(env):
    if env.p("intake/intake_receipt.json").exists():
        return C.read(env.p("intake/intake_receipt.json"))
    env.event("intake_start")
    t0 = time.time()
    srcs = env.sources()
    infos = []
    for block_src in srcs["providers"]:
        for ctx in block_src.contexts():
            info, train = block_src.resolve(ctx)
            d = ctx_dir(env, ctx)
            h = C.write_parquet(train, d / "train_inputs.parquet")
            info.update({"train_inputs_path": env.relp(d / "train_inputs.parquet"), "train_inputs_sha256": h,
                         "train_label_counts": {"n1": int((train.label == 1).sum()),
                                                "n0": int((train.label == 0).sum())}})
            infos.append(info)
    infos.sort(key=lambda i: (priority(i), C.BLOCK_ORDER.index(i["block"]) if i["block"] in C.BLOCK_ORDER else 9,
                              i["context_id"]))
    exp = {b["dataset"]: (b["full"], b["half"]) for b in env.cfg["blocks"]}
    for b, (nf, nh) in exp.items():
        got = [i for i in infos if i["block"] == b]
        if sum(i["lane"] == "full" for i in got) != nf or sum(i["lane"] == "half" for i in got) != nh:
            raise C.IntegrityError(f"{b}: context counts differ from the configuration")
    if len(infos) != env.cfg["limits"]["contexts"] or len({i["context_id"] for i in infos}) != len(infos):
        raise C.IntegrityError("context registry size or uniqueness")
    for k, i in enumerate(infos):
        i["priority_index"] = k
    lines = "".join(C.canonical(i).decode() + "\n" for i in infos)
    env.p("intake").mkdir(parents=True, exist_ok=True)
    env.p("intake/context_registry.jsonl").write_text(lines)
    ids = [{"identity": f"{i['context_id']}::{p}", "context_id": i["context_id"], "profile": p,
            "family": C.PROFILE_OF[p]["family"], "alpha": C.PROFILE_OF[p]["alpha"], "block": i["block"],
            "lane": i["lane"], "priority_index": i["priority_index"], "initial_status": "PENDING"}
           for i in infos for p in C.PROFILE_NAMES]
    if len(ids) != env.cfg["limits"]["calibration_identities"] or len({r["identity"] for r in ids}) != len(ids):
        raise C.IntegrityError("identity registry size or uniqueness")
    write_csv(env.p("intake/identity_registry.csv"), ids)
    hist = srcs.get("historical_arms", [])
    hcols = ["source_experiment", "source_status", "source_table", "source_table_sha256", "context_id", "arm",
             "historical_status", "profile_key", "alpha_column", "prediction_path", "prediction_sha256", "cutoff",
             "selector_freeze_sha256", "provenance", "selector_override"]
    write_csv(env.p("intake/historical_arms.csv"), hist, hcols)
    rec = srcs["recorder"]
    C.write(env.p("intake/files_read.json"), {"files": dict(sorted(rec.files.items())),
                                              "touched_by_v7_helpers": srcs.get("touched", {}),
                                              "interfaces": rec.interfaces,
                                              "never_opened": srcs.get("never_opened", [])})
    du = shutil.disk_usage(env.root)
    receipt = {"kind": "v9_intake", "utc": C.utc(), "seconds": time.time() - t0, "contexts": len(infos),
               "identities": len(ids), "registry_sha256": C.filehash(env.p("intake/context_registry.jsonl")),
               "identity_registry_sha256": C.filehash(env.p("intake/identity_registry.csv")),
               "historical_arms_sha256": C.filehash(env.p("intake/historical_arms.csv")),
               "files_read_sha256": C.filehash(env.p("intake/files_read.json")),
               "protected_sources": srcs.get("protected", {}), "real_optimizations": 0,
               "inventory": {"disk_free_gb": du.free / 1e9, "cpu_count": os.cpu_count(),
                             "memory": srcs.get("memory")},
               "label_access": srcs.get("label_access")}
    C.write(env.p("intake/intake_receipt.json"), receipt)
    env.event("intake_finish", contexts=len(infos), identities=len(ids), status_all="PENDING")
    return receipt


def freeze(env, tests_receipt):
    fp = env.p("freezes/F0.json")
    if fp.exists():
        return C.read(fp)
    ir = env.p("intake/intake_receipt.json")
    if not ir.exists():
        raise C.IntegrityError("F0 requires a completed intake")
    if tests_receipt is not None and tests_receipt.get("code") != code_hashes(env):
        raise C.IntegrityError("synthetic test receipt was produced by different code")
    content = {"kind": "v9_F0", "assignment": C.ASSIGNMENT, "utc": C.utc(), "code": code_hashes(env),
               "docs": env.docs, "versions": C.versions(), "thread_env": C.thread_env(),
               "intake_receipt_sha256": C.filehash(ir),
               "context_registry_sha256": C.filehash(env.p("intake/context_registry.jsonl")),
               "identity_registry_sha256": C.filehash(env.p("intake/identity_registry.csv")),
               "historical_arms_sha256": C.filehash(env.p("intake/historical_arms.csv")),
               "runtime": env.deadline, "runtime_ack_sha256": C.filehash(env.p("runtime_ack.json"))
               if env.p("runtime_ack.json").exists() else None,
               "synthetic_tests": tests_receipt, "real_optimizations_before_F0": 0,
               "solver": {"gtol": S.GTOL, "dtol": S.DTOL, "max_iter": S.MAX_ITER, "max_trials": S.MAX_TRIALS,
                          "c1": S.C1, "factor": S.FACTOR, "roundoff_mult": S.ROUNDOFF_MULT, "rank_rel": S.RANK_REL,
                          "nest_slack": S.NEST_SLACK, "raw_atol": S.RAW_ATOL, "raw_rtol": S.RAW_RTOL}}
    C.write_new(fp, content)
    env.event("F0_written", sha256=C.filehash(fp))
    return content


def f0_chain(env):
    fp = env.p("freezes/F0.json")
    if not fp.exists():
        raise C.IntegrityError("F0 is missing: no real optimization is permitted")
    f0 = C.read(fp)
    allowed = producer_subset(f0["code"])
    chain = [{"F0_sha256": C.filehash(fp)}]
    for am in sorted(env.p("freezes").glob("F0_amendment_*.json")):
        a = C.read(am)
        if a["original_F0_sha256"] != chain[0]["F0_sha256"] or a.get("after_F1"):
            raise C.IntegrityError(f"invalid amendment {am.name}")
        if env.p("freezes/F1.json").exists() and a["utc"] > C.read(env.p("freezes/F1.json"))["utc"]:
            raise C.IntegrityError("amendment written after F1")
        allowed = {**allowed, **producer_subset(a["corrected_code"])}
        chain.append({"amendment": am.name, "sha256": C.filehash(am), "affected": a["affected_identities"]})
    return f0, allowed, chain


def require_export_code(env):
    f0, allowed, chain = f0_chain(env)
    f1h = C.filehash(env.p("freezes/F1.json"))
    for pp in sorted(env.p("freezes").glob("EXPORT_PATCH_*.json")):
        x = C.read(pp)
        if x["F1_sha256"] != f1h or x["kind"] != "v9_post_F1_export_patch":
            raise C.IntegrityError(f"invalid export patch {pp.name}")
        fixed = producer_subset(x["corrected_code"])
        if any(k.endswith("solver.py") and fixed[k] != allowed.get(k) for k in fixed):
            raise C.IntegrityError("an export patch may not change the solver")
        allowed = {**allowed, **fixed}
        chain.append({"export_patch": pp.name, "sha256": C.filehash(pp)})
    now = producer_subset(code_hashes(env))
    if now != allowed:
        diff = sorted(k for k in set(now) | set(allowed) if now.get(k) != allowed.get(k))
        raise C.IntegrityError(f"export code differs from F0 and its recorded patches: {diff}")
    return chain


def require_producer_code(env):
    f0, allowed, chain = f0_chain(env)
    now = producer_subset(code_hashes(env))
    if now != allowed:
        diff = sorted(k for k in set(now) | set(allowed) if now.get(k) != allowed.get(k))
        raise C.IntegrityError(f"producer code differs from F0 and its amendments: {diff}")
    return f0, chain


def cutoff_record(y, p):
    cut, _, info = design_threshold(np.asarray(y).astype(np.int64), p, 0.9)
    r = repr(float(cut))
    if float(r) != cut:
        raise C.IntegrityError("cutoff representation does not round-trip")
    dec = p >= float(r)
    return {**info, "cutoff_repr": r, "train_positive": int(dec.sum()),
            "train_decisions_digest": C.digest(dec.astype(int).tolist()), "train_probability_digest": C.float_digest(p)}


def load_train(env, info):
    path = env.resolve(info["train_inputs_path"])
    if C.filehash(path) != info["train_inputs_sha256"]:
        raise C.IntegrityError(f"{info['context_id']}: training inputs changed after intake")
    return pd.read_parquet(path)


def attempts_of(d):
    return sorted(int(p.name.split("_")[1]) for p in d.glob("attempt_*") if p.is_dir())


def fit_context(env, info, chain, max_iter=S.MAX_ITER, max_trials=S.MAX_TRIALS):
    ctx = info["context_id"]
    cd = ctx_dir(env, ctx)
    if (cd / "training.json").exists():
        return C.read(cd / "training.json")
    tr = load_train(env, info)
    z, I = tr.z_base.to_numpy(np.float64), tr.I_raw.to_numpy(np.float64)
    y = tr.label.to_numpy().astype(np.int64)
    try:
        T, counts = S.smoothed_targets(y)
        icpt = S.intercept_reference(T)
    except S.Unsupported as u:
        T, counts, icpt = None, {"error": u.detail}, None
    amended = {i for c in chain[1:] for i in c["affected"]}
    out = {}
    t_ctx = time.time()
    for prof in C.PROFILE_NAMES:
        fam, alpha = C.PROFILE_OF[prof]["family"], C.PROFILE_OF[prof]["alpha"]
        ident = f"{ctx}::{prof}"
        d = identity_dir(env, ctx, prof)
        if (d / "completion.json").exists():
            out[prof] = C.read(d / "completion.json")
            continue
        prev = attempts_of(d)
        n = (prev[-1] + 1) if prev else 1
        if n > C.MAX_ATTEMPTS:
            comp = {"identity": ident, "disposition": "FAILED_AFTER_PERMITTED_REPAIR", "attempt": None,
                    "attempts": prev, "utc": C.utc()}
            C.write_new(d / "completion.json", comp)
            out[prof] = comp
            continue
        if n == 2 and ident not in amended:
            raise C.IntegrityError(f"{ident}: second attempt requires an F0 amendment naming this identity")
        ad = d / f"attempt_{n}"
        ad.mkdir(parents=True, exist_ok=False)
        C.write(ad / "start.json", {"identity": ident, "attempt": n, "utc": C.utc(), "chain": chain})
        env.event("attempt_start", identity=ident, attempt=n)
        t0 = time.time()
        rec = {"identity": ident, "context_id": ctx, "profile": prof, "family": fam, "alpha": alpha, "attempt": n,
               "train_inputs_sha256": info["train_inputs_sha256"], "smoothing": "(n1+1)/(n1+2), 1/(n0+2)",
               "class_counts": counts, "start_utc": C.utc()}
        try:
            if T is None:
                raise S.Unsupported("SINGLE_CLASS_SUPPORT", counts.get("error", "single class"))
            F, diag = S.features(fam, alpha, z, I)
            rec["feature_digest"] = C.float_digest(F)
            rec["train_clip"] = diag
            fr, eta = S.fit_head(F, y, max_iter, max_trials)
            p = expit(eta)
            rec.update(fr)
            rec["cutoff"] = cutoff_record(y, p)
            rec["train_saturated"] = {"p_eq_0": int((p == 0).sum()), "p_eq_1": int((p == 1).sum())}
            disp = "ACCEPTED"
        except S.Unsupported as u:
            rec.update(u.state)
            rec["error"] = u.detail
            disp = u.category
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {str(exc)[:500]}"
            C.write(ad / "record.json", {**rec, "disposition": "IMPLEMENTATION_ERROR", "seconds": time.time() - t0})
            env.event("attempt_crash", identity=ident, attempt=n, error=rec["error"])
            raise
        rec.update({"disposition": disp, "seconds": time.time() - t0, "finish_utc": C.utc()})
        rh = C.write(ad / "record.json", rec)
        comp = {"identity": ident, "disposition": disp, "attempt": f"attempt_{n}", "record_sha256": rh,
                "utc": C.utc()}
        C.write_new(d / "completion.json", comp)
        env.event("attempt_finish", identity=ident, attempt=n, disposition=disp)
        out[prof] = comp
    recs = {p: C.read(identity_dir(env, ctx, p) / c["attempt"] / "record.json") if c.get("attempt") else None
            for p, c in out.items()}
    checks = nesting_checks(recs, icpt, z, I, T)
    disp = {p: c["disposition"] for p, c in out.items()}
    tr_rec = {"context_id": ctx, "class_counts": counts, "intercept_reference": icpt, "dispositions": disp,
              "completions": {p: C.filehash(identity_dir(env, ctx, p) / "completion.json") for p in out},
              "checks": checks, "nesting_pass": checks["pass"],
              "context_status": "COMPLETE" if all(v == "ACCEPTED" for v in disp.values()) and checks["pass"]
              else ("NESTING_INVALID" if not checks["pass"] else "INCOMPLETE"),
              "seconds": time.time() - t_ctx, "utc": C.utc()}
    C.write_new(cd / "training.json", tr_rec)
    env.event("context_trained", context=ctx, status=tr_rec["context_status"])
    return tr_rec


def nesting_checks(recs, icpt, z, I, T):
    out = {"scalar_vs_intercept": {}, "free_vs_exact": {}, "embedded_exact_on_free": {}, "pass": True}
    if icpt is None:
        return out
    for p, r in recs.items():
        if r is None or r["disposition"] != "ACCEPTED" or r["family"] == "free":
            continue
        gap = r["mean_objective"] - icpt["mean_objective"]
        ok = gap <= S.NEST_SLACK
        out["scalar_vs_intercept"][p] = {"gap": gap, "pass": ok}
        out["pass"] &= ok
    fr = recs.get("FREE_MI")
    if fr is not None and fr["disposition"] == "ACCEPTED":
        Ffree = np.column_stack([z - I, I])
        for p, r in recs.items():
            if r is None or r["disposition"] != "ACCEPTED" or r["family"] != "exact":
                continue
            gap = fr["mean_objective"] - r["mean_objective"]
            ok = gap <= S.NEST_SLACK
            out["free_vs_exact"][p] = {"gap": gap, "pass": ok}
            out["pass"] &= ok
            c, t = r["theta_raw"]
            eta = c + Ffree @ np.array([t, t * float(r["alpha"])])
            Lm = float(np.sum(T * np.logaddexp(0.0, -eta) + (1 - T) * np.logaddexp(0.0, eta))) / len(T)
            dm = abs(Lm - r["mean_objective"])
            ok2 = dm <= S.NEST_SLACK
            out["embedded_exact_on_free"][p] = {"mean_objective_abs_diff": dm, "pass": ok2,
                                                "free_minus_embedded": fr["mean_objective"] - Lm}
            out["pass"] &= ok2
    return out


def fit(env, max_iter=S.MAX_ITER, max_trials=S.MAX_TRIALS):
    f0, chain = require_producer_code(env)
    if env.p("freezes/F1.json").exists():
        raise C.IntegrityError("F1 exists: no further fitting is permitted")
    env.event("fit_start", chain=chain)
    done = 0
    for info in read_registry(env):
        if env.time_left() <= 0:
            env.event("fit_stopped_at_cleanup_boundary")
            break
        fit_context(env, info, chain, max_iter, max_trials)
        done += 1
    env.event("fit_finish", contexts_trained=done)
    return done


def alias_choices(env, dispositions):
    from .sources import PRIMARY, alpha_of_profile_key
    rows = []
    for h in read_csv(env.p("intake/historical_arms.csv")):
        a = alpha_of_profile_key(h)
        block = h["context_id"].split("/")[0]
        lane = h["context_id"].split("/")[1]
        prim = h["arm"] == PRIMARY.get(block)
        base = {"source_experiment": h["source_experiment"], "context_id": h["context_id"], "arm": h["arm"],
                "historical_profile_key": h["profile_key"], "historical_alpha": a, "primary_arm": prim,
                "lane": lane, "historical_prediction_path": h["prediction_path"],
                "historical_prediction_sha256": h["prediction_sha256"], "historical_cutoff": h["cutoff"],
                "historical_status": h["historical_status"], "source_status": h["source_status"],
                "selector_freeze_sha256": h["selector_freeze_sha256"], "selector_override": h["selector_override"]}
        rows.append({**base, "alias_kind": "HISTORICAL_REFERENCE", "v9_profile": None, "v9_disposition": None})
        if a is None:
            continue
        for fam in ("EXACT", "CLIPPED"):
            prof = f"{fam}_{C.ALPHA_TAG[a]}"
            rows.append({**base, "alias_kind": "INHERITED_SELECTOR_CHOICE", "v9_profile": prof,
                         "v9_disposition": dispositions.get(f"{h['context_id']}::{prof}", "NOT_IN_V9_MATRIX")})
    return rows


ALIAS_COLS = ["source_experiment", "source_status", "context_id", "lane", "arm", "primary_arm", "alias_kind",
              "historical_profile_key", "historical_alpha", "v9_profile", "v9_disposition", "historical_status",
              "historical_prediction_path", "historical_prediction_sha256", "historical_cutoff",
              "selector_freeze_sha256", "selector_override"]


def freeze_heads(env, final=False):
    fp = env.p("freezes/F1.json")
    if fp.exists():
        return C.read(fp)
    f0, chain = require_producer_code(env)
    reg = read_registry(env)
    heads, disp = {}, {}
    for info in reg:
        ctx = info["context_id"]
        trp = ctx_dir(env, ctx) / "training.json"
        tr = C.read(trp) if trp.exists() else None
        for prof in C.PROFILE_NAMES:
            ident = f"{ctx}::{prof}"
            d = identity_dir(env, ctx, prof)
            cp = d / "completion.json"
            if cp.exists():
                comp = C.read(cp)
                e = {"disposition": comp["disposition"], "completion_path": env.relp(cp), "completion_sha256":
                     C.filehash(cp), "attempts": attempts_of(d)}
                if comp.get("attempt"):
                    rp = d / comp["attempt"] / "record.json"
                    if C.filehash(rp) != comp["record_sha256"]:
                        raise C.IntegrityError(f"{ident}: record changed after completion")
                    r = C.read(rp)
                    e.update({"attempt": comp["attempt"], "record_path": env.relp(rp), "record_sha256":
                              comp["record_sha256"]})
                    if comp["disposition"] == "ACCEPTED":
                        if tr is None or not tr["nesting_pass"]:
                            e["disposition"] = "NESTING_INVALID" if tr is not None else "CONTEXT_RECORD_MISSING"
                        e.update({"family": r["family"], "alpha": r["alpha"], "mean": r["mean"], "scale": r["scale"],
                                  "theta": r["theta"], "theta_raw": r["theta_raw"],
                                  "cutoff_repr": r["cutoff"]["cutoff_repr"]})
            elif not final:
                raise C.IntegrityError(f"{ident}: no terminal disposition; F1 refused")
            else:
                e = {"disposition": "UNFINISHED_TIME_BOUND" if not attempts_of(d) else
                     "FAILED_AFTER_PERMITTED_REPAIR", "attempts": attempts_of(d)}
            e["training_record_sha256"] = C.filehash(trp) if trp.exists() else None
            heads[ident] = e
            disp[ident] = e["disposition"]
    if len(heads) != env.cfg["limits"]["calibration_identities"]:
        raise C.IntegrityError("head index does not cover the identity registry")
    hi = env.p("freezes/HEAD_INDEX.json")
    C.write_new(hi, {"kind": "v9_head_index", "identities": heads})
    rows = alias_choices(env, disp)
    ah = write_csv(env.p("freezes/alias_choices.csv"), rows, ALIAS_COLS)
    counts = {}
    for v in disp.values():
        counts[v] = counts.get(v, 0) + 1
    content = {"kind": "v9_F1", "utc": C.utc(), "F0_chain": chain, "head_index_sha256": C.filehash(hi),
               "alias_choices_sha256": ah, "historical_arms_sha256": C.filehash(env.p("intake/historical_arms.csv")),
               "dispositions": counts, "accepted": counts.get("ACCEPTED", 0), "identities": len(heads),
               "final_time_bound": bool(final), "evaluation_predictors_used_before_F1": False,
               "dev_evaluation_cache_contents_read_before_F1": False}
    C.write_new(fp, content)
    env.event("F1_written", sha256=C.filehash(fp), dispositions=counts)
    return content


def require_f1(env):
    fp = env.p("freezes/F1.json")
    if not fp.exists():
        raise C.IntegrityError("F1 missing: evaluation transformation is not permitted")
    f1 = C.read(fp)
    if C.filehash(env.p("freezes/HEAD_INDEX.json")) != f1["head_index_sha256"]:
        raise C.IntegrityError("HEAD_INDEX differs from F1")
    if C.filehash(env.p("freezes/alias_choices.csv")) != f1["alias_choices_sha256"]:
        raise C.IntegrityError("alias choices differ from F1")
    return f1, C.read(env.p("freezes/HEAD_INDEX.json"))["identities"]


def eval_features(e, z, I):
    F, diag = S.features(e["family"], e["alpha"], z, I)
    X = S.design(F, np.asarray(e["mean"]), np.asarray(e["scale"]))
    return X, diag


def export_context(env, info, heads, src):
    ctx = info["context_id"]
    cd = ctx_dir(env, ctx)
    rp = cd / "export_receipt.json"
    if rp.exists():
        return C.read(rp)
    acc = {p: heads[f"{ctx}::{p}"] for p in C.PROFILE_NAMES if heads[f"{ctx}::{p}"]["disposition"] == "ACCEPTED"}
    if not acc:
        rec = {"context_id": ctx, "status": "NO_ACCEPTED_HEADS", "utc": C.utc()}
        C.write_new(rp, rec)
        return rec
    ev = src.evaluation(env, info)
    keys, z, I = ev["keys"], ev["z_base"], ev["I_raw"]
    if len(set(keys.tolist())) != len(keys) or C.keys_digest(keys) != info["eval_keys_digest"]:
        raise C.IntegrityError(f"{ctx}: evaluation keys differ from the registry")
    preds = {}
    if not (np.isfinite(z).all() and np.isfinite(I).all()):
        raise C.IntegrityError(f"{ctx}: nonfinite evaluation components")
    for prof, e in acc.items():
        X, diag = eval_features(e, z, I)
        eta = X @ np.asarray(e["theta"], dtype=np.float64)
        if not np.isfinite(eta).all():
            raise C.IntegrityError(f"{ctx}/{prof}: nonfinite evaluation logit")
        p = expit(eta)
        pol = p >= float(e["cutoff_repr"])
        df = pd.DataFrame({"row_key": pd.array(keys.astype(str), dtype="string"), "logit": eta.astype(np.float64),
                           "probability": p.astype(np.float64), "policy_positive": pol.astype(bool)})
        pp = cd / "predictions" / f"{prof}.parquet"
        ph = C.write_parquet(df, pp)
        side = {"context_id": ctx, "profile": prof, "identity": f"{ctx}::{prof}", "family": e["family"],
                "alpha": e["alpha"], "head_record_sha256": e["record_sha256"], "prediction_sha256": ph,
                "row_order_digest": C.keys_digest(keys), "n": int(len(keys)),
                "eval_components_sha256": ev["components_sha256"], "parent_or_cache_sha256": ev["source_sha256"],
                "cutoff_repr": e["cutoff_repr"], "eval_clip": diag,
                "saturated": {"p_eq_0": int((p == 0).sum()), "p_eq_1": int((p == 1).sum())},
                "policy_positive": int(pol.sum()), "row_key_convention": info["row_key_convention"],
                "canonical_arithmetic": "standardized design @ theta; probability = expit(logit); "
                                        "policy = probability >= float(cutoff_repr)"}
        C.write(cd / "predictions" / f"{prof}.json", side)
        preds[prof] = {"path": env.relp(pp),
                       "sha256": ph, "sidecar_sha256": C.filehash(cd / "predictions" / f"{prof}.json")}
    rec = {"context_id": ctx, "status": "EXPORTED", "components": ev["receipt"], "predictions": preds,
           "utc": C.utc()}
    C.write_new(rp, rec)
    env.event("context_exported", context=ctx, profiles=len(preds))
    return rec


def export(env):
    f1, heads = require_f1(env)
    chain = require_export_code(env)
    env.event("export_start", chain=chain)
    srcs = env.sources()
    by_block = srcs["by_block"]
    for info in read_registry(env):
        if env.deadline is not None and time.time() >= env.deadline["deadline_epoch"]:
            env.event("export_stopped_at_hard_deadline")
            break
        try:
            export_context(env, info, heads, by_block[info["block"]])
        except Exception as exc:
            cd = ctx_dir(env, info["context_id"])
            k = len(list(cd.glob("export_failure_*.json"))) + 1
            C.write(cd / f"export_failure_{k}.json", {"context_id": info["context_id"], "utc": C.utc(),
                                                       "error": f"{type(exc).__name__}: {str(exc)[:1000]}"})
            env.event("context_export_failed", context=info["context_id"], error=f"{type(exc).__name__}: {exc}"[:300])
    return build_reference_tables(env, heads)


def build_reference_tables(env, heads):
    rows = []
    for info in read_registry(env):
        ctx = info["context_id"]
        rp = ctx_dir(env, ctx) / "export_receipt.json"
        er = C.read(rp) if rp.exists() else {"predictions": {}}
        for prof in C.PROFILE_NAMES:
            e = heads[f"{ctx}::{prof}"]
            pr = er.get("predictions", {}).get(prof)
            rows.append({"identity": f"{ctx}::{prof}", "context_id": ctx, "block": info["block"],
                         "lane": info["lane"], "repeat": info["repeat"], "fold": info["fold"], "half": info["half"],
                         "profile": prof, "family": C.PROFILE_OF[prof]["family"], "alpha": C.PROFILE_OF[prof]["alpha"],
                         "disposition": e["disposition"], "prediction_path": pr["path"] if pr else None,
                         "prediction_sha256": pr["sha256"] if pr else None,
                         "sidecar_sha256": pr["sidecar_sha256"] if pr else None,
                         "head_record_sha256": e.get("record_sha256"), "cutoff_repr": e.get("cutoff_repr"),
                         "export_status": "EXPORTED" if pr else ("NOT_ACCEPTED" if e["disposition"] != "ACCEPTED"
                                                                 else "MISSING_EXPORT")})
    write_csv(env.p("exports/prediction_references.csv"), rows)
    pred = {r["identity"]: r for r in rows}
    al = []
    for a in read_csv(env.p("freezes/alias_choices.csv")):
        r = pred.get(f"{a['context_id']}::{a['v9_profile']}") if a["v9_profile"] else None
        al.append({**a, "v9_prediction_path": r["prediction_path"] if r else None,
                   "v9_prediction_sha256": r["prediction_sha256"] if r else None})
    write_csv(env.p("exports/alias_references.csv"), al, ALIAS_COLS + ["v9_prediction_path", "v9_prediction_sha256"])
    return {"prediction_rows": len(rows), "alias_rows": len(al),
            "exported": sum(r["export_status"] == "EXPORTED" for r in rows)}
