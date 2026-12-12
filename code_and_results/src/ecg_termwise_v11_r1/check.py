from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import datetime
import hashlib
import json
import pickle
import platform
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

RECORD_VERSION = "termwise_v11_r1_check/1"
REPO = Path(__file__).resolve().parents[2]
V_REL = Path("artifacts/termwise_comparison/v11")
R_REL = Path("artifacts/termwise_comparison/v11_r1")
OWN_FILES = ("src/ecg_termwise_v11_r1/check.py", "tests/test_termwise_v11_r1_check.py")

ACTIVE_GENERATION = "artifacts/termwise_comparison/v11/seal/gen_0001"
INDEX_SHA = "e07c197643f00bff137665f8ebc35804f8795232d3118483c03eb53035ca72d0"
F2_SHA = "e12b2f50f1a7cfe1cec2d83712ad1c2b7dfc333a87aec8b1b592ba86b24e2246"
COMPLETION_SHA = "65c1fd8a0e7d80e3913d686b0697075317030901e01f2929365cf5cd171a1981"
EXPORT_VERIFICATION_SHA = "8f9e1ead0ccf1cc2755a00b74f6fd786615d8dca476f40ec677c5f863c66d1ee"

TIMING = ("arrhythmia/full/r2027/f0", "arrhythmia/half/r2027/f0/h0", "ctg/full/r2027/f0", "ctg/half/r2027/f0/h0",
          "diabetes/full/r2027/f0", "diabetes/half/r2027/f0/h0", "smart_development/full/r2027/f0",
          "smart_development/half/r2027/f0/h0", "smart_transport/full/r2027")
RELOAD = ("arrhythmia/full/r2027/f0", "ctg/full/r2027/f0", "diabetes/full/r2027/f0",
          "smart_development/full/r2027/f0", "smart_transport/full/r2027")
SLOTS = ("c0_k16", "c0_k32", "final")
SLOT_K = {"c0_k16": 16, "c0_k32": 32}
TAU = np.array([10.0 ** (-k / 8.0) for k in range(33)], dtype=np.float64)
TRAIN_COLS = ("row_key", "row", "cal_fold", "label")
EXPORT_COLS = ["context_id", "row_key", "logit", "probability"]
N_EXPECTED = 183
MAX_REAL_STARTS = 54
MAX_SYNTHETIC_STARTS = 100
MAX_ATTEMPTS = 2

KKT_MAX = 1e-7
REF_AGREE = 1e-8
START_INCREASE = 1e-10
DEPENDENCE = 1e-4
TIE_ABS = 1e-12
HELD_TOL = 1e-10
RECON_TOL = 1e-9
LOGIT_TOL = 1e-10
PROB_TOL = 1e-12
LAMBDA_REL = 1e-12
CMP_OBJ = 1e-10
CMP_GRAD = 1e-12
CMP_PROB = 1e-12
TINY = 1e-12
INTEGRITY = ("lambda_binding", "constants_binding", "fit_rows_binding", "fit_matrix_binding", "primary_binding",
             "reference_head_hash", "reference_head_location", "reference_head_shape", "reference_identity",
             "attempt_bound", "reference_attempt_hash")


class ForbiddenCall(RuntimeError):
    pass


COUNTERS = {"optimizer_calls": 0, "model_loads": 0, "forbidden_reads": 0}
DETAIL: dict = {}
ALLOWED_READS: dict = {}
_RESTORE: list = []
_EXPORT_ROOTS: list = []
GUARD_STATUS: dict = {}


def _hit(category, name):
    COUNTERS[category] += 1
    DETAIL[name] = DETAIL.get(name, 0) + 1
    raise ForbiddenCall(f"forbidden in no-fit checker: {name}")


def _guard(category, name):
    def g(*a, **k):
        _hit(category, name)
    g.__name__ = "forbidden_" + name.replace(".", "_")
    return g


def _patch(obj, attr, category, name, repl=None):
    if obj is None or not hasattr(obj, attr):
        return False
    own = attr in getattr(obj, "__dict__", {})
    _RESTORE.append((obj, attr, obj.__dict__[attr] if own else getattr(obj, attr), own))
    setattr(obj, attr, repl if repl is not None else _guard(category, name))
    return True


def _under(p: Path, root: Path) -> bool:
    try:
        p.relative_to(root)
        return True
    except ValueError:
        return False


def _export_path_allowed(p: Path) -> bool:
    if not p.name.endswith("__TERMWISE_NNL1_LOCAL.parquet") or p.parent.name != "export":
        return False
    for root in _EXPORT_ROOTS:
        base = (root / "private" / "contexts").resolve()
        if _under(p, base) and p.parent.parent.parent == base:
            return True
    return False


def _guarded_read_parquet(orig):
    def rp(path, columns=None, **kw):
        p = Path(str(path)).resolve()
        cols = list(columns) if columns is not None else None
        if p.name == "train_inputs.parquet" and cols and set(cols) <= set(TRAIN_COLS) and len(set(cols)) == len(cols):
            role = "train_inputs[" + ",".join(cols) + "]"
        elif _export_path_allowed(p) and cols is not None and set(cols) <= set(EXPORT_COLS):
            role = "v11_r1_export[" + ",".join(cols) + "]"
        else:
            _hit("forbidden_reads", f"pandas.read_parquet:{p.name}:{cols}")
        ALLOWED_READS[role] = ALLOWED_READS.get(role, 0) + 1
        return orig(path, columns=columns, **kw)
    return rp


def install_guards(export_roots=None) -> dict:
    _EXPORT_ROOTS.clear()
    _EXPORT_ROOTS.extend(Path(r).resolve() for r in (export_roots or [REPO / R_REL]))
    if _RESTORE:
        return dict(GUARD_STATUS)
    st = {}
    import scipy.optimize as so
    import scipy.optimize._minimize as som
    for n in ("minimize", "minimize_scalar", "fmin_l_bfgs_b", "fmin_slsqp", "fmin_tnc", "least_squares", "root",
              "linprog", "fmin", "fmin_bfgs", "nnls", "curve_fit"):
        st[f"scipy.optimize.{n}"] = _patch(so, n, "optimizer_calls", f"scipy.optimize.{n}")
        if n in som.__dict__:
            _patch(som, n, "optimizer_calls", f"scipy.optimize.{n}")
    for mod, fn in (("scipy.optimize._tnc", "_minimize_tnc"), ("scipy.optimize._tnc", "fmin_tnc"),
                    ("scipy.optimize._slsqp_py", "_minimize_slsqp"), ("scipy.optimize._lbfgsb_py", "_minimize_lbfgsb")):
        try:
            m = __import__(mod, fromlist=[fn])
            st[f"{mod}.{fn}"] = _patch(m, fn, "optimizer_calls", f"{mod}.{fn}")
        except ImportError:
            st[f"{mod}.{fn}"] = False
    try:
        import joblib
        import joblib.numpy_pickle as jnp
        st["joblib.load"] = _patch(joblib, "load", "model_loads", "joblib.load")
        _patch(jnp, "load", "model_loads", "joblib.load")
    except ImportError:
        st["joblib.load"] = False
    st["pickle.load"] = _patch(pickle, "load", "model_loads", "pickle.load")
    st["pickle.loads"] = _patch(pickle, "loads", "model_loads", "pickle.loads")
    try:
        from interpret.glassbox import ExplainableBoostingClassifier as EBC
        from interpret.glassbox._ebm._ebm import EBMModel
        for cls in (EBMModel, EBC):
            for m in ("eval_terms", "decision_function", "predict_proba", "predict", "fit", "explain_local"):
                if m in cls.__dict__:
                    st[f"{cls.__name__}.{m}"] = _patch(cls, m, "model_loads", f"interpret.{cls.__name__}.{m}")
    except ImportError as exc:
        st["interpret"] = f"not importable: {exc}"
    for n in ("read_csv", "read_table", "read_excel", "read_pickle", "read_feather", "read_sql", "read_hdf"):
        st[f"pandas.{n}"] = _patch(pd, n, "forbidden_reads", f"pandas.{n}")
    st["pandas.read_parquet"] = _patch(pd, "read_parquet", "forbidden_reads", "pandas.read_parquet",
                                       repl=_guarded_read_parquet(pd.read_parquet))
    GUARD_STATUS.clear()
    GUARD_STATUS.update(st)
    return dict(st)


def restore_guards():
    while _RESTORE:
        obj, attr, orig, own = _RESTORE.pop()
        if own:
            setattr(obj, attr, orig)
        else:
            try:
                delattr(obj, attr)
            except AttributeError:
                setattr(obj, attr, orig)
    GUARD_STATUS.clear()


def utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def sha_or_none(p):
    p = Path(p)
    return sha256_file(p) if p.is_file() else None


def cdigest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def keys_digest(keys) -> str:
    return cdigest([str(k) for k in keys])


def float_digest(a) -> str:
    a = np.ascontiguousarray(np.asarray(a, dtype="<f8")).copy()
    a = np.where(a == 0.0, 0.0, a)
    h = hashlib.sha256(repr(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def read_json(p):
    return json.loads(Path(p).read_text())


def load_npy(p):
    return np.load(p, allow_pickle=False)


def slug(ctx: str) -> str:
    return ctx.replace("/", "__")


def logistic_rows(eta, y):
    return np.where(y == 1.0, np.logaddexp(0.0, -eta), np.logaddexp(0.0, eta))


def objective(b, beta, Z, y, lam) -> float:
    eta = float(b) + Z @ np.asarray(beta, np.float64)
    return float(np.sum(logistic_rows(eta, y)) / y.shape[0] + lam * np.sum(beta))


def gradient(b, beta, Z, y, lam):
    eta = float(b) + Z @ np.asarray(beta, np.float64)
    res = expit(eta) - y
    n = y.shape[0]
    return float(np.sum(res) / n), np.einsum("ij,i->j", Z, res) / n + lam


def constant_mask(Z):
    if Z.shape[0] == 0:
        return np.ones(Z.shape[1], dtype=bool)
    return (Z.max(axis=0) == Z.min(axis=0))


def analytic_b0(y) -> float:
    p = float(np.sum(y) / y.shape[0])
    return float(np.log(p / (1.0 - p)))


def lambda_max(Z, y, const) -> float:
    free = np.flatnonzero(~const)
    if free.size == 0:
        return 0.0
    r = y - float(np.sum(y) / y.shape[0])
    c = np.einsum("ij,i->j", Z[:, free], r) / y.shape[0]
    return float(max(0.0, float(c.max())))


def certificate(b, beta, Z, y, lam, const) -> dict:
    beta = np.asarray(beta, np.float64)
    free = ~const
    finite = bool(np.isfinite(b) and np.isfinite(beta).all())
    out = {"finite": finite, "feasible": bool(np.all(beta[free] >= 0.0)) if finite else False,
           "constants_zero": bool(np.all(beta[const] == 0.0)),
           "n_active": int(np.sum(beta[free] > 0.0)) if finite else 0,
           "n_tiny_positive_diagnostic": int(np.sum((beta[free] > 0.0) & (beta[free] <= TINY))) if finite else 0}
    if not finite:
        out.update(g_b_abs=float("inf"), active_stationarity=float("inf"), inactive_dual_violation=float("inf"),
                   max_violation=float("inf"), kkt_pass=False, passes=False)
        return out
    gb, g = gradient(b, beta, Z, y, lam)
    gf, bf = g[free], beta[free]
    act = bf > 0.0
    stat = float(np.max(np.abs(gf[act]))) if act.any() else 0.0
    dual = float(np.max(np.maximum(0.0, -gf[~act]))) if (~act).any() else 0.0
    mv = max(abs(gb), stat, dual)
    out.update(g_b_abs=abs(gb), active_stationarity=stat, inactive_dual_violation=dual, max_violation=mv,
               kkt_pass=bool(mv <= KKT_MAX))
    out["passes"] = bool(out["kkt_pass"] and out["feasible"] and out["constants_zero"] and out["finite"])
    return out


def evaluate_reference(Z, y, lam, const, primary, ref, Zv=None) -> dict:
    pb, pbeta = float(primary[0]), np.asarray(primary[1], np.float64)
    q = Z.shape[1]
    b0 = analytic_b0(y)
    j_start = objective(b0, np.zeros(q), Z, y, lam)
    j_primary = objective(pb, pbeta, Z, y, lam)
    cert_primary = certificate(pb, pbeta, Z, y, lam, const)
    out = {"lambda": float(lam), "objective_start": j_start, "objective_primary": j_primary,
           "primary_certificate": cert_primary, "reference_present": ref is not None}
    if ref is None:
        out.update(passes=False, objective_agree=False, not_above_start=False, primary_optimality_flag=False,
                   implementation_dependence=False)
        return out
    rb, rbeta = float(ref[0]), np.asarray(ref[1], np.float64)
    cert = certificate(rb, rbeta, Z, y, lam, const)
    j_ref = objective(rb, rbeta, Z, y, lam) if cert["finite"] else float("inf")
    diff = abs(j_ref - j_primary)
    agree = bool(diff <= REF_AGREE)
    not_above = bool(j_ref <= j_start + START_INCREASE)
    flag = bool(cert["passes"] and j_ref < j_primary - REF_AGREE)
    tp = float(np.max(np.abs(expit(pb + Z @ pbeta) - expit(rb + Z @ rbeta)))) if cert["finite"] else float("inf")
    out.update(objective_reference=j_ref, objective_abs_diff=diff, objective_agree=agree, not_above_start=not_above,
               primary_optimality_flag=flag, certificate=cert, train_prob_max_abs_diff=tp,
               coef_max_abs_diff=float(np.max(np.abs(np.r_[rb - pb, rbeta - pbeta]))),
               active_set_equal=bool(np.array_equal(rbeta > 0.0, pbeta > 0.0)))
    dep = False
    if Zv is not None:
        vd = float(np.max(np.abs(expit(pb + Zv @ pbeta) - expit(rb + Zv @ rbeta)))) if cert["finite"] else float("inf")
        out["v0_prob_max_abs_diff"] = vd
        dep = bool(cert["passes"] and cert_primary["passes"] and vd > DEPENDENCE)
    out["implementation_dependence"] = dep
    out["passes"] = bool(cert["passes"] and agree and not_above and not flag and q == rbeta.shape[0])
    return out


def admission(slot_results: dict) -> bool:
    return all(bool((slot_results.get(s) or {}).get("passes")) for s in SLOTS)


def select_k(S, N) -> dict:
    S = np.asarray(S, np.float64)
    pooled = S.sum(axis=0) / float(np.sum(N))
    m = float(pooled.min())
    ties = [k for k in range(S.shape[1]) if pooled[k] <= m + TIE_ABS]
    return {"pooled": pooled, "minimum": m, "tie_set": ties, "selected_k": min(ties)}


def apply_head(b, beta, Z):
    return float(b) + Z @ np.asarray(beta, np.float64)


class Run:
    def __init__(self):
        self.findings = []
        self.maxima = {}
        self.counts = {}

    def check(self, ctx, name, ok, detail=""):
        self.counts[name] = self.counts.get(name, 0) + 1
        if not ok:
            self.findings.append({"context": ctx, "check": name, "detail": str(detail)[:600]})
        return bool(ok)

    def fail(self, ctx, name, detail):
        return self.check(ctx, name, False, detail)

    def value(self, name, v):
        v = float(v) if v is not None else float("inf")
        if not np.isfinite(v):
            v = float("inf")
        self.maxima[name] = max(self.maxima.get(name, 0.0), v)


def rel(repo, p):
    try:
        return str(Path(p).resolve().relative_to(Path(repo).resolve()))
    except ValueError:
        return str(p)


def authenticate_original(run, repo, rehash=True) -> dict:
    V = repo / V_REL
    out = {}
    act = read_json(V / "seal" / "ACTIVE.json")
    gen = repo / act.get("generation", "")
    run.check("ORIGINAL", "original_seal", act.get("generation") == ACTIVE_GENERATION
              and act.get("artifact_index_sha256") == INDEX_SHA and act.get("F2_sha256") == F2_SHA
              and act.get("completion_sha256") == COMPLETION_SHA, f"ACTIVE.json content {act}")
    files = {"ARTIFACT_INDEX.json": INDEX_SHA, "F2.json": F2_SHA, "COMPLETION.json": COMPLETION_SHA}
    for fn, want in files.items():
        got = sha_or_none(gen / fn)
        out[fn] = got
        run.check("ORIGINAL", "original_seal", got == want, f"{fn} sha {got} != {want}")
    f0, f1 = sha_or_none(V / "freeze" / "F0.json"), sha_or_none(V / "freeze" / "F1.json")
    out["F0_sha256"], out["F1_sha256"] = f0, f1
    f2 = read_json(gen / "F2.json")
    run.check("ORIGINAL", "original_seal", f2.get("F0_sha256") == f0 and f2.get("F1_sha256") == f1
              and f2.get("artifact_index_sha256") == INDEX_SHA, "F2 binding to F0/F1/index")
    comp = read_json(gen / "COMPLETION.json")
    run.check("ORIGINAL", "original_seal", comp.get("F2_sha256") == F2_SHA
              and comp.get("artifact_index_sha256") == INDEX_SHA, "COMPLETION binding")
    F1 = read_json(V / "freeze" / "F1.json")
    run.check("ORIGINAL", "original_seal", F1.get("F0_sha256") == f0, "F1.F0_sha256 != F0 file sha")
    idx = read_json(gen / "ARTIFACT_INDEX.json")
    root = repo / idx["root"]
    arts = idx["artifacts"]
    out["index_root"] = idx["root"]
    out["index_entries"] = len(arts)
    run.check("ORIGINAL", "original_index", len(arts) == idx.get("n") == 79259, f"index n {len(arts)} / {idx.get('n')}")
    by_path = {a["path"]: a["sha256"] for a in arts}
    out["index_by_path"] = by_path
    if rehash:
        t0 = time.perf_counter()
        mism, missing, nbytes = [], [], 0
        for a in arts:
            p = (repo if a.get("repo_relative") else root) / a["path"]
            if not p.is_file():
                missing.append(a["path"])
                continue
            nbytes += p.stat().st_size
            if sha256_file(p) != a["sha256"]:
                mism.append(a["path"])
        out["rehash"] = {"files": len(arts), "repo_relative_entries": sum(1 for a in arts if a.get("repo_relative")),
                         "bytes": nbytes, "mismatches": len(mism), "missing": len(missing),
                         "mismatch_examples": mism[:20], "missing_examples": missing[:20],
                         "seconds": time.perf_counter() - t0}
        run.check("ORIGINAL", "original_output_preservation", not mism and not missing,
                  f"{len(mism)} mismatches, {len(missing)} missing; e.g. {(mism + missing)[:5]}")
    else:
        out["rehash"] = "SKIPPED"
    out["F1"] = F1
    out["F0"] = read_json(V / "freeze" / "F0.json")
    return out


def original_coverage(run, repo, orig) -> dict:
    V = repo / V_REL
    F1 = orig["F1"]
    by_path = orig["index_by_path"]
    out = {}
    tv = F1.get("verification") or {}
    tvp = repo / str(tv.get("path"))
    tvs = sha_or_none(tvp)
    run.check("ORIGINAL", "original_checker_receipts", tvs is not None and tvs == tv.get("sha256"),
              f"training_verification sha {tvs} != F1 binding {tv.get('sha256')}")
    evp = V / "verify" / "export_verification_1.json"
    evs = sha_or_none(evp)
    run.check("ORIGINAL", "original_checker_receipts", evs == EXPORT_VERIFICATION_SHA, f"export_verification sha {evs}")
    for name, p, s in (("training", tvp, tvs), ("export", evp, evs)):
        k = rel(repo / V_REL, p)
        out[f"{name}_in_sealed_index"] = by_path.get(k) == s if k in by_path else "NOT_INDEXED"
    admitted = set((F1.get("admitted") or {}).keys())
    blocked = set((F1.get("accepted_reference_blocked") or {}).keys())
    run.check("ORIGINAL", "original_f1_partition", len(admitted) == 174 and blocked == set(TIMING)
              and not (admitted & blocked), f"F1 admitted {len(admitted)} blocked {sorted(blocked)}")
    if tvs is not None:
        T = read_json(tvp)
        passed, failed = set(T.get("contexts_passed", [])), set(T.get("contexts_failed", []))
        allowed = {"reference_accepted", "reference_agreement", "reference_math", "reference_present"}
        per = {}
        bad = []
        for f in T.get("findings", []):
            per.setdefault(f["context"], {}).setdefault(f["check"], 0)
            per[f["context"]][f["check"]] += 1
            ok = f["check"] in allowed or (f["check"] == "context_result" and "reference_disagreement" in f["detail"])
            if not ok:
                bad.append(f)
        out["training"] = {"contexts_examined": len(T.get("contexts_examined", [])), "passed": len(passed),
                           "failed": sorted(failed), "n_findings": T.get("n_findings"),
                           "findings_by_context": per, "non_reference_findings": bad,
                           "optimizer_calls": T.get("optimizer_calls"),
                           "native_model_loads_or_inference": T.get("native_model_loads_or_inference"),
                           "forbidden_calls_total": T.get("forbidden_calls_total"),
                           "maxima": T.get("maxima")}
        run.check("ORIGINAL", "original_primary_coverage", len(T.get("contexts_examined", [])) == N_EXPECTED
                  and passed == admitted and failed == set(TIMING) and not bad
                  and T.get("optimizer_calls") == 0 and T.get("native_model_loads_or_inference") == 0
                  and T.get("forbidden_calls_total") == 0,
                  f"training verification coverage passed={len(passed)} failed={sorted(failed)} bad={bad[:3]}")
    if evs is not None:
        E = read_json(evp)
        ep = set(E.get("contexts_passed", []))
        out["export"] = {"contexts_examined": len(E.get("contexts_examined", [])), "passed": len(ep),
                         "failed": E.get("contexts_failed"), "n_findings": E.get("n_findings"),
                         "verification_complete": E.get("verification_complete"),
                         "optimizer_calls": E.get("optimizer_calls"),
                         "native_model_loads_or_inference": E.get("native_model_loads_or_inference")}
        run.check("ORIGINAL", "original_export_coverage", ep == admitted and E.get("n_findings") == 0
                  and E.get("verification_complete") is True and E.get("optimizer_calls") == 0,
                  f"export verification passed={len(ep)}")
    missing_idx = []
    for c in sorted(admitted):
        k = f"private/contexts/{slug(c)}/export/{slug(c)}__TERMWISE_NNL1_LOCAL.parquet"
        if k not in by_path:
            missing_idx.append(c)
    out["original_exports_indexed"] = len(admitted) - len(missing_idx)
    run.check("ORIGINAL", "original_export_coverage", not missing_idx, f"exports absent from index: {missing_idx[:5]}")
    return out


def load_bundle(run, ctx, base, label):
    cp = Path(base) / "completion.json"
    if not run.check(ctx, "bundle_present", cp.is_file(), f"{label}: completion.json missing at {cp}"):
        return None
    comp = read_json(cp)
    ad = Path(base) / comp["attempt"]
    rp = ad / "receipt.json"
    if not run.check(ctx, "bundle_hashes", rp.is_file() and sha256_file(rp) == comp.get("receipt_sha256"),
                     f"{label}: receipt hash differs from completion"):
        return None
    rec = read_json(rp)
    outs = rec.get("outputs", {})
    files = outs.get("files", {})
    for fn in ("Z.npy", "row_keys.npy"):
        run.check(ctx, "bundle_hashes", (ad / fn).is_file() and sha256_file(ad / fn) == files.get(fn),
                  f"{label}/{fn}: sha differs from receipt")
    Z = load_npy(ad / "Z.npy")
    keys = load_npy(ad / "row_keys.npy").astype(str)
    run.check(ctx, "bundle_shape", Z.dtype == np.float64 and Z.ndim == 2 and Z.shape[0] == keys.shape[0]
              and bool(np.isfinite(Z).all()), f"{label}: Z {Z.dtype}{Z.shape} keys {keys.shape}")
    b = {"Z": Z, "keys": keys, "receipt": rec, "attempt_dir": ad, "Z_sha256": files.get("Z.npy"),
         "Z_path": ad / "Z.npy", "schema_digest": outs.get("schema_digest")}
    if (ad / "schema.json").is_file():
        b["schema"] = read_json(ad / "schema.json")
        run.check(ctx, "bundle_hashes", sha256_file(ad / "schema.json") == files.get("schema.json")
                  and cdigest(b["schema"]) == outs.get("schema_digest"), f"{label}: schema hash/digest")
    if (ad / "native_logit.npy").is_file():
        run.check(ctx, "bundle_hashes", sha256_file(ad / "native_logit.npy") == files.get("native_logit.npy"),
                  f"{label}/native_logit.npy sha")
        b["native_logit"] = load_npy(ad / "native_logit.npy")
    return b


def train_panel(run, repo, ctx, src):
    p = repo / src["train_inputs_path"]
    if not run.check(ctx, "train_inputs_hash", p.is_file() and sha256_file(p) == src["train_inputs_sha256"],
                     "train_inputs hash differs from context source"):
        return None
    df = pd.read_parquet(p, columns=list(TRAIN_COLS))
    df = df.sort_values("row", kind="stable").reset_index(drop=True)
    lab = df["label"].to_numpy()
    run.check(ctx, "hard_labels", bool(np.isin(lab, (0, 1)).all()), "labels not hard 0/1")
    return {"y": lab.astype(np.float64), "cal": df["cal_fold"].to_numpy(np.int64),
            "keys": df["row_key"].astype(str).to_numpy(), "n": len(df)}


def cell_head(run, ctx, cell, q, y_fit, label):
    if (cell / "alias.json").is_file() and not (cell / "completion.json").is_file():
        a = read_json(cell / "alias.json")
        b0 = analytic_b0(y_fit)
        run.check(ctx, "primary_alias", abs(float(a.get("b0")) - b0) <= 1e-12 * max(1.0, abs(b0)), f"{label}: alias b0")
        return float(a["b0"]), np.zeros(q), {"kind": "ALIAS"}
    cp = cell / "completion.json"
    if not run.check(ctx, "primary_head_present", cp.is_file(), f"{label}: completion missing"):
        return None
    comp = read_json(cp)
    ad = cell / comp["attempt"]
    rp = ad / "receipt.json"
    if not run.check(ctx, "primary_head_hash", rp.is_file() and sha256_file(rp) == comp.get("receipt_sha256"),
                     f"{label}: receipt hash"):
        return None
    rec = read_json(rp)
    hp = ad / "head.npy"
    hs = sha_or_none(hp)
    if not run.check(ctx, "primary_head_hash", hs is not None and hs == rec.get("outputs", {}).get("head_sha256")
                     and rec.get("status") == "ACCEPTED", f"{label}: head sha/status"):
        return None
    h = load_npy(hp)
    if not run.check(ctx, "primary_head_shape", h.ndim == 1 and h.shape[0] == q + 1, f"{label}: head shape {h.shape}"):
        return None
    return float(h[0]), h[1:].astype(np.float64), {"kind": "FIT", "head_path": hp, "head_sha256": hs,
                                                    "receipt_objective": rec.get("outputs", {}).get("objective")}


def replay_primary(run, repo, ctx, orig) -> dict | None:
    V = repo / V_REL
    cdir = V / "private" / "contexts" / slug(ctx)
    src = read_json(V / "intake" / "context_sources" / f"{slug(ctx)}.json")
    run.check(ctx, "context_source", src.get("context_id") == ctx, "context source id")
    panel = train_panel(run, repo, ctx, src)
    if panel is None:
        return None
    y, cal = panel["y"], panel["cal"]
    B = {}
    for role in ("parent", "c0", "c1", "c2"):
        bd = load_bundle(run, ctx, cdir / "extract" / role, f"train/{role}")
        if bd is None:
            return None
        run.check(ctx, "row_order", np.array_equal(bd["keys"], panel["keys"]), f"train/{role}: keys != panel row order")
        B[role] = bd
    entry = (orig["F1"].get("accepted_reference_blocked") or {}).get(ctx) or {}
    fin = read_json(cdir / "final.json")
    run.check(ctx, "original_f1_binding", sha256_file(cdir / "final.json") == entry.get("final_json_sha256")
              and sha256_file(cdir / "selection.json") == entry.get("selection_sha256"), "final/selection sha vs F1")
    sel = read_json(cdir / "selection.json")
    S, N, lam_c0 = np.zeros((3, 33)), [], {}
    kkt_max = 0.0
    heads_c0 = {}
    consts = {}
    for j in range(3):
        Zc = B[f"c{j}"]["Z"]
        D, Vm = cal != j, cal == j
        Zd, yd = Zc[D], y[D]
        const = constant_mask(Zd)
        lm = lambda_max(Zd, yd, const)
        path = read_json(cdir / "fits" / f"c{j}" / "path.json")
        lams_rec = np.asarray(path.get("lambdas", []), np.float64)
        lams = TAU * lm
        dl = float(np.max(np.abs(lams_rec - lams) / np.maximum(1.0, np.abs(lams)))) if lams_rec.shape == (33,) else np.inf
        run.value("primary_lambda_rel_diff", dl)
        run.check(ctx, "primary_lambda", dl <= LAMBDA_REL, f"c{j} lambda path rel diff {dl}")
        run.check(ctx, "primary_constants", path.get("constant_indices") == np.flatnonzero(const).tolist(),
                  f"c{j} constant indices")
        N.append(int(Vm.sum()))
        for k in range(33):
            h = cell_head(run, ctx, cdir / "fits" / f"c{j}" / f"k{k:02d}", Zc.shape[1], yd, f"c{j}/k{k:02d}")
            if h is None:
                S[j, k] = np.nan
                continue
            cert = certificate(h[0], h[1], Zd, yd, float(lams[k]), const)
            kkt_max = max(kkt_max, cert["max_violation"])
            run.check(ctx, "primary_certificate", cert["passes"], f"c{j}/k{k:02d}: {cert}")
            S[j, k] = float(np.sum(logistic_rows(apply_head(h[0], h[1], Zc[Vm]), y[Vm])))
            if j == 0 and k in (16, 32):
                heads_c0[k] = (h[0], h[1])
                lam_c0[k] = (float(lams[k]), float(lams_rec[k]) if lams_rec.shape == (33,) else None)
        consts[j] = const
    run.value("primary_kkt_max_violation_grid", kkt_max)
    fs = np.asarray(sel.get("fold_sums", []), np.float64)
    hd = float(np.nanmax(np.abs(S - fs))) if fs.shape == S.shape and not np.isnan(S).any() else np.inf
    run.value("primary_held_sum_abs_diff", hd)
    run.check(ctx, "primary_held_sums", hd <= HELD_TOL, f"held sums diff {hd}")
    mine = select_k(np.nan_to_num(S, nan=np.inf), N)
    k_sel = mine["selected_k"]
    run.check(ctx, "primary_selection", k_sel == sel.get("selected_k") == entry.get("selected_k") == fin.get("k"),
              f"selected k mine {k_sel} sel {sel.get('selected_k')} F1 {entry.get('selected_k')} final {fin.get('k')}")
    Zp = B["parent"]["Z"]
    const_p = constant_mask(Zp)
    lm_p = lambda_max(Zp, y, const_p)
    lam_f = float(TAU[k_sel] * lm_p)
    dlf = abs(lam_f - float(fin.get("lambda", np.nan))) / max(1.0, abs(lam_f))
    run.value("primary_lambda_rel_diff", dlf)
    run.check(ctx, "primary_lambda", dlf <= LAMBDA_REL, f"final lambda {fin.get('lambda')} vs {lam_f}")
    run.check(ctx, "primary_constants", fin.get("constant_indices") == np.flatnonzero(const_p).tolist(), "final constants")
    hp = repo / str(fin.get("head_path"))
    hs = sha_or_none(hp)
    run.check(ctx, "primary_head_hash", hs is not None and hs == fin.get("head_sha256") == entry.get("head_sha256")
              and str(fin.get("head_path")) == entry.get("head_path"), f"final head sha {hs}")
    if hs is None:
        return None
    hf = load_npy(hp)
    final_head = (float(hf[0]), hf[1:].astype(np.float64))
    cf = certificate(final_head[0], final_head[1], Zp, y, lam_f, const_p)
    run.value("primary_final_kkt_max_violation", cf["max_violation"])
    run.check(ctx, "primary_certificate", cf["passes"], f"final primary certificate {cf}")
    Zc0 = B["c0"]["Z"]
    D0, V0 = cal != 0, cal == 0
    slots = {}
    for kk in (16, 32):
        if kk not in heads_c0:
            continue
        slots[f"c0_k{kk}"] = {"Z": Zc0[D0], "y": y[D0], "Zv": Zc0[V0], "lambda": lam_c0[kk][0],
                              "lambda_recorded": lam_c0[kk][1], "const": consts[0], "primary": heads_c0[kk],
                              "fit_rows": "cal!=0", "fit_bundle": B["c0"],
                              "primary_head_sha256": sha_or_none(cdir / "fits" / "c0" / f"k{kk:02d}" /
                                                                 read_json(cdir / "fits" / "c0" / f"k{kk:02d}" / "completion.json")["attempt"] / "head.npy")}
    slots["final"] = {"Z": Zp, "y": y, "Zv": None, "lambda": lam_f, "lambda_recorded": fin.get("lambda"),
                      "const": const_p, "primary": final_head, "fit_rows": "all", "fit_bundle": B["parent"],
                      "primary_head_sha256": hs, "primary_head_path": str(fin.get("head_path"))}
    return {"src": src, "panel": panel, "bundles": B, "final": fin, "selected_k": k_sel, "slots": slots,
            "primary_final_certificate": cf, "primary_grid_kkt_max": kkt_max, "entry": entry}


def _cmp_num(run, ctx, res, field, mine, theirs, tol):
    if theirs is None:
        run.fail(ctx, "reference_json_fields", f"{res['slot']}: field {field} missing")
        return
    try:
        t = float(theirs)
    except (TypeError, ValueError):
        run.fail(ctx, "reference_json_fields", f"{res['slot']}: field {field} not numeric ({theirs!r})")
        return
    if not np.isfinite(mine) and not np.isfinite(t):
        d = 0.0
    else:
        d = abs(float(mine) - t)
    res["discrepancies"][field] = d
    run.value("reference_json_max_discrepancy", d)
    run.check(ctx, "reference_json_values", d <= tol, f"{res['slot']}: {field} mine {mine!r} vs recorded {theirs!r}")


def _cmp_bool(run, ctx, res, field, mine, theirs):
    if theirs is None:
        run.fail(ctx, "reference_json_fields", f"{res['slot']}: field {field} missing")
        return
    run.check(ctx, "reference_json_flags", bool(mine) == bool(theirs),
              f"{res['slot']}: flag {field} mine {mine} vs recorded {theirs}")


def check_slot(run, repo, ctx, slot, info) -> dict:
    R = repo / R_REL
    sdir = R / "private" / "refs" / slug(ctx) / slot
    res = {"context_id": ctx, "slot": slot, "discrepancies": {}, "attempts": []}
    n0 = len(run.findings)
    Z, y, lam, const = info["Z"], info["y"], info["lambda"], info["const"]
    q = Z.shape[1]
    lr = info.get("lambda_recorded")
    res["lambda_recomputed"] = lam
    res["lambda_original_record"] = lr
    if lr is not None:
        d = abs(lam - float(lr)) / max(1.0, abs(lam))
        run.value("lambda_rel_diff", d)
        run.check(ctx, "lambda_binding", d <= LAMBDA_REL, f"{slot}: lambda {lam!r} vs original {lr!r}")
    attempts = sorted(p for p in sdir.glob("attempt_*") if p.is_dir()) if sdir.is_dir() else []
    res["n_attempts"] = len(attempts)
    run.check(ctx, "attempt_bound", len(attempts) <= MAX_ATTEMPTS, f"{slot}: {len(attempts)} attempt dirs")
    for ad in attempts:
        a = {"attempt": ad.name, "head_present": (ad / "head.npy").is_file()}
        if (ad / "receipt.json").is_file():
            rec = read_json(ad / "receipt.json")
            o = rec.get("outputs", {}) if isinstance(rec.get("outputs"), dict) else {}
            hsr = o.get("head_sha256", rec.get("head_sha256"))
            a["status"] = rec.get("status")
            a["termination"] = {k: o.get(k, rec.get(k)) for k in ("success", "message", "status_code", "nit", "nfev")
                                if o.get(k, rec.get(k)) is not None}
            if a["head_present"]:
                hs = sha256_file(ad / "head.npy")
                a["head_sha256"] = hs
                if hsr is not None:
                    run.check(ctx, "reference_attempt_hash", hs == hsr, f"{slot}/{ad.name}: head sha vs receipt")
        if a["head_present"]:
            h = load_npy(ad / "head.npy")
            if h.ndim == 1 and h.shape[0] == q + 1:
                c = certificate(float(h[0]), h[1:], Z, y, lam, const)
                a["certificate_max_violation"] = c["max_violation"]
                a["certificate_passes"] = c["passes"]
                a["objective"] = objective(float(h[0]), h[1:], Z, y, lam) if c["finite"] else None
        res["attempts"].append(a)
    rp = sdir / "reference.json"
    ref = None
    if run.check(ctx, "reference_present", rp.is_file(), f"{slot}: reference.json missing"):
        ref = read_json(rp)
        res["reference_json_sha256"] = sha256_file(rp)
    head = None
    if ref is not None:
        run.check(ctx, "reference_identity", ref.get("context_id") == ctx and ref.get("slot") == slot,
                  f"{slot}: reference.json identity {ref.get('context_id')}/{ref.get('slot')}")
        if ref.get("lambda") is not None:
            d = abs(float(ref["lambda"]) - lam) / max(1.0, abs(lam))
            run.value("lambda_rel_diff", d)
            run.check(ctx, "lambda_binding", d <= LAMBDA_REL, f"{slot}: reference lambda {ref.get('lambda')!r} vs {lam!r}")
        else:
            run.fail(ctx, "reference_json_fields", f"{slot}: lambda missing")
        run.check(ctx, "constants_binding", ref.get("constant_indices") == np.flatnonzero(const).tolist(),
                  f"{slot}: constant indices differ")
        run.check(ctx, "fit_rows_binding", ref.get("fit_rows") == info["fit_rows"],
                  f"{slot}: fit_rows {ref.get('fit_rows')} != {info['fit_rows']}")
        fb = info["fit_bundle"]
        fmp = ref.get("fit_matrix_path")
        fms = sha_or_none(repo / str(fmp)) if fmp else None
        run.check(ctx, "fit_matrix_binding", fms is not None and fms == ref.get("fit_matrix_sha256") == fb["Z_sha256"],
                  f"{slot}: fit matrix {fmp} sha {fms} vs original {fb['Z_sha256']}")
        run.check(ctx, "primary_binding", ref.get("primary_head_sha256") == info["primary_head_sha256"]
                  and (ref.get("primary_head_path") is None or sha_or_none(repo / str(ref.get("primary_head_path")))
                       == info["primary_head_sha256"]), f"{slot}: primary head binding")
        hpath = ref.get("head_path")
        if hpath:
            hp = repo / str(hpath)
            hs = sha_or_none(hp)
            ok = run.check(ctx, "reference_head_hash", hs is not None and hs == ref.get("head_sha256"),
                           f"{slot}: reference head sha {hs} vs {ref.get('head_sha256')}")
            want_dir = (sdir / f"attempt_{ref.get('accepted_attempt')}").resolve() if ref.get("accepted_attempt") else None
            run.check(ctx, "reference_head_location", _under(hp.resolve(), sdir.resolve())
                      and (want_dir is None or hp.resolve().parent == want_dir),
                      f"{slot}: head path {hpath} not under its slot/accepted attempt")
            if ok:
                h = load_npy(hp)
                if run.check(ctx, "reference_head_shape", h.ndim == 1 and h.shape[0] == q + 1, f"{slot}: shape {h.shape}"):
                    head = (float(h[0]), h[1:].astype(np.float64))
        elif ref.get("accepted"):
            run.fail(ctx, "reference_head_hash", f"{slot}: accepted but no head_path")
    ev = evaluate_reference(Z, y, lam, const, info["primary"], head, info.get("Zv"))
    res["recomputed"] = ev
    integ = [f for f in run.findings[n0:] if f["check"] in INTEGRITY]
    res["integrity_findings"] = len(integ)
    res["passes"] = bool(ev["passes"] and ref is not None and not integ)
    pc = ev["primary_certificate"]
    run.value("primary_slot_kkt_max_violation", pc["max_violation"])
    run.check(ctx, "primary_certificate", pc["passes"], f"{slot}: primary certificate {pc}")
    if head is not None:
        res["reference_tiny_positive_diagnostic"] = ev["certificate"]["n_tiny_positive_diagnostic"]
        run.value("reference_kkt_max_violation", ev["certificate"]["max_violation"])
        run.value("reference_objective_abs_diff", ev["objective_abs_diff"])
    if ref is not None:
        _cmp_bool(run, ctx, res, "passes", res["passes"], ref.get("passes"))
        _cmp_bool(run, ctx, res, "accepted", res["passes"], ref.get("accepted"))
        if head is not None:
            cr = ref.get("certificate") or {}
            for f in ("g_b_abs", "active_stationarity", "inactive_dual_violation", "max_violation"):
                _cmp_num(run, ctx, res, f"certificate.{f}", ev["certificate"][f], cr.get(f), CMP_GRAD)
            for f in ("feasible", "constants_zero", "finite"):
                _cmp_bool(run, ctx, res, f"certificate.{f}", ev["certificate"][f], cr.get(f))
            _cmp_num(run, ctx, res, "objective_primary", ev["objective_primary"], ref.get("objective_primary"), CMP_OBJ)
            pcr = ref.get("primary_certificate") or {}
            _cmp_num(run, ctx, res, "primary_certificate.max_violation", ev["primary_certificate"]["max_violation"],
                     pcr.get("max_violation"), CMP_GRAD)
            _cmp_num(run, ctx, res, "objective_reference", ev["objective_reference"], ref.get("objective_reference"), CMP_OBJ)
            _cmp_num(run, ctx, res, "objective_abs_diff", ev["objective_abs_diff"], ref.get("objective_abs_diff"), CMP_OBJ)
            _cmp_num(run, ctx, res, "objective_start", ev["objective_start"], ref.get("objective_start"), CMP_OBJ)
            _cmp_bool(run, ctx, res, "objective_agree", ev["objective_agree"], ref.get("objective_agree"))
            _cmp_num(run, ctx, res, "train_prob_max_abs_diff", ev["train_prob_max_abs_diff"],
                     ref.get("train_prob_max_abs_diff"), CMP_PROB)
            if info.get("Zv") is not None:
                _cmp_num(run, ctx, res, "v0_prob_max_abs_diff", ev["v0_prob_max_abs_diff"],
                         ref.get("v0_prob_max_abs_diff"), CMP_PROB)
            _cmp_bool(run, ctx, res, "implementation_dependence", ev["implementation_dependence"],
                      ref.get("implementation_dependence", False))
            _cmp_bool(run, ctx, res, "primary_optimality_flag", ev["primary_optimality_flag"],
                      ref.get("primary_optimality_flag", False))
    return res


def ledger_summary(run, repo) -> dict:
    p = repo / R_REL / "receipts" / "attempt_ledger.jsonl"
    if not run.check("AMENDMENT", "attempt_ledger_present", p.is_file(), "R/receipts/attempt_ledger.jsonl missing"):
        return {"present": False}
    by_kind, per_identity, synth = {}, {}, 0
    rows = 0
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        rows += 1
        r = json.loads(line)
        if r.get("action") != "reserve":
            continue
        kind = str(r.get("kind"))
        by_kind[kind] = by_kind.get(kind, 0) + 1
        is_synth = "synthetic" in kind or str(r.get("purpose", "")).startswith("synthetic")
        if is_synth:
            synth += 1
        elif kind == "optimizer_start":
            per_identity[r.get("identity")] = per_identity.get(r.get("identity"), 0) + 1
    sp = repo / R_REL / "receipts" / "synthetic_start_ledger.jsonl"
    if sp.is_file():
        synth += sum(1 for x in sp.read_text().splitlines() if x.strip())
    real = sum(per_identity.values())
    out = {"present": True, "rows": rows, "reserves_by_kind": by_kind, "real_optimizer_starts": real,
           "synthetic_optimizer_starts": synth, "identities": len(per_identity),
           "max_starts_per_identity": max(per_identity.values()) if per_identity else 0}
    run.check("AMENDMENT", "start_budget", real <= MAX_REAL_STARTS, f"{real} real optimizer starts > {MAX_REAL_STARTS}")
    run.check("AMENDMENT", "start_budget", all(v <= MAX_ATTEMPTS for v in per_identity.values()),
              f"identity with >2 starts: {[k for k, v in per_identity.items() if v > 2][:5]}")
    run.check("AMENDMENT", "start_budget", len(per_identity) <= 27, f"{len(per_identity)} distinct start identities")
    run.check("AMENDMENT", "synthetic_budget", synth <= MAX_SYNTHETIC_STARTS, f"{synth} synthetic starts")
    return out


def compare_f1r1(run, repo, orig, replays, decision) -> dict:
    R = repo / R_REL
    p1, p0 = R / "freeze" / "F1_R1.json", R / "freeze" / "F0_R1.json"
    out = {"F0_R1_sha256": sha_or_none(p0), "F1_R1_sha256": sha_or_none(p1)}
    run.check("AMENDMENT", "f0_r1_present", p0.is_file(), "F0_R1.json missing")
    if not run.check("AMENDMENT", "f1_r1_present", p1.is_file(), "F1_R1.json missing"):
        out["present"] = False
        return out
    F = read_json(p1)
    out["present"] = True
    run.check("AMENDMENT", "f1_r1_binding", F.get("F0_R1_sha256") == out["F0_R1_sha256"], "F1_R1.F0_R1_sha256")
    adm = set((F.get("admitted") or {}).keys())
    nadm = set((F.get("not_admitted") or {}).keys())
    mine = {c for c, v in decision.items() if v}
    out["admitted_recorded"] = sorted(adm)
    out["admitted_recomputed"] = sorted(mine)
    run.check("AMENDMENT", "admission", adm == mine, f"F1_R1 admitted {sorted(adm)} vs recomputed {sorted(mine)}")
    run.check("AMENDMENT", "admission", adm | nadm == set(TIMING) and not (adm & nadm),
              f"F1_R1 partition admitted {sorted(adm)} not_admitted {sorted(nadm)}")
    blocked = orig["F1"].get("accepted_reference_blocked") or {}
    for c, e in (F.get("admitted") or {}).items():
        ob = blocked.get(c) or {}
        rp = replays.get(c) or {}
        run.check(c, "f1_r1_head", e.get("head_sha256") == ob.get("head_sha256") and e.get("head_path") == ob.get("head_path")
                  and sha_or_none(repo / str(e.get("head_path"))) == ob.get("head_sha256"), "F1_R1 head != original")
        run.check(c, "f1_r1_selected_k", e.get("selected_k") == ob.get("selected_k") == rp.get("selected_k"), "selected_k")
        if rp:
            lam = rp["slots"]["final"]["lambda"]
            run.check(c, "f1_r1_lambda", e.get("lambda") is not None
                      and abs(float(e["lambda"]) - lam) <= LAMBDA_REL * max(1.0, abs(lam)), f"lambda {e.get('lambda')}")
            pb = rp["bundles"]["parent"]
            run.check(c, "f1_r1_parent", e.get("parent_schema_digest") == pb["schema_digest"]
                      and e.get("parent_model_sha256") == rp["src"]["models"]["parent"]["model_sha256"],
                      "parent schema/model binding")
        rj = e.get("reference_json_sha256") or {k: (v or {}).get("sha256") for k, v in (e.get("references") or {}).items()}
        rfp = e.get("reference_final_head_path")
        if rfp is not None:
            rr = read_json(R / "private" / "refs" / slug(c) / "final" / "reference.json")
            run.check(c, "f1_r1_references", rfp == rr.get("head_path") and e.get("reference_final_head_sha256")
                      == rr.get("head_sha256") == sha_or_none(repo / str(rfp)), "reference final head binding")
        for s in SLOTS:
            run.check(c, "f1_r1_references", rj.get(s) == sha_or_none(R / "private" / "refs" / slug(c) / s / "reference.json"),
                      f"{s}: reference.json sha binding")
    return out


def phase_references(run, repo, orig) -> dict:
    replays, slots, decision, ctx_out = {}, [], {}, {}
    for ctx in TIMING:
        try:
            rp = replay_primary(run, repo, ctx, orig)
        except Exception as exc:
            run.fail(ctx, "exception", f"{type(exc).__name__}: {exc} | {traceback.format_exc()[-600:]}")
            rp = None
        if rp is None:
            decision[ctx] = False
            ctx_out[ctx] = {"admitted_recomputed": False, "reason": "primary replay unavailable"}
            continue
        replays[ctx] = rp
        sres = {}
        for s in SLOTS:
            if s not in rp["slots"]:
                run.fail(ctx, "primary_head_present", f"{s}: primary unavailable")
                continue
            try:
                r = check_slot(run, repo, ctx, s, rp["slots"][s])
            except Exception as exc:
                run.fail(ctx, "exception", f"{s}: {type(exc).__name__}: {exc} | {traceback.format_exc()[-600:]}")
                r = {"context_id": ctx, "slot": s, "passes": False}
            sres[s] = r
            slots.append(r)
        decision[ctx] = admission(sres)
        ctx_out[ctx] = {"admitted_recomputed": decision[ctx], "selected_k": rp["selected_k"],
                        "slot_passes": {s: bool(sres.get(s, {}).get("passes")) for s in SLOTS},
                        "primary_final_kkt": rp["primary_final_certificate"]["max_violation"],
                        "primary_grid_kkt_max": rp["primary_grid_kkt_max"]}
    f1 = compare_f1r1(run, repo, orig, replays, decision)
    led = ledger_summary(run, repo)
    present = sum(1 for r in slots if r.get("reference_json_sha256"))
    return {"slots": slots, "contexts": ctx_out, "admission_recomputed": decision, "f1_r1": f1, "ledger": led,
            "n_slots_examined": len(slots), "n_reference_json_present": present,
            "n_slots_passing": sum(1 for r in slots if r.get("passes")),
            "complete_inputs": present == 27 and len(slots) == 27 and f1.get("present") is True}


def check_export(run, repo, ctx, orig, F1R1, f1r1_sha) -> dict:
    V, R = repo / V_REL, repo / R_REL
    out = {"context_id": ctx}
    e = (F1R1.get("admitted") or {}).get(ctx) or {}
    ob = (orig["F1"].get("accepted_reference_blocked") or {}).get(ctx) or {}
    src = read_json(V / "intake" / "context_sources" / f"{slug(ctx)}.json")
    rdir = R / "private" / "contexts" / slug(ctx)
    hp = repo / str(e.get("head_path"))
    hs = sha_or_none(hp)
    if not run.check(ctx, "export_head", hs is not None and hs == e.get("head_sha256") == ob.get("head_sha256"),
                     f"head sha {hs} vs original {ob.get('head_sha256')}"):
        return out
    head = load_npy(hp)
    tr = load_bundle(run, ctx, V / "private" / "contexts" / slug(ctx) / "extract" / "parent", "train/parent")
    ev = load_bundle(run, ctx, rdir / "evaluation" / "parent", "eval/parent")
    if tr is None or ev is None:
        run.fail(ctx, "export_bundle", "training or evaluation parent bundle unavailable")
        return out
    erec = ev["receipt"].get("outputs", {})
    run.check(ctx, "eval_schema", ev.get("schema") is not None and ev.get("schema") == tr.get("schema")
              and ev["schema_digest"] == tr["schema_digest"] == e.get("parent_schema_digest"), "eval schema != train schema")
    run.check(ctx, "eval_schema", (ev.get("schema") or {}).get("model_sha256") == src["models"]["parent"]["model_sha256"],
              "eval schema model sha")
    Z, keys = ev["Z"], ev["keys"]
    nl = ev.get("native_logit")
    if run.check(ctx, "eval_native_logit", nl is not None and nl.shape == (Z.shape[0],), "native_logit missing/shape"):
        recon = float(np.max(np.abs(float(ev["schema"]["intercept"][0]) + Z.sum(axis=1) - nl))) if len(nl) else 0.0
        out["reconstruction_max_abs"] = recon
        run.value("eval_reconstruction_max_abs", recon)
        run.check(ctx, "eval_reconstruction", recon <= RECON_TOL, f"reconstruction {recon}")
        rr = erec.get("reconstruction_max_abs")
        run.check(ctx, "eval_reconstruction", rr is not None and abs(float(rr) - recon) <= 1e-12,
                  f"receipt reconstruction {rr} vs {recon}")
    kd = keys_digest(keys)
    run.check(ctx, "eval_keys_digest", kd == src.get("eval_keys_digest"), f"keys digest {kd} vs registry")
    run.check(ctx, "eval_keys", len(keys) == int(src.get("n_eval", -1)) and len(set(keys.tolist())) == len(keys),
              "eval row count/uniqueness")
    run.check(ctx, "eval_train_disjoint", not (set(keys.tolist()) & set(tr["keys"].tolist())), "eval/train overlap")
    if not run.check(ctx, "head_length", head.ndim == 1 and head.shape[0] == Z.shape[1] + 1, f"head {head.shape} Z {Z.shape}"):
        return out
    mine = apply_head(head[0], head[1:], Z)
    sp = rdir / "export" / "sidecar.json"
    pp = rdir / "export" / f"{slug(ctx)}__TERMWISE_NNL1_LOCAL.parquet"
    if not run.check(ctx, "export_present", sp.is_file() and pp.is_file(), "sidecar/parquet missing"):
        return out
    side = read_json(sp)
    psha = sha256_file(pp)
    import pyarrow.parquet as pq
    names = list(pq.read_schema(pp).names)
    run.check(ctx, "export_columns", names == EXPORT_COLS, f"columns {names}")
    df = pd.read_parquet(pp, columns=EXPORT_COLS)
    logit, prob = df["logit"].to_numpy(), df["probability"].to_numpy()
    run.check(ctx, "export_columns", logit.dtype == np.float64 and prob.dtype == np.float64
              and bool((df["context_id"].astype(str) == ctx).all()), "dtypes/context_id")
    run.check(ctx, "export_keys", np.array_equal(df["row_key"].astype(str).to_numpy(), keys), "export keys != eval keys")
    run.check(ctx, "export_finite", bool(np.isfinite(logit).all() and np.isfinite(prob).all() and np.isfinite(mine).all()),
              "nonfinite")
    dl = float(np.max(np.abs(mine - logit))) if len(logit) else 0.0
    dp = max(float(np.max(np.abs(expit(mine) - prob))), float(np.max(np.abs(expit(logit) - prob)))) if len(prob) else 0.0
    out.update(logit_max_abs_diff=dl, probability_max_abs_diff=dp, rows=len(df), prediction_sha256=psha)
    run.value("export_logit_abs_diff", dl)
    run.value("export_probability_abs_diff", dp)
    run.check(ctx, "export_logits", dl <= LOGIT_TOL, f"logit diff {dl}")
    run.check(ctx, "export_probabilities", dp <= PROB_TOL, f"prob diff {dp}")
    s0, s1 = int((prob == 0.0).sum()), int((prob == 1.0).sum())
    run.check(ctx, "export_saturation", s0 == 0 and s1 == 0, f"saturated {s0}/{s1}")
    want = {"context_id": ctx, "evaluation_labels_read": False, "prediction_sha256": psha, "head_sha256": hs,
            "head_path": e.get("head_path"), "ordered_row_keys_digest": kd, "rows": len(df),
            "parent_schema_digest": tr["schema_digest"], "parent_model_sha256": src["models"]["parent"]["model_sha256"],
            "selected_k": ob.get("selected_k"), "evaluation_matrix_sha256": ev["Z_sha256"],
            "logit_float_digest": float_digest(logit), "probability_float_digest": float_digest(prob),
            "saturated_probability_0": s0, "saturated_probability_1": s1, "arm": "TERMWISE_NNL1_LOCAL"}
    for k, v in want.items():
        run.check(ctx, "sidecar_binding", side.get(k) == v, f"sidecar {k}={side.get(k)!r} expected {v!r}")
    run.check(ctx, "sidecar_binding", (repo / str(side.get("prediction_path"))).resolve() == pp.resolve()
              and (repo / str(side.get("evaluation_matrix_path"))).resolve() == ev["Z_path"].resolve(), "sidecar paths")
    if side.get("lambda") is not None and e.get("lambda") is not None:
        run.check(ctx, "sidecar_binding", float(side["lambda"]) == float(e["lambda"]), "sidecar lambda")
    fbind = [side.get(k) for k in ("f1_r1_sha256", "F1_R1_sha256", "f1_sha256") if side.get(k) is not None]
    run.check(ctx, "sidecar_binding", f1r1_sha in fbind, f"sidecar F1_R1 binding {fbind}")
    rf = rdir / "export" / "reference_final_E.json"
    rj = read_json(rf) if rf.is_file() else side
    refj = R / "private" / "refs" / slug(ctx) / "final" / "reference.json"
    rr = read_json(refj) if refj.is_file() else {}
    rhp = repo / str(rr.get("head_path"))
    out["reference_final_E_source"] = "reference_final_E.json" if rf.is_file() else "sidecar"
    if run.check(ctx, "reference_final_E", bool(rr.get("head_path")) and sha_or_none(rhp) == rr.get("head_sha256")
                 and rj.get("reference_final_head_sha256", rr.get("head_sha256")) == rr.get("head_sha256")
                 == e.get("reference_final_head_sha256", rr.get("head_sha256")), "reference final head hash/binding"):
        rh = load_npy(rhp)
        dv = float(np.max(np.abs(expit(apply_head(rh[0], rh[1:], Z)) - expit(mine)))) if len(mine) else 0.0
        out["reference_final_E_prob_max_abs_diff"] = dv
        out["implementation_dependence"] = bool(dv > DEPENDENCE)
        rec = rj.get("reference_final_E_prob_max_abs_diff")
        if rec is None:
            rec = next((v for k, v in rj.items() if "max_abs_diff" in k and isinstance(v, (int, float))), None)
        run.check(ctx, "reference_final_E", rec is not None and abs(float(rec) - dv) <= CMP_PROB, f"recorded {rec} vs {dv}")
        run.check(ctx, "reference_final_E", rj.get("implementation_dependence") is not None
                  and bool(rj.get("implementation_dependence")) == (dv > DEPENDENCE), "implementation_dependence flag")
    rc = rdir / "export" / "reload_check.json"
    if rc.is_file():
        r = read_json(rc)
        out["reload_status"] = r.get("status")
        rl_base = rdir / "reload" / "parent"
        ok = r.get("status") == "IDENTICAL"
        if (rl_base / "completion.json").is_file():
            rl = load_bundle(run, ctx, rl_base, "reload/parent")
            if rl is not None:
                same = (np.array_equal(rl["keys"], keys) and rl["Z"].shape == Z.shape and np.array_equal(rl["Z"], Z)
                        and rl.get("native_logit") is not None and nl is not None
                        and np.array_equal(rl["native_logit"], nl) and rl["schema_digest"] == ev["schema_digest"])
                out["reload_arrays_identical"] = bool(same)
                ok = ok and same
        run.check(ctx, "reload_check", ok and r.get("evaluation_labels_read", False) is False, f"reload status {r.get('status')}")
    else:
        out["reload_status"] = None
    out["passes"] = not any(f["context"] == ctx for f in run.findings)
    return out


def phase_exports(run, repo, orig) -> dict:
    R = repo / R_REL
    p1 = R / "freeze" / "F1_R1.json"
    F = read_json(p1) if p1.is_file() else {}
    run.check("AMENDMENT", "f1_r1_present", p1.is_file(), "F1_R1.json missing")
    f1s = sha_or_none(p1)
    adm = sorted((F.get("admitted") or {}).keys())
    run.check("AMENDMENT", "admission", set(adm) <= set(TIMING), f"admitted outside timing set {adm}")
    per = {}
    for c in adm:
        try:
            per[c] = check_export(run, repo, c, orig, F, f1s)
        except Exception as exc:
            run.fail(c, "exception", f"{type(exc).__name__}: {exc} | {traceback.format_exc()[-600:]}")
            per[c] = {"context_id": c, "passes": False}
    new_ok = sorted(c for c, r in per.items() if r.get("passes"))
    original = sorted((orig["F1"].get("admitted") or {}).keys())
    missing = sorted(set(TIMING) - set(new_ok))
    reload = {}
    for c in RELOAD:
        if c not in adm:
            reload[c] = "NOT_ADMITTED"
        else:
            s = (per.get(c) or {}).get("reload_status")
            reload[c] = s if s is not None else "MISSING_RELOAD_CHECK"
            run.check(c, "reload_required", s == "IDENTICAL", f"designated reload disposition {reload[c]}")
    total = len(original) + len(new_ok)
    cov = {"expected": N_EXPECTED, "original_exported": len(original), "newly_exported": new_ok,
           "combined_exported": total, "missing": missing, "reload_dispositions": reload,
           "combined_complete": total == N_EXPECTED and all(v == "IDENTICAL" for v in reload.values())}
    return {"F1_R1_sha256": f1s, "admitted": adm, "contexts": per, "coverage": cov}


def own_hashes(repo) -> dict:
    return {p: sha_or_none(Path(repo) / p) for p in OWN_FILES}


def _sanitize(x):
    if isinstance(x, dict):
        return {str(k): _sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_sanitize(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else str(float(x))
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return _sanitize(x.tolist())
    if isinstance(x, Path):
        return str(x)
    return x


def write_exclusive(path: Path, obj) -> str:
    data = (json.dumps(_sanitize(obj), indent=1, sort_keys=True, allow_nan=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    return hashlib.sha256(data).hexdigest()


def run_phase(phase, repo=REPO, rehash=True) -> dict:
    t0 = time.perf_counter()
    started = utc()
    repo = Path(repo)
    guards = install_guards([repo / R_REL])
    before = dict(COUNTERS)
    run = Run()
    body = {}
    orig = None
    try:
        orig = authenticate_original(run, repo, rehash=rehash)
        body["original_seal"] = {k: v for k, v in orig.items() if k not in ("F1", "F0", "index_by_path")}
        body["original_coverage"] = original_coverage(run, repo, orig)
        if phase == "references":
            body["references"] = phase_references(run, repo, orig)
        else:
            body["exports"] = phase_exports(run, repo, orig)
    except Exception as exc:
        run.fail("CHECKER", "exception", f"{type(exc).__name__}: {exc} | {traceback.format_exc()[-1200:]}")
    guard_counts = {k: COUNTERS[k] - before.get(k, 0) for k in COUNTERS}
    no_exc = not any(f["check"] == "exception" for f in run.findings)
    if phase == "references":
        inputs = bool(body.get("references", {}).get("complete_inputs"))
    else:
        ex = body.get("exports", {})
        inputs = bool(ex.get("F1_R1_sha256")) and all(r.get("passes") is not None for r in ex.get("contexts", {}).values())
    complete = bool(no_exc and inputs and sum(guard_counts.values()) == 0 and orig is not None
                    and isinstance(orig.get("rehash"), dict))
    import scipy
    rec = {"record_version": RECORD_VERSION, "phase": phase, "utc": utc(), "started_utc": started,
           "seconds": time.perf_counter() - t0, "command": sys.argv, "repo": str(repo),
           "checker_code_sha256": own_hashes(repo),
           "runtime": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                       "scipy": scipy.__version__},
           "guard_counters": guard_counts, "guard_detail": dict(DETAIL), "guards_installed": guards,
           "allowed_reads": dict(ALLOWED_READS), "optimizer_calls": guard_counts["optimizer_calls"],
           "model_loads": guard_counts["model_loads"], "forbidden_reads": guard_counts["forbidden_reads"],
           "evaluation_labels_read": False,
           "tolerances": {"kkt": KKT_MAX, "reference_objective_agreement": REF_AGREE, "start_increase": START_INCREASE,
                          "implementation_dependence": DEPENDENCE, "tie_abs": TIE_ABS, "held_sum_abs": HELD_TOL,
                          "reconstruction_abs": RECON_TOL, "logit_abs": LOGIT_TOL, "probability_abs": PROB_TOL,
                          "lambda_rel": LAMBDA_REL, "compare_objective": CMP_OBJ, "compare_gradient": CMP_GRAD,
                          "compare_probability": CMP_PROB, "tiny_positive_diagnostic": TINY},
           "check_counts": run.counts, "maxima": run.maxima, "findings": run.findings, "n_findings": len(run.findings),
           "findings_by_check": {c: sum(1 for f in run.findings if f["check"] == c) for c in {f["check"] for f in run.findings}},
           "verification_complete": complete, "all_passed": complete and not run.findings,
           "independence": {"reimplemented": ["sha256 and canonical/key/float digests", "stable logistic loss",
                                              "objective", "gradient", "literal KKT certificate", "constant mask",
                                              "lambda_max and ratio grid", "analytic intercept start",
                                              "held-loss sums, pooling, tie set and selected k",
                                              "admission rule", "head application and expit",
                                              "native reconstruction", "ledger/budget counting"],
                            "shared": ["numpy", "scipy.special.expit", "pandas/pyarrow parquet readers",
                                       "producer-written receipt/JSON layout", "original intake context_sources"],
                            "not_imported": ["ecg_termwise_v11", "ecg_termwise_v11_r1 producer modules"]}}
    rec.update(body)
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ecg_termwise_v11_r1.check")
    ap.add_argument("--phase", choices=("references", "exports"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", default=str(REPO))
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        print(f"refusing to overwrite {out}", file=sys.stderr)
        return 3
    rec = run_phase(a.phase, repo=Path(a.repo))
    digest = write_exclusive(out, rec)
    print(f"{digest}  {out}")
    print(json.dumps({"phase": a.phase, "verification_complete": rec["verification_complete"],
                      "all_passed": rec["all_passed"], "n_findings": rec["n_findings"],
                      "findings_by_check": rec["findings_by_check"], "guard_counters": rec["guard_counters"]},
                     sort_keys=True))
    return 0 if rec["all_passed"] else (1 if rec["n_findings"] else 2)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
