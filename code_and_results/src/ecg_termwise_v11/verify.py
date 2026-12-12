from __future__ import annotations

import os

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
for _v in THREAD_VARS:
    os.environ[_v] = "1"

import datetime
import hashlib
import json
import platform
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

RECORD_VERSION = "termwise_v11_verify/1"
REPO = Path(__file__).resolve().parents[2]
ROOT_REL = Path("artifacts/termwise_comparison/v11")
CONFIG_REL = Path("configs/termwise_v11.json")
OWN_FILES = ("src/ecg_termwise_v11/verify.py", "scripts/termwise_v11_verify.py", "tests/test_termwise_v11_verify.py")
TAU = np.array([10.0 ** (-k / 8.0) for k in range(33)], dtype=np.float64)
ROLES = ("parent", "c0", "c1", "c2")
SLOTS = ("c0_k16", "c0_k32", "final")
TRAIN_COLS = ["row_key", "row", "cal_fold", "label"]
EXPORT_COLS = ["context_id", "row_key", "logit", "probability"]

KKT_MAX = 1e-7
OBJ_TOL = 1e-10
OBJ_INCREASE = 1e-10
HELD_TOL = 1e-10
TIE_ABS = 1e-12
RECON_TOL = 1e-9
LOGIT_TOL = 1e-10
PROB_TOL = 1e-12
REF_AGREE = 1e-8
DEPENDENCE = 1e-4
LMAX_REL = 1e-15

TRAINING_REQUIRED = ("file_hashes", "receipt_status", "schema_digest", "model_binding", "schema_rules",
                     "matrix_shape", "finite", "reconstruction", "array_digests", "row_keys", "panel_membership",
                     "hard_labels", "both_classes", "constants", "lambda_max", "lambdas", "path_metadata",
                     "ratio_cells_present", "alias_b0", "head_length", "constants_zero", "feasibility", "kkt",
                     "objective", "held_sums", "selection_counts", "pooled", "tie_set", "selected_k",
                     "final_metadata", "final_alias_rule", "final_head_binding", "context_result")
REFERENCE_REQUIRED = ("reference_present", "reference_math")
EXPORT_REQUIRED = ("prediction_hash", "export_columns", "export_keys", "eval_keys_digest", "eval_schema",
                   "file_hashes", "head_binding", "head_length", "export_logits", "export_probabilities",
                   "export_finite", "reconstruction", "eval_train_disjoint", "sidecar_binding")
RELOAD_REQUIRED = ("reload_check",)


class ForbiddenCall(RuntimeError):
    pass


FORBIDDEN: dict = {}
SEMANTIC_READS: dict = {}
_RESTORE: list = []
GUARD_STATUS: dict = {}


def _guard(name):
    FORBIDDEN.setdefault(name, 0)

    def g(*a, **k):
        FORBIDDEN[name] += 1
        raise ForbiddenCall(f"forbidden in no-fit verifier: {name}")
    g.__name__ = f"forbidden_{name.replace('.', '_')}"
    return g


def _patch(obj, attr, name, repl=None):
    if obj is None or not hasattr(obj, attr):
        return False
    own = attr in getattr(obj, "__dict__", {})
    _RESTORE.append((obj, attr, obj.__dict__[attr] if own else getattr(obj, attr), own))
    setattr(obj, attr, repl if repl is not None else _guard(name))
    return True


def _guarded_read_parquet(orig):
    def rp(path, columns=None, **kw):
        name = Path(str(path)).name
        cols = list(columns) if columns is not None else None
        if name == "train_inputs.parquet" and cols == TRAIN_COLS:
            role = "training_panel[row_key,row,cal_fold,label]"
        elif name.endswith("__TERMWISE_NNL1_LOCAL.parquet") and cols == EXPORT_COLS:
            role = "termwise_export[context_id,row_key,logit,probability]"
        else:
            FORBIDDEN["pandas.read_parquet:unauthorized"] = FORBIDDEN.get("pandas.read_parquet:unauthorized", 0) + 1
            raise ForbiddenCall(f"unauthorized parquet read {name} columns={cols}")
        SEMANTIC_READS[role] = SEMANTIC_READS.get(role, 0) + 1
        return orig(path, columns=columns, **kw)
    return rp


def install_guards() -> dict:
    if _RESTORE:
        return dict(GUARD_STATUS)
    st = {}
    import scipy.optimize as so
    import scipy.optimize._minimize as som
    for n in ("minimize", "minimize_scalar", "fmin_l_bfgs_b", "fmin_slsqp", "least_squares", "root", "linprog",
              "fmin", "fmin_bfgs", "fmin_tnc", "nnls"):
        st[f"scipy.optimize.{n}"] = _patch(so, n, f"scipy.optimize.{n}")
        if n in som.__dict__:
            _patch(som, n, f"scipy.optimize.{n}")
    for mod, fn in (("scipy.optimize._lbfgsb_py", "_minimize_lbfgsb"), ("scipy.optimize._slsqp_py", "_minimize_slsqp"),
                    ("scipy.optimize._lbfgsb_py", "fmin_l_bfgs_b"), ("scipy.optimize._slsqp_py", "fmin_slsqp")):
        try:
            m = __import__(mod, fromlist=[fn])
            st[f"{mod}.{fn}"] = _patch(m, fn, f"{mod}.{fn}")
        except ImportError:
            st[f"{mod}.{fn}"] = False
    import joblib
    import joblib.numpy_pickle as jnp
    st["joblib.load"] = _patch(joblib, "load", "joblib.load")
    _patch(jnp, "load", "joblib.load")
    try:
        from interpret.glassbox import ExplainableBoostingClassifier as EBC
        from interpret.glassbox._ebm._ebm import EBMModel
        for cls in (EBMModel, EBC):
            for m in ("eval_terms", "decision_function", "predict_proba", "predict", "fit", "explain_local"):
                if m in cls.__dict__:
                    st[f"{cls.__name__}.{m}"] = _patch(cls, m, f"interpret.{cls.__name__}.{m}")
    except ImportError as exc:
        st["interpret"] = f"not importable: {exc}"
    try:
        from sklearn.linear_model import LogisticRegression
        st["sklearn.LogisticRegression.fit"] = _patch(LogisticRegression, "fit", "sklearn.LogisticRegression.fit")
    except ImportError:
        st["sklearn.LogisticRegression.fit"] = False
    for n in ("read_csv", "read_table", "read_excel", "read_pickle", "read_feather", "read_sql"):
        st[f"pandas.{n}"] = _patch(pd, n, f"pandas.{n}")
    st["pandas.read_parquet"] = _patch(pd, "read_parquet", "pandas.read_parquet",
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


def counters_snapshot() -> dict:
    return {"forbidden_calls": dict(FORBIDDEN), "semantic_reads": dict(SEMANTIC_READS)}


def utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def cdigest(obj) -> str:
    return hashlib.sha256(canonical(obj)).hexdigest()


def keys_digest(keys) -> str:
    return cdigest([str(k) for k in keys])


def float_digest(a) -> str:
    a = np.ascontiguousarray(np.asarray(a, dtype="<f8")).copy()
    a = np.where(a == 0.0, 0.0, a)
    h = hashlib.sha256(repr(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def start_digest(b, beta) -> str:
    return cdigest([float(b), [float(v) for v in np.asarray(beta, np.float64)]])


def read_json(p):
    return json.loads(Path(p).read_text())


def load_npy(p):
    return np.load(p, allow_pickle=False)


def slug(ctx: str) -> str:
    return ctx.replace("/", "__")


def rel_to(repo: Path, p: Path) -> str:
    return str(Path(p).resolve().relative_to(Path(repo).resolve()))


def close(a, b, rel=LMAX_REL) -> bool:
    return abs(float(a) - float(b)) <= rel * max(1.0, abs(float(b)))


def row_loss(eta, y):
    return np.where(y == 1.0, np.logaddexp(0.0, -eta), np.logaddexp(0.0, eta))


def const_mask(Z):
    if Z.shape[0] == 0:
        return np.ones(Z.shape[1], bool)
    return np.all(Z == Z[0:1, :], axis=0)


def intercept_only(y) -> float:
    p = float(np.mean(y))
    return float(np.log(p) - np.log1p(-p))


def lam_max(Z, y, const) -> float:
    free = ~const
    if not free.any():
        return 0.0
    r = y - float(np.mean(y))
    c = Z[:, free].T @ r / len(y)
    return float(max(0.0, float(np.max(c))))


def objective(b, beta, Z, y, lam) -> float:
    return float(np.mean(row_loss(b + Z @ beta, y)) + lam * float(np.sum(beta)))


def kkt_violation(b, beta, Z, y, lam, const):
    r = expit(b + Z @ beta) - y
    gb = float(np.mean(r))
    g = Z.T @ r / len(y) + lam
    free = ~const
    bf, gf = beta[free], g[free]
    act = bf > 0
    stat = float(np.max(np.abs(gf[act]))) if act.any() else 0.0
    dual = float(np.max(np.maximum(0.0, -gf[~act]))) if (~act).any() else 0.0
    return max(abs(gb), stat, dual), int(act.sum())


def select_from_sums(S, N) -> dict:
    S = np.asarray(S, np.float64)
    N = np.asarray(N, np.float64)
    pooled = S.sum(axis=0) / N.sum()
    m = float(pooled.min())
    ties = [k for k in range(S.shape[1]) if pooled[k] <= m + TIE_ABS]
    return {"pooled": pooled, "minimum": m, "tie_set": ties, "selected_k": min(ties)}


class Acc:
    def __init__(self, ctx):
        self.ctx = ctx
        self.counts = {}
        self.maxima = {}
        self.findings = []
        self.n = {"heads_checked": 0, "clone_ratio_cells": 0, "alias_cells": 0, "fit_cells": 0, "final_heads": 0,
                  "reference_slots": 0, "reference_heads": 0, "export_rows": 0, "reload_contexts": 0}

    def check(self, name, ok, detail=""):
        self.counts[name] = self.counts.get(name, 0) + 1
        if not ok:
            self.findings.append({"context": self.ctx, "check": name, "detail": str(detail)[:600]})
        return bool(ok)

    def fail(self, name, detail):
        return self.check(name, False, detail)

    def value(self, name, v):
        v = float(v)
        if not np.isfinite(v):
            v = float("inf")
        self.maxima[name] = max(self.maxima.get(name, 0.0), v)

    def result(self):
        return {"context_id": self.ctx, "counts": self.counts, "maxima": self.maxima, "findings": self.findings,
                "n": self.n}


def head_math(acc, label, b, beta, Z, y, lam, const):
    acc.n["heads_checked"] += 1
    finite = bool(np.isfinite(b) and np.isfinite(beta).all())
    if not acc.check("finite", finite, f"{label}: nonfinite head"):
        return None
    free = ~const
    acc.check("constants_zero", bool((beta[const] == 0).all()),
              f"{label}: nonzero coefficient on constant columns {np.flatnonzero(const & (beta != 0)).tolist()}")
    acc.check("feasibility", bool((beta[free] >= 0).all()),
              f"{label}: negative coefficient min={float(beta[free].min()) if free.any() else 0.0}")
    J = objective(b, beta, Z, y, lam)
    viol, nact = kkt_violation(b, beta, Z, y, lam, const)
    acc.value("kkt_max_violation", viol)
    acc.check("kkt", viol <= KKT_MAX, f"{label}: KKT violation {viol:.3e} > {KKT_MAX}")
    acc.check("finite", bool(np.isfinite(J)), f"{label}: nonfinite objective")
    return {"J": J, "kkt": viol, "n_active": nact}


def load_bundle(acc, base, role, model_sha, label):
    d = Path(base) / role
    cp = d / "completion.json"
    if not cp.exists():
        acc.fail("file_hashes", f"{label}/{role}: completion.json missing")
        return None
    comp = read_json(cp)
    ad = d / comp["attempt"]
    rp = ad / "receipt.json"
    if not acc.check("file_hashes", rp.exists() and sha256_file(rp) == comp.get("receipt_sha256"),
                     f"{label}/{role}: receipt hash differs from completion"):
        return None
    rec = read_json(rp)
    out = rec.get("outputs", {})
    acc.check("receipt_status", rec.get("status") == "ACCEPTED", f"{label}/{role}: receipt status {rec.get('status')}")
    files = out.get("files", {})
    for fn in ("Z.npy", "row_keys.npy", "native_logit.npy", "schema.json"):
        acc.check("file_hashes", (ad / fn).exists() and sha256_file(ad / fn) == files.get(fn),
                  f"{label}/{role}/{fn}: sha256 differs from receipt")
    schema = read_json(ad / "schema.json")
    sd = cdigest(schema)
    acc.check("schema_digest", sd == out.get("schema_digest"), f"{label}/{role}: schema digest differs from receipt")
    acc.check("model_binding", schema.get("model_sha256") == model_sha,
              f"{label}/{role}: schema model_sha256 {schema.get('model_sha256')} != context source {model_sha}")
    sb = (rec.get("source_bindings") or {}).get("model_sha256")
    if sb is not None:
        acc.check("model_binding", sb == model_sha, f"{label}/{role}: receipt source binding model differs")
    if rec.get("role") is not None:
        acc.check("receipt_identity", rec.get("role") == role, f"{label}/{role}: receipt role {rec.get('role')}")
    if rec.get("context_id") is not None:
        acc.check("receipt_identity", rec.get("context_id") == acc.ctx, f"{label}/{role}: receipt context differs")
    tf = schema.get("term_features", [])
    acc.check("schema_rules", schema.get("classes") == [0, 1] and schema.get("n_higher_terms") == 0
              and len(schema.get("intercept", [])) == 1 and all(1 <= len(t) <= 2 for t in tf)
              and len(schema.get("term_names", [])) == len(tf), f"{label}/{role}: schema rule violation")
    Z = load_npy(ad / "Z.npy")
    keys = load_npy(ad / "row_keys.npy")
    logit = load_npy(ad / "native_logit.npy")
    q = len(tf)
    if not acc.check("matrix_shape", Z.dtype == np.float64 and Z.ndim == 2 and Z.shape == (len(keys), q)
                     and logit.dtype == np.float64 and logit.shape == (len(keys),),
                     f"{label}/{role}: shapes Z{Z.shape} keys{keys.shape} logit{logit.shape} q={q}"):
        return None
    if not acc.check("finite", bool(np.isfinite(Z).all() and np.isfinite(logit).all()), f"{label}/{role}: nonfinite"):
        return None
    recon = float(np.max(np.abs(float(schema["intercept"][0]) + Z.sum(axis=1) - logit))) if len(keys) else 0.0
    acc.value(f"reconstruction_max_abs_{label}", recon)
    acc.check("reconstruction", recon <= RECON_TOL, f"{label}/{role}: reconstruction {recon:.3e}")
    acc.check("array_digests", float_digest(Z) == out.get("Z_float_digest")
              and float_digest(logit) == out.get("native_logit_float_digest")
              and keys_digest(keys) == out.get("row_keys_digest"), f"{label}/{role}: float/key digest differs")
    acc.check("receipt_counts", out.get("rows") == len(keys) and out.get("terms") == q,
              f"{label}/{role}: receipt rows/terms differ")
    acc.check("row_keys", len(np.unique(keys)) == len(keys), f"{label}/{role}: duplicate keys")
    return {"Z": Z, "keys": keys, "logit": logit, "schema": schema, "schema_digest": sd, "q": q, "receipt": rec,
            "attempt_dir": ad}


def train_panel(acc, repo, e):
    p = Path(repo) / e["train_inputs_path"]
    if not acc.check("file_hashes", p.exists() and sha256_file(p) == e["train_inputs_sha256"],
                     "train_inputs.parquet hash differs from context source"):
        return None
    df = pd.read_parquet(p, columns=TRAIN_COLS)
    df = df.sort_values("row", kind="stable").reset_index(drop=True)
    rows = df["row"].to_numpy(np.int64)
    cal = df["cal_fold"].to_numpy(np.int64)
    lab = df["label"].to_numpy()
    keys = df["row_key"].astype(str).to_numpy()
    acc.check("panel_membership", len(np.unique(rows)) == len(rows) == int(e["n_train"])
              and len(np.unique(keys)) == len(keys), "training rows/keys not unique or n_train differs")
    acc.check("panel_membership", set(np.unique(cal).tolist()) == {0, 1, 2}, "calibration folds not exactly {0,1,2}")
    if not acc.check("hard_labels", bool(np.isin(lab, (0, 1)).all()), "training labels not hard 0/1"):
        return None
    y = lab.astype(np.float64)
    tc = e.get("train_label_counts")
    if isinstance(tc, dict) and "n1" in tc:
        acc.check("panel_membership", int(y.sum()) == tc["n1"] and int(len(y) - y.sum()) == tc["n0"],
                  "training label counts differ from registry")
    acc.check("both_classes", 0 < y.sum() < len(y), "final T single class")
    for j in range(3):
        D = cal != j
        acc.check("both_classes", 0 < y[D].sum() < D.sum(), f"D{j} single class")
    return {"rows": rows, "cal": cal, "y": y, "keys": keys}


def verify_alias_cell(acc, cell, label, Z, y, lam, lmax, const, k, q):
    p = cell / "alias.json"
    if not p.exists():
        acc.fail("ratio_cells_present", f"{label}: alias.json missing")
        return None
    a = read_json(p)
    b0 = intercept_only(y)
    acc.check("alias_b0", close(a.get("b0"), b0) and a.get("optimizer_starts", 0) == 0 and a.get("k") == k,
              f"{label}: alias b0/k/starts mismatch ({a.get('b0')} vs {b0})")
    acc.check("lambdas", close(a.get("lambda"), lam) and close(a.get("lambda_max"), lmax),
              f"{label}: alias lambda/lambda_max mismatch")
    acc.check("constants", a.get("constants") == np.flatnonzero(const).tolist(), f"{label}: alias constants differ")
    acc.check("alias_exclusive", not (cell / "completion.json").exists(), f"{label}: alias cell also has completion")
    acc.n["alias_cells"] += 1
    b = float(a["b0"])
    beta = np.zeros(q)
    if head_math(acc, label, b, beta, Z, y, lam, const) is None:
        return None
    return b, beta


def verify_fit_cell(acc, repo, cell, label, Z, y, lam, const, prev, q):
    if (cell / "failed.json").exists():
        acc.fail("ratio_cells_present", f"{label}: failed.json present in COMPLETE context")
    cp = cell / "completion.json"
    if not cp.exists():
        acc.fail("ratio_cells_present", f"{label}: completion.json missing")
        return None
    comp = read_json(cp)
    ad = cell / comp["attempt"]
    rp = ad / "receipt.json"
    if not acc.check("file_hashes", rp.exists() and sha256_file(rp) == comp.get("receipt_sha256"),
                     f"{label}: fit receipt hash differs from completion"):
        return None
    rec = read_json(rp)
    out = rec.get("outputs", {})
    acc.check("receipt_status", rec.get("status") == "ACCEPTED" and rec.get("failure_category") is None,
              f"{label}: fit receipt status {rec.get('status')}")
    hp = ad / "head.npy"
    if not acc.check("file_hashes", hp.exists() and sha256_file(hp) == out.get("head_sha256"),
                     f"{label}: head.npy hash differs from receipt"):
        return None
    head = load_npy(hp)
    if not acc.check("head_length", head.dtype == np.float64 and head.ndim == 1 and head.shape[0] == q + 1,
                     f"{label}: head shape {head.shape} != ({q + 1},)"):
        return None
    attempts = sorted(p.name for p in cell.glob("attempt_*") if p.is_dir())
    acc.check("attempt_bound", len(attempts) <= 2, f"{label}: {len(attempts)} attempt directories")
    b, beta = float(head[0]), head[1:].copy()
    r = head_math(acc, label, b, beta, Z, y, lam, const)
    if r is None:
        return None
    acc.n["fit_cells"] += 1
    d = abs(r["J"] - float(out.get("objective", np.nan)))
    acc.value("objective_abs_diff", d)
    acc.check("objective", d <= OBJ_TOL, f"{label}: objective {r['J']!r} vs receipt {out.get('objective')!r}")
    acc.check("lambdas", close(out.get("lambda", np.nan), lam), f"{label}: receipt lambda {out.get('lambda')} != {lam}")
    if "b" in out:
        acc.check("receipt_b", float(out["b"]) == b, f"{label}: receipt b differs from head")
    starts = []
    if comp["attempt"] == "attempt_1":
        if prev is not None:
            starts.append(prev)
    else:
        ck = cell / "attempt_1" / "checkpoint.npy"
        if ck.exists():
            h = load_npy(ck)
            starts.append((float(h[0]), h[1:].copy()))
        if prev is not None:
            starts.append(prev)
    if starts:
        matched = None
        for s in starts:
            if start_digest(*s) == out.get("start_sha256"):
                matched = s
                break
        if acc.check("warm_start_binding", matched is not None, f"{label}: start state not reproduced"):
            Js = objective(matched[0], matched[1], Z, y, lam)
            ds = abs(Js - float(out.get("objective_start", np.nan)))
            acc.value("objective_start_abs_diff", ds)
            acc.check("warm_start_binding", ds <= OBJ_TOL, f"{label}: start objective {Js!r} vs receipt")
            acc.check("objective_descent", r["J"] <= Js + OBJ_INCREASE, f"{label}: objective increased from start")
    return b, beta


def verify_clone(acc, repo, cdir, j, Zc, y, cal, q):
    D, V = cal != j, cal == j
    Z, yD, Zv, yv = Zc[D], y[D], Zc[V], y[V]
    const = const_mask(Z)
    lmax = lam_max(Z, yD, const)
    b0 = intercept_only(yD)
    base = cdir / "fits" / f"c{j}"
    pp = base / "path.json"
    res = {"sums": [None] * 33, "heads": [None] * 33, "lmax": lmax, "const": const, "status": [None] * 33,
           "D": D, "V": V}
    if not acc.check("path_metadata", pp.exists(), f"c{j}: path.json missing"):
        return res
    path = read_json(pp)
    acc.check("constants", path.get("constant_indices") == np.flatnonzero(const).tolist(),
              f"c{j}: constant indices differ")
    d = abs(float(path.get("lambda_max", np.nan)) - lmax)
    acc.value("lambda_max_abs_diff", d)
    acc.check("lambda_max", d <= LMAX_REL * max(1.0, abs(lmax)), f"c{j}: lambda_max {path.get('lambda_max')!r} vs {lmax!r}")
    lams = TAU * lmax
    st = np.asarray(path.get("lambdas", []), np.float64)
    acc.check("lambdas", st.shape == (33,) and bool(np.all(np.abs(st - lams) <= LMAX_REL * np.maximum(1.0, np.abs(lams)))),
              f"c{j}: lambda path differs")
    acc.check("path_metadata", path.get("n_fit") == int(D.sum()) and path.get("n_held") == int(V.sum())
              and path.get("terms") == q and close(path.get("b0", np.nan), b0), f"c{j}: path metadata differs")
    prev = (b0, np.zeros(q))
    for k in range(33):
        lam = float(TAU[k] * lmax)
        cell = base / f"k{k:02d}"
        label = f"c{j}/k{k:02d}"
        acc.n["clone_ratio_cells"] += 1
        if not acc.check("ratio_cells_present", cell.is_dir(), f"{label}: cell directory missing"):
            prev = None
            continue
        if k == 0 or lmax == 0.0:
            h = verify_alias_cell(acc, cell, label, Z, yD, lam, lmax, const, k, q)
            res["status"][k] = "ALIAS"
        else:
            if (cell / "alias.json").exists():
                acc.fail("final_alias_rule", f"{label}: alias.json present where lambda_max>0 and k>0")
            h = verify_fit_cell(acc, repo, cell, label, Z, yD, lam, const, prev, q)
            res["status"][k] = "FIT"
        if h is None:
            prev = None
            continue
        res["heads"][k] = h
        res["sums"][k] = float(np.sum(row_loss(h[0] + Zv @ h[1], yv)))
        prev = h
    return res


def verify_selection(acc, cdir, clones, cal):
    sp = cdir / "selection.json"
    if not acc.check("selection_present", sp.exists(), "selection.json missing"):
        return None
    sel = read_json(sp)
    N = [int((cal == j).sum()) for j in range(3)]
    acc.check("selection_counts", list(sel.get("fold_counts", [])) == N, f"fold counts {sel.get('fold_counts')} != {N}")
    fs = np.asarray(sel.get("fold_sums", []), np.float64)
    if not acc.check("selection_counts", fs.shape == (3, 33), f"fold_sums shape {fs.shape}"):
        return None
    complete = all(s is not None for j in range(3) for s in clones[j]["sums"])
    if not acc.check("held_sums", complete, "held sums unavailable for some cells"):
        mine = None
    else:
        mine = np.array([clones[j]["sums"] for j in range(3)], np.float64)
        d = float(np.max(np.abs(mine - fs)))
        acc.value("held_sum_abs_diff", d)
        acc.check("held_sums", d <= HELD_TOL, f"held sums differ by {d:.3e}")
    stored = select_from_sums(fs, N)
    pooled_rec = np.asarray(sel.get("pooled", []), np.float64)
    acc.check("pooled", pooled_rec.shape == (33,) and bool(np.array_equal(pooled_rec, stored["pooled"])),
              "stored pooled != column sums / total held count")
    acc.check("pooled", sel.get("minimum") == stored["minimum"], "stored minimum differs")
    acc.check("tie_set", list(sel.get("tie_set", [])) == stored["tie_set"],
              f"tie set {sel.get('tie_set')} != reconstructed {stored['tie_set']}")
    acc.check("selected_k", sel.get("selected_k") == stored["selected_k"],
              f"selected_k {sel.get('selected_k')} != min(tie set) {stored['selected_k']}")
    if mine is not None:
        m = select_from_sums(mine, N)
        acc.value("pooled_abs_diff", float(np.max(np.abs(m["pooled"] - stored["pooled"]))))
        acc.check("tie_set", m["tie_set"] == stored["tie_set"], f"recomputed tie set {m['tie_set']} differs")
        acc.check("selected_k", m["selected_k"] == sel.get("selected_k"), "recomputed selected_k differs")
    lb = sel.get("lambda_max_by_clone")
    if lb is not None:
        acc.check("lambda_max", all(close(lb[j], clones[j]["lmax"]) for j in range(3)), "selection lambda_max_by_clone")
    sg = sel.get("status_grid")
    if sg is not None:
        acc.check("selection_status_grid", sg == [clones[j]["status"] for j in range(3)], "status grid differs")
    acc.check("selection_no_eval", sel.get("evaluation_access") is False, "selection evaluation_access not False")
    return stored["selected_k"]


def verify_final(acc, repo, cdir, Zp, y, k, q):
    fp = cdir / "final.json"
    if not acc.check("final_metadata", fp.exists(), "final.json missing"):
        return None
    fin = read_json(fp)
    const = const_mask(Zp)
    lmax = lam_max(Zp, y, const)
    lam = float(TAU[k] * lmax)
    d = abs(float(fin.get("lambda_max", np.nan)) - lmax)
    acc.value("lambda_max_abs_diff", d)
    acc.check("lambda_max", d <= LMAX_REL * max(1.0, abs(lmax)), f"final lambda_max {fin.get('lambda_max')!r} vs {lmax!r}")
    acc.check("final_metadata", fin.get("k") == k and fin.get("tau") == float(TAU[k]),
              f"final k/tau {fin.get('k')}/{fin.get('tau')} vs selection {k}")
    acc.check("lambdas", close(fin.get("lambda", np.nan), lam), f"final lambda {fin.get('lambda')!r} vs {lam!r}")
    acc.check("constants", fin.get("constant_indices") == np.flatnonzero(const).tolist(), "final constants differ")
    alias = k == 0 or lmax == 0.0
    acc.check("final_alias_rule", fin.get("kind") == ("ANALYTIC_ALIAS" if alias else "NEW_FIT"),
              f"final kind {fin.get('kind')} but alias rule says {'ANALYTIC_ALIAS' if alias else 'NEW_FIT'}")
    hp = Path(repo) / str(fin.get("head_path"))
    if not acc.check("final_head_binding", hp.exists() and sha256_file(hp) == fin.get("head_sha256"),
                     "final head hash differs"):
        return None
    head = load_npy(hp)
    if not acc.check("head_length", head.dtype == np.float64 and head.ndim == 1 and head.shape[0] == q + 1,
                     f"final head shape {head.shape} != ({q + 1},)"):
        return None
    b, beta = float(head[0]), head[1:].copy()
    acc.check("final_head_binding", fin.get("b") == b, "final.json b differs from head")
    start = (intercept_only(y), np.zeros(q))
    if alias:
        acc.check("final_alias_rule", close(b, start[0]) and bool(np.all(beta == 0)), "final alias head not b0/zero")
        acc.check("final_head_binding", hp.resolve() == (cdir / "fits" / "final" / "alias_head.npy").resolve(),
                  "final alias head path")
    else:
        fd = cdir / "fits" / "final"
        cp = fd / "completion.json"
        if acc.check("final_head_binding", cp.exists(), "final completion missing"):
            comp = read_json(cp)
            rp = fd / comp["attempt"] / "receipt.json"
            ok = rp.exists() and sha256_file(rp) == comp.get("receipt_sha256")
            acc.check("final_head_binding", ok, "final receipt hash differs from completion")
            acc.check("final_head_binding", hp.resolve() == (fd / comp["attempt"] / "head.npy").resolve(),
                      "final head_path is not the accepted attempt head")
            if ok:
                rec = read_json(rp)
                out = rec.get("outputs", {})
                acc.check("final_head_binding", out.get("head_sha256") == fin.get("head_sha256")
                          and rec.get("status") == "ACCEPTED", "final receipt head/status")
                acc.check("lambdas", close(out.get("lambda", np.nan), lam), "final receipt lambda")
                if comp["attempt"] == "attempt_1":
                    acc.check("warm_start_binding", start_digest(*start) == out.get("start_sha256"),
                              "final fit did not start at its own analytic intercept-only point")
                Js = objective(start[0], start[1], Zp, y, lam)
                acc.check("objective_descent", float(out.get("objective", np.inf)) <= Js + OBJ_INCREASE
                          or comp["attempt"] != "attempt_1", "final objective above analytic start")
                acc.check("attempt_bound", len([p for p in fd.glob("attempt_*") if p.is_dir()]) <= 2, "final attempts")
    r = head_math(acc, "final", b, beta, Zp, y, lam, const)
    if r is None:
        return None
    acc.n["final_heads"] += 1
    d = abs(r["J"] - float(fin.get("objective", np.nan)))
    acc.value("objective_abs_diff", d)
    acc.check("objective", d <= OBJ_TOL, f"final objective {r['J']!r} vs {fin.get('objective')!r}")
    acc.check("final_metadata", fin.get("n_active") == r["n_active"], "final n_active differs")
    return {"b": b, "beta": beta, "lam": lam, "const": const, "lmax": lmax, "fin": fin}


def verify_reference(acc, cdir, slot, Z, y, lam, const, primary, Zout, q):
    p = cdir / "refs" / slot / "reference.json"
    acc.n["reference_slots"] += 1
    if not acc.check("reference_present", p.exists(), f"{slot}: reference.json missing"):
        return
    ref = read_json(p)
    b0 = intercept_only(y)
    pb, pbeta = primary
    if ref.get("kind") == "analytic":
        lmax = lam_max(Z, y, const)
        ok = lam >= lmax or not (~const).any()
        acc.check("reference_math", ok, f"{slot}: analytic reference but lambda {lam!r} < lambda_max {lmax!r}")
        viol, _ = kkt_violation(b0, np.zeros(q), Z, y, lam, const)
        acc.value("kkt_max_violation", viol)
        acc.check("reference_math", viol <= KKT_MAX, f"{slot}: analytic reference KKT {viol:.3e}")
        acc.check("reference_math", ref.get("primary_is_alias") == bool(np.all(pbeta == 0) and pb == b0),
                  f"{slot}: primary_is_alias flag inconsistent")
        return
    if not acc.check("reference_accepted", ref.get("accepted") is True,
                     f"{slot}: SLSQP reference not accepted ({(ref.get('failure') or {}).get('category')}); "
                     f"contract REFERENCE_DISAGREEMENT should prevent COMPLETE"):
        return
    d = cdir / "refs" / slot
    comp = read_json(d / "completion.json")
    ad = d / comp["attempt"]
    rp = ad / "receipt.json"
    if not acc.check("file_hashes", sha256_file(rp) == comp.get("receipt_sha256"), f"{slot}: reference receipt hash"):
        return
    rec = read_json(rp)
    out = rec.get("outputs", {})
    hp = ad / "head.npy"
    acc.check("file_hashes", sha256_file(hp) == out.get("head_sha256") == ref.get("reference_head_sha256"),
              f"{slot}: reference head hash")
    head = load_npy(hp)
    if not acc.check("head_length", head.ndim == 1 and head.shape[0] == q + 1, f"{slot}: reference head length"):
        return
    rb, rbeta = float(head[0]), head[1:].copy()
    acc.n["reference_heads"] += 1
    r = head_math(acc, f"ref/{slot}", rb, rbeta, Z, y, lam, const)
    if r is None:
        return
    if comp["attempt"] == "attempt_1":
        acc.check("reference_math", start_digest(b0, np.zeros(q)) == out.get("start_sha256"),
                  f"{slot}: reference did not start at analytic intercept-only point")
    jp = objective(pb, pbeta, Z, y, lam)
    diff = abs(jp - r["J"])
    acc.value("reference_objective_abs_diff", diff)
    acc.check("reference_math", abs(diff - float(ref.get("objective_abs_diff", np.nan))) <= OBJ_TOL,
              f"{slot}: recorded objective diff {ref.get('objective_abs_diff')!r} vs {diff!r}")
    acc.check("reference_math", ref.get("objective_agree") == (diff <= REF_AGREE), f"{slot}: objective_agree flag")
    acc.check("reference_agreement", diff <= REF_AGREE, f"{slot}: primary/reference objective differ by {diff:.3e}")
    acc.check("reference_math", abs(float(ref.get("kkt_reference", np.nan)) - r["kkt"]) <= 1e-12,
              f"{slot}: recorded reference KKT differs")
    acc.check("reference_math", ref.get("disagreement") == (not (diff <= REF_AGREE)), f"{slot}: disagreement flag")
    if Zout is not None:
        dv = float(np.max(np.abs(expit(pb + Zout @ pbeta) - expit(rb + Zout @ rbeta))))
        acc.value("reference_heldout_prob_max_abs_diff", dv)
        acc.check("reference_math", abs(dv - float(ref.get("heldout_prob_max_abs_diff", np.nan))) <= PROB_TOL,
                  f"{slot}: recorded held-out probability difference")
        acc.check("reference_math", ref.get("implementation_dependence") == (dv > DEPENDENCE),
                  f"{slot}: implementation_dependence flag")


def verify_training_context(repo, root, ctx, timing=()):
    repo, root = Path(repo), Path(root)
    acc = Acc(ctx)
    try:
        _training(acc, repo, root, ctx, set(timing))
    except Exception as exc:
        acc.fail("exception", f"{type(exc).__name__}: {exc} | {traceback.format_exc()[-800:]}")
    return acc.result()


def _training(acc, repo, root, ctx, timing):
    cdir = root / "private" / "contexts" / slug(ctx)
    e = read_json(root / "intake" / "context_sources" / f"{slug(ctx)}.json")
    acc.check("context_result", e.get("context_id") == ctx and not e.get("blocked"), "context source id/blocked")
    cr = read_json(cdir / "context_result.json")
    acc.check("context_result", cr.get("status") == "COMPLETE", f"context_result status {cr.get('status')}")
    panel = train_panel(acc, repo, e)
    if panel is None:
        return
    y, cal = panel["y"], panel["cal"]
    B = {}
    for role in ROLES:
        bnd = load_bundle(acc, cdir / "extract", role, e["models"][role]["model_sha256"], "train")
        if bnd is None:
            return
        acc.check("row_keys", bnd["keys"].shape == panel["keys"].shape
                  and bool(np.array_equal(bnd["keys"].astype(str), panel["keys"])),
                  f"train/{role}: row keys differ from train_inputs row_key in ascending row order")
        B[role] = bnd
    digs = [B[r]["schema_digest"] for r in ROLES]
    acc.check("schema_distinct", len(set(digs)) == 4, "two roles share an identical schema digest")
    clones = {}
    for j in range(3):
        clones[j] = verify_clone(acc, repo, cdir, j, B[f"c{j}"]["Z"], y, cal, B[f"c{j}"]["q"])
    k = verify_selection(acc, cdir, clones, cal)
    if k is None:
        return
    fin = verify_final(acc, repo, cdir, B["parent"]["Z"], y, k, B["parent"]["q"])
    acc.check("context_result", cr.get("selected_k") == k, f"context_result selected_k {cr.get('selected_k')} != {k}")
    if fin is not None:
        acc.check("context_result", cr.get("final_kind") == fin["fin"].get("kind"), "context_result final_kind")
    if ctx in timing:
        acc.check("context_result", not cr.get("reference_disagreement"), "reference_disagreement recorded in COMPLETE context")
        c0 = clones[0]
        Zc0 = B["c0"]["Z"]
        for kk in (16, 32):
            h = c0["heads"][kk]
            if h is None:
                acc.fail("reference_present", f"c0_k{kk}: primary head unavailable")
                continue
            verify_reference(acc, cdir, f"c0_k{kk}", Zc0[c0["D"]], y[c0["D"]], float(TAU[kk] * c0["lmax"]),
                             c0["const"], h, Zc0[c0["V"]], B["c0"]["q"])
        if fin is not None:
            verify_reference(acc, cdir, "final", B["parent"]["Z"], y, fin["lam"], fin["const"], (fin["b"], fin["beta"]),
                             None, B["parent"]["q"])


def verify_export_context(repo, root, ctx, reload_contexts=(), timing=()):
    repo, root = Path(repo), Path(root)
    acc = Acc(ctx)
    try:
        _export(acc, repo, root, ctx, set(reload_contexts), set(timing))
    except Exception as exc:
        acc.fail("exception", f"{type(exc).__name__}: {exc} | {traceback.format_exc()[-800:]}")
    return acc.result()


def _export(acc, repo, root, ctx, reload_contexts, timing):
    cdir = root / "private" / "contexts" / slug(ctx)
    e = read_json(root / "intake" / "context_sources" / f"{slug(ctx)}.json")
    side = read_json(cdir / "export" / "sidecar.json")
    fin = read_json(cdir / "final.json")
    acc.check("sidecar_binding", side.get("context_id") == ctx and side.get("evaluation_labels_read") is False,
              "sidecar context/evaluation_labels_read")
    pp = repo / str(side.get("prediction_path"))
    acc.check("sidecar_binding", pp.resolve() == (cdir / "export" / f"{slug(ctx)}__TERMWISE_NNL1_LOCAL.parquet").resolve(),
              "prediction path")
    if not acc.check("prediction_hash", pp.exists() and sha256_file(pp) == side.get("prediction_sha256"),
                     "prediction parquet hash differs from sidecar"):
        return
    import pyarrow.parquet as pq
    names = list(pq.read_schema(pp).names)
    acc.check("export_columns", names == EXPORT_COLS, f"export columns {names}")
    df = pd.read_parquet(pp, columns=EXPORT_COLS)
    logit = df["logit"].to_numpy()
    prob = df["probability"].to_numpy()
    acc.check("export_columns", logit.dtype == np.float64 and prob.dtype == np.float64, "export dtypes not float64")
    acc.check("export_columns", bool((df["context_id"].astype(str) == ctx).all()), "export context_id column")
    pkeys = df["row_key"].astype(str).to_numpy()
    acc.n["export_rows"] += len(df)
    tr = load_bundle(acc, cdir / "extract", "parent", e["models"]["parent"]["model_sha256"], "train")
    ev = load_bundle(acc, cdir / "evaluation", "parent", e["models"]["parent"]["model_sha256"], "eval")
    if tr is None or ev is None:
        acc.fail("eval_schema", "training or evaluation parent bundle unavailable")
        return
    acc.check("export_keys", bool(np.array_equal(ev["keys"].astype(str), pkeys)), "export keys != evaluation extraction keys")
    kd = keys_digest(ev["keys"])
    acc.check("eval_keys_digest", kd == e.get("eval_keys_digest") and kd == side.get("ordered_row_keys_digest"),
              "evaluation keys digest differs from context source/sidecar")
    acc.check("export_keys", len(pkeys) == int(e.get("n_eval", -1)) == side.get("rows"), "export row count")
    acc.check("eval_train_disjoint", not (set(ev["keys"].astype(str).tolist()) & set(tr["keys"].astype(str).tolist())),
              "evaluation keys overlap training keys")
    acc.check("eval_schema", ev["schema_digest"] == tr["schema_digest"] == side.get("parent_schema_digest"),
              "evaluation schema digest != training parent schema digest")
    acc.check("eval_schema", ev["schema"] == tr["schema"], "evaluation schema content differs from training parent")
    acc.check("sidecar_binding", side.get("evaluation_matrix_sha256") == ev["receipt"]["outputs"]["files"]["Z.npy"]
              and (repo / str(side.get("evaluation_matrix_path"))).resolve() == (ev["attempt_dir"] / "Z.npy").resolve(),
              "sidecar evaluation matrix binding")
    acc.check("head_binding", side.get("head_path") == fin.get("head_path") and side.get("head_sha256") == fin.get("head_sha256"),
              "sidecar head differs from final.json")
    hp = repo / str(side.get("head_path"))
    if not acc.check("head_binding", hp.exists() and sha256_file(hp) == side.get("head_sha256"), "head file hash"):
        return
    head = load_npy(hp)
    if not acc.check("head_length", head.ndim == 1 and head.shape[0] == ev["q"] + 1 == tr["q"] + 1,
                     f"head length {head.shape} vs eval q={ev['q']}"):
        return
    b, beta = float(head[0]), head[1:]
    mine = b + ev["Z"] @ beta
    acc.check("export_finite", bool(np.isfinite(logit).all() and np.isfinite(prob).all() and np.isfinite(mine).all()),
              "nonfinite export")
    dl = float(np.max(np.abs(mine - logit))) if len(logit) else 0.0
    acc.value("export_logit_abs_diff", dl)
    acc.check("export_logits", dl <= LOGIT_TOL, f"logit differs by {dl:.3e}")
    dp = float(np.max(np.abs(expit(logit) - prob))) if len(prob) else 0.0
    dp2 = float(np.max(np.abs(expit(mine) - prob))) if len(prob) else 0.0
    acc.value("export_probability_abs_diff", max(dp, dp2))
    acc.check("export_probabilities", dp <= PROB_TOL and dp2 <= PROB_TOL, f"probability differs by {max(dp, dp2):.3e}")
    acc.check("export_probabilities", bool(((prob >= 0) & (prob <= 1)).all()), "probability outside [0,1]")
    acc.check("sidecar_binding", side.get("logit_float_digest") == float_digest(logit)
              and side.get("probability_float_digest") == float_digest(prob), "sidecar float digests")
    acc.check("sidecar_binding", side.get("saturated_probability_0") == int((prob == 0.0).sum())
              and side.get("saturated_probability_1") == int((prob == 1.0).sum()), "saturation counts")
    f1p = root / "freeze" / "F1.json"
    if f1p.exists():
        F1 = read_json(f1p)
        ent = (F1.get("admitted") or {}).get(ctx)
        acc.check("sidecar_binding", side.get("f1_sha256") == sha256_file(f1p) and ent is not None
                  and ent.get("head_sha256") == side.get("head_sha256"), "F1 binding")
    else:
        acc.fail("sidecar_binding", "F1.json missing")
    if "reference_final_E_prob_max_abs_diff" in side:
        rd = cdir / "refs" / "final"
        comp = read_json(rd / "completion.json")
        rh = load_npy(rd / comp["attempt"] / "head.npy")
        rec = read_json(rd / comp["attempt"] / "receipt.json")
        acc.check("file_hashes", sha256_file(rd / comp["attempt"] / "head.npy") == rec["outputs"]["head_sha256"],
                  "reference final head hash")
        dv = float(np.max(np.abs(expit(float(rh[0]) + ev["Z"] @ rh[1:]) - prob)))
        acc.value("reference_final_E_prob_abs_diff", dv)
        acc.check("reference_math", abs(dv - float(side["reference_final_E_prob_max_abs_diff"])) <= PROB_TOL
                  and side.get("implementation_dependence") == (dv > DEPENDENCE), "reference E probability comparison")
    elif ctx in timing:
        ref = cdir / "refs" / "final" / "reference.json"
        if ref.exists() and read_json(ref).get("kind") == "SLSQP":
            acc.fail("reference_math", "timing context SLSQP final reference lacks E probability comparison")
    if ctx in reload_contexts:
        acc.n["reload_contexts"] += 1
        rcp = cdir / "export" / "reload_check.json"
        if not acc.check("reload_check", rcp.exists(), "reload_check.json missing for designated reload context"):
            return
        rc = read_json(rcp)
        rl = load_bundle(acc, cdir / "reload", "parent", e["models"]["parent"]["model_sha256"], "reload")
        if rl is None:
            acc.fail("reload_check", "reload bundle unavailable")
            return
        same_k = bool(np.array_equal(rl["keys"], ev["keys"]))
        same_z = bool(rl["Z"].shape == ev["Z"].shape and np.array_equal(rl["Z"], ev["Z"]))
        same_l = bool(np.array_equal(rl["logit"], ev["logit"]))
        acc.check("reload_check", rl["schema_digest"] == ev["schema_digest"], "reload schema differs")
        acc.check("reload_check", same_k and same_z and same_l, "reload arrays differ from accepted evaluation extraction")
        acc.check("reload_check", rc.get("status") == ("IDENTICAL" if same_k and same_z and same_l else "MISMATCH")
                  and rc.get("keys_identical") == same_k and rc.get("Z_identical") == same_z
                  and rc.get("native_logit_identical") == same_l and rc.get("evaluation_labels_read") is False,
                  "reload_check.json flags inconsistent with saved arrays")


def _sanitize(x):
    if isinstance(x, dict):
        return {k: _sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_sanitize(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else str(float(x))
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def _worker_init():
    install_guards()


def _task(args):
    kind, repo, root, ctx, extra = args
    before = {k: v for k, v in FORBIDDEN.items()}
    if kind == "training":
        r = verify_training_context(repo, root, ctx, extra["timing"])
    else:
        r = verify_export_context(repo, root, ctx, extra["reload"], extra["timing"])
    r["forbidden_delta"] = {k: v - before.get(k, 0) for k, v in FORBIDDEN.items()}
    r["pid"] = os.getpid()
    return r


def own_hashes(repo) -> dict:
    return {p: (sha256_file(Path(repo) / p) if (Path(repo) / p).exists() else None) for p in OWN_FILES}


def _next_path(d: Path, stem: str) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    ns = [int(p.stem.rsplit("_", 1)[1]) for p in d.glob(f"{stem}_*.json") if p.stem.rsplit("_", 1)[1].isdigit()]
    return d / f"{stem}_{(max(ns) + 1) if ns else 1}.json"


def write_exclusive(d: Path, stem: str, obj) -> Path:
    data = (json.dumps(_sanitize(obj), indent=1, sort_keys=True, allow_nan=False) + "\n").encode()
    for _ in range(100):
        p = _next_path(d, stem)
        tmp = p.with_name(p.name + f".tmp{os.getpid()}")
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, p)
            os.unlink(tmp)
            return p
        except FileExistsError:
            os.unlink(tmp)
    raise RuntimeError("could not allocate output number")


def write_freeze(repo, root) -> Path:
    import scipy
    rec = {"record_version": RECORD_VERSION, "kind": "VERIFY_FREEZE", "utc": utc(), "files": own_hashes(repo),
           "runtime": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                       "scipy": scipy.__version__}}
    rec["freeze_digest"] = cdigest(rec["files"])
    return write_exclusive(Path(root) / "verify", "VERIFY_FREEZE", rec)


def latest_freeze(root):
    d = Path(root) / "verify"
    ps = [p for p in d.glob("VERIFY_FREEZE_*.json") if p.stem.rsplit("_", 1)[1].isdigit()]
    if not ps:
        return None
    return max(ps, key=lambda p: int(p.stem.rsplit("_", 1)[1]))


def require_freeze(repo, root):
    p = latest_freeze(root)
    if p is None:
        raise RuntimeError("no VERIFY_FREEZE present; run `freeze` first")
    fr = read_json(p)
    cur = own_hashes(repo)
    if fr["files"] != cur:
        raise RuntimeError(f"verifier code differs from {p.name}; refreeze required")
    return {"path": rel_to(repo, p) if Path(p).resolve().is_relative_to(Path(repo).resolve()) else str(p),
            "sha256": sha256_file(p), "freeze_digest": fr["freeze_digest"]}


def complete_contexts(root):
    out, other = [], {}
    base = Path(root) / "private" / "contexts"
    for d in sorted(base.glob("*")) if base.exists() else []:
        p = d / "context_result.json"
        if p.exists():
            r = read_json(p)
            (out.append(r["context_id"]) if r.get("status") == "COMPLETE" else other.__setitem__(r["context_id"], r.get("status")))
    return out, other


def export_contexts(root):
    base = Path(root) / "private" / "contexts"
    out = []
    for d in sorted(base.glob("*")) if base.exists() else []:
        if (d / "export" / "sidecar.json").exists():
            out.append(read_json(d / "export" / "sidecar.json").get("context_id", d.name.replace("__", "/")))
    return out


def run(kind, repo=REPO, root=None, contexts=None, workers=3, timing=(), reload_contexts=(), out_dir=None,
        command=None, freeze=None):
    t0 = time.perf_counter()
    started = utc()
    repo = Path(repo)
    root = Path(root) if root is not None else repo / ROOT_REL
    skipped = {}
    if kind == "training":
        avail, other = complete_contexts(root)
        if contexts:
            todo = [c for c in contexts if c in avail]
            for c in contexts:
                if c not in avail:
                    skipped[c] = other.get(c, "NO_CONTEXT_RESULT")
        else:
            todo, skipped = avail, other
    else:
        avail = export_contexts(root)
        todo = [c for c in contexts if c in avail] if contexts else avail
        for c in contexts or []:
            if c not in avail:
                skipped[c] = "NO_SIDECAR"
    extra = {"timing": list(timing), "reload": list(reload_contexts)}
    args = [(kind, str(repo), str(root), c, extra) for c in todo]
    main_before = dict(FORBIDDEN)
    results, mode = None, "single_process"
    if workers > 1 and len(args) > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        try:
            with ProcessPoolExecutor(max_workers=min(3, workers, len(args)), mp_context=mp.get_context("spawn"),
                                     initializer=_worker_init) as ex:
                results = list(ex.map(_task, args))
            mode = f"spawn_pool_{min(3, workers, len(args))}"
        except (PermissionError, OSError) as exc:
            mode = f"single_process_fallback:{type(exc).__name__}"
    if results is None:
        results = [_task(a) for a in args]
    counts, maxima, findings, n = {}, {}, [], {}
    forbidden = {k: FORBIDDEN.get(k, 0) - main_before.get(k, 0) for k in FORBIDDEN}
    for r in results:
        for k, v in r["counts"].items():
            counts[k] = counts.get(k, 0) + v
        for k, v in r["maxima"].items():
            maxima[k] = max(maxima.get(k, 0.0), v)
        for k, v in r["n"].items():
            n[k] = n.get(k, 0) + v
        for k, v in r["forbidden_delta"].items():
            forbidden[k] = forbidden.get(k, 0) + v
        findings.extend(r["findings"])
    if kind == "training":
        required = list(TRAINING_REQUIRED) + (list(REFERENCE_REQUIRED) if set(todo) & set(timing) else [])
    else:
        required = list(EXPORT_REQUIRED) + (list(RELOAD_REQUIRED) if set(todo) & set(reload_contexts) else [])
    req_exec = {c: counts.get(c, 0) for c in required}
    failed = sorted({f["context"] for f in findings})
    passed = [c for c in todo if c not in failed]
    forbidden_total = int(sum(forbidden.values()))
    complete = bool(todo) and all(v > 0 for v in req_exec.values()) and forbidden_total == 0
    rec = {"record_version": RECORD_VERSION, "kind": f"{kind}_verification", "started_utc": started,
           "finished_utc": utc(), "seconds": time.perf_counter() - t0, "command": command or sys.argv, "process_mode": mode,
           "verifier_code_sha256": own_hashes(repo), "verify_freeze": freeze, "root": str(root),
           "contexts_requested": list(contexts) if contexts else "ALL", "contexts_examined": todo,
           "contexts_skipped": skipped, "contexts_passed": passed, "contexts_failed": failed,
           "counts": {"contexts": len(todo), **n}, "check_counts": counts, "required_checks": required,
           "required_executed": req_exec, "maxima": maxima,
           "tolerances": {"kkt": KKT_MAX, "objective_abs": OBJ_TOL, "held_sum_abs": HELD_TOL, "tie_abs": TIE_ABS,
                          "reconstruction_abs": RECON_TOL, "logit_abs": LOGIT_TOL, "probability_abs": PROB_TOL,
                          "lambda_max_rel": LMAX_REL, "reference_objective_agreement": REF_AGREE,
                          "implementation_dependence": DEPENDENCE},
           "findings": findings, "n_findings": len(findings), "verification_complete": complete,
           "all_passed": complete and not findings, "forbidden_call_counters": forbidden,
           "forbidden_calls_total": forbidden_total, "guards_installed": dict(GUARD_STATUS),
           "semantic_reads_main_process": dict(SEMANTIC_READS), "evaluation_labels_read": False,
           "optimizer_calls": int(sum(v for k, v in forbidden.items() if "optimize" in k or "LogisticRegression" in k)),
           "native_model_loads_or_inference": int(sum(v for k, v in forbidden.items() if "joblib" in k or "interpret" in k)),
           "independence": {"reimplemented": ["sha256/canonical JSON/key and float digests", "stable hard-label loss",
                                              "objective", "gradient/KKT", "constant mask", "lambda_max", "ratio grid",
                                              "analytic alias b0", "held-loss sums", "pooling/tie/selection",
                                              "head application and expit", "native reconstruction"],
                            "shared": ["numpy", "scipy.special.expit", "pandas/pyarrow parquet readers",
                                       "producer-written receipts/JSON layout", "intake context_sources (producer)"],
                            "not_checked": ["source/ancestry authentication upstream of context_sources",
                                            "cal_fold membership digests (historical digest convention)",
                                            "native model files (never loaded)"]},
           "exit_status": 0 if complete and not findings else (1 if findings else 2)}
    out_dir = Path(out_dir) if out_dir is not None else root / "verify"
    path = write_exclusive(out_dir, f"{kind}_verification", rec)
    return rec, path


def config_lists(repo):
    cfg = read_json(Path(repo) / CONFIG_REL)
    return list(cfg.get("timing_contexts", [])), list(cfg.get("reload_contexts", []))
