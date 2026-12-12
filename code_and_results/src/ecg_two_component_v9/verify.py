from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from ecg_smart_reciprocal.metrics import design_threshold

from . import common as C

GTOL, DTOL, NEST, CLIP = 1e-8, 1e-12, 1e-10, 1e-15
SHARED = ["source re-resolution uses the producer source readers (sources.py) and the historical v8/v5/v6/v7 "
          "authentication helpers", "cutoff recomputation uses the prescribed ecg_smart_reciprocal design_threshold",
          "scipy.special expit/logit"]
INDEPENDENT = ["smoothed targets", "feature construction for all three families", "training mean and RMS scale",
               "summed objective (own softplus)", "gradient and Hessian (own logistic)",
               "gradient infinity norm and Newton decrement", "raw-coefficient mapping", "intercept reference",
               "nesting inequalities", "evaluation logits from saved components and coefficients",
               "probability and policy flags", "key-set alignment and one-to-one joins", "file hashes"]


_ENV = {}


def _path(s):
    return _ENV["env"].resolve(s)


def _csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def softplus(x):
    return np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x)))


def sig(x):
    e = np.exp(-np.abs(x))
    return np.where(x >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def feats(family, alpha, z, I):
    if family == "free":
        return np.column_stack([z - I, I])
    s = np.array(z, dtype=np.float64, copy=True) if float(alpha) == 1.0 else z + (float(alpha) - 1.0) * I
    if family == "exact":
        return s[:, None]
    return logit(np.clip(expit(s), CLIP, 1 - CLIP))[:, None]


class Findings:
    def __init__(self):
        self.items = []
        self.counts = {}

    def add(self, code, where, detail=""):
        self.items.append({"code": code, "where": where, "detail": str(detail)[:400]})

    def n(self, k, v=1):
        self.counts[k] = self.counts.get(k, 0) + v


def verify(env, reread=True):
    _ENV["env"] = env
    F = Findings()
    root = env.root
    try:
        reg = [json.loads(x) for x in (root / "intake/context_registry.jsonl").read_text().splitlines()]
    except FileNotFoundError:
        F.add("MISSING_REGISTRY", "intake")
        return _result(F)
    ids = _csv(root / "intake/identity_registry.csv")
    expected = {f"{i['context_id']}::{p}" for i in reg for p in C.PROFILE_NAMES}
    got = [r["identity"] for r in ids]
    if len(reg) != env.cfg["limits"]["contexts"] or len(expected) != env.cfg["limits"]["calibration_identities"]:
        F.add("MATRIX_SIZE", "registry", f"{len(reg)} contexts / {len(expected)} identities")
    if set(got) != expected or len(got) != len(set(got)):
        F.add("IDENTITY_REGISTRY", "registry", f"missing {len(expected - set(got))} dup {len(got) - len(set(got))}")
    for name in ("F0.json", "F1.json", "HEAD_INDEX.json", "alias_choices.csv"):
        if not (root / "freezes" / name).exists():
            F.add("MISSING_FREEZE", name)
    if F.items:
        return _result(F)
    f1 = C.read(root / "freezes/F1.json")
    if C.filehash(root / "freezes/HEAD_INDEX.json") != f1["head_index_sha256"]:
        F.add("F1_BINDING", "HEAD_INDEX.json")
    if C.filehash(root / "freezes/alias_choices.csv") != f1["alias_choices_sha256"]:
        F.add("F1_BINDING", "alias_choices.csv")
    heads = C.read(root / "freezes/HEAD_INDEX.json")["identities"]
    if set(heads) != expected:
        F.add("HEAD_COVERAGE", "HEAD_INDEX", f"{len(set(heads) ^ expected)} differences")
    if f1["F0_chain"][0]["F0_sha256"] != C.filehash(root / "freezes/F0.json"):
        F.add("F0_BINDING", "F1.F0_chain")
    f0 = C.read(root / "freezes/F0.json")
    if f0["utc"] > _first_attempt_utc(root):
        F.add("ORDER", "F0 written after the first real attempt")
    srcs = env.sources() if reread else None
    pref = {}
    if (root / "exports/prediction_references.csv").exists():
        for r in _csv(root / "exports/prediction_references.csv"):
            if r["identity"] in pref:
                F.add("DUPLICATE_REFERENCE", r["identity"])
            pref[r["identity"]] = r
    else:
        F.add("MISSING_EXPORT_TABLE", "exports/prediction_references.csv")
    for info in reg:
        _context(env, F, info, heads, srcs, pref)
    _aliases(env, F, heads, pref)
    return _result(F)


def _first_attempt_utc(root):
    t = "9999"
    p = root / "events.jsonl"
    if p.exists():
        for line in p.read_text().splitlines():
            e = json.loads(line)
            if e["event"] == "attempt_start":
                return e["utc"]
    return t


def _context(env, F, info, heads, srcs, pref):
    ctx = info["context_id"]
    tp = _path(info["train_inputs_path"])
    if not tp.exists() or C.filehash(tp) != info["train_inputs_sha256"]:
        F.add("TRAIN_INPUT_HASH", ctx)
        return
    tr = pd.read_parquet(tp)
    if srcs is not None:
        _, again = srcs["by_block"][info["block"]].resolve(ctx)
        if not again.equals(tr):
            F.add("SOURCE_MISMATCH", ctx, "re-resolved training inputs differ")
    if tr.row_key.duplicated().any():
        F.add("DUPLICATE_ROW", ctx, "training")
    z, I = tr.z_base.to_numpy(np.float64), tr.I_raw.to_numpy(np.float64)
    y = tr.label.to_numpy().astype(np.int64)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    T = np.where(y == 1, (n1 + 1.0) / (n1 + 2.0), 1.0 / (n0 + 2.0)) if n1 and n0 else None
    icpt = None
    if T is not None:
        b0 = float(np.log(T.mean()) - np.log1p(-T.mean()))
        icpt = float(np.mean(T * softplus(-b0) + (1 - T) * softplus(b0)))
    objs = {}
    for prof in C.PROFILE_NAMES:
        ident = f"{ctx}::{prof}"
        e = heads.get(ident)
        F.n("identities")
        if e is None:
            F.add("HEAD_MISSING", ident)
            continue
        cp = _path(e["completion_path"]) if e.get("completion_path") else None
        if cp is None:
            F.n(f"disposition:{e['disposition']}")
            if e["disposition"] == "ACCEPTED":
                F.add("ACCEPTED_WITHOUT_COMPLETION", ident)
            continue
        if not cp.exists() or C.filehash(cp) != e["completion_sha256"]:
            F.add("COMPLETION_HASH", ident)
            continue
        comp = C.read(cp)
        F.n(f"disposition:{e['disposition']}")
        r = None
        if comp.get("attempt"):
            rp = cp.parent / comp["attempt"] / "record.json"
            if comp["attempt"] != e.get("attempt") or not rp.exists() or C.filehash(rp) != comp["record_sha256"] \
                    or C.filehash(rp) != e.get("record_sha256"):
                F.add("ATTEMPT_POINTER", ident, comp["attempt"])
                continue
            r = C.read(rp)
            if r["identity"] != ident or r["context_id"] != ctx or r["profile"] != prof:
                F.add("CONTEXT_SWAP", ident, "record identity")
                continue
            if r["family"] != C.PROFILE_OF[prof]["family"] or r["alpha"] != C.PROFILE_OF[prof]["alpha"] or \
                    e.get("alpha", r["alpha"]) != r["alpha"] or e.get("family", r["family"]) != r["family"]:
                F.add("ALTERED_ALPHA", ident)
                continue
        if e["disposition"] != "ACCEPTED":
            if pref.get(ident, {}).get("prediction_path"):
                F.add("EXPORT_FOR_UNACCEPTED", ident)
            continue
        if r is None:
            F.add("ACCEPTED_WITHOUT_RECORD", ident)
            continue
        if T is None:
            F.add("ACCEPTED_SINGLE_CLASS", ident)
            continue
        objs[prof] = _head(F, ident, e, r, z, I, y, T)
        if ident in pref:
            _export(env, F, ident, info, e, pref[ident])
        else:
            F.add("MISSING_EXPORT", ident)
    if icpt is not None:
        for p, L in objs.items():
            if L is None:
                continue
            if C.PROFILE_OF[p]["family"] != "free" and L - icpt > NEST:
                F.add("NESTING_INTERCEPT", f"{ctx}::{p}", L - icpt)
            if p.startswith("EXACT") and objs.get("FREE_MI") is not None and objs["FREE_MI"] - L > NEST:
                F.add("NESTING_FREE_EXACT", f"{ctx}::{p}", objs["FREE_MI"] - L)
            F.n("nesting_checks")


def _head(F, ident, e, r, z, I, y, T):
    n = len(T)
    Fm = feats(e["family"], e["alpha"], z, I)
    mu = Fm.mean(axis=0)
    sc = np.sqrt(((Fm - mu) ** 2).mean(axis=0))
    if not (np.allclose(mu, e["mean"], rtol=1e-12, atol=1e-14) and np.allclose(sc, e["scale"], rtol=1e-12, atol=0)):
        F.add("TRANSFORM_MISMATCH", ident)
        return None
    X = np.column_stack([np.ones(n), (Fm - np.asarray(e["mean"])) / np.asarray(e["scale"])])
    th = np.asarray(e["theta"], dtype=np.float64)
    if th.tolist() != r["theta"]:
        F.add("COEFFICIENT_CHANGED", ident, "head index and record differ")
    eta = X @ th
    L = float(np.sum(T * softplus(-eta) + (1 - T) * softplus(eta)))
    s = sig(eta)
    g = X.T @ (s - T)
    H = (X * (s * sig(-eta))[:, None]).T @ X
    gi = float(np.abs(g).max())
    try:
        np.linalg.cholesky(H)
        dec = float(g @ np.linalg.solve(H, g)) / n
    except np.linalg.LinAlgError:
        F.add("HESSIAN_NOT_PD", ident)
        return None
    F.n("heads_recomputed")
    if gi > GTOL:
        F.add("GRADIENT_THRESHOLD", ident, gi)
    if not dec <= DTOL:
        F.add("DECREMENT_THRESHOLD", ident, dec)
    if abs(L - r["objective"]) > 1e-9 * max(1.0, abs(L)):
        F.add("OBJECTIVE_MISMATCH", ident, L - r["objective"])
    raw = np.concatenate([[th[0] - np.sum(th[1:] * np.asarray(e["mean"]) / np.asarray(e["scale"]))],
                          th[1:] / np.asarray(e["scale"])])
    if not np.allclose(raw, e["theta_raw"], rtol=1e-12, atol=1e-12):
        F.add("RAW_COEFFICIENTS", ident)
    er = raw[0] + Fm @ raw[1:]
    if not np.all(np.abs(er - eta) <= 1e-10 + 1e-12 * np.abs(eta)):
        F.add("RAW_LOGITS", ident)
    p = expit(eta)
    cut, _, info = design_threshold(y, p, 0.9)
    if repr(float(cut)) != e["cutoff_repr"] or r["cutoff"]["cutoff_repr"] != e["cutoff_repr"]:
        F.add("CUTOFF_MISMATCH", ident)
    elif C.digest((p >= float(e["cutoff_repr"])).astype(int).tolist()) != r["cutoff"]["train_decisions_digest"]:
        F.add("CUTOFF_DECISIONS", ident)
    return L / n


def _export(env, F, ident, info, e, ref):
    ctx = info["context_id"]
    if ref["disposition"] != "ACCEPTED" or not ref["prediction_path"]:
        F.add("MISSING_EXPORT", ident)
        return
    pp = _path(ref["prediction_path"])
    if not pp.exists():
        F.add("BROKEN_REFERENCE", ident, ref["prediction_path"])
        return
    if C.filehash(pp) != ref["prediction_sha256"]:
        F.add("PAYLOAD_HASH", ident)
        return
    side_p = pp.with_suffix(".json")
    if not side_p.exists() or C.filehash(side_p) != ref["sidecar_sha256"]:
        F.add("SIDECAR_HASH", ident)
        return
    side = C.read(side_p)
    if side.get("context_id") != ctx or side.get("identity") != ident or side.get("profile") != ident.split("::")[1]:
        F.add("CONTEXT_SWAP", ident, "sidecar")
        return
    if side.get("prediction_sha256") != ref["prediction_sha256"] or side.get("head_record_sha256") != e["record_sha256"]:
        F.add("SIDECAR_BINDING", ident)
        return
    df = pd.read_parquet(pp)
    if list(df.columns) != C.PREDICTION_COLUMNS or str(df.logit.dtype) != "float64" or \
            str(df.probability.dtype) != "float64" or str(df.policy_positive.dtype) != "bool" or \
            df.row_key.dtype.kind not in "OU" and str(df.row_key.dtype) != "string":
        F.add("SCHEMA", ident, dict(df.dtypes.astype(str)))
        return
    if df.row_key.duplicated().any():
        F.add("DUPLICATE_ROW", ident, int(df.row_key.duplicated().sum()))
        return
    comp = _components(env, F, info, side)
    if comp is None:
        return
    exp_keys = set(comp.row_key.tolist())
    keys = set(df.row_key.astype(str).tolist())
    if keys - exp_keys:
        F.add("FOREIGN_ROW", ident, len(keys - exp_keys))
        return
    if exp_keys - keys:
        F.add("MISSING_ROW", ident, len(exp_keys - keys))
        return
    if side.get("row_order_digest") != C.keys_digest(df.row_key.astype(str).tolist()):
        F.add("ROW_ORDER_RECEIPT", ident)
        return
    m = df.assign(row_key=df.row_key.astype(str)).merge(comp, on="row_key", how="inner", validate="one_to_one")
    z, I = m.z_base.to_numpy(np.float64), m.I_raw.to_numpy(np.float64)
    Fm = feats(e["family"], e["alpha"], z, I)
    X = np.column_stack([np.ones(len(m)), (Fm - np.asarray(e["mean"])) / np.asarray(e["scale"])])
    eta = X @ np.asarray(e["theta"], dtype=np.float64)
    if not np.all(np.abs(eta - m.logit.to_numpy()) <= 1e-12 * np.maximum(1.0, np.abs(eta))):
        F.add("VALUE_MAPPING", ident, float(np.max(np.abs(eta - m.logit.to_numpy()))))
        return
    if not np.array_equal(expit(m.logit.to_numpy()), m.probability.to_numpy()):
        F.add("PROBABILITY_MISMATCH", ident)
        return
    if not np.array_equal(m.probability.to_numpy() >= float(e["cutoff_repr"]), m.policy_positive.to_numpy()):
        F.add("POLICY_FLAG", ident)
        return
    F.n("exports_verified")


_COMP_CACHE = {}


def _components(env, F, info, side):
    ctx = info["context_id"]
    key = (str(env.root), ctx, side.get("eval_components_sha256"))
    if key in _COMP_CACHE:
        return _COMP_CACHE[key]
    if info["eval_kind"] == "dev_cache":
        p = _path(info["eval_cache_path"])
        if C.filehash(p) != info["eval_cache_sha256"] or side.get("eval_components_sha256") != info["eval_cache_sha256"]:
            F.add("COMPONENT_HASH", ctx)
            return None
        d = pd.read_parquet(p, columns=["row_index", "z_base", "I_raw"])
        comp = pd.DataFrame({"row_key": [f"smart_derivation:{v}" for v in d.row_index], "z_base": d.z_base,
                             "I_raw": d.I_raw})
        if C.keys_digest(sorted(comp.row_key, key=lambda k: int(k.split(":")[1]))) != info["eval_keys_digest"]:
            F.add("COMPONENT_KEYS", ctx)
            return None
    else:
        sd = env.root / "private/contexts" / C.slug(ctx) / "scoring"
        c = C.read(sd / "completion.json")
        rc = C.read(sd / c["attempt"] / "receipt.json")
        p = _path(rc["components_path"])
        if C.filehash(sd / c["attempt"] / "receipt.json") != c["receipt_sha256"] or C.filehash(p) != \
                rc["components_sha256"] or side.get("eval_components_sha256") != rc["components_sha256"]:
            F.add("COMPONENT_HASH", ctx)
            return None
        comp = pd.read_parquet(p, columns=["row_key", "z_base", "I_raw"])
        comp["row_key"] = comp.row_key.astype(str)
        if C.keys_digest(comp.row_key.tolist()) != info["eval_keys_digest"] or comp.row_key.duplicated().any():
            F.add("COMPONENT_KEYS", ctx)
            return None
    _COMP_CACHE[key] = comp
    return comp


def _aliases(env, F, heads, pref):
    p = env.root / "exports/alias_references.csv"
    if not p.exists():
        F.add("MISSING_ALIAS_TABLE", "exports")
        return
    choices = _csv(env.root / "freezes/alias_choices.csv")
    rows = _csv(p)
    if len(rows) != len(choices):
        F.add("ALIAS_COVERAGE", "alias_references", f"{len(rows)} vs {len(choices)}")
    for a, c in zip(rows, choices):
        if any(a[k] != c[k] for k in c):
            F.add("ALIAS_CHANGED_AFTER_F1", a["context_id"] + "::" + a["arm"])
            continue
        if a["alias_kind"] != "INHERITED_SELECTOR_CHOICE":
            continue
        F.n("inherited_aliases")
        al = float(a["historical_alpha"])
        tag = {0.0: "A000", 0.25: "A025", 0.5: "A050", 0.75: "A075", 1.0: "A100"}.get(al)
        pk = a["historical_profile_key"]
        if not pk.endswith(f"alpha_{str(al).replace('.', 'p')}") or a["v9_profile"].split("_")[1] != tag:
            F.add("ALIAS_ALPHA", f"{a['context_id']}::{a['arm']}::{a['v9_profile']}")
            continue
        ident = f"{a['context_id']}::{a['v9_profile']}"
        r = pref.get(ident)
        if (r or {}).get("prediction_sha256", "") != (a["v9_prediction_sha256"] or ""):
            F.add("ALIAS_REFERENCE", ident)


def _result(F):
    codes = {}
    for f in F.items:
        codes[f["code"]] = codes.get(f["code"], 0) + 1
    return {"pass": not F.items, "n_findings": len(F.items), "codes": codes, "findings": F.items[:500],
            "counts": F.counts, "independent": INDEPENDENT, "shared": SHARED}


def check_seal(gen_dir, root):
    gen_dir, root = Path(gen_dir), Path(root)
    F = Findings()
    idx = C.read(gen_dir / "ARTIFACT_INDEX.json")
    seen = set()
    for e in idx["artifacts"]:
        p = root / e["path"]
        seen.add(e["path"])
        if not p.exists():
            F.add("SEAL_MISSING_FILE", e["path"])
        elif C.filehash(p) != e["sha256"]:
            F.add("SEAL_HASH", e["path"])
    for p in root.rglob("*"):
        if p.is_file():
            r = str(p.relative_to(root))
            if r.split("/")[0] in idx["excluded_top"] or r in idx["excluded_files"] or p.name.startswith("."):
                continue
            if r not in seen:
                F.add("UNINDEXED_FILE", r)
    comp = C.read(gen_dir / "completion.json")
    if comp["index_sha256"] != C.filehash(gen_dir / "ARTIFACT_INDEX.json"):
        F.add("SEAL_BINDING", "completion.index_sha256")
    return _result(F)
