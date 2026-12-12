from __future__ import annotations

import math

import numpy as np
import pandas as pd

from scipy.special import expit

from ecg_smart_reciprocal.metrics import design_threshold

from . import common as C

LAMS = (0.0, 1e-05, 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0)
GTOL_RECHECK = 1e-8 + 1e-9
DTOL_RECHECK = 1e-12 + 1e-14
OBJ_RTOL = 1e-10
HELD_ATOL = 1e-12
LOGIT_ATOL = 1e-12


def sig(x):
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    e = np.exp(x[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def targets(y):
    y = np.asarray(y)
    n1, n0 = int(np.sum(y == 1)), int(np.sum(y == 0))
    return np.where(y == 1, (n1 + 1.0) / (n1 + 2.0), 1.0 / (n0 + 2.0))


def feats(df):
    z = df.z_base.to_numpy(np.float64)
    i = df.I_raw.to_numpy(np.float64)
    return np.stack([z - i, i], axis=1)


def xform(F, lam):
    mu = np.mean(F, axis=0)
    s = np.sqrt(np.mean(np.square(F - mu), axis=0))
    if lam > 0:
        s = np.where(s == 0, 1.0, s)
    return mu, s


def dmat(F, mu, s):
    return np.hstack([np.ones((F.shape[0], 1)), (F - mu) / s])


def penalized(X, T, th, lam):
    eta = X @ th
    n = X.shape[0]
    data = float(np.sum(np.logaddexp(0.0, eta) - T * eta))
    J = data + 0.5 * n * lam * float(th[1] ** 2 + th[2] ** 2)
    p = sig(eta)
    pen = np.array([0.0, th[1], th[2]]) * (n * lam)
    g = X.T @ (p - T) + pen
    H = (X * (p * (1.0 - p))[:, None]).T @ X + n * lam * np.diag([0.0, 1.0, 1.0])
    return J, data, g, H


def held(y, eta):
    p = np.clip(sig(eta), C.BCE_EPS, 1.0 - C.BCE_EPS)
    y = np.asarray(y, dtype=np.float64)
    return float(np.mean(-(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))))


def choose(means):
    m = min(means.values())
    ties = sorted(k for k, v in means.items() if v <= m + C.TIE_ATOL)
    return ties[-1], ties


class Checker:
    def __init__(self, env):
        self.env = env
        self.findings = []
        self.max = {"objective_rel": 0.0, "ginf": 0.0, "dec": 0.0, "held_abs": 0.0, "logit_abs": 0.0,
                    "prob_abs": 0.0, "raw_gap": 0.0}
        self.n = {"inner_checked": 0, "final_new_checked": 0, "final_reuse_checked": 0, "selections_checked": 0,
                  "exports_checked": 0, "panels_authenticated": 0, "contexts": 0, "aliases_checked": 0,
                  "partitions_rederived": 0, "attempt_dirs_scanned": 0}

    def bad(self, what, where):
        self.findings.append({"finding": what, "where": where})

    def panel(self, ref, ctx):
        p = self.env.resolve(ref["path"])
        if C.filehash(p) != ref["sha256"]:
            self.bad("panel hash mismatch", f"{ctx}:{ref['path']}")
            return None
        self.n["panels_authenticated"] += 1
        return pd.read_parquet(p)

    def fit_record(self, r, F, y, lam, where):
        T = targets(y)
        mu, s = xform(F, lam)
        if r["mean"] != mu.tolist() or r["scale"] != s.tolist():
            self.bad("transform differs from recomputation", where)
        if r["penalty"] != lam:
            self.bad("penalty differs", where)
        X = dmat(F, np.asarray(r["mean"]), np.asarray(r["scale"]))
        th = np.asarray(r["theta"], dtype=np.float64)
        J, data, g, H = penalized(X, T, th, lam)
        rel = abs(J - r["objective"]) / max(1.0, abs(J))
        self.max["objective_rel"] = max(self.max["objective_rel"], rel)
        if rel > OBJ_RTOL or abs(data - r["data_loss"]) / max(1.0, abs(data)) > OBJ_RTOL:
            self.bad("objective differs from independent recomputation", where)
        gi = float(np.max(np.abs(g)))
        try:
            dec = float(g @ np.linalg.solve(H, g)) / len(y)
            pd_ok = bool(np.all(np.linalg.eigvalsh(H) > 0))
        except np.linalg.LinAlgError:
            dec, pd_ok = math.inf, False
        self.max["ginf"] = max(self.max["ginf"], gi)
        self.max["dec"] = max(self.max["dec"], dec)
        if not (gi <= GTOL_RECHECK and dec <= DTOL_RECHECK and pd_ok):
            self.bad("independent convergence check failed", where)
        n = len(y)
        b0 = math.log(np.mean(T) / (1 - np.mean(T)))
        J0 = float(np.sum(np.logaddexp(0.0, b0) - T * b0))
        if J / n > J0 / n + 1e-10:
            self.bad("penalized optimum exceeds intercept-only objective", where)
        raw = np.concatenate([[th[0] - np.sum(th[1:] * np.asarray(r["mean"]) / np.asarray(r["scale"]))],
                              th[1:] / np.asarray(r["scale"])])
        gap = np.abs(X @ th - (raw[0] + F @ raw[1:]))
        self.max["raw_gap"] = max(self.max["raw_gap"], float(gap.max()))
        if not np.all(gap <= 1e-10 + 1e-12 * np.abs(X @ th)):
            self.bad("raw coefficients disagree", where)
        if lam == 0.0:
            sv = np.linalg.svd(X, compute_uv=False)
            if not sv.min() > 1e-12 * sv.max():
                self.bad("lambda-zero accepted with unsupported rank", where)
        return X, th

    def context(self, row, f1):
        env = self.env
        from .pipeline import ctx_dir, fit_dir, inner_tag
        ctx = row["context_id"]
        ent = f1["contexts"][ctx]
        self.n["contexts"] += 1
        means, folds = {lam: [] for lam in LAMS}, {}
        tp = self.panel({"path": row["train_inputs_path"], "sha256": row["train_inputs_sha256"]}, ctx)
        if tp is None:
            return
        lab = dict(zip(tp.row.to_numpy(np.int64).tolist(), tp.label.to_numpy(np.int64).tolist()))
        for j in range(3):
            nd = self.panel(row["panels"][f"nested_c{j}"], ctx)
            td = self.panel(row["panels"][f"tune_c{j}"], ctx)
            if nd is None or td is None:
                return
            if set(nd.row) & set(td.row) or len(nd) + len(td) != row["n_train"]:
                self.bad("nested and tuning panels do not partition T", f"{ctx}:c{j}")
            V = tp[tp.cal_fold == j]
            if set(td.row) != set(V.row) or set(nd.row) != set(tp.row) - set(V.row) or \
                    nd.row.duplicated().any() or td.row.duplicated().any():
                self.bad("panels differ from partition re-derived from training cal_fold", f"{ctx}:c{j}")
            if any(lab.get(int(r)) != int(l) for r, l in zip(nd.row, nd.label)) or \
                    any(lab.get(int(r)) != int(l) for r, l in zip(td.row, td.label)):
                self.bad("panel labels differ from keyed training labels", f"{ctx}:c{j}")
            m = td[["row", "z_base", "I_raw"]].merge(V[["row", "z_base", "I_raw"]], on="row", suffixes=("", "_t"))
            if len(m) != len(V) or not (np.array_equal(m.z_base.to_numpy(), m.z_base_t.to_numpy()) and
                                        np.array_equal(m.I_raw.to_numpy(), m.I_raw_t.to_numpy())):
                self.bad("tuning components differ from training-panel values", f"{ctx}:c{j}")
            self.n["partitions_rederived"] += 1
            F, y = feats(nd), nd.label.to_numpy(np.int64)
            Fv, yv = feats(td), td.label.to_numpy(np.int64)
            for lam in LAMS:
                tag = inner_tag(j, lam)
                e = ent["inner"].get(tag)
                d = fit_dir(env, ctx, tag)
                if e is None:
                    self.bad("inner identity missing from F1", f"{ctx}::{tag}")
                    means[lam].append(None)
                    continue
                if C.filehash(d / "completion.json") != e["completion_sha256"]:
                    self.bad("completion hash differs from F1", f"{ctx}::{tag}")
                if e["disposition"] != "ACCEPTED":
                    means[lam].append(None)
                    continue
                rp = d / f"attempt_{e['attempt']}" / "record.json"
                if C.filehash(rp) != e["record_sha256"]:
                    self.bad("record hash differs from F1", f"{ctx}::{tag}")
                    continue
                r = C.read(rp)
                if r.get("fit_panel_sha256") != row["panels"][f"nested_c{j}"]["sha256"]:
                    self.bad("inner record bound to wrong fitting panel", f"{ctx}::{tag}")
                X, th = self.fit_record(r, F, y, lam, f"{ctx}::{tag}")
                ev = dmat(Fv, np.asarray(r["mean"]), np.asarray(r["scale"])) @ th
                L = held(yv, ev)
                hl = C.read(d / "held_loss.json")
                if C.filehash(d / "held_loss.json") != e["held_loss_sha256"]:
                    self.bad("held loss hash differs from F1", f"{ctx}::{tag}")
                self.max["held_abs"] = max(self.max["held_abs"], abs(L - hl["held_bce"]))
                if abs(L - hl["held_bce"]) > HELD_ATOL:
                    self.bad("held BCE differs from independent recomputation", f"{ctx}::{tag}")
                means[lam].append(L)
                self.n["inner_checked"] += 1
        complete = all(len(v) == 3 and all(x is not None for x in v) for v in means.values())
        self.n["selections_checked"] += 1
        if not complete:
            if ent["selection_status"] != "BLOCKED_INCOMPLETE_GRID" or ent["disposition"] == "ACCEPTED":
                self.bad("incomplete grid not blocked", ctx)
            return
        chosen, ties = choose({lam: sum(v) / 3.0 for lam, v in means.items()})
        if ent["selected_lambda"] != chosen:
            self.bad(f"selected lambda {ent['selected_lambda']} differs from reconstruction {chosen}", ctx)
        sel = C.read(ctx_dir(env, ctx) / "selection.json")
        if sorted(sel["tie_set"]) != ties:
            self.bad("tie set differs from reconstruction", ctx)
        if ent.get("disposition") != "ACCEPTED":
            return
        t = self.panel({"path": row["train_inputs_path"], "sha256": row["train_inputs_sha256"]}, ctx)
        F, y = feats(t), t.label.to_numpy(np.int64)
        if len(t) != row["n_train"]:
            self.bad("final panel is not ordinary T", ctx)
        if ent["final_kind"] == "NEW_FIT":
            rp = env.resolve(ent["record_path"])
            if C.filehash(rp) != ent["record_sha256"]:
                self.bad("final record hash differs", ctx)
                return
            r = C.read(rp)
            if r.get("fit_panel_sha256") != row["train_inputs_sha256"]:
                self.bad("final head not fitted on ordinary T", ctx)
            X, th = self.fit_record(r, F, y, ent["selected_lambda"], f"{ctx}::final")
            self.n["final_new_checked"] += 1
        else:
            if ent["selected_lambda"] != 0.0:
                self.bad("reuse of v9 FREE_MI for positive lambda", ctx)
            rp = env.resolve(ent["record_path"])
            if C.filehash(rp) != ent["record_sha256"] or rp.parent.parent.name != "FREE_MI":
                self.bad("reused v9 record not authenticated FREE_MI", ctx)
                return
            r = {**C.read(rp), "penalty": 0.0, "data_loss": C.read(rp)["objective"]}
            X, th = self.fit_record(r, F, y, 0.0, f"{ctx}::reuse")
            self.n["final_reuse_checked"] += 1
        if [ent["mean"], ent["scale"], ent["theta"]] != [r["mean"], r["scale"], r["theta"]]:
            self.bad("F1 head parameters differ from record", ctx)
        p = expit(X @ th)
        cut, _, _ = design_threshold(y, p, 0.9)
        if repr(float(cut)) != ent["cutoff_repr"]:
            self.bad("cutoff differs from recomputation", ctx)

    def export(self, row, f1, ref):
        env = self.env
        ctx = row["context_id"]
        ent = f1["contexts"][ctx]
        pp = env.resolve(ref["prediction_path"])
        if C.filehash(pp) != ref["prediction_sha256"]:
            self.bad("prediction hash mismatch", ctx)
            return
        df = pd.read_parquet(pp)
        if list(df.columns) != C.PREDICTION_COLUMNS or [str(df[c].dtype) for c in df.columns[1:]] != \
                ["float64", "float64", "bool"]:
            self.bad("prediction schema", ctx)
            return
        side = C.read(env.resolve(ref["sidecar_path"]))
        if C.filehash(env.resolve(ref["sidecar_path"])) != ref["sidecar_sha256"]:
            self.bad("sidecar hash mismatch", ctx)
        if side["head_record_sha256"] != ent["record_sha256"] or side["cutoff_repr"] != ent["cutoff_repr"] or \
                side["selected_lambda"] != ent["selected_lambda"] or side["theta"] != ent["theta"]:
            self.bad("sidecar not bound to F1 head", ctx)
        ev = env.sources.evaluation(env.sources.info(ctx))
        if side["eval_source"]["sha256"] != ev["source"]["sha256"] or ref["eval_source_sha256"] != ev["source"]["sha256"]:
            self.bad("evaluation source hash differs", ctx)
        keys = df.row_key.astype(str).to_numpy()
        if len(keys) != row["n_eval"] or len(set(keys)) != len(keys) or not np.array_equal(keys, ev["keys"]):
            self.bad("prediction row keys differ from authenticated evaluation keys", ctx)
            return
        Fe = np.stack([ev["z_base"] - ev["I_raw"], ev["I_raw"]], axis=1)
        eta = dmat(Fe, np.asarray(ent["mean"]), np.asarray(ent["scale"])) @ np.asarray(ent["theta"])
        lg = df.logit.to_numpy()
        pr = df.probability.to_numpy()
        if not (np.isfinite(lg).all() and np.isfinite(pr).all()):
            self.bad("nonfinite exported values", ctx)
        dl = float(np.max(np.abs(lg - eta)))
        dp = float(np.max(np.abs(pr - sig(lg))))
        self.max["logit_abs"] = max(self.max["logit_abs"], dl)
        self.max["prob_abs"] = max(self.max["prob_abs"], dp)
        if dl > LOGIT_ATOL or dp > 1e-15:
            self.bad("exported logits/probabilities differ from coefficient application", ctx)
        if not np.array_equal(df.policy_positive.to_numpy(bool), pr >= float(ent["cutoff_repr"])):
            self.bad("policy flags differ", ctx)
        if ref["file_kind"] == "ALIAS":
            self.n["aliases_checked"] += 1
            if ent["final_kind"] != "REUSE_V9_FREE_MI" or pp.name != "FREE_MI.parquet":
                self.bad("alias for a non-reused head", ctx)
        self.n["exports_checked"] += 1


def verify(env, exports=True):
    from .pipeline import registry
    ck = Checker(env)
    f1p = env.p("freezes/F1.json")
    f0p = env.p("freezes/F0.json")
    if not (f0p.exists() and f1p.exists()):
        return {"pass": False, "findings": [{"finding": "F0/F1 missing"}]}
    f1 = C.read(f1p)
    if f1["F0_sha256"] != C.filehash(f0p):
        ck.bad("F1 does not bind current F0", "F1")
    ev = C.read_jsonl(env.p("events.jsonl"))
    t_f0 = next((e["t"] for e in ev if e["event"] == "F0_written"), None)
    t_f1 = next((e["t"] for e in ev if e["event"] == "F1_written"), None)
    starts = [e["t"] for e in ev if e["event"] == "attempt_start"]
    exp_starts = [e["t"] for e in ev if e["event"] == "export_attempt_start"]
    if t_f0 is None or t_f1 is None or (starts and min(starts) < t_f0) or (exp_starts and min(exp_starts) < t_f1):
        ck.bad("freeze ordering violated", "events")
    reg = registry(env)
    fits = env.p("private/fits")
    over, orphan, n_attempt_dirs = [], [], 0
    if fits.exists():
        for d in sorted(x for x in fits.glob("*/*") if x.is_dir()):
            att = sorted(x for x in d.glob("attempt_*") if x.is_dir())
            n_attempt_dirs += len(att)
            if len(att) > C.MAX_ATTEMPTS:
                over.append(str(d.relative_to(fits)))
            for a in att:
                if not ((a / "record.json").exists() or (a / "failure.json").exists() or (a / "interrupted.json").exists()):
                    orphan.append(str(a.relative_to(fits)))
            if att and not (d / "completion.json").exists():
                orphan.append(str(d.relative_to(fits)) + "/completion.json")
    for x in over:
        ck.bad("attempt ceiling exceeded", x)
    for x in orphan:
        ck.bad("attempt without terminal record", x)
    ck.n["attempt_dirs_scanned"] = n_attempt_dirs
    for row in reg:
        if row["context_id"] not in f1["contexts"]:
            ck.bad("context missing from F1", row["context_id"])
            continue
        if "inner" in f1["contexts"][row["context_id"]]:
            ck.context(row, f1)
    refs = {}
    if exports:
        rp = env.p("exports/prediction_references.csv")
        df = pd.read_csv(rp) if rp.exists() else pd.DataFrame()
        refs = {r["context_id"]: r for r in df.to_dict("records")}
        acc = {c for c, e in f1["contexts"].items() if e.get("disposition") == "ACCEPTED"}
        if set(refs) != acc:
            ck.bad("exported contexts differ from accepted F1 contexts", "exports")
        for row in reg:
            if row["context_id"] in refs and row["context_id"] in acc:
                ck.export(row, f1, refs[row["context_id"]])
    return {"pass": not ck.findings, "n_findings": len(ck.findings), "findings": ck.findings[:200],
            "coverage": ck.n, "max_observed": ck.max,
            "tolerances": {"gradient_recheck": GTOL_RECHECK, "decrement_recheck": DTOL_RECHECK,
                           "objective_rel": OBJ_RTOL, "held_bce_abs": HELD_ATOL, "logit_abs": LOGIT_ATOL},
            "independent": ["targets", "transform", "objective", "gradient", "hessian", "decrement", "raw coefficients",
                            "intercept bound", "held BCE", "selection and tie set", "coefficient application"],
            "shared_with_producer": ["source readers and historical authentication helpers", "design_threshold",
                                     "scipy expit for cutoff recomputation (cutoffs are observed probabilities)",
                                     "parquet/json IO"],
            "fits_performed": 0, "parent_inference": 0, "evaluation_labels_joined": False}
