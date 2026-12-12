#!/usr/bin/env python














from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = REPO / "artifacts/smart_interaction_attenuation/v5"
CFG = REPO / "configs/smart_interaction_attenuation_v5.json"
CFG_SHA = "8498b59f88fed0c0d4080033a30a0e2afae14bd402a4febe997e84928d6fd110"
REPEATS, FOLDS, HALVES = (2027, 2028, 2029), (0, 1, 2, 3, 4), (0, 1)
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
METRICS = ("pauc", "ap", "auroc", "bce", "brier")
FULL_ARMS = ("GLOBAL", "RAW_ZERO", "PURE_ZERO", "RAW_ADAPT", "PURE_ADAPT", "ADD_F", "HGB24_F", "HGB4_F")
HALF_ARMS = ("GLOBAL", "RAW_ZERO", "PURE_ZERO", "RAW_ADAPT", "PURE_ADAPT", "ADD_F", "HGB4_F")
GRAD_TOL = 1e-5



def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rd(p):
    return json.loads(Path(p).read_text())


def adigest(a) -> str:
    a = np.ascontiguousarray(np.asarray(a))
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def akey(a):
    return "alpha_" + repr(float(a)).replace(".", "p")


def pkey(basis, a):
    return "COMMON/alpha_1p0" if a == 1.0 else f"{basis}/{akey(a)}"


def pids():
    return ([f"full/r{r}/f{f}" for r in REPEATS for f in FOLDS] +
            [f"half/r{r}/f{f}/h{h}" for r in REPEATS for f in FOLDS for h in HALVES])


def expit(x):
    from scipy.special import expit as e
    return e(x)


def logit_clip(p):
    q = np.clip(np.asarray(p, float), 1e-15, 1 - 1e-15)
    return np.log(q / (1 - q))


def calibrate(p, c):
    return 1.0 / (1.0 + np.exp(c["a_"] * logit_clip(p) + c["b_"]))


def platt_objective(p, y, a, b):

    F = logit_clip(p)
    m = float(np.max(np.abs(F)))
    s = m if m >= 30 else 1.0
    Fs, A = F / s, a * s
    n1 = float(np.sum(y > 0))
    n0 = float(len(y) - n1)
    T = np.where(y > 0, (n1 + 1.0) / (n1 + 2.0), 1.0 / (n0 + 2.0))
    r = -(A * Fs + b)
    loss = float(np.sum(np.logaddexp(0.0, r) - T * r))
    g = np.where(r >= 0, 1.0 / (1.0 + np.exp(-r)), np.exp(r) / (1.0 + np.exp(r))) - T
    return loss, np.array([-g @ Fs, -g.sum()])


def sigmoid_stationarity(p, y, a, b) -> dict:
    loss, g = platt_objective(np.asarray(p), np.asarray(y), a, b)
    gi = float(np.max(np.abs(g)))
    return {"loss": loss, "grad_inf": gi, "ok": bool(np.isfinite(loss) and np.isfinite(g).all() and gi <= GRAD_TOL)}


def own_threshold(y, p, target=0.9):
    cuts = np.append(np.unique(p), np.nextafter(np.max(p), np.inf))
    neg = np.sort(p[y == 0])
    spec = np.searchsorted(neg, cuts, side="left") / neg.size
    i = int(np.flatnonzero(spec >= target)[0])
    return float(cuts[i])


def own_select(means: dict, tol=1e-12):
    mn = min(means.values())
    return min(a for a, v in means.items() if v <= mn + tol)


def own_auc(y, p):
    from scipy.stats import rankdata
    r = rankdata(p)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def own_roc(y, p):
    o = np.argsort(-p, kind="mergesort")
    ps, ys = p[o], y[o]
    distinct = np.r_[np.flatnonzero(np.diff(ps)), len(ps) - 1]
    tps = np.cumsum(ys)[distinct]
    fps = (1 + distinct) - tps
    tpr = np.r_[0, tps / tps[-1]]
    fpr = np.r_[0, fps / fps[-1]]
    return fpr, tpr, tps, fps


def own_pauc(y, p, max_fpr=0.1):
    fpr, tpr, _, _ = own_roc(y, p)
    stop = np.searchsorted(fpr, max_fpr, "right")
    xi = np.r_[fpr[:stop], max_fpr]
    yi = np.r_[tpr[:stop], np.interp(max_fpr, fpr[stop - 1:stop + 1], tpr[stop - 1:stop + 1])]
    pa = np.trapezoid(yi, xi)
    mn, mx = max_fpr ** 2 / 2, max_fpr
    return 0.5 * (1 + (pa - mn) / (mx - mn))


def own_ap(y, p):
    _, _, tps, fps = own_roc(y, p)
    prec = tps / (tps + fps)
    rec = tps / tps[-1]
    return float(np.sum(np.diff(np.r_[0, rec]) * prec))


def own_metrics(y, p):
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    q = np.clip(p, 1e-15, 1 - 1e-15)
    return {"pauc": own_pauc(y, p), "ap": own_ap(y, p), "auroc": own_auc(y, p),
            "bce": float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))), "brier": float(np.mean((p - y) ** 2))}


class Report:
    def __init__(self):
        self.rows = []

    def add(self, name, ok, artifact="", key="", observed=None, expected="", severity="error", coverage=""):
        self.rows.append({"check": name, "pass": bool(ok), "artifact": str(artifact), "key": str(key),
                          "observed": observed if isinstance(observed, (int, float, str, bool, type(None)))
                          else str(observed)[:300], "expected": expected, "severity": severity,
                          "coverage": coverage})
        return ok

    def failed(self):
        return [r for r in self.rows if not r["pass"]]



class Data:


    def __init__(self):
        cfg = rd(CFG)
        d = cfg["data"]
        man = rd(REPO / d["feature_manifest"])
        self.names = list(man["full_predictors"])
        f = pd.read_csv(REPO / d["derivation"], dtype=str, keep_default_na=False, na_filter=False)
        self.y = (f[d["label"]] == "1").to_numpy(np.int8)
        cols = []
        for c in self.names:
            s = f[c]
            miss = s == ""
            v = pd.to_numeric(s.where(~miss), errors="coerce")
            if (v.isna() & ~miss).any():
                raise ValueError(f"non-numeric token in {c}")
            cols.append(v.to_numpy(np.float64))
        self.X = np.column_stack(cols).astype(np.float64)
        self.n = len(self.y)
        g = pd.read_parquet(REPO / "artifacts/smart_reciprocal/v1/intake/private/groups.parquet").sort_values(
            "row_index")
        self.group = g.group.to_numpy()
        self.splits = pd.read_parquet(REPO / "artifacts/smart_reciprocal/v1/intake/private/splits.parquet")
        self.half = pd.read_parquet(REPO / "artifacts/smart_interactions/v1/intake/private/half_assignments.parquet")

    def sets(self, pid):
        parts = pid.split("/")
        r, f = int(parts[1][1:]), int(parts[2][1:])
        s = self.splits[(self.splits.repeat == r) & (self.splits.fold == f)]
        ev = np.sort(s.loc[s.outer_role == "outer_eval", "row_index"].to_numpy())
        if parts[0] == "full":
            tr = s[s.outer_role == "train"]
            rows = np.sort(tr.row_index.to_numpy())
            fold = dict(zip(tr.row_index.to_numpy(), tr.cal_research_fold.to_numpy()))
        else:
            h = int(parts[3][1:])
            sub = self.half[(self.half.repeat == r) & (self.half.fold == f) & (self.half.half == h)]
            rows = np.sort(sub.row_index.to_numpy())
            fold = dict(zip(sub.row_index.to_numpy(), sub.cal_fold.to_numpy()))
        return rows.astype(np.int64), np.array([fold[x] for x in rows]), ev.astype(np.int64)



def own_sidecar(model):
    out = {}
    for ti, t in enumerate(model.term_features_):
        if len(t) != 2:
            continue
        H = np.asarray(model.term_scores_[ti], float)
        W = np.asarray(model.bin_weights_[ti], float)
        tot = W.sum()
        rs, cs = W.sum(1), W.sum(0)
        A, B = rs > 0, cs > 0
        u, v = rs[A] / tot, cs[B] / tot
        Ha = H[A][:, B]
        Pa = Ha - np.outer(Ha @ v, np.ones(len(v))) - np.outer(np.ones(len(u)), u @ Ha) + u @ Ha @ v
        P = np.zeros_like(H)
        P[np.outer(A, B)] = Pa.ravel()
        out[ti] = {"P": P, "A": A, "B": B, "H": H, "W": W,
                   "bound": 1e-10 * (1 + float(np.max(np.abs(Ha)))) if Ha.size else 1e-10}
    return out


def native_bin_indexes(model, X):
    from interpret.glassbox._ebm._bin import eval_terms
    from interpret.utils._clean_x import preclean_X
    X1, n = preclean_X(X, model.feature_names_in_, model.feature_types_in_)
    return list(eval_terms(X1, n, model.feature_names_in_, model.feature_types_in_, model.bins_,
                           model.term_features_))


def own_components(model, side, X):
    idx = native_bin_indexes(model, X)
    z = np.asarray(model.decision_function(X), float)
    icpt = float(np.asarray(model.intercept_).reshape(-1)[0])
    terms = np.column_stack([np.asarray(model.term_scores_[i])[idx[i]] for i in range(len(idx))])
    pr = [ti for ti in side]
    i_raw = terms[:, pr].sum(1)
    i_pure = np.sum([side[ti]["P"][idx[ti]] for ti in pr], axis=0) if pr else np.zeros(len(z))
    off = np.zeros(len(z), bool)
    for ti in pr:
        a, b = idx[ti]
        off |= ~(side[ti]["A"][a] & side[ti]["B"][b])
    return {"z": z, "recon": float(np.max(np.abs(icpt + terms.sum(1) - z))), "I_raw": i_raw, "I_pure": i_pure,
            "off": off}



def check_f0(root, rep: Report):
    f0p = root / "freezes/F0.json"
    if not rep.add("f0_present", f0p.exists(), f0p):
        return None
    f0 = rd(f0p)
    exp = json.loads(json.dumps(f0["identity"]))
    for am in sorted((root / "freezes").glob("F0_AMENDMENT_*.json")):
        a = rd(am)
        for f, ch in a["changed_sources"].items():
            rep.add("f0_amendment_chain", exp["sources"].get(f) == ch["from"], am.name, f)
            exp["sources"][f] = ch["to"]
    bad = [f for f, h in {**exp["sources"], **exp["configs"], **exp["data_inputs"]}.items()
           if not (REPO / f).exists() or sha(REPO / f) != h]
    rep.add("f0_current", not bad, "freezes/F0.json", observed=bad[:5], expected="no mismatches")
    rep.add("f0_config_hash", exp["config_sha256"] == CFG_SHA == sha(CFG))
    rep.add("f0_external_closed", exp["external_access"] is False)
    return f0


def expected_inventory():
    clones = [f"{p}/calibration/c{j}" for p in pids() for j in range(3)]
    keys = [pkey(b, a) for b in ("RAW", "PURE") for a in ALPHAS[:-1]] + ["COMMON/alpha_1p0"]
    sig = [f"{p}/{k}/sig/{s}" for p in pids() for k in keys for s in ("meta0", "meta1", "meta2", "final")]
    cells = [(p, a) for p in pids() for a in (FULL_ARMS if p.startswith("full") else HALF_ARMS)]
    return clones, keys, sig, cells


def check_inventory(root, rep: Report):
    clones, keys, sig, cells = expected_inventory()
    rep.add("expected_counts", (len(pids()), len(clones), len(sig), len(cells), len(pids()) * len(keys)) ==
            (45, 135, 1620, 330, 405), observed=(len(pids()), len(clones), len(sig), len(cells)))
    g = rd(root / "intake/expected_graph.json")
    rep.add("producer_graph_matches_independent", sorted(g["clones"]) == sorted(clones) and
            sorted(g["sigmoids"]) == sorted(sig) and len(g["arm_cells"]) == 330, "intake/expected_graph.json")
    inv = [json.loads(x) for x in (root / "intake/source_parent_inventory.jsonl").read_text().splitlines()]
    rep.add("parent_inventory_45", sorted(r["parent_id"] for r in inv) == sorted(pids()) and
            all(r["status"] == "authenticated" for r in inv))
    for r in inv:
        ok = sha(REPO / r["model_path"]) == r["model_sha256"] and sha(REPO / r["completion_path"]) == \
            r["completion_sha256"]
        comp = rd(REPO / r["completion_path"])
        ok = ok and comp["files"]["model.joblib"] == r["model_sha256"] and \
            str(Path(r["completion_path"]).parent / comp["attempt"]) == r["attempt_path"]
        if r["family"] == "full":
            al = rd(REPO / r["alias_path"])
            ok = ok and al["aliased_completion_sha256"] == r["completion_sha256"] and \
                f"artifacts/smart_capacity_alignment/v3/{al['aliased_completion']}" == r["completion_path"] and \
                al["alias"] == "NAT_F_ADAPT" and (al["repeat"], al["fold"]) == (r["repeat"], r["fold"])
            res = rd(REPO / r["result_path"])
            ok = ok and r["recipe"] == {"kind": "ebm", "k": res["spec"]["k"], "bins": res["spec"]["interaction_bins"],
                                        "max_bins": res["selected_params"]["max_bins"],
                                        "reg_lambda": res["selected_params"]["reg_lambda"]}
        else:
            ok = ok and r["recipe"] == {"kind": "ebm", "bins": 16, "max_bins": 128, "reg_lambda": 1.0, "k": 50} and \
                f"STAB_NATIVE50_F/r{r['repeat']}/f{r['fold']}/h{r['half']}/" in r["completion_path"]
        rep.add("parent_authentication", ok, r["completion_path"], r["parent_id"])
    ctl = [json.loads(x) for x in (root / "intake/control_inventory.jsonl").read_text().splitlines()]
    need = {(f"full/r{r}/f{f}", a) for r in REPEATS for f in FOLDS for a in ("ADD_F", "HGB24_F", "HGB4_F")} | \
           {(f"half/r{r}/f{f}/h{h}", a) for r in REPEATS for f in FOLDS for h in HALVES for a in ("ADD_F", "HGB4_F")}
    got = {(c["context"], c["arm"]) for c in ctl if c["status"] == "authenticated"}
    rep.add("control_inventory_complete", got == need, observed=len(got), expected="105")
    for c in ctl:
        rep.add("control_predictions_hash", sha(REPO / c["predictions_path"]) == c["predictions_sha256"],
                c["predictions_path"])
        if c["arm"] == "HGB4_F" and c["context"].startswith("full"):
            b = rd(REPO / "artifacts/smart_capacity_alignment/v3/bridge/historical_controls.json")
            r_, f_ = int(c["context"].split("/")[1][1:]), int(c["context"].split("/")[2][1:])
            e = [x for x in b["controls"] if x.get("label") == "V1_F_HGB_NATIVE" and x["repeat"] == r_ and
                 x["fold"] == f_]
            rep.add("hgb4_bridge_binding", len(e) == 1 and e[0]["predictions_sha256"] == c["predictions_sha256"] and
                    sha(REPO / e[0]["result_path"]) == e[0]["result_sha256"], c["context"])
    return inv, ctl


def check_ledger(root, rep: Report):
    clones, _, sig, _ = expected_inventory()
    ev = [json.loads(x) for x in (root / "fit_events.jsonl").read_text().splitlines() if x.strip()]
    for kind, ids in (("ebm", clones), ("sigmoid", sig)):
        st = [e for e in ev if e["kind"] == kind and e["event"] == "start"]
        term = [e for e in ev if e["kind"] == kind and e["event"] in ("complete", "failed")]
        per = {}
        for e in st:
            per[e["identity"]] = per.get(e["identity"], 0) + 1
        rep.add(f"ledger_{kind}_allowlist", set(per) <= set(ids), observed=len(set(per) - set(ids)))
        rep.add(f"ledger_{kind}_max_two", max(per.values()) <= 2, observed=max(per.values()))
        rep.add(f"ledger_{kind}_complete", {e["identity"] for e in term if e["event"] == "complete"} == set(ids),
                observed=len({e["identity"] for e in term if e["event"] == "complete"}))
        rep.add(f"ledger_{kind}_terminal_consistency", sorted(e["attempt_id"] for e in st) ==
                sorted(e["attempt_id"] for e in term), observed=(len(st), len(term)))
        cap = 270 if kind == "ebm" else 3240
        rep.add(f"ledger_{kind}_cap", len(st) <= cap, observed=len(st))
    c = rd(root / "ledger_counters.json")
    rep.add("ledger_counter", c["ebm"]["started"] == sum(e["kind"] == "ebm" and e["event"] == "start" for e in ev)
            and c["sigmoid"]["started"] == sum(e["kind"] == "sigmoid" and e["event"] == "start" for e in ev))
    return ev


def check_parent(root, data: Data, rec, ctl_by, rep: Report, deep=True):
    import joblib
    pid = rec["parent_id"]
    rows, folds, ev = data.sets(pid)
    pdir = root / "private/parents" / pid
    fz, er = rd(pdir / "parent_freeze.json"), rd(pdir / "evaluation_receipt.json")
    rep.add("parent_freeze_binding", er["parent_freeze_sha256"] == sha(pdir / "parent_freeze.json") and
            fz["created_utc"] <= er["completed_utc"], pid)
    for f, k in (("profile_predictions.parquet", "profile_predictions_sha256"),
                 ("eval_components.parquet", "eval_components_sha256"), ("eval_labels.parquet", "eval_labels_sha256"),
                 ("support_mask.parquet", "support_mask_sha256")):
        rep.add("evaluation_receipt_binding", sha(pdir / f) == er[k], pid, f)
    rep.add("freeze_binds_sidecar", sha(pdir / "parent_sidecar.npz") == fz["parent_sidecar_npz_sha256"] and
            sha(pdir / "component_oof.parquet") == fz["component_oof_sha256"], pid)
    oof = pd.read_parquet(pdir / "component_oof.parquet")
    lab = pd.read_parquet(pdir / "oof_labels.parquet")
    rep.add("oof_membership", np.array_equal(oof.row_index.to_numpy(), rows) and
            np.array_equal(oof.cal_fold.to_numpy(), folds) and np.array_equal(lab.label.to_numpy(), data.y[rows]),
            pid, coverage="all OOF rows")
    man = {m["parent_id"]: m for m in rd(root / "intake/input_manifest.json")["parents"]}[pid]
    rep.add("own_matrix_matches_input_manifest", adigest(data.X[rows]) == man["train_matrix_digest"] and
            adigest(rows) == man["train_rows_digest"] and adigest(ev) == man["eval_rows_digest"], pid)
    rep.add("oof_alignment_digest",adigest(np.stack([oof.row_index.to_numpy(np.int64),
                                                      oof.cal_fold.to_numpy(np.int64)])) ==
            fz["oof_alignment_digest"], pid)
    src = pd.read_parquet(REPO / rec["oof_path"]).sort_values("row_index")
    rep.add("raw_oof_bridge", float(np.max(np.abs(src.raw_oof.to_numpy() - oof.p_native.to_numpy()))) <= 1e-10,
            pid, observed=float(np.max(np.abs(src.raw_oof.to_numpy() - oof.p_native.to_numpy()))),
            coverage="all OOF rows")
    y = data.y[rows].astype(int)

    if deep:
        for j in range(3):
            cdir = root / "private/clones" / pid / f"c{j}"
            comp = rd(cdir / "completion.json")
            d = cdir / comp["attempt"]
            okh = all(sha(d / f) == h for f, h in comp["files"].items())
            m = joblib.load(d / "model.joblib")
            held = rows[folds == j]
            X = data.X[held]
            side = own_sidecar(m)
            oc = own_components(m, side, X)
            st = oof[oof.cal_fold == j]
            saved = np.load(d / "sidecar.npz")
            sd_ok = all(np.max(np.abs(saved[f"P_{ti}"] - side[ti]["P"])) <= side[ti]["bound"] and
                        np.array_equal(saved[f"W_{ti}"], side[ti]["W"]) and np.all(saved[f"P_{ti}"][~np.outer(
                            side[ti]["A"], side[ti]["B"])] == 0) for ti in side)
            tot = {float(np.asarray(w).sum()) for w in m.bin_weights_}
            rep.add("clone_payload_hashes", okh, d, pid)
            rep.add("clone_weights_fit_rows_only", tot == {float(len(rows) - len(held))}, d, observed=sorted(tot))
            rep.add("clone_sidecar_recomputed", sd_ok, d)
            rep.add("clone_components_recomputed",
                    np.array_equal(st.row_index.to_numpy(), held) and np.array_equal(st.z_base.to_numpy(), oc["z"]) and
                    np.max(np.abs(st.I_raw.to_numpy() - oc["I_raw"])) <= 1e-12 and
                    np.max(np.abs(st.I_pure.to_numpy() - oc["I_pure"])) <= 1e-12 and
                    np.array_equal(st.off_support_any.to_numpy(), oc["off"]) and oc["recon"] <= 1e-9, d,
                    coverage="all held rows")
            rep.add("clone_native_probability", np.array_equal(st.p_native.to_numpy(),
                                                                np.asarray(m.predict_proba(X)[:, 1], float)), d)
            if list(m.classes_) != [0, 1] or m.link_ != "logit":
                rep.add("clone_binary_logit", False, d)

    pm = joblib.load(REPO / rec["model_path"])
    side = own_sidecar(pm)
    saved = np.load(pdir / "parent_sidecar.npz")
    rep.add("sidecar_recomputed", all(np.max(np.abs(saved[f"P_{ti}"] - side[ti]["P"])) <= side[ti]["bound"] and
                                      np.array_equal(saved[f"W_{ti}"], side[ti]["W"]) for ti in side), pid)
    rep.add("sidecar_zero_extension", all(np.all(saved[f"P_{ti}"][~np.outer(side[ti]["A"], side[ti]["B"])] == 0)
                                          for ti in side), pid)
    evc = pd.read_parquet(pdir / "eval_components.parquet")
    elab = pd.read_parquet(pdir / "eval_labels.parquet")
    mask = pd.read_parquet(pdir / "support_mask.parquet")
    rep.add("eval_rows_membership", np.array_equal(evc.row_index.to_numpy(), ev) and
            np.array_equal(elab.row_index.to_numpy(), ev) and np.array_equal(elab.label.to_numpy(), data.y[ev]) and
            not (set(ev.tolist()) & set(rows.tolist())) and
            not (set(data.group[ev].tolist()) & set(data.group[rows].tolist())), pid, coverage="all eval rows")
    oc = own_components(pm, side, data.X[ev])
    rep.add("eval_components_recomputed", np.array_equal(evc.z_base.to_numpy(), oc["z"]) and
            np.max(np.abs(evc.I_raw.to_numpy() - oc["I_raw"])) <= 1e-12 and
            np.max(np.abs(evc.I_pure.to_numpy() - oc["I_pure"])) <= 1e-12 and oc["recon"] <= 1e-9, pid)
    rep.add("support_mask_recomputed", np.array_equal(mask.off_support_any.to_numpy(), oc["off"]), pid)
    pred = pd.read_parquet(pdir / "profile_predictions.parquet")
    yev = data.y[ev].astype(int)

    means = {"RAW": {}, "PURE": {}}
    for k, pr in fz["profiles"].items():
        basis = "RAW" if pr["basis"] == "COMMON" else pr["basis"]
        a = pr["alpha"]
        comp_oof = oof.I_raw.to_numpy() if basis == "RAW" else oof.I_pure.to_numpy()
        raw = expit(oof.z_base.to_numpy() if a == 1.0 else oof.z_base.to_numpy() + (a - 1.0) * comp_oof)
        fb = []
        for jj in range(3):
            c = pr["sigmoids"][f"meta{jj}"]["calibrator"]
            fit_m = folds != jj
            stn = sigmoid_stationarity(raw[fit_m], y[fit_m], c["a_"], c["b_"])
            rep.add("sigmoid_stationarity", stn["ok"], pid, f"{k}/meta{jj}", observed=stn["grad_inf"],
                    expected=f"<= {GRAD_TOL}")
            q = np.clip(calibrate(raw[folds == jj], c), 1e-15, 1 - 1e-15)
            yy = y[folds == jj]
            fb.append(float(-np.mean(yy * np.log(q) + (1 - yy) * np.log(1 - q))))
        rep.add("meta_bce_recomputed", np.max(np.abs(np.array(fb) - np.array(pr["meta_fold_bce"]))) <= 1e-12, pid, k)
        c = pr["sigmoids"]["final"]["calibrator"]
        stn = sigmoid_stationarity(raw, y, c["a_"], c["b_"])
        rep.add("sigmoid_stationarity", stn["ok"], pid, f"{k}/final", observed=stn["grad_inf"])
        cal_oof = calibrate(raw, c)
        from ecg_smart_interactions.estimators import apply_sigmoid as _prod_apply
        prod = _prod_apply(c, raw)[0]
        rep.add("calibration_application", float(np.max(np.abs(cal_oof - prod))) <= 1e-12, pid, k,
                observed=float(np.max(np.abs(cal_oof - prod))))
        rep.add("cutoff_recomputed", own_threshold(y, prod) == pr["cutoff"], pid, k)
        for b in ("RAW", "PURE"):
            if k == "COMMON/alpha_1p0" or k.startswith(b):
                means[b][a] = float(np.mean(pr["meta_fold_bce"]))
        cmp_ev = evc.I_raw.to_numpy() if basis == "RAW" else evc.I_pure.to_numpy()
        rawe = expit(evc.z_base.to_numpy() if a == 1.0 else evc.z_base.to_numpy() + (a - 1.0) * cmp_ev)
        p = pred[pred.profile_key == k]
        cale = _prod_apply(c, rawe)[0]
        rep.add("profile_predictions_recomputed", np.array_equal(p.row_index.to_numpy(), ev) and
                np.array_equal(p.raw.to_numpy(), rawe) and np.array_equal(p.calibrated.to_numpy(), cale), pid, k,
                coverage="all eval rows")
        rep.add("policy_recomputed", np.array_equal(p.policy_positive.to_numpy(), cale >= pr["cutoff"]), pid, k)
    for b in ("RAW", "PURE"):
        rep.add("selection_recomputed", own_select(means[b]) == fz["selection"][b]["selected_alpha"], pid, b,
                observed=fz["selection"][b]["selected_alpha"])
    rep.add("nine_profiles", sorted(fz["profiles"]) == sorted(expected_inventory()[1]), pid)
    return {"pid": pid, "y": yev, "pred": pred, "fz": fz}


def check_tables(root, data, parent_cache, ctl, rep: Report):
    t = root / "tables"
    am = pd.read_csv(t / "arm_metrics.csv")
    pm = pd.read_csv(t / "profile_metrics.csv")
    alias = pd.read_csv(t / "arm_alias.csv")
    _, keys, _, cells = expected_inventory()
    have = set(zip(am.context, am.arm))
    rep.add("arm_metrics_complete", have == set(cells) and len(am) == 3300, "tables/arm_metrics.csv",
            observed=len(have))
    rep.add("profile_metrics_complete", len(pm) == 4050 and set(zip(pm.context, pm.profile_key)) ==
            {(p, k) for p in pids() for k in keys}, "tables/profile_metrics.csv", observed=len(pm))
    ctl_by = {(c["context"], c["arm"]): c for c in ctl}
    worst = 0.0
    checked = 0
    for pid, pc in parent_cache.items():
        fz = pc["fz"]
        sel = {"GLOBAL": "COMMON/alpha_1p0", "RAW_ZERO": "RAW/alpha_0p0", "PURE_ZERO": "PURE/alpha_0p0",
               "RAW_ADAPT": pkey("RAW", fz["selection"]["RAW"]["selected_alpha"]),
               "PURE_ADAPT": pkey("PURE", fz["selection"]["PURE"]["selected_alpha"])}
        for arm in (FULL_ARMS if pid.startswith("full") else HALF_ARMS):
            arow = alias[(alias.context == pid) & (alias.arm == arm)]
            if arm in sel:
                rep.add("arm_alias", len(arow) == 1 and arow.profile_key.iloc[0] == sel[arm], pid, arm)
                p = pc["pred"][pc["pred"].profile_key == sel[arm]]
            else:
                c = ctl_by[(pid, arm)]
                rep.add("arm_alias", len(arow) == 1 and arow.target.iloc[0] == c["predictions_path"], pid, arm)
                p = pd.read_parquet(REPO / c["predictions_path"])
            for view in ("raw", "calibrated"):
                mine = own_metrics(pc["y"], p[view].to_numpy())
                for m in METRICS:
                    v = am[(am.context == pid) & (am.arm == arm) & (am.view == view) & (am.metric == m)].value
                    d = abs(float(v.iloc[0]) - mine[m]) if len(v) == 1 else np.inf
                    worst = max(worst, d)
                    checked += 1
                    rep.add("arm_metric_recomputed", d <= 1e-12, pid, f"{arm}/{view}/{m}", observed=d) if d > 1e-12 \
                        else None
        for k in keys:
            p = pc["pred"][pc["pred"].profile_key == k]
            for view in ("raw", "calibrated"):
                mine = own_metrics(pc["y"], p[view].to_numpy())
                for m in METRICS:
                    v = pm[(pm.context == pid) & (pm.profile_key == k) & (pm.view == view) & (pm.metric == m)].value
                    d = abs(float(v.iloc[0]) - mine[m]) if len(v) == 1 else np.inf
                    worst = max(worst, d)
                    checked += 1
                    if d > 1e-12:
                        rep.add("profile_metric_recomputed", False, pid, f"{k}/{view}/{m}", observed=d)
    rep.add("metrics_recomputed_all", worst <= 1e-12, observed=worst, expected="<= 1e-12",
            coverage=f"{checked} metric values from all evaluation rows")

    pol = pd.read_csv(t / "policy_counts.csv")
    bad = 0
    for pid, pc in parent_cache.items():
        for arm in (FULL_ARMS if pid.startswith("full") else HALF_ARMS):
            row = pol[(pol.context == pid) & (pol.arm == arm)]
            a = alias[(alias.context == pid) & (alias.arm == arm)].iloc[0]
            if isinstance(a.profile_key, str):
                p = pc["pred"][pc["pred"].profile_key == a.profile_key]
                flag = p.policy_positive.to_numpy()
            else:
                flag = pd.read_parquet(REPO / a.target).policy_positive.to_numpy()
            y = pc["y"]
            tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
            tn, fn = int((~flag & (y == 0)).sum()), int((~flag & (y == 1)).sum())
            r = row.iloc[0]
            ok = (r.tp, r.fp, r.tn, r.fn) == (tp, fp, tn, fn)
            ok &= (pd.isna(r.ppv) and tp + fp == 0) or abs(r.ppv - tp / (tp + fp)) <= 1e-15
            bad += not ok
    rep.add("policy_counts_recomputed", bad == 0, "tables/policy_counts.csv", observed=bad)
    return am


def own_contrasts(am, family, a, b, view, metric):
    am = am[(am.family == family) & (am.population == "all") & (am.view == view) & (am.metric == metric)]
    A = am[am.arm == a].set_index("context").value
    B = am[am.arm == b].set_index("context").value
    reps = []
    for r in REPEATS:
        fm = []
        for f in FOLDS:
            ctx = [f"full/r{r}/f{f}"] if family == "full" else [f"half/r{r}/f{f}/h{h}" for h in HALVES]
            fm.append(np.mean([A[c] - B[c] for c in ctx]))
        reps.append(float(np.mean(fm)))
    return reps, float(np.mean(reps))


def check_contrasts_routing(root, am, rep: Report):
    con = pd.read_csv(root / "tables/contrasts.csv")
    worst = 0.0
    pairs = [("PURE_ADAPT", "GLOBAL"), ("RAW_ADAPT", "GLOBAL"), ("PURE_ADAPT", "RAW_ADAPT"), ("PURE_ZERO", "GLOBAL"),
             ("RAW_ZERO", "GLOBAL"), ("PURE_ADAPT", "PURE_ZERO"), ("RAW_ADAPT", "RAW_ZERO"), ("PURE_ADAPT", "ADD_F"),
             ("PURE_ADAPT", "HGB24_F"), ("PURE_ADAPT", "HGB4_F")]
    n = 0
    for fam in ("full", "half"):
        for a, b in pairs:
            if fam == "half" and "HGB24_F" in (a, b):
                continue
            for view in ("raw", "calibrated"):
                for m in METRICS:
                    reps, ov = own_contrasts(am, fam, a, b, view, m)
                    q = con[(con.family == fam) & (con.a == a) & (con.b == b) & (con.view == view) &
                            (con.metric == m)]
                    o = q[q.level == "overall"]["diff"]
                    rr = [q[(q.level == "repeat") & (q.repeat == r)]["diff"] for r in REPEATS]
                    d = max([abs(float(o.iloc[0]) - ov)] + [abs(float(x.iloc[0]) - y) for x, y in zip(rr, reps)])
                    worst = max(worst, d)
                    n += 1
    rep.add("contrasts_recomputed", worst <= 1e-12, "tables/contrasts.csv", observed=worst, coverage=f"{n} pairs")
    cfg = rd(CFG)["routing"]
    r = rd(root / "tables/routing.json")
    reps_b, ov_b = own_contrasts(am, "full", "PURE_ADAPT", "GLOBAL", "calibrated", "bce")
    reps_p, ov_p = own_contrasts(am, "full", "PURE_ADAPT", "GLOBAL", "calibrated", "pauc")
    reps_a, ov_a = own_contrasts(am, "full", "PURE_ADAPT", "GLOBAL", "calibrated", "ap")
    g = am[(am.family == "full") & (am.population == "all") & (am.view == "calibrated") & (am.metric == "bce") &
           (am.arm == "GLOBAL")]
    gm = float(np.mean([g[g.repeat == x].value.mean() for x in REPEATS]))
    rel = -ov_b / gm
    pr, ad = cfg["promising"], cfg["adverse_any"]
    if (-rel) >= ad["relative_bce_increase_min"] or ov_p < ad["mean_pauc_difference_strictly_below"] or \
            ov_a < ad["mean_ap_difference_strictly_below"]:
        route = "ADVERSE_DEV_TRADEOFF"
    elif rel >= pr["relative_bce_reduction_min"] and all(x < 0 for x in reps_b) and \
            ov_p >= pr["mean_pauc_difference_min"] and ov_a >= pr["mean_ap_difference_min"] and \
            all(x >= pr["each_repeat_pauc_difference_min"] for x in reps_p) and \
            all(x >= pr["each_repeat_ap_difference_min"] for x in reps_a):
        route = "PROMISING_DEV_SIGNAL"
    else:
        route = "WEAK_OR_MIXED_DEV_SIGNAL"
    rep.add("routing_recomputed", r["route"] == route and abs(r["inputs"]["relative_bce_reduction"] - rel) <= 1e-12,
            "tables/routing.json", observed=r["route"], expected=route)


def check_half_agreement(root, parent_cache, rep: Report):
    from scipy.stats import spearmanr
    ha = pd.read_csv(root / "tables/half_agreement.csv")
    alias = pd.read_csv(root / "tables/arm_alias.csv")
    worst = 0.0
    for r in REPEATS:
        for f in FOLDS:
            for arm in HALF_ARMS:
                vals = []
                for h in HALVES:
                    pid = f"half/r{r}/f{f}/h{h}"
                    a = alias[(alias.context == pid) & (alias.arm == arm)].iloc[0]
                    if isinstance(a.profile_key, str):
                        p = parent_cache[pid]["pred"]
                        p = p[p.profile_key == a.profile_key]
                    else:
                        p = pd.read_parquet(REPO / a.target)
                    vals.append(p)
                row = ha[(ha.repeat == r) & (ha.fold == f) & (ha.arm == arm)].iloc[0]
                s = float(spearmanr(vals[0].calibrated, vals[1].calibrated).statistic)
                mad = float(np.mean(np.abs(vals[0].calibrated.to_numpy() - vals[1].calibrated.to_numpy())))
                pa = float(np.mean(vals[0].policy_positive.to_numpy() == vals[1].policy_positive.to_numpy()))
                worst = max(worst, abs(s - row.spearman_calibrated), abs(mad - row.mean_abs_diff_calibrated),
                            abs(pa - row.policy_agreement))
    rep.add("half_agreement_recomputed", worst <= 1e-12 and len(ha) == 105, "tables/half_agreement.csv",
            observed=worst)


def check_privacy(rep: Report):
    tr = REPO / "docs/results/smart_interaction_attenuation_v5"
    bad = []
    if tr.exists():
        for p in tr.rglob("*"):
            if p.suffix in (".parquet", ".joblib", ".npz"):
                bad.append(str(p))
            if p.suffix == ".csv":
                cols = pd.read_csv(p, nrows=0).columns
                if "row_index" in cols or "label" in cols:
                    bad.append(str(p))
    rep.add("tracked_privacy", not bad, observed=bad[:3], expected="no row-level tracked files")


def check_package(root, rep: Report):
    idxp = root / "ARTIFACT_INDEX.json"
    f2p = root / "freezes/F2.json"
    if not rep.add("artifact_index_present", idxp.exists() and f2p.exists()):
        return
    idx = rd(idxp)
    f2 = rd(f2p)
    paths = {e["path"] for e in idx["artifacts"]}
    missing = [e["path"] for e in idx["artifacts"] if not (root / e["path"]).exists() or
               sha(root / e["path"]) != e["sha256"]]
    rep.add("artifact_index", not missing, observed=missing[:3], expected="all indexed payloads present+hash")
    sci = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix in (".parquet", ".joblib", ".npz", ".csv") and \
                str(p.relative_to(root)) not in paths and "corruption" not in str(p):
            sci.append(str(p.relative_to(root)))
    rep.add("artifact_index_unindexed", not sci, observed=sci[:3], expected="no unindexed scientific payload")
    excluded = {"ARTIFACT_INDEX.json", "freezes/F2.json", "completion.json", "CODEX_RETURN.md",
                "verification/final_packaging_check.json"}
    rep.add("closure_acyclic", not (paths & excluded) and f2["artifact_index_sha256"] == sha(idxp) and
            all("F2.json" not in e["path"] for e in idx["artifacts"]), observed=sorted(paths & excluded))
    rep.add("f2_binds_f0", f2["f0_sha256"] == sha(root / "freezes/F0.json"))



def run(root, stage, parents_subset=None, quiet=False):
    t0 = time.time()
    rep = Report()
    check_f0(root, rep)
    inv, ctl = check_inventory(root, rep)
    if stage in ("science", "package"):
        check_ledger(root, rep)
        data = Data()
        man = rd(root / "intake/input_manifest.json")
        rep.add("feature_order", man["feature_digest"] == hashlib.sha256(json.dumps(
            {"input": "F", "names": data.names}, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
            "intake/input_manifest.json")
        recs = {r["parent_id"]: r for r in inv}
        cache = {}
        for pid in pids():
            deep = parents_subset is None or pid in parents_subset
            if parents_subset is not None and pid not in parents_subset:
                continue
            cache[pid] = check_parent(root, data, recs[pid], None, rep, deep=deep)
        if parents_subset is None:
            am = check_tables(root, data, cache, ctl, rep)
            check_contrasts_routing(root, am, rep)
            check_half_agreement(root, cache, rep)
        else:
            am = pd.read_csv(root / "tables/arm_metrics.csv")
            _, _, _, cells = expected_inventory()
            rep.add("arm_metrics_complete", set(zip(am.context, am.arm)) == set(cells) and len(am) == 3300)
            alias = pd.read_csv(root / "tables/arm_alias.csv")
            for pid, pc in cache.items():
                for arm in ("GLOBAL",):
                    a = alias[(alias.context == pid) & (alias.arm == arm)]
                    rep.add("arm_alias", len(a) == 1 and a.profile_key.iloc[0] == "COMMON/alpha_1p0", pid, arm)
        check_privacy(rep)
    if stage == "package":
        check_package(root, rep)
    out = {"stage": stage, "root": str(root), "seconds": time.time() - t0, "n_checks": len(rep.rows),
           "n_failed": len(rep.failed()), "failed": rep.failed()[:200], "fitting_calls": 0,
           "independence": __doc__.split("Independence:")[1].strip(), "subset": sorted(parents_subset or [])}
    if not quiet:
        print(json.dumps({k: out[k] for k in ("stage", "n_checks", "n_failed", "seconds")}), flush=True)
        for f in rep.failed()[:20]:
            print("FAIL", json.dumps(f), flush=True)
    return out, rep



def disposable_copy(root: Path, dest: Path):


    for p in root.rglob("*"):
        if p.is_file() and "corruption" not in p.parts:
            q = dest / p.relative_to(root)
            q.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(p, q)


def materialize(p: Path):
    if p.is_symlink():
        tgt = p.resolve()
        p.unlink()
        shutil.copyfile(tgt, p)
        os.chmod(p, 0o644)


def _pq_edit(p, fn):
    materialize(p)
    df = pd.read_parquet(p)
    fn(df).to_parquet(p, index=False)


def _json_edit(p, fn):
    materialize(p)
    d = rd(p)
    fn(d)
    Path(p).write_text(json.dumps(d, indent=2))


def _rebind_receipt(c, pid, fname, key):
    pdir = c / "private/parents" / pid
    _json_edit(pdir / "evaluation_receipt.json", lambda d: d.__setitem__(key, sha(pdir / fname)))


CORRUPTIONS = {}


def corruption(name, expect, scope="parent"):
    def deco(fn):
        CORRUPTIONS[name] = (fn, expect, scope)
        return fn
    return deco


PID = "full/r2027/f0"


@corruption("changed_prediction", "profile_predictions_recomputed")
def _c1(c):
    p = c / "private/parents" / PID / "profile_predictions.parquet"
    _pq_edit(p, lambda d: d.assign(calibrated=np.where(np.arange(len(d)) == 7, d.calibrated + 1e-6, d.calibrated)))
    _rebind_receipt(c, PID, "profile_predictions.parquet", "profile_predictions_sha256")


@corruption("swapped_row_order", "eval_rows_membership")
def _c2(c):
    p = c / "private/parents" / PID / "eval_labels.parquet"
    _pq_edit(p, lambda d: d.iloc[np.r_[1, 0, np.arange(2, len(d))]].reset_index(drop=True))
    _rebind_receipt(c, PID, "eval_labels.parquet", "eval_labels_sha256")


@corruption("duplicate_omitted_eval_row", "eval_rows_membership")
def _c3(c):
    p = c / "private/parents" / PID / "eval_components.parquet"
    _pq_edit(p, lambda d: pd.concat([d.iloc[:1], d.iloc[:-1]]).reset_index(drop=True))
    _rebind_receipt(c, PID, "eval_components.parquet", "eval_components_sha256")


@corruption("wrong_feature_order", "feature_order")
def _c4(c):
    _json_edit(c / "intake/input_manifest.json", lambda d: d.__setitem__("feature_digest", "0" * 64))


@corruption("wrong_parent_hash", "parent_authentication")
def _c5(c):
    p = c / "intake/source_parent_inventory.jsonl"
    materialize(p)
    rows = [json.loads(x) for x in p.read_text().splitlines()]
    rows[0]["model_sha256"] = "f" * 64
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


@corruption("incorrect_source_alias", "parent_authentication")
def _c6(c):
    p = c / "intake/source_parent_inventory.jsonl"
    materialize(p)
    rows = [json.loads(x) for x in p.read_text().splitlines()]
    rows[0]["completion_path"] = rows[0]["completion_path"].replace("NAT_F_K", "NAT_F_KX")
    rows[0]["completion_path"] = rows[1]["completion_path"]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


@corruption("lost_failed_attempt", "ledger_ebm_terminal_consistency", "ledger")
def _c7(c):
    p = c / "fit_events.jsonl"
    materialize(p)
    lines = p.read_text().splitlines()
    ev = [json.loads(x) for x in lines]
    i = next(k for k, e in enumerate(ev) if e["kind"] == "ebm" and e["event"] == "start")
    p.write_text("\n".join(lines[:i] + lines[i + 1:]) + "\n")


@corruption("excessive_retry", "ledger_ebm_max_two", "ledger")
def _c8(c):
    p = c / "fit_events.jsonl"
    materialize(p)
    ev = [json.loads(x) for x in p.read_text().splitlines()]
    s = next(e for e in ev if e["kind"] == "ebm" and e["event"] == "start")
    extra = []
    for k in range(2):
        e = dict(s, attempt_id=f"fake{k}")
        extra += [e, dict(e, event="failed")]
    p.write_text(p.read_text() + "".join(json.dumps(e) + "\n" for e in extra))


@corruption("stale_source_freeze", "f0_current", "ledger")
def _c9(c):
    def f(d):
        k = "scripts/smart_interaction_attenuation_v5.py"
        d["identity"]["sources"][k] = "0" * 64
    _json_edit(c / "freezes/F0.json", f)


@corruption("modified_calibration_coefficient", "sigmoid_stationarity")
def _c10(c):
    pdir = c / "private/parents" / PID
    _json_edit(pdir / "parent_freeze.json", lambda d: d["profiles"]["PURE/alpha_0p5"]["sigmoids"]["final"][
        "calibrator"].__setitem__("a_", d["profiles"]["PURE/alpha_0p5"]["sigmoids"]["final"]["calibrator"]["a_"]
                                  * 1.01))
    _rebind_receipt(c, PID, "parent_freeze.json", "parent_freeze_sha256")


@corruption("cutoff_comparison_reversal", "policy_recomputed")
def _c11(c):
    p = c / "private/parents" / PID / "profile_predictions.parquet"
    _pq_edit(p, lambda d: d.assign(policy_positive=~d.policy_positive.to_numpy()))
    _rebind_receipt(c, PID, "profile_predictions.parquet", "profile_predictions_sha256")


@corruption("selected_alpha_inconsistent", "selection_recomputed")
def _c12(c):
    pdir = c / "private/parents" / PID

    def f(d):
        s = d["selection"]["PURE"]["selected_alpha"]
        d["selection"]["PURE"]["selected_alpha"] = 0.75 if s != 0.75 else 0.25
    _json_edit(pdir / "parent_freeze.json", f)
    _rebind_receipt(c, PID, "parent_freeze.json", "parent_freeze_sha256")


def _npz_edit(p, fn):
    materialize(p)
    z = dict(np.load(p))
    fn(z)
    with open(p, "wb") as fh:
        np.savez(fh, **{k: z[k] for k in sorted(z)})


def _rebind_sidecar(c):
    pdir = c / "private/parents" / PID
    _json_edit(pdir / "parent_freeze.json", lambda d: d.__setitem__("parent_sidecar_npz_sha256",
                                                                    sha(pdir / "parent_sidecar.npz")))
    _rebind_receipt(c, PID, "parent_freeze.json", "parent_freeze_sha256")


def _first_pair(z):
    return sorted(int(k.split("_")[1]) for k in z if k.startswith("P_"))[0]


@corruption("overwritten_sidecar", "freeze_binds_sidecar")
def _c13(c):
    _npz_edit(c / "private/parents" / PID / "parent_sidecar.npz",
              lambda z: z.__setitem__(f"P_{_first_pair(z)}", z[f"P_{_first_pair(z)}"] + 1e-3))


@corruption("evaluation_derived_weights", "sidecar_recomputed")
def _c15(c):
    def f(z):
        t = _first_pair(z)
        W = z[f"W_{t}"].copy()
        W[W > 0] = 1.0
        H = z[f"H_{t}"]
        rs, cs = W.sum(1), W.sum(0)
        A, B = rs > 0, cs > 0
        u, v = rs[A] / W.sum(), cs[B] / W.sum()
        Ha = H[A][:, B]
        P = np.zeros_like(H)
        P[np.outer(A, B)] = (Ha - np.outer(Ha @ v, np.ones(len(v))) - np.outer(np.ones(len(u)), u @ Ha)
                             + u @ Ha @ v).ravel()
        z[f"W_{t}"], z[f"P_{t}"] = W, P
    _npz_edit(c / "private/parents" / PID / "parent_sidecar.npz", f)
    _rebind_sidecar(c)


@corruption("transposed_pair_axis", "sidecar_recomputed")
def _c16(c):
    def f(z):
        t = _first_pair(z)
        if z[f"P_{t}"].shape[0] == z[f"P_{t}"].shape[1]:
            z[f"P_{t}"] = z[f"P_{t}"].T.copy()
        else:
            z[f"P_{t}"] = z[f"P_{t}"][::-1].copy()
    _npz_edit(c / "private/parents" / PID / "parent_sidecar.npz", f)
    _rebind_sidecar(c)


@corruption("omitted_score_remainder", "eval_components_recomputed")
def _c17(c):
    p = c / "private/parents" / PID / "eval_components.parquet"
    _pq_edit(p, lambda d: d.assign(z_base=d.z_base - d.I_raw + d.I_pure))
    _rebind_receipt(c, PID, "eval_components.parquet", "eval_components_sha256")


@corruption("attenuated_unseen_marginal_bin", "sidecar_zero_extension")
def _c18(c):
    def f(z):
        t = _first_pair(z)
        P = z[f"P_{t}"].copy()
        P[-1, :] = 0.5
        z[f"P_{t}"] = P
    _npz_edit(c / "private/parents" / PID / "parent_sidecar.npz", f)
    _rebind_sidecar(c)


@corruption("modified_alpha_one_alias", "arm_alias")
def _c19(c):
    p = c / "tables/arm_alias.csv"
    materialize(p)
    d = pd.read_csv(p)
    d.loc[(d.context == PID) & (d.arm == "GLOBAL"), "profile_key"] = "RAW/alpha_0p75"
    d.to_csv(p, index=False)


@corruption("pure_replaced_by_raw", "profile_predictions_recomputed")
def _c20(c):
    p = c / "private/parents" / PID / "profile_predictions.parquet"

    def f(d):
        r = d[d.profile_key == "RAW/alpha_0p0"]
        d.loc[d.profile_key == "PURE/alpha_0p0", ["raw", "calibrated", "policy_positive"]] = \
            r[["raw", "calibrated", "policy_positive"]].to_numpy()
        return d
    _pq_edit(p, f)
    _rebind_receipt(c, PID, "profile_predictions.parquet", "profile_predictions_sha256")


@corruption("incomplete_matrix_presented_ready", "arm_metrics_complete")
def _c14(c):
    p = c / "tables/arm_metrics.csv"
    materialize(p)
    d = pd.read_csv(p)
    d = d[~((d.context == "half/r2029/f4/h1") & (d.arm == "HGB4_F"))]
    d.to_csv(p, index=False)


@corruption("hash_cycle", "closure_acyclic", "package")
def _c21(c):
    def f(d):
        d["artifacts"].append({"path": "freezes/F2.json", "sha256": sha(c / "freezes/F2.json"), "role": "cycle"})
    _json_edit(c / "ARTIFACT_INDEX.json", f)


@corruption("missing_indexed_payload", "artifact_index", "package")
def _c22(c):
    idx = rd(c / "ARTIFACT_INDEX.json")
    victim = "tables/latency.csv"
    (c / victim).unlink()


@corruption("extra_unindexed_payload", "artifact_index_unindexed", "package")
def _c23(c):
    pd.DataFrame({"x": [1]}).to_parquet(c / "private/extra_unindexed.parquet")


def run_corruptions(root: Path, out: Path):
    results = []
    tmp = Path(tempfile.mkdtemp(prefix="v5corr_", dir=os.environ.get("TMPDIR")))
    have_pkg = (root / "ARTIFACT_INDEX.json").exists()
    try:
        def go(c, scope):
            stage = "package" if scope == "package" else "science"
            subset = {PID} if scope in ("parent", "package", "ledger") else None
            o, rep = run(c, stage, subset, quiet=True)
            return o, rep
        base = tmp / "baseline"
        disposable_copy(root, base)
        for scope in ("parent", "package"):
            if scope == "package" and not have_pkg:
                continue
            o, _ = go(base, scope)
            results.append({"corruption": f"UNMODIFIED_{scope}", "expected_check": None,
                            "n_failed": o["n_failed"], "pass": o["n_failed"] == 0,
                            "failed_checks": sorted({f["check"] for f in o["failed"]})})
        for name, (fn, expect, scope) in CORRUPTIONS.items():
            if scope == "package" and not have_pkg:
                results.append({"corruption": name, "expected_check": expect, "pass": None,
                                "skipped": "package not closed yet"})
                continue
            c = tmp / name
            disposable_copy(root, c)
            fn(c)
            o, rep = go(c, scope)
            names = sorted({f["check"] for f in o["failed"]})
            results.append({"corruption": name, "expected_check": expect, "failed_checks": names,
                            "n_failed": o["n_failed"], "detected": expect in names,
                            "nonzero_exit": o["n_failed"] > 0, "pass": expect in names and o["n_failed"] > 0,
                            "example": next((f for f in o["failed"] if f["check"] == expect), None)})
            shutil.rmtree(c)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    allp = all(r["pass"] for r in results if r["pass"] is not None)
    rec = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "results": results, "all_pass": allp,
           "checker_sha256": sha(__file__)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=2, default=str))
    for r in results:
        print(("OK  " if r["pass"] else ("SKIP" if r["pass"] is None else "BAD ")), r["corruption"],
              r.get("expected_check"), r.get("failed_checks", "")[:4] if r.get("failed_checks") else "", flush=True)
    return 0 if allp else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["preflight", "science", "package", "corruption"])
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    a = ap.parse_args()
    root = Path(a.root)
    sys.path.insert(0, str(REPO / "src"))
    start = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if a.stage == "corruption":
        name = "corruption_postclosure.json" if (root / "freezes/F2.json").exists() else "corruption.json"
        return run_corruptions(root, root / "independent_check" / name)
    out, _ = run(root, a.stage)
    out.update(started_utc=start, ended_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               checker_sha256=sha(__file__), invocation=" ".join(sys.argv),
               environment={"python": sys.version.split()[0], "cwd": os.getcwd()})
    d = root / "independent_check"
    d.mkdir(exist_ok=True)
    p = d / f"{a.stage}.json"
    if p.exists():
        k = len(list(d.glob(f"{a.stage}*.json")))
        p = d / f"{a.stage}_run{k + 1}.json"
    p.write_text(json.dumps(out, indent=2, default=str))
    return 0 if out["n_failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
