from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from ecg_two_component_v9 import solver as V9

from . import common as C
from . import pipeline as P
from . import selection as SEL
from . import sources as SRC
from .verify import verify


def _context(rng, n, shift):
    z = rng.normal(-1.0 + shift, 2.0, n)
    I = 0.4 * z + rng.normal(0.0, 0.7, n)
    y = (rng.random(n) < expit(0.8 * z + 0.3 * I)).astype(np.int8)
    return z, I, y


class SyntheticSources:
    def __init__(self, root, n_ctx=3, seed=7, n_train=240, n_eval=90, bad=None):
        self.root = Path(root)
        self.rec = SRC.Recorder()
        self.bad = bad or {}
        rng = np.random.default_rng(seed)
        self.data = {}
        self.registry = []
        for c in range(n_ctx):
            ctx = f"synth/full/r2027/f{c}"
            n = n_train + 7 * c
            z, I, y = _context(rng, n, 0.2 * c)
            rows = np.arange(1000 * c, 1000 * c + n, dtype=np.int64)
            cal = rng.permutation(np.arange(n) % 3)
            inner = np.full(n, -1)
            train = pd.DataFrame({"row_key": [f"s:{r}" for r in rows], "row": rows, "cal_fold": cal.astype(np.int64),
                                  "z_base": z, "I_raw": I, "label": y})
            folds = []
            nest = []
            for j in range(3):
                V = rows[cal == j]
                D = rows[cal != j]
                wk = rng.permutation(np.arange(len(D)) % 3)
                inner_m = [{"k": k, "W": np.sort(D[wk == k]), "A": np.sort(D[wk != k])} for k in range(3)]
                folds.append({"j": j, "V": np.sort(V), "D": np.sort(D), "inner": inner_m})
                parts = []
                for k in range(3):
                    W = inner_m[k]["W"]
                    sel = np.isin(rows, W)
                    parts.append(pd.DataFrame({"row": rows[sel], "z_base": z[sel] + rng.normal(0, 0.3, sel.sum()),
                                               "I_raw": I[sel] + rng.normal(0, 0.2, sel.sum())}))
                nest.append(parts)
            ze, Ie, _ = _context(rng, n_eval, 0.2 * c + 0.3)
            keys = np.array([f"e:{c}:{i}" for i in range(n_eval)])
            tp = self.root / "src" / C.slug(ctx) / "train_inputs.parquet"
            h = C.write_parquet(train, tp)
            fr, cut, theta = self._v9_free(train)
            rp = self.root / "src" / C.slug(ctx) / "FREE_MI" / "attempt_1" / "record.json"
            rh = C.write(rp, {**fr, "train_inputs_sha256": h, "cutoff": cut})
            Fe = np.column_stack([ze - Ie, Ie])
            eta = V9.design(Fe, np.asarray(fr["mean"]), np.asarray(fr["scale"])) @ np.asarray(theta)
            pe = expit(eta)
            free = pd.DataFrame({"row_key": keys, "logit": eta, "probability": pe,
                                 "policy_positive": pe >= float(cut["cutoff_repr"])})
            fp = self.root / "src" / C.slug(ctx) / "FREE_MI.parquet"
            fh = C.write_parquet(free, fp)
            ec = self.root / "src" / C.slug(ctx) / "eval_components.parquet"
            eh = C.write_parquet(pd.DataFrame({"row_key": keys, "z_base": ze, "I_raw": Ie}), ec)
            info = {"context_id": ctx, "block": "synth", "dataset": "synth", "lane": "full", "repeat": 2027, "fold": c,
                    "half": None, "n_eval": n_eval, "train_inputs_path": "root:" + str(tp.relative_to(self.root.parent)),
                    "train_inputs_sha256": h, "train_label_counts": {"n0": int((y == 0).sum()), "n1": int(y.sum())}}
            self.registry.append(info)
            self.data[ctx] = {"train": train, "folds": folds, "nest": nest, "free_record": (rp, rh, cut),
                              "free_pred": (fp, fh), "eval": (ec, eh)}

    def _v9_free(self, train):
        F = V9.features("free", None, train.z_base.to_numpy(), train.I_raw.to_numpy())[0]
        rec, eta = V9.fit_head(F, train.label.to_numpy())
        cut = SEL.cutoff_record(train.label.to_numpy(), expit(eta))
        return rec, cut, rec["theta"]

    def contexts(self):
        return self.registry

    def info(self, ctx):
        return next(r for r in self.registry if r["context_id"] == ctx)

    def training(self, info):
        d = self.data[info["context_id"]]
        folds = [dict(f) for f in d["folds"]]
        nest = [list(x) for x in d["nest"]]
        if "foreign_producer" in self.bad:
            j = self.bad["foreign_producer"]
            folds[j] = dict(folds[j])
            inner = [dict(i) for i in folds[j]["inner"]]
            inner[0]["A"] = np.sort(np.concatenate([inner[0]["A"], folds[j]["V"][:1]]))
            folds[j]["inner"] = inner
        train = d["train"].copy()
        tune = [train[train.cal_fold == j][["row", "z_base", "I_raw"]] for j in range(3)]
        out = SRC.assemble(info["context_id"], train, folds, nest, tune)
        prov = [{"j": j, "k": k, "source": "v8_main_nested", "n_fit": int(len(folds[j]["inner"][k]["A"])),
                 "n_held": int(len(folds[j]["inner"][k]["W"]))} for j in range(3) for k in range(3)]
        return {"train": train, "folds": out, "nested_provenance": prov, "routing": {"memberships": "synthetic"}}

    def v9_free(self, info):
        rp, rh, cut = self.data[info["context_id"]]["free_record"]
        return C.read(rp), {"record_path": "root:" + str(rp.relative_to(self.root.parent)), "record_sha256": rh,
                            "cutoff_repr": cut["cutoff_repr"]}

    def evaluation_hashes(self, info):
        ec, eh = self.data[info["context_id"]]["eval"]
        fp, fh = self.data[info["context_id"]]["free_pred"]
        return {"path": "root:" + str(ec.relative_to(self.root.parent)), "sha256": eh, "kind": "synthetic",
                "v9_free_prediction": {"path": "root:" + str(fp.relative_to(self.root.parent)), "sha256": fh}}

    def evaluation(self, info):
        h = self.evaluation_hashes(info)
        ec = self.root.parent / h["path"][5:]
        if C.filehash(ec) != h["sha256"]:
            raise C.IntegrityError("synthetic evaluation components changed")
        df = pd.read_parquet(ec)
        fp = self.root.parent / h["v9_free_prediction"]["path"][5:]
        return {"keys": df.row_key.astype(str).to_numpy(), "z_base": df.z_base.to_numpy(np.float64),
                "I_raw": df.I_raw.to_numpy(np.float64), "source": {"path": h["path"], "sha256": h["sha256"],
                                                                   "kind": "synthetic"},
                "v9_free_prediction": h["v9_free_prediction"], "v9_free": pd.read_parquet(fp)}


def synthetic_env(root, **kw):
    root = Path(root)
    src = SyntheticSources(root / "pkg" / "synthetic_sources", **kw)
    env = P.Env(root / "pkg", {}, lambda: src, synthetic=True)
    env.root.mkdir(parents=True, exist_ok=True)
    return env


def build_package(root, **kw):
    env = synthetic_env(root, **kw)
    P.intake(env)
    P.freeze(env, {"synthetic": True})
    P.fit(env)
    P.freeze_heads(env)
    P.export(env)
    return env


def _rehash_f1(env, ctx, **upd):
    f1p = env.p("freezes/F1.json")
    f1 = C.read(f1p)
    f1["contexts"][ctx].update(upd)
    C.write(f1p, f1)


def corruption_suite(tmp):
    tmp = Path(tmp)
    base = build_package(tmp / "base")
    clean = verify(base)
    out = {"clean_pass": clean["pass"], "cases": {}}
    f1 = C.read(base.p("freezes/F1.json"))
    accepted = [c for c, e in f1["contexts"].items() if e.get("disposition") == "ACCEPTED"]
    newfit = [c for c in accepted if f1["contexts"][c]["final_kind"] == "NEW_FIT"]

    def case(name, mutate, expect):
        d = tmp / name
        shutil.copytree(tmp / "base", d)
        src = SyntheticSources(d / "pkg" / "synthetic_sources")
        env = P.Env(d / "pkg", {}, lambda: src, synthetic=True)
        mutate(env)
        r = verify(env)
        hit = [f for f in r["findings"] if expect in f["finding"]]
        out["cases"][name] = {"detected": not r["pass"], "intended_reason": bool(hit),
                              "first_finding": r["findings"][0] if r["findings"] else None}

    ctx = accepted[0]
    ctxn = newfit[0] if newfit else accepted[0]

    def coef(env):
        e = C.read(env.p("freezes/F1.json"))["contexts"][ctxn]
        rp = env.resolve(e["record_path"])
        r = C.read(rp)
        r["theta"] = [r["theta"][0], r["theta"][1] * 1.01, r["theta"][2]]
        h = C.write(rp, r)
        _rehash_f1(env, ctxn, record_sha256=h, theta=r["theta"])
    case("coefficients", coef, "objective differs" if newfit else "differs")

    def penalty(env):
        tag = P.inner_tag(1, 0.01)
        d = P.fit_dir(env, ctx, tag)
        comp = C.read(d / "completion.json")
        rp = d / f"attempt_{comp['attempt']}" / "record.json"
        r = C.read(rp)
        r["penalty"] = 0.1
        comp["record_sha256"] = C.write(rp, r)
        ch = C.write(d / "completion.json", comp)
        f1p = env.p("freezes/F1.json")
        f1x = C.read(f1p)
        f1x["contexts"][ctx]["inner"][tag].update(record_sha256=comp["record_sha256"], completion_sha256=ch)
        C.write(f1p, f1x)
    case("penalty", penalty, "penalty differs")

    def sel_lambda(env):
        e = C.read(env.p("freezes/F1.json"))["contexts"][ctx]
        other = [x for x in C.LAMBDAS if x != e["selected_lambda"]][0]
        _rehash_f1(env, ctx, selected_lambda=other)
    case("selected_lambda", sel_lambda, "selected lambda")

    def source(env):
        reg = P.registry(env)
        ref = reg[0]["panels"]["nested_c0"]
        p = env.resolve(ref["path"])
        df = pd.read_parquet(p)
        df.loc[0, "z_base"] = df.loc[0, "z_base"] + 0.5
        df.to_parquet(p, index=False)
    case("source_hash", source, "panel hash mismatch")

    def rowkey(env):
        refs = pd.read_csv(env.p("exports/prediction_references.csv"))
        i = 0
        p = env.resolve(refs.loc[i, "prediction_path"])
        df = pd.read_parquet(p)
        df.loc[0, "row_key"] = "e:foreign"
        refs.loc[i, "prediction_sha256"] = C.write_parquet(df, p)
        C.write_csv(refs, env.p("exports/prediction_references.csv"))
    case("row_key", rowkey, "row keys differ")

    def cutoff(env):
        e = C.read(env.p("freezes/F1.json"))["contexts"][ctx]
        _rehash_f1(env, ctx, cutoff_repr=repr(float(e["cutoff_repr"]) + 1e-3))
    case("cutoff", cutoff, "cutoff differs")

    def prob(env):
        refs = pd.read_csv(env.p("exports/prediction_references.csv"))
        i = 0
        p = env.resolve(refs.loc[i, "prediction_path"])
        df = pd.read_parquet(p)
        df.loc[3, "probability"] = min(1.0, df.loc[3, "probability"] + 1e-6)
        refs.loc[i, "prediction_sha256"] = C.write_parquet(df, p)
        C.write_csv(refs, env.p("exports/prediction_references.csv"))
    case("probability", prob, "coefficient application")

    def manifest(env):
        refs = pd.read_csv(env.p("exports/prediction_references.csv"))
        refs.loc[0, "prediction_path"] = refs.loc[1, "prediction_path"]
        refs.loc[0, "prediction_sha256"] = refs.loc[1, "prediction_sha256"]
        C.write_csv(refs, env.p("exports/prediction_references.csv"))
    case("manifest_path", manifest, "row keys differ")

    out["all_detected_as_intended"] = bool(clean["pass"]) and all(
        v["detected"] and v["intended_reason"] for v in out["cases"].values())
    return out
