from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import common as C

V9_ROOT = "artifacts/two_component_calibration/v9"
V7_ROOT = "artifacts/smart_nested_selection/v7"
A2_ROOT = "artifacts/smart_nested_selection/v7_bag_support_a2"
A2_OVERRIDE = ("half/r2029/f0/h0", 2, 1)
TRAIN_COLUMNS = ["row_key", "row", "cal_fold", "z_base", "I_raw", "label"]


class Recorder:
    def __init__(self):
        self.refs = []
        self.files = {}

    def add(self, path, sha, expected, by, context, role):
        p = C.rel(C.REPO / path) if not Path(path).is_absolute() else C.rel(path)
        if sha != expected:
            raise C.IntegrityError(f"{context}: {role} {p} hash {sha} differs from {expected} ({by})")
        prev = self.files.get(p)
        if prev is not None and prev != sha:
            raise C.IntegrityError(f"{p}: two different hashes observed")
        self.files[p] = sha
        self.refs.append({"path": p, "sha256": sha, "expected_sha256": expected, "authenticated_by": by,
                          "context": context, "role": role})


class Index:
    def __init__(self, path, expected, base, rec, by):
        h = C.filehash(C.REPO / path)
        rec.add(path, h, expected, by, "*", "artifact_index")
        doc = C.read(C.REPO / path)
        self.path = path
        self.base = base
        self.map = {}
        for a in doc["artifacts"]:
            p = a["path"] if base is None else f"{base}/{a['path']}"
            self.map[p] = a["sha256"]

    def check(self, path, rec, context, role):
        p = C.rel(C.REPO / path)
        if p not in self.map:
            raise C.IntegrityError(f"{context}: {p} is not bound by {self.path}")
        rec.add(p, C.filehash(C.REPO / p), self.map[p], self.path, context, role)
        return C.REPO / p


def ids_digest(a):
    from ecg_public_selection_v8.common import ids_digest as f
    return f(a)


def array_digest(a):
    from ecg_smart_interactions.core import array_digest as f
    return f(a)


def ancestry(T, V, D, inner, ctx, j):
    T, V, D = (np.sort(np.asarray(x, np.int64)) for x in (T, V, D))
    if np.intersect1d(D, V).size or not np.array_equal(np.union1d(D, V), T):
        raise C.IntegrityError(f"{ctx} c{j}: D_j and V_j do not partition T")
    Ws = [np.sort(np.asarray(i["W"], np.int64)) for i in inner]
    if not np.array_equal(np.sort(np.concatenate(Ws)), D):
        raise C.IntegrityError(f"{ctx} c{j}: nested held folds do not cover D_j exactly once")
    for k, i in enumerate(inner):
        A = np.sort(np.asarray(i["A"], np.int64))
        if np.intersect1d(A, V).size:
            raise C.IntegrityError(f"{ctx} c{j} w{k}: nested producer fit rows include V_j records")
        if not np.array_equal(A, np.setdiff1d(D, Ws[k])) or np.intersect1d(A, Ws[k]).size:
            raise C.IntegrityError(f"{ctx} c{j} w{k}: nested producer fit rows are not D_j minus W_jk")
    return True


def keyed_labels(train, rows, ctx, what):
    lab = train.set_index("row")["label"]
    rows = np.asarray(rows, np.int64)
    if len(np.unique(rows)) != len(rows):
        raise C.IntegrityError(f"{ctx}: {what} has duplicate rows")
    missing = np.setdiff1d(rows, lab.index.to_numpy())
    if missing.size:
        raise C.IntegrityError(f"{ctx}: {what} has rows outside the training panel")
    return lab.loc[rows].to_numpy(np.int64)


def assemble(ctx, train, folds_mem, nested, tune):
    T = np.sort(train.row.to_numpy(np.int64))
    out = []
    for j in range(3):
        fm = folds_mem[j]
        ancestry(T, fm["V"], fm["D"], fm["inner"], ctx, j)
        parts = []
        for k in range(3):
            h = nested[j][k]
            r = h.row.to_numpy(np.int64)
            if not np.array_equal(np.sort(r), np.sort(np.asarray(fm["inner"][k]["W"], np.int64))):
                raise C.IntegrityError(f"{ctx} c{j} w{k}: nested held rows differ from the membership W_jk")
            parts.append(pd.DataFrame({"row": r, "inner_fold": k, "z_base": h.z_base.to_numpy(np.float64),
                                       "I_raw": h.I_raw.to_numpy(np.float64)}))
        nd = pd.concat(parts, ignore_index=True).sort_values("row", kind="mergesort").reset_index(drop=True)
        if not np.array_equal(nd.row.to_numpy(np.int64), np.sort(np.asarray(fm["D"], np.int64))):
            raise C.IntegrityError(f"{ctx} c{j}: nested panel does not equal D_j")
        nd["label"] = keyed_labels(train, nd.row, ctx, f"nested panel c{j}")
        tv = tune[j]
        tr = tv.row.to_numpy(np.int64)
        if not np.array_equal(np.sort(tr), np.sort(np.asarray(fm["V"], np.int64))):
            raise C.IntegrityError(f"{ctx} c{j}: tuning rows differ from V_j")
        td = pd.DataFrame({"row": tr, "z_base": tv.z_base.to_numpy(np.float64),
                           "I_raw": tv.I_raw.to_numpy(np.float64)}).sort_values("row", kind="mergesort")
        td = td.reset_index(drop=True)
        td["label"] = keyed_labels(train, td.row, ctx, f"tuning fold c{j}")
        sub = train.set_index("row").loc[td.row.to_numpy()]
        if not (np.array_equal(sub.z_base.to_numpy(np.float64), td.z_base.to_numpy()) and
                np.array_equal(sub.I_raw.to_numpy(np.float64), td.I_raw.to_numpy()) and
                np.all(sub.cal_fold.to_numpy() == j)):
            raise C.IntegrityError(f"{ctx} c{j}: original clone held components differ from the v9 training panel")
        for df, w in ((nd, "nested"), (td, "tuning")):
            if not (np.isfinite(df.z_base).all() and np.isfinite(df.I_raw).all()):
                raise C.IntegrityError(f"{ctx} c{j}: nonfinite {w} components")
        out.append({"j": j, "nested": nd, "tune": td, "n_D": int(len(nd)), "n_V": int(len(td))})
    return out


class RealSources:
    def __init__(self, cfg):
        self.cfg = cfg
        self.rec = Recorder()
        r = self.rec
        src = cfg["source_sha256"]
        reg = f"{V9_ROOT}/intake/context_registry.jsonl"
        r.add(reg, C.filehash(C.REPO / reg), src[reg], "configs/regularized_head_v10.json", "*", "v9_registry")
        self.registry = C.read_jsonl(C.REPO / reg)
        act = f"{V9_ROOT}/seal/ACTIVE.json"
        r.add(act, C.filehash(C.REPO / act), src[act], "configs/regularized_head_v10.json", "*", "v9_active")
        a = C.read(C.REPO / act)
        if a["generation"] != f"{V9_ROOT}/seal/gen_3" or a["category"] != "EXECUTION_READY_FOR_CODEX":
            raise C.IntegrityError("v9 active seal is not the accepted gen_3 package")
        self.v9 = Index(f"{V9_ROOT}/seal/gen_3/ARTIFACT_INDEX.json", a["index_sha256"], V9_ROOT, r,
                        f"{V9_ROOT}/seal/ACTIVE.json")
        cp = f"{V9_ROOT}/seal/gen_3/completion.json"
        r.add(cp, C.filehash(C.REPO / cp), a["completion_sha256"], act, "*", "v9_completion")
        hi = f"{V9_ROOT}/freezes/HEAD_INDEX.json"
        r.add(hi, C.filehash(C.REPO / hi), src[hi], "configs/regularized_head_v10.json", "*", "v9_head_index")
        self.heads = C.read(C.REPO / hi)["identities"]
        a2f2 = f"{A2_ROOT}/freezes/F2.json"
        r.add(a2f2, C.filehash(C.REPO / a2f2), src[a2f2], "configs/regularized_head_v10.json", "*", "a2_F2")
        f2 = C.read(C.REPO / a2f2)
        self.a2 = Index(f"{A2_ROOT}/ARTIFACT_INDEX.json", src[f"{A2_ROOT}/ARTIFACT_INDEX.json"], A2_ROOT, r, a2f2)
        v7f2 = f"{V7_ROOT}/freezes/F2.json"
        r.add(v7f2, C.filehash(C.REPO / v7f2), f2["original_v7"]["F2_sha256"], a2f2, "*", "v7_F2")
        self.v7 = Index(f"{V7_ROOT}/ARTIFACT_INDEX.json", f2["original_v7"]["artifact_index_sha256"], V7_ROOT, r,
                        v7f2)
        a2_inner = sorted({p.split("/attempt_")[0].removesuffix("/completion.json")
                           for p in self.a2.map if "/private/inner/" in p})
        if a2_inner != [f"{A2_ROOT}/private/inner/{A2_OVERRIDE[0]}/c{A2_OVERRIDE[1]}/w{A2_OVERRIDE[2]}"]:
            raise C.IntegrityError(f"A2 package binds unexpected inner identities: {a2_inner}")
        self.v8_index = {}
        self.mem_tables = {}

    def contexts(self):
        return self.registry

    def info(self, ctx):
        for r in self.registry:
            if r["context_id"] == ctx:
                return r
        raise C.IntegrityError(f"unknown context {ctx}")

    def evaluation_hashes(self, info):
        ctx = info["context_id"]
        er = self.v9_export(info)
        fp = er["predictions"]["FREE_MI"]
        self.v9.check(fp["path"], self.rec, ctx, "v9_free_prediction")
        if info["block"] == "smart_development":
            ep = info["eval_cache_path"]
            h = C.filehash(C.REPO / ep)
            self.rec.add(ep, h, info["eval_cache_sha256"], f"{V9_ROOT}/intake/context_registry.jsonl", ctx,
                         "eval_cache")
            if er["components"]["cache_sha256"] != h:
                raise C.IntegrityError(f"{ctx}: v9 export cache hash differs")
            return {"path": ep, "sha256": h, "kind": "dev_cache", "v9_free_prediction": fp}
        comp = C.read(self.v9.check(f"{V9_ROOT}/private/contexts/{C.slug(ctx)}/scoring/completion.json", self.rec,
                                    ctx, "v9_scoring_completion"))
        rp = self.v9.check(f"{V9_ROOT}/private/contexts/{C.slug(ctx)}/scoring/{comp['attempt']}/receipt.json",
                           self.rec, ctx, "v9_scoring_receipt")
        if C.filehash(rp) != comp["receipt_sha256"]:
            raise C.IntegrityError(f"{ctx}: scoring receipt differs from completion")
        rc = C.read(rp)
        self.v9.check(rc["components_path"], self.rec, ctx, "eval_components")
        if rc["components_sha256"] != er["components"]["components_sha256"]:
            raise C.IntegrityError(f"{ctx}: scoring receipt components differ from export receipt")
        return {"path": rc["components_path"], "sha256": rc["components_sha256"], "kind": "v9_scoring",
                "attempt": comp["attempt"], "v9_free_prediction": fp}

    def train_panel(self, info):
        ctx = info["context_id"]
        p = self.v9.check(info["train_inputs_path"], self.rec, ctx, "v9_train_inputs")
        if C.filehash(p) != info["train_inputs_sha256"]:
            raise C.IntegrityError(f"{ctx}: train inputs differ from registry")
        t = pd.read_parquet(p)
        if list(t.columns) != TRAIN_COLUMNS:
            raise C.IntegrityError(f"{ctx}: training panel schema {list(t.columns)}")
        if t.row_key.duplicated().any() or t.row.duplicated().any():
            raise C.IntegrityError(f"{ctx}: duplicate training rows")
        if not np.isin(t.label.to_numpy(), (0, 1)).all():
            raise C.IntegrityError(f"{ctx}: nonbinary training labels")
        cc = info["train_label_counts"]
        if int((t.label == 0).sum()) != cc["n0"] or int((t.label == 1).sum()) != cc["n1"]:
            raise C.IntegrityError(f"{ctx}: training class counts differ from registry")
        return t

    def _v8(self, info):
        g = info["source_seal"]["generation"]
        if g not in self.v8_index:
            self.v8_index[g] = Index(f"{g}/ARTIFACT_INDEX.json", info["source_seal"]["artifact_index_sha256"], None,
                                     self.rec, f"{V9_ROOT}/intake/context_registry.jsonl")
        return self.v8_index[g]

    def _v8_memberships(self, info, idx, T):
        ctx = info["context_id"]
        store = info["v8_store"]
        if info["block"] == "smart_transport":
            m = C.read(idx.check(f"{store}/memberships.json", self.rec, ctx, "memberships"))
            if m["ctx"] != ctx or not np.array_equal(np.sort(np.asarray(m["T"], np.int64)), T):
                raise C.IntegrityError(f"{ctx}: SMART transport memberships differ from training panel")
            out = []
            for f in m["cal"]:
                V = np.sort(np.asarray(f["V"], np.int64))
                D = np.setdiff1d(T, V)
                inner = []
                for k, W in enumerate(f["inner_W"]):
                    W = np.sort(np.asarray(W, np.int64))
                    inner.append({"k": k, "A": np.setdiff1d(D, W), "W": W})
                out.append({"j": int(f["j"]), "V": V, "D": D, "inner": inner})
            return out, "memberships.json T/V/inner_W"
        from ecg_public_selection_v8.data import memberships
        ds = info["dataset"]
        mp = f"artifacts/public_selection/v8/intake/{ds}/private/memberships.parquet"
        if mp not in self.mem_tables:
            self.mem_tables[mp] = pd.read_parquet(idx.check(mp, self.rec, ctx, "membership_table"))
        m = memberships(self.mem_tables[mp], ctx)
        if not np.array_equal(np.asarray(m["P"], np.int64), T):
            raise C.IntegrityError(f"{ctx}: public membership P differs from training panel")
        return [{"j": f["j"], "V": f["V"], "D": f["D"], "inner": f["inner"]} for f in m["cal"]], \
            "ecg_public_selection_v8.data.memberships"

    def _v8_training(self, info, train):
        ctx = info["context_id"]
        idx = self._v8(info)
        store = info["v8_store"]
        T = np.sort(train.row.to_numpy(np.int64))
        cf = C.read(idx.check(f"{store}/context_freeze.json", self.rec, ctx, "context_freeze"))
        folds, how = self._v8_memberships(info, idx, T)
        nested, tune, prov = [], [], []
        for j in range(3):
            fm = folds[j]
            cd = f"{store}/fits/ebm__main__clone__c{j}"
            comp = C.read(idx.check(f"{cd}/completion.json", self.rec, ctx, f"clone_c{j}_completion"))
            idn = comp["identity"]
            if idn["role"] != f"ebm/main/clone/c{j}" or idn["ctx"] != ctx:
                raise C.IntegrityError(f"{ctx}: clone c{j} completion identity mismatch")
            if idn["fit_rows"] != ids_digest(fm["D"]) or idn["held_rows"] != ids_digest(fm["V"]):
                raise C.IntegrityError(f"{ctx}: clone c{j} fit/held rows differ from D_j/V_j")
            if comp["files"]["model.joblib"] != cf["models"]["main_clones"][j]:
                raise C.IntegrityError(f"{ctx}: clone c{j} model hash not bound by context freeze")
            hp = f"{cd}/{comp['attempt']}/held.parquet"
            if idx.map.get(hp) != comp["files"]["held.parquet"]:
                raise C.IntegrityError(f"{ctx}: clone c{j} held file not the accepted attempt")
            tune.append(pd.read_parquet(idx.check(hp, self.rec, ctx, f"clone_c{j}_held"), columns=["row", "z_base",
                                                                                                    "I_raw"]))
            row = []
            for k in range(3):
                nd = f"{store}/fits/ebm__main__nest__c{j}__w{k}"
                comp = C.read(idx.check(f"{nd}/completion.json", self.rec, ctx, f"nest_c{j}_w{k}_completion"))
                idn = comp["identity"]
                i = fm["inner"][k]
                if idn["role"] != f"ebm/main/nest/c{j}/w{k}" or idn["ctx"] != ctx:
                    raise C.IntegrityError(f"{ctx}: nested c{j} w{k} completion identity mismatch")
                if idn["fit_rows"] != ids_digest(i["A"]) or idn["held_rows"] != ids_digest(i["W"]):
                    raise C.IntegrityError(f"{ctx}: nested c{j} w{k} fit/held rows differ from membership")
                if comp["files"]["model.joblib"] != cf["models"]["main_nested"][str(j)][k]:
                    raise C.IntegrityError(f"{ctx}: nested c{j} w{k} model not bound by context freeze")
                hp = f"{nd}/{comp['attempt']}/held.parquet"
                if idx.map.get(hp) != comp["files"]["held.parquet"]:
                    raise C.IntegrityError(f"{ctx}: nested c{j} w{k} held file not the accepted attempt")
                row.append(pd.read_parquet(idx.check(hp, self.rec, ctx, f"nest_c{j}_w{k}_held"),
                                           columns=["row", "z_base", "I_raw"]))
                prov.append({"j": j, "k": k, "completion_identity_digest": comp["identity_digest"],
                             "attempt": comp["attempt"], "held_sha256": comp["files"]["held.parquet"],
                             "model_sha256": comp["files"]["model.joblib"], "fit_rows_digest": idn["fit_rows"],
                             "held_rows_digest": idn["held_rows"], "n_fit": int(len(i["A"])),
                             "n_held": int(len(i["W"])), "source": "v8_main_nested"})
            nested.append(row)
        return assemble(ctx, train, folds, nested, tune), prov, {"memberships": how, "digest": "v8 ids_digest",
                                                                  "clone_ancestry": "v8 clone completion identity"}

    def _dev_training(self, info, train):
        from ecg_smart_nested_v7.work import load_memberships
        ctx = info["context_id"]
        pid = ctx.split("/", 1)[1]
        for f in ("nested_memberships.json", "nested_memberships.parquet"):
            self.v7.check(f"{V7_ROOT}/private/contexts/{pid}/{f}", self.rec, ctx, f"v7_{f}")
        mem = load_memberships(C.REPO / V7_ROOT, pid)
        T = np.sort(train.row.to_numpy(np.int64))
        if not np.array_equal(np.asarray(mem["T"], np.int64), T):
            raise C.IntegrityError(f"{ctx}: v7 nested T differs from the v9 training panel")
        if not all(f"smart_derivation:{r}" == k for r, k in zip(train.row, train.row_key)):
            raise C.IntegrityError(f"{ctx}: SMART development row_key does not match row index")
        folds, nested, tune, prov = [], [], [], []
        for j in range(3):
            f = mem["folds"][j]
            if array_digest(f["V"]) != info["cal_fold_digests"][j]:
                raise C.IntegrityError(f"{ctx}: v7 V_{j} differs from the v9 registry calibration fold")
            folds.append({"j": j, "V": f["V"], "D": f["D"], "inner": f["inner"]})
            tv = train[train.cal_fold == j]
            tune.append(tv[["row", "z_base", "I_raw"]])
            row = []
            for k in range(3):
                over = (pid, j, k) == A2_OVERRIDE
                base, idx = (A2_ROOT, self.a2) if over else (V7_ROOT, self.v7)
                d = f"{base}/private/inner/{pid}/c{j}/w{k}"
                if over and (C.REPO / f"{V7_ROOT}/private/inner/{pid}/c{j}/w{k}/completion.json").exists():
                    raise C.IntegrityError(f"{ctx}: original v7 c{j} w{k} unexpectedly accepted; A2 override invalid")
                comp = C.read(idx.check(f"{d}/completion.json", self.rec, ctx, f"nest_c{j}_w{k}_completion"))
                idn = comp["identity"]
                i = f["inner"][k]
                if comp["state"] != "accepted" or idn["context"] != pid or idn["calibration_fold"] != j or \
                        idn["inner_fold"] != k:
                    raise C.IntegrityError(f"{ctx}: v7 nested c{j} w{k} completion identity mismatch")
                if (idn["fit_rows"], idn["held_rows"], idn["calibration_complement_rows"],
                        idn["calibration_held_rows"]) != (array_digest(i["A"]), array_digest(i["W"]),
                                                          array_digest(f["D"]), array_digest(f["V"])):
                    raise C.IntegrityError(f"{ctx}: v7 nested c{j} w{k} row digests differ from membership")
                if over and idn.get("amendment") != "A2":
                    raise C.IntegrityError(f"{ctx}: A2 override completion lacks the A2 amendment")
                cp = f"{d}/{comp['attempt']}/components.parquet"
                if idx.map.get(cp) != comp["files"]["components.parquet"]:
                    raise C.IntegrityError(f"{ctx}: v7 nested c{j} w{k} components not the accepted attempt")
                df = pd.read_parquet(idx.check(cp, self.rec, ctx, f"nest_c{j}_w{k}_components"),
                                     columns=["row_index", "cal_fold", "inner_fold", "z_base", "I_raw"])
                if not ((df.cal_fold == j).all() and (df.inner_fold == k).all()):
                    raise C.IntegrityError(f"{ctx}: v7 nested c{j} w{k} fold labels differ")
                row.append(df.rename(columns={"row_index": "row"}))
                prov.append({"j": j, "k": k, "completion_identity_digest": comp["identity_digest"],
                             "attempt": comp["attempt"], "held_sha256": comp["files"]["components.parquet"],
                             "model_sha256": comp["files"]["model.joblib"], "fit_rows_digest": idn["fit_rows"],
                             "held_rows_digest": idn["held_rows"], "n_fit": int(len(i["A"])),
                             "n_held": int(len(i["W"])), "source": "v7_A2_override" if over else "v7_inner"})
            nested.append(row)
        return assemble(ctx, train, folds, nested, tune), prov, {
            "memberships": "ecg_smart_nested_v7.work.load_memberships", "digest": "v7 array_digest",
            "clone_ancestry": "historical v5/v6 clone receipts; V_j digest equals v9 registry and v7 identity"}

    def training(self, info):
        train = self.train_panel(info)
        if info["block"] == "smart_development":
            folds, prov, how = self._dev_training(info, train)
        else:
            folds, prov, how = self._v8_training(info, train)
        return {"train": train, "folds": folds, "nested_provenance": prov, "routing": how}

    def v9_free(self, info):
        ctx = info["context_id"]
        h = self.heads[f"{ctx}::FREE_MI"]
        if h["disposition"] != "ACCEPTED":
            raise C.IntegrityError(f"{ctx}: v9 FREE_MI not accepted")
        rp = self.v9.check(h["record_path"], self.rec, ctx, "v9_free_record")
        if C.filehash(rp) != h["record_sha256"]:
            raise C.IntegrityError(f"{ctx}: v9 FREE_MI record differs from HEAD_INDEX")
        return C.read(rp), h

    def v9_export(self, info):
        ctx = info["context_id"]
        er = C.read(self.v9.check(f"{V9_ROOT}/private/contexts/{C.slug(ctx)}/export_receipt.json", self.rec, ctx,
                                  "v9_export_receipt"))
        return er

    def evaluation(self, info):
        ctx = info["context_id"]
        er = self.v9_export(info)
        fp = er["predictions"]["FREE_MI"]
        free = pd.read_parquet(self.v9.check(fp["path"], self.rec, ctx, "v9_free_prediction"))
        if info["block"] == "smart_development":
            ep = info["eval_cache_path"]
            if er["components"]["cache_sha256"] != info["eval_cache_sha256"]:
                raise C.IntegrityError(f"{ctx}: v9 export cache hash differs from registry")
            h = C.filehash(C.REPO / ep)
            self.rec.add(ep, h, info["eval_cache_sha256"], f"{V9_ROOT}/intake/context_registry.jsonl", ctx,
                         "eval_cache")
            df = pd.read_parquet(C.REPO / ep, columns=["row_index", "z_base", "I_raw", "p_native"])
            df = df.sort_values("row_index", kind="mergesort")
            keys = np.array([f"smart_derivation:{v}" for v in df.row_index.to_numpy(np.int64)])
            src = {"path": ep, "sha256": h, "kind": "dev_cache"}
        else:
            comp = C.read(self.v9.check(f"{V9_ROOT}/private/contexts/{C.slug(ctx)}/scoring/completion.json",
                                        self.rec, ctx, "v9_scoring_completion"))
            rp = self.v9.check(f"{V9_ROOT}/private/contexts/{C.slug(ctx)}/scoring/{comp['attempt']}/receipt.json",
                               self.rec, ctx, "v9_scoring_receipt")
            if C.filehash(rp) != comp["receipt_sha256"]:
                raise C.IntegrityError(f"{ctx}: scoring receipt differs from completion")
            rc = C.read(rp)
            if rc["components_sha256"] != er["components"]["components_sha256"]:
                raise C.IntegrityError(f"{ctx}: scoring receipt components differ from the export receipt")
            cp = self.v9.check(rc["components_path"], self.rec, ctx, "eval_components")
            if C.filehash(cp) != rc["components_sha256"]:
                raise C.IntegrityError(f"{ctx}: evaluation components differ from receipt")
            df = pd.read_parquet(cp, columns=["row_key", "z_base", "I_raw", "p_native"])
            keys = df.row_key.astype(str).to_numpy()
            src = {"path": rc["components_path"], "sha256": rc["components_sha256"], "kind": "v9_scoring",
                   "attempt": comp["attempt"]}
        if len(keys) != info["n_eval"] or len(np.unique(keys)) != len(keys) or \
                not np.array_equal(keys, free.row_key.astype(str).to_numpy()):
            raise C.IntegrityError(f"{ctx}: evaluation keys differ from the accepted v9 export key set")
        z = df.z_base.to_numpy(np.float64)
        I = df.I_raw.to_numpy(np.float64)
        if not (np.isfinite(z).all() and np.isfinite(I).all()):
            raise C.IntegrityError(f"{ctx}: nonfinite evaluation components")
        return {"keys": keys, "z_base": z, "I_raw": I, "source": src, "v9_free_prediction": fp,
                "v9_free": free}
