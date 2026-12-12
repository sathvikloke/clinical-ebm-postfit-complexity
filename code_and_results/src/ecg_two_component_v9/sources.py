from __future__ import annotations

import csv
import io
import json

import numpy as np
import pandas as pd
from scipy.special import expit

from . import common as C

V8 = C.REPO / "artifacts/public_selection/v8"
A2 = C.REPO / "artifacts/public_selection/v8_diabetes_numerical_sensitivity_a2"
V7A2 = C.REPO / "artifacts/smart_nested_selection/v7_bag_support_a2"
PUBLIC = ("ctg", "arrhythmia", "diabetes")
LANES = ("smart_transport",) + PUBLIC
REPEATS = (2027, 2028, 2029)
PRIMARY = {"smart_transport": "NEST_CAL_MIN", "ctg": "NEST_CAL_PAIRED", "arrhythmia": "NEST_CAL_PAIRED",
           "diabetes": "NEST_CAL_PAIRED", "smart_development": "NEST_CAL_MIN"}
LABEL_FILES_NEVER_OPENED = ("evaluation_labels.parquet", "eval_labels.parquet", "Outcome_Occlusion_MI column")


class Recorder:
    def __init__(self):
        self.files = {}
        self.interfaces = []

    def hash(self, path):
        h = C.filehash(path)
        k = C.rel(path)
        if self.files.get(k, h) != h:
            raise C.IntegrityError(f"source changed during intake: {k}")
        self.files[k] = h
        return h

    def call(self, name, detail):
        self.interfaces.append({"interface": name, "detail": detail})


def check_config_sources(cfg, rec):
    out = {}
    for path, h in cfg["source_sha256"].items():
        got = rec.hash(C.REPO / path)
        if got != h:
            raise C.IntegrityError(f"protected source differs from the v9 configuration: {path}")
        out[path] = got
    return out


class Closure:
    def __init__(self, lane, cfg, rec):
        ap = V8 / f"recovery_a1/closures/{lane}/ACTIVE.json"
        if rec.hash(ap) != cfg["source_sha256"][C.rel(ap)]:
            raise C.IntegrityError(f"{lane}: ACTIVE pointer differs")
        self.active = C.read(ap)
        gen = C.REPO / self.active["generation"]
        f2h = rec.hash(gen / "F2.json")
        if f2h != self.active["F2_sha256"]:
            raise C.IntegrityError(f"{lane}: F2 differs from ACTIVE")
        f2 = C.read(gen / "F2.json")
        comp = C.read(gen / "completion.json")
        rec.hash(gen / "completion.json")
        if comp["F2_sha256"] != f2h or comp["status"] != self.active["status"]:
            raise C.IntegrityError(f"{lane}: completion does not bind F2/status")
        ih = rec.hash(gen / "ARTIFACT_INDEX.json")
        if ih != f2["artifact_index_sha256"]:
            raise C.IntegrityError(f"{lane}: F2 does not bind the artifact index")
        self.by = {e["path"]: e["sha256"] for e in C.read(gen / "ARTIFACT_INDEX.json")["artifacts"]}
        self.lane, self.rec = lane, rec
        self.receipt = {"lane": lane, "active": C.rel(ap), "active_sha256": C.filehash(ap),
                        "generation": self.active["generation"], "status": self.active["status"],
                        "F2_sha256": f2h, "artifact_index_sha256": ih,
                        "completion_sha256": C.filehash(gen / "completion.json")}

    def check(self, path):
        k = C.rel(path)
        h = self.rec.hash(path)
        if self.by.get(k) != h:
            raise C.IntegrityError(f"{self.lane}: {k} absent from the sealed index or changed")
        return h


def _ref(role, path, h, by):
    return {"role": role, "path": C.rel(path), "sha256": h, "authenticated_by": by}


def _held(cl, store, j, ctx, V, D, refs):
    from ecg_public_selection_v8 import common as V8C
    cp = store / f"fits/ebm__main__clone__c{j}/completion.json"
    ch = cl.check(cp)
    comp = C.read(cp)
    idn = comp["identity"]
    if idn["ctx"] != ctx or idn["role"] != f"ebm/main/clone/c{j}" or idn["k"] != 50:
        raise C.IntegrityError(f"{ctx}: clone c{j} identity")
    if idn["held_rows"] != V8C.ids_digest(np.asarray(V, np.int64)) or \
            idn["fit_rows"] != V8C.ids_digest(np.asarray(D, np.int64)):
        raise C.IntegrityError(f"{ctx}: clone c{j} ancestry differs from the frozen calibration fold")
    hp = store / f"fits/ebm__main__clone__c{j}" / comp["attempt"] / "held.parquet"
    hh = cl.check(hp)
    if hh != comp["files"]["held.parquet"]:
        raise C.IntegrityError(f"{ctx}: clone c{j} held file differs from its completion")
    df = pd.read_parquet(hp, columns=["row", "z_base", "I_raw"])
    rows = df.row.to_numpy(np.int64)
    if len(np.unique(rows)) != len(rows) or not np.array_equal(np.sort(rows), np.asarray(V, np.int64)):
        raise C.IntegrityError(f"{ctx}: clone c{j} held rows differ from calibration fold {j}")
    refs += [_ref(f"clone_c{j}_completion", cp, ch, cl.receipt["generation"]),
             _ref(f"clone_c{j}_held", hp, hh, cl.receipt["generation"])]
    df["cal_fold"] = j
    return df, comp["files"]["model.joblib"]


def _panel(parts, P, forbid, ctx):
    oof = pd.concat(parts, ignore_index=True)
    r = oof.row.to_numpy(np.int64)
    if len(np.unique(r)) != len(r):
        raise C.IntegrityError(f"{ctx}: duplicate OOF row")
    if set(r.tolist()) != set(np.asarray(P).tolist()):
        raise C.IntegrityError(f"{ctx}: OOF rows do not cover the training rows exactly")
    if set(r.tolist()) & set(np.asarray(forbid).tolist()):
        raise C.IntegrityError(f"{ctx}: evaluation or opposite-half row in the OOF panel")
    return oof.set_index("row").loc[np.asarray(P)].reset_index()


def _common_checks(ctx, fz, clone_shas, oof, refs):
    from ecg_public_selection_v8 import common as V8C
    if fz["ctx"] != ctx or fz["models"]["main_clones"] != clone_shas:
        raise C.IntegrityError(f"{ctx}: context freeze does not bind these clones")
    if fz["oof_digest"] != V8C.float_digest(oof[["z_base", "I_raw"]].to_numpy()):
        raise C.IntegrityError(f"{ctx}: OOF panel differs from the v8 frozen OOF digest")


class PublicSource:
    def __init__(self, cfg, rec):
        self.cfg, self.rec = cfg, rec
        self.closures = {l: Closure(l, cfg, rec) for l in LANES}
        self._cohort = {}
        self._intake = None

    def cohort(self, name):
        if name not in self._cohort:
            from ecg_public_selection_v8.work import load_public
            cl = self.closures[name]
            for f in ("intake_receipt.json",):
                cl.check(V8 / "intake" / name / f)
            for f in ("cohort.parquet", "memberships.parquet"):
                cl.check(V8 / "intake" / name / "private" / f)
            self.rec.call("ecg_public_selection_v8.work.load_public",
                          f"{name}: authenticated Cohort object (holds every row's label in memory) + memberships")
            self._cohort[name] = load_public(name)
        return self._cohort[name]

    def smart_intake(self):
        if self._intake is None:
            from ecg_public_selection_v8.smart import intake
            self.rec.call("ecg_smart_validation_v4.core.Intake", "SMART derivation dataset (labels used for T rows)")
            self._intake = intake()
        return self._intake

    def contexts(self):
        out = [f"smart_transport/full/r{r}" for r in REPEATS]
        from ecg_public_selection_v8.data import context_ids
        for name in PUBLIC:
            out += context_ids(name)
        return out

    def store(self, ctx):
        lane, rest = ctx.split("/", 1)
        return V8 / "private" / lane / "contexts" / rest

    def resolve(self, ctx):
        lane = ctx.split("/")[0]
        return self._transport(ctx) if lane == "smart_transport" else self._public(ctx)

    def _parent(self, cl, store, fz, ctx, refs, encoder):
        pc = store / "fits/ebm__main__parent/completion.json"
        refs.append(_ref("parent_completion", pc, cl.check(pc), cl.receipt["generation"]))
        comp = C.read(pc)
        if comp["identity"]["ctx"] != ctx or comp["identity"]["role"] != "ebm/main/parent":
            raise C.IntegrityError(f"{ctx}: parent identity")
        mp = store / "fits/ebm__main__parent" / comp["attempt"] / "model.joblib"
        mh = cl.check(mp)
        if mh != comp["files"]["model.joblib"] or mh != fz["models"]["main_parent"]:
            raise C.IntegrityError(f"{ctx}: parent model differs from completion/freeze")
        refs.append(_ref("parent_model", mp, mh, cl.receipt["generation"]))
        out = {"parent_model_path": C.rel(mp), "parent_model_sha256": mh}
        if encoder:
            ep = store / "fits/ebm__main__parent" / comp["attempt"] / "encoder.json"
            eh = cl.check(ep)
            if eh != comp["files"]["encoder.json"] or C.read(ep)["digest"] != fz["encoders"]["main_parent"]:
                raise C.IntegrityError(f"{ctx}: parent encoder differs from completion/freeze")
            refs.append(_ref("parent_encoder", ep, eh, cl.receipt["generation"]))
            out.update({"encoder_path": C.rel(ep), "encoder_sha256": eh})
        return out

    def _public(self, ctx):
        from ecg_public_selection_v8 import common as V8C
        from ecg_public_selection_v8.data import memberships
        name = ctx.split("/")[0]
        cl = self.closures[name]
        co, tab = self.cohort(name)
        mem = memberships(tab, ctx)
        store = self.store(ctx)
        refs = []
        fzp = store / "context_freeze.json"
        refs.append(_ref("context_freeze", fzp, cl.check(fzp), cl.receipt["generation"]))
        fz = C.read(fzp)
        parts, shas = [], []
        for f in mem["cal"]:
            df, ms = _held(cl, store, f["j"], ctx, f["V"], f["D"], refs)
            parts.append(df)
            shas.append(ms)
        P = mem["P"]
        oof = _panel(parts, P, np.concatenate([mem["E"], mem["other"]]), ctx)
        _common_checks(ctx, fz, shas, oof, refs)
        y = np.asarray(co.labels(P)).astype(np.int8)
        keys = np.asarray(co.keys[P]).astype(str)
        train = pd.DataFrame({"row_key": keys, "row": P, "cal_fold": oof.cal_fold.to_numpy(np.int64),
                              "z_base": oof.z_base.to_numpy(np.float64), "I_raw": oof.I_raw.to_numpy(np.float64),
                              "label": y})
        par = self._parent(cl, store, fz, ctx, refs, True)
        E = mem["E"]
        p = ctx.split("/")
        info = {"context_id": ctx, "block": name, "dataset": name, "lane": p[1], "repeat": int(p[2][1:]),
                "fold": int(p[3][1:]), "half": int(p[4][1:]) if p[1] == "half" else None,
                "cohort_role": "distinct_endpoint_method_replication",
                "training_fraction": "full" if p[1] == "full" else "half",
                "source_seal": cl.receipt, "eval_kind": "v8_public_parent", **par,
                "train_rows_digest": V8C.ids_digest(P), "eval_rows_digest": V8C.ids_digest(E),
                "opposite_half_rows_digest": V8C.ids_digest(mem["other"]),
                "cal_fold_digests": [V8C.ids_digest(f["V"]) for f in mem["cal"]],
                "n_train": int(len(P)), "n_eval": int(len(E)), "n_opposite_half": int(len(mem["other"])),
                "eval_keys_digest": C.keys_digest(np.asarray(co.keys[E]).astype(str)),
                "row_key_convention": "public cohort row_key (authenticated v8 cohort.parquet)",
                "v8_store": C.rel(store), "refs": refs}
        return info, train

    def _transport(self, ctx):
        from ecg_public_selection_v8 import common as V8C
        cl = self.closures["smart_transport"]
        store = self.store(ctx)
        refs = []
        mpth = store / "memberships.json"
        refs.append(_ref("memberships", mpth, cl.check(mpth), cl.receipt["generation"]))
        mj = C.read(mpth)
        T = np.asarray(mj["T"], np.int64)
        fzp = store / "context_freeze.json"
        refs.append(_ref("context_freeze", fzp, cl.check(fzp), cl.receipt["generation"]))
        fz = C.read(fzp)
        parts, shas = [], []
        for f in mj["cal"]:
            V = np.asarray(f["V"], np.int64)
            df, ms = _held(cl, store, f["j"], ctx, V, np.setdiff1d(T, V), refs)
            parts.append(df)
            shas.append(ms)
        oof = _panel(parts, T, np.array([], np.int64), ctx)
        _common_checks(ctx, fz, shas, oof, refs)
        it = self.smart_intake()
        if not np.array_equal(np.sort(np.asarray(it.final_sets(int(ctx.split("r")[-1]))["rows"], np.int64)), T):
            raise C.IntegrityError(f"{ctx}: SMART final training rows differ from memberships.json")
        y = np.asarray(it.ds.labels(T)).astype(np.int8)
        train = pd.DataFrame({"row_key": [f"smart_derivation:{r}" for r in T], "row": T,
                              "cal_fold": oof.cal_fold.to_numpy(np.int64), "z_base": oof.z_base.to_numpy(np.float64),
                              "I_raw": oof.I_raw.to_numpy(np.float64), "label": y})
        par = self._parent(cl, store, fz, ctx, refs, False)
        d = self.cfg_v8()["datasets"]["smart_transport"]
        ep = C.REPO / d["evaluation_path"]
        eh = self.rec.hash(ep)
        if eh != d["evaluation_sha256"]:
            raise C.IntegrityError("SMART external validation CSV hash differs")
        refs.append(_ref("evaluation_predictor_source", ep, eh, "configs/public_selection_v8.json"))
        n = int(d["evaluation_rows"])
        info = {"context_id": ctx, "block": "smart_transport", "dataset": "smart_transport", "lane": "full",
                "repeat": int(ctx.split("r")[-1]), "fold": None, "half": None,
                "cohort_role": "retrospective_geographic_evaluation", "training_fraction": "full",
                "source_seal": cl.receipt, "eval_kind": "v8_transport_parent", **par,
                "train_rows_digest": V8C.ids_digest(T), "eval_rows_digest": None,
                "cal_fold_digests": [V8C.ids_digest(np.asarray(f["V"], np.int64)) for f in mj["cal"]],
                "n_train": int(len(T)), "n_eval": n, "n_opposite_half": 0,
                "eval_keys_digest": C.keys_digest([f"smart_external:{i}" for i in range(n)]),
                "evaluation_path": C.rel(ep), "evaluation_sha256": eh,
                "row_key_convention": "training smart_derivation:{derivation row index}; evaluation "
                                      "smart_external:{zero-based data-row ordinal}",
                "v8_store": C.rel(store), "refs": refs}
        return info, train

    def cfg_v8(self):
        return C.read(C.REPO / "configs/public_selection_v8.json")


class DevSource:
    def __init__(self, cfg, rec):
        from ecg_smart_nested_v7.common import make_intake
        from ecg_smart_nested_v7.sources import Touched, V6Index, registry
        from ecg_smart_recipe_v6.sources import V5Index
        self.rec = rec
        self.touched = Touched()
        rec.call("ecg_smart_nested_v7.common.make_intake", "v5 DevIntake (SMART derivation; labels used for T rows)")
        self.intake = make_intake()
        rec.call("ecg_smart_nested_v7.sources.registry", "authenticated 45-context v6/v5 registry")
        self.reg = {r["context"]: r for r in registry(self.intake, self.touched)}
        self.v6 = V6Index(self.touched)
        self.v5 = V5Index(self.touched)
        from ecg_smart_nested_v7.common import V5_ROOT, V6_ROOT
        self.V5, self.V6 = V5_ROOT, V6_ROOT
        self.man = {json.loads(x)["parent_id"]: json.loads(x) for x in
                    (V6_ROOT / "intake/source_manifest.jsonl").read_text().splitlines()}

    def contexts(self):
        return [f"smart_development/{p}" for p in self.reg]

    def _paths(self, pid):
        m = self.man[pid]
        if m["category"] == "reuse_parent_reuse_v5_clones_and_profiles":
            d = m["v5_parent_dir"]
            def chk(name):
                h = self.v5.check(f"{d}/{name}")
                if h != m["v5_files"][name]:
                    raise C.IntegrityError(f"{pid}: v5 {name} differs from the v6 manifest")
                return self.V5 / d / name, h, "v5 ARTIFACT_INDEX/F2 + v6 source manifest v5_files"
        else:
            d = f"private/contexts/{pid}"
            def chk(name):
                return self.V6 / d / name, self.v6.check(f"{d}/{name}"), "v6 ARTIFACT_INDEX/F2"
        return chk

    def resolve(self, ctx):
        from ecg_smart_interactions.core import array_digest
        pid = ctx.split("/", 1)[1]
        r = self.reg[pid]
        chk = self._paths(pid)
        refs = []
        cp = C.REPO / r["component_path"]
        if self.rec.hash(cp) != r["component_sha256"]:
            raise C.IntegrityError(f"{ctx}: component cache hash")
        refs.append(_ref("component_oof", cp, r["component_sha256"], r["component_source"]))
        df = pd.read_parquet(cp, columns=["row_index", "cal_fold", "z_base", "I_raw", "p_native"])
        sets = self.intake.parent_sets(pid)
        T, E = sets["rows"], sets["eval"]
        rows = df.row_index.to_numpy(np.int64)
        if len(np.unique(rows)) != len(rows) or not np.array_equal(np.sort(rows), T):
            raise C.IntegrityError(f"{ctx}: OOF rows do not cover the training rows exactly once")
        if set(rows.tolist()) & set(E.tolist()):
            raise C.IntegrityError(f"{ctx}: evaluation row in the OOF panel")
        if array_digest(T) != r["train_rows_digest"] or array_digest(E) != r["eval_rows_digest"]:
            raise C.IntegrityError(f"{ctx}: membership digest")
        fold = np.full(len(rows), -1, np.int64)
        labels_seen = sorted(set(df.cal_fold.tolist()))
        if len(labels_seen) != 3:
            raise C.IntegrityError(f"{ctx}: expected three calibration folds")
        for j, (_, va) in enumerate(sets["cal"]):
            hit = [c for c in labels_seen if np.array_equal(np.sort(rows[df.cal_fold.to_numpy() == c]), va)]
            if len(hit) != 1:
                raise C.IntegrityError(f"{ctx}: calibration fold {j} not matched by the cache")
            fold[df.cal_fold.to_numpy() == hit[0]] = j
        lp, lh, lby = chk("oof_labels.parquet")
        refs.append(_ref("oof_labels", lp, lh, lby))
        lab = pd.read_parquet(lp, columns=["row_index", "label"]).set_index("row_index")
        y_cache = lab.loc[rows, "label"].to_numpy().astype(np.int8)
        y = np.asarray(self.intake.ds.labels(rows)).astype(np.int8)
        if not np.array_equal(y, y_cache):
            raise C.IntegrityError(f"{ctx}: cache training labels differ from the derivation labels")
        ep, eh, eby = chk("eval_components.parquet")
        refs.append(_ref("eval_components_cache", ep, eh, eby))
        pnat = float(np.max(np.abs(expit(df.z_base.to_numpy()) - df.p_native.to_numpy())))
        train = pd.DataFrame({"row_key": [f"smart_derivation:{v}" for v in rows], "row": rows, "cal_fold": fold,
                              "z_base": df.z_base.to_numpy(np.float64), "I_raw": df.I_raw.to_numpy(np.float64),
                              "label": y}).sort_values("row", kind="stable").reset_index(drop=True)
        info = {"context_id": ctx, "block": "smart_development", "dataset": "smart_development", "lane": r["lane"],
                "repeat": r["repeat"], "fold": r["fold"], "half": r["half"],
                "cohort_role": "exploratory_development_sensitivity", "training_fraction": r["lane"],
                "source_seal": {"v7_registry": "ecg_smart_nested_v7.sources.registry", "category": r["category"],
                                "v6_F0_sha256": self.v6.f0_sha256, "v5_F2_sha256": self.v5.f2_sha256},
                "eval_kind": "dev_cache", "parent_model_sha256": r["parent_model_sha256"],
                "eval_cache_path": C.rel(ep), "eval_cache_sha256": eh,
                "train_rows_digest": r["train_rows_digest"], "eval_rows_digest": r["eval_rows_digest"],
                "opposite_half_rows_digest": r["other_half_rows_digest"],
                "cal_fold_digests": [array_digest(va) for _, va in sets["cal"]],
                "cache_fold_labels": labels_seen,
                "n_train": int(len(T)), "n_eval": int(len(E)), "n_opposite_half": int(r["n_other_half"]),
                "eval_keys_digest": C.keys_digest([f"smart_derivation:{v}" for v in E]),
                "train_p_native_max_abs": pnat,
                "row_key_convention": "smart_derivation:{derivation row_index}", "refs": refs}
        return info, train

    def eval_rows(self, ctx):
        return self.intake.parent_sets(ctx.split("/", 1)[1])["eval"]


def _csv(path):
    return list(csv.DictReader(io.StringIO(path.read_text())))


def historical_arms(cfg, rec, closures):
    rows = []
    for lane in LANES:
        p = V8 / f"recovery_a1/lanes/{lane}/exports/arm_references.csv"
        h = closures[lane].check(p)
        for r in _csv(p):
            rows.append({"source_experiment": f"v8_recovery_a1/{lane}", "source_status": closures[lane].active["status"],
                         "source_table": C.rel(p), "source_table_sha256": h, "context_id": r["context_id"],
                         "arm": r["arm"], "historical_status": r["status"], "profile_key": r["profile_key"],
                         "prediction_path": r["prediction_path"], "prediction_sha256": r["prediction_sha256"],
                         "cutoff": r["cutoff"], "selector_freeze_sha256": r["selector_freeze_sha256"],
                         "provenance": r["provenance"]})
    ap = A2 / "seal/ACTIVE.json"
    if rec.hash(ap) != cfg["source_sha256"][C.rel(ap)]:
        raise C.IntegrityError("A2 ACTIVE differs")
    act = C.read(ap)
    gen = C.REPO / act["generation"]
    if rec.hash(gen / "ARTIFACT_INDEX.json") != act["index_sha256"]:
        raise C.IntegrityError("A2 index differs from ACTIVE")
    a2by = {e["path"]: e["sha256"] for e in C.read(gen / "ARTIFACT_INDEX.json")["artifacts"]}
    a2status = C.read(gen / "completion.json")["category"]
    p = A2 / "exports/arm_references.csv"
    h = rec.hash(p)
    if a2by.get(C.rel(p)) != h:
        raise C.IntegrityError("A2 arm references not sealed")
    for r in _csv(p):
        rows.append({"source_experiment": "v8_diabetes_a2", "source_status": a2status, "source_table": C.rel(p),
                     "source_table_sha256": h, "context_id": r["context_id"], "arm": r["arm"],
                     "historical_status": r["status"], "profile_key": r["profile_key"],
                     "prediction_path": r["prediction_path"], "prediction_sha256": r["prediction_sha256"],
                     "cutoff": r["cutoff"], "selector_freeze_sha256": r["selector_freeze_sha256"],
                     "provenance": r["provenance"]})
    p = V7A2 / "arm_references.csv"
    h = rec.hash(p)
    if h != cfg["source_sha256"][C.rel(p)]:
        raise C.IntegrityError("v7 A2 arm references differ")
    ov = cfg["smart_development_alias_source"]["selector_freeze_overrides"]
    ovh = {k: rec.hash(C.REPO / v) for k, v in ov.items()}
    an = C.read(C.REPO / "configs/smart_nested_analysis_v7.json")
    if an["selector_freeze_overrides"] != ov:
        raise C.IntegrityError("v7 analysis config overrides differ from the v9 configuration")
    for r in _csv(p):
        key = f"{r['context']}::{r['arm']}"
        if key in ovh and r["selector_freeze_sha256"] != ovh[key]:
            raise C.IntegrityError(f"v7 override not applied in arm references: {key}")
        rows.append({"source_experiment": "smart_nested_v7_a2", "source_status": "A2_RECOVERY_SEALED",
                     "source_table": C.rel(p), "source_table_sha256": h,
                     "context_id": f"smart_development/{r['context']}", "arm": r["arm"],
                     "historical_status": r["kind"], "profile_key": r["profile_key"],
                     "alpha_column": r["alpha"], "prediction_path": r["source_path"],
                     "prediction_sha256": r["source_sha256"], "cutoff": r["cutoff"],
                     "selector_freeze_sha256": r["selector_freeze_sha256"], "provenance": r["producer"],
                     "selector_override": ov.get(key)})
    return rows


def alpha_of_profile_key(row):
    pk = row["profile_key"]
    if row.get("alpha_column") not in (None, ""):
        a = float(row["alpha_column"])
        if not pk.endswith(f"alpha_{str(a).replace('.', 'p')}"):
            raise C.IntegrityError(f"alpha column and profile key disagree: {pk} {a}")
        return a
    if pk.startswith("alpha_"):
        return float(pk[len("alpha_"):].replace("p", "."))
    return None


def _score_dir(env, ctx):
    return env.p("private/contexts", C.slug(ctx), "scoring")


def _next_attempt(d, limit):
    d.mkdir(parents=True, exist_ok=True)
    prev = sorted(int(p.name.split("_")[1]) for p in d.glob("attempt_*") if p.is_dir())
    n = (prev[-1] + 1) if prev else 1
    if n > limit:
        raise C.IntegrityError(f"scoring attempt budget exhausted in {d}")
    (d / f"attempt_{n}").mkdir()
    return n


def first_contexts(contexts):
    out = {}
    for c in sorted(contexts):
        out.setdefault(c.split("/")[0], c)
    return set(out.values())


def _public_matrix(self, info):
    from ecg_public_selection_v8.data import memberships
    from ecg_public_selection_v8.work import PublicLane
    ctx = info["context_id"]
    if info["eval_kind"] == "v8_public_parent":
        co, tab = self.cohort(info["dataset"])
        mem = memberships(tab, ctx)
        view = co.predictor_view(mem["E"])
        ep = C.REPO / info["encoder_path"]
        if C.filehash(ep) != info["encoder_sha256"]:
            raise C.IntegrityError(f"{ctx}: encoder changed")
        X = PublicLane(co, mem, "").apply_view(C.read(ep), view)
        return np.asarray(view.keys).astype(str), X
    from ecg_smart_validation_v4.external import read_predictors
    ep = C.REPO / info["evaluation_path"]
    if C.filehash(ep) != info["evaluation_sha256"]:
        raise C.IntegrityError("SMART external CSV changed")
    names = list(self.smart_intake().fs("F").names)
    X, _, _ = read_predictors(ep, names)
    X = np.asarray(X, np.float64)
    if X.shape != (info["n_eval"], 74):
        raise C.IntegrityError(f"SMART external predictor shape {X.shape}")
    return np.array([f"smart_external:{i}" for i in range(len(X))]), X


def _public_evaluation(self, env, info):
    import time as _t

    import joblib

    from ecg_smart_recipe_v6.pipeline import raw_components
    ctx = info["context_id"]
    sd = _score_dir(env, ctx)
    n = _next_attempt(sd, 2)
    ad = sd / f"attempt_{n}"
    mp = C.REPO / info["parent_model_path"]
    if C.filehash(mp) != info["parent_model_sha256"]:
        raise C.IntegrityError(f"{ctx}: parent model changed")
    env.event("parent_scoring_start", context=ctx, attempt=n, pass_kind="scientific")
    t0 = _t.time()
    keys, X = _public_matrix(self, info)
    comps = raw_components(joblib.load(mp), X)
    sec = _t.time() - t0
    df = pd.DataFrame({"row_key": pd.array(keys, dtype="string"), "z_base": comps["z_base"],
                       "I_raw": comps["I_raw"], "p_native": comps["p_native"]})
    h = C.write_parquet(df, ad / "eval_components.parquet")
    rec = {"context_id": ctx, "kind": "scientific_parent_scoring", "attempt": n, "parent_model_sha256":
           info["parent_model_sha256"], "encoder_sha256": info.get("encoder_sha256"), "n": int(len(keys)),
           "row_order_digest": C.keys_digest(keys), "components_sha256": h,
           "components_path": env.relp(ad / "eval_components.parquet"),
           "score_reconstruction_max_abs": comps["score_reconstruction_max_abs"],
           "alpha_one_probability_max_abs": comps["alpha_one_probability_max_abs"], "n_pairs": comps["n_pairs"],
           "seconds": sec, "utc": C.utc(), "evaluation_labels_accessed": False,
           "interface": "Cohort.predictor_view + PublicLane.apply_view + raw_components"
           if info["eval_kind"] == "v8_public_parent" else "external.read_predictors (outcome excluded) + raw_components"}
    C.write(ad / "receipt.json", rec)
    C.write(sd / "completion.json", {"attempt": f"attempt_{n}", "receipt_sha256": C.filehash(ad / "receipt.json")})
    env.event("parent_scoring_finish", context=ctx, attempt=n, pass_kind="scientific", seconds=sec)
    if ctx in first_contexts(self.contexts()):
        env.event("reload_check_start", context=ctx, pass_kind="verification")
        t1 = _t.time()
        keys2, X2 = _public_matrix(self, info)
        c2 = raw_components(joblib.load(mp), X2)
        same = bool(np.array_equal(keys2, keys) and all(np.array_equal(c2[k], comps[k])
                                                         for k in ("z_base", "I_raw", "p_native")))
        C.write(sd / "reload_check.json", {"context_id": ctx, "kind": "reload_verification", "identical": same,
                                            "n": int(len(keys2)), "seconds": _t.time() - t1, "utc": C.utc()})
        env.event("reload_check_finish", context=ctx, pass_kind="verification", identical=same)
        if not same:
            raise C.IntegrityError(f"{ctx}: reload verification differs")
    return {"keys": keys, "z_base": comps["z_base"], "I_raw": comps["I_raw"], "components_sha256": h,
            "source_sha256": info["parent_model_sha256"], "receipt": rec}


def _dev_evaluation(self, env, info):
    ctx = info["context_id"]
    ep = C.REPO / info["eval_cache_path"]
    h = C.filehash(ep)
    if h != info["eval_cache_sha256"]:
        raise C.IntegrityError(f"{ctx}: evaluation component cache changed")
    df = pd.read_parquet(ep, columns=["row_index", "z_base", "I_raw", "p_native"])
    E = np.asarray(self.eval_rows(ctx), np.int64)
    r = df.row_index.to_numpy(np.int64)
    if len(np.unique(r)) != len(r) or not np.array_equal(np.sort(r), E):
        raise C.IntegrityError(f"{ctx}: evaluation cache rows differ from the outer evaluation rows")
    df = df.set_index("row_index").loc[E]
    z, I = df.z_base.to_numpy(np.float64), df.I_raw.to_numpy(np.float64)
    pn = float(np.max(np.abs(expit(z) - df.p_native.to_numpy(np.float64))))
    rec = {"context_id": ctx, "kind": "authenticated_cache_reuse", "cache_path": info["eval_cache_path"],
           "cache_sha256": h, "n": int(len(E)), "cache_rows_sorted": bool(np.array_equal(r, E)),
           "p_native_vs_expit_z_max_abs": pn, "parent_model_sha256": info["parent_model_sha256"],
           "model_inference": False, "utc": C.utc()}
    C.write(_score_dir(env, ctx) / "cache_receipt.json", rec)
    env.event("dev_cache_applied", context=ctx)
    return {"keys": np.array([f"smart_derivation:{v}" for v in E]), "z_base": z, "I_raw": I,
            "components_sha256": h, "source_sha256": h, "receipt": rec}


PublicSource.evaluation = _public_evaluation
DevSource.evaluation = _dev_evaluation


def real_sources(cfg):
    import resource
    rec = Recorder()
    protected = check_config_sources(cfg, rec)
    pub = PublicSource(cfg, rec)
    dev = DevSource(cfg, rec)
    hist = historical_arms(cfg, rec, pub.closures)
    by = {b: pub for b in LANES}
    by["smart_development"] = dev
    return {"providers": [pub, dev], "by_block": by, "recorder": rec, "historical_arms": hist,
            "protected": protected, "touched": dict(sorted(dev.touched.files.items())),
            "never_opened": list(LABEL_FILES_NEVER_OPENED),
            "memory": {"maxrss_mb_at_intake": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6},
            "label_access": (
                "Public lanes: ecg_public_selection_v8.work.load_public materializes a Cohort object that may hold "
                "labels for every cohort row in memory; v9 calls Cohort.labels only on training rows P and scores "
                "evaluation rows through Cohort.predictor_view. SMART: the v4 and v5 derivation intakes hold every "
                "derivation label in memory; v9 uses labels only for training rows. SMART development training "
                "labels are also cross-checked against the authenticated oof_labels cache. v9 code never opens "
                "evaluation_labels.parquet or eval_labels.parquet and reads the SMART external CSV only through the "
                "predictor allowlist reader.")}
