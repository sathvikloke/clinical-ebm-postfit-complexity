





from __future__ import annotations

import time
import traceback
import uuid

import joblib
import numpy as np
import pandas as pd

from ecg_smart_capacity_v3 import science as S3
from ecg_smart_interactions.estimators import apply_sigmoid
from ecg_smart_nested_v7 import nesting as N
from ecg_smart_nested_v7_a2 import bags as B
from ecg_smart_recipe_v6.pipeline import profile_raw, raw_components
from ecg_smart_validation_v4 import final as V4F

from . import common as C
from . import work as W

FIXED_RECIPE = {"kind": "ebm", "k": 50, "bins": 16, "max_bins": 128, "reg_lambda": 1.0}
V4_ROOT = C.REPO / "artifacts/smart_validation/v4"
CONTROLS = ("ADD_F", "HGB4_F")
_INTAKE = {}


def intake():
    if "i" not in _INTAKE:
        from ecg_smart_validation_v4.core import Intake
        _INTAKE["i"] = Intake()
    return _INTAKE["i"]


class SmartLane:
    name = "smart_transport"

    def __init__(self, repeat: int, f0: str):
        it = intake()
        self.ds, self.fs = it.ds, it.fs("F")
        self.settings = S3.Settings()
        self.repeat = int(repeat)
        self.ctx = f"smart_transport/full/r{repeat}"
        self.f0 = f0
        fsets = it.final_sets(repeat)
        T = np.sort(fsets["rows"])
        mem = N.context_memberships(self.ds, repeat, T, fsets["cal"])
        N.validate_context(mem, np.array([], np.int64), groups_of=self.ds.groups_of)
        self.P = T
        self.mem = {"ctx": self.ctx, "P": T, "E": np.array([], np.int64), "other": np.array([], np.int64),
                    "cal": [{"j": f["j"], "V": f["V"], "D": f["D"], "inner": f["inner"], "nested_seed": f["seed"]}
                            for f in mem["folds"]]}
        self.forbidden = np.array([], np.int64)
        self.features = list(self.fs.names)
        self.nominal = np.zeros(len(self.features), bool)

    def labels(self, rows):
        return self.ds.labels(rows)

    def groups_of(self, rows):
        return self.ds.groups_of(rows)

    def prep_fit(self, rows):
        return None, S3.matrix(self.ds, self.fs, np.sort(np.asarray(rows, np.int64)))

    def apply(self, enc, rows):
        return S3.matrix(self.ds, self.fs, np.sort(np.asarray(rows, np.int64)))

    def bags(self, rows):
        rows = np.sort(np.asarray(rows, np.int64))
        seeds = [int(S3.seed(self.repeat, rows, "bag", b)) for b in range(4)]
        return W.cached_bags(self.name, rows, seeds, self.labels(rows), self.groups_of(rows))

    def build_ebm(self, k, rows):
        rows = np.sort(np.asarray(rows, np.int64))
        s = int(S3.seed(self.repeat, rows, "learner"))
        model, params, family = V4F.build(self.settings, self.fs, FIXED_RECIPE, s)
        if family != "native" or k != 50:
            raise C.IntegrityError("SMART transport fits only the fixed native recipe")
        base = {kk: vv for kk, vv in params.items() if kk not in ("feature_types", "random_state", "interactions")}
        if base != W.EBM_BASE or params["interactions"] != 50 or set(params["feature_types"]) != {"continuous"}:
            raise C.IntegrityError("SMART constructor differs from the fixed v8 EBM constructor")
        return model, params, s


def run_smart_context(repeat: int, f0: str, registry: dict, session: str) -> dict:
    t0 = time.time()
    lane = SmartLane(repeat, f0)
    store = W.ctx_dir(lane.name, lane.ctx)
    if (store / "context_completion.json").exists():
        return {"ctx": lane.ctx, "status": "already_complete"}
    store.mkdir(parents=True, exist_ok=True)
    ledger = W.make_ledger(registry, session)
    try:
        C.write(store / "memberships.json", membership_record(lane))
        main = W.main_menu(lane, ledger, store, {})
        fz = W.context_freeze(lane, store, main, None)
        C.write(store / "context_completion.json", {"ctx": lane.ctx, "status": "trained_and_frozen",
                                                    "freeze_sha256": fz["sha"], "seconds": time.time() - t0,
                                                    "maxrss_mb": C.maxrss_mb(), "utc": C.utc()})
        return {"ctx": lane.ctx, "status": "complete", "seconds": time.time() - t0}
    except BaseException as exc:
        C.write(store / f"failure_{uuid.uuid4().hex[:8]}.json",
                {"ctx": lane.ctx, "error": type(exc).__name__, "message": str(exc)[:2000],
                 "traceback": traceback.format_exc()[-4000:], "utc": C.utc()})
        return {"ctx": lane.ctx, "status": "failed", "error": f"{type(exc).__name__}: {str(exc)[:300]}"}


def membership_record(lane) -> dict:
    return {"ctx": lane.ctx, "repeat": lane.repeat, "T": [int(v) for v in lane.P],
            "cal": [{"j": f["j"], "V": [int(v) for v in f["V"]], "nested_seed": int(f["nested_seed"]),
                     "inner_W": [[int(v) for v in i["W"]] for i in f["inner"]]} for f in lane.mem["cal"]],
            "source": "ecg_smart_validation_v4.core.Intake.final_sets + ecg_smart_nested_v7.nesting."
                      "context_memberships (derive_seed purpose final_calibration_assignment on D_j)"}



def authenticate_controls(cfg) -> dict:

    sb = cfg["source_bindings"]
    for rel_, h in sb.items():
        if C.filehash(C.REPO / rel_) != h:
            raise C.IntegrityError(f"source binding changed: {rel_}")
    f2 = C.read(V4_ROOT / "freezes/F2.json")
    if f2["artifact_index_sha256"] != C.filehash(V4_ROOT / "ARTIFACT_INDEX.json"):
        raise C.IntegrityError("v4 F2 does not bind its artifact index")
    inv_p = C.REPO / "docs/results/smart_validation_v4/external/export_inventory.json"
    fin_p = C.REPO / "docs/results/smart_validation_v4/final_inventory.json"
    inv = C.read(inv_p)
    d = cfg["datasets"]["smart_transport"]
    if inv["source_sha256"] != d["evaluation_sha256"] or inv["rows_parsed"] != d["evaluation_rows"]:
        raise C.IntegrityError("v4 export inventory source/rows differ")
    out = []
    order = None
    for arm in CONTROLS:
        for r in C.REPEATS:
            e = next(x for x in inv["exports"] if x["arm"] == arm and x["repeat"] == r)
            p = V4_ROOT / e["path"]
            h = C.filehash(p)
            if h != e["sha256"]:
                raise C.IntegrityError(f"{arm} r{r}: export bytes differ from the sealed inventory")
            df = pd.read_parquet(p)
            if len(df) != d["evaluation_rows"] or not np.array_equal(df.external_row.to_numpy(),
                                                                     np.arange(d["evaluation_rows"])):
                raise C.IntegrityError(f"{arm} r{r}: row identity/order differs")
            if (df.source_sha256 != d["evaluation_sha256"]).any() or (df.arm != arm).any() or (df.repeat != r).any():
                raise C.IntegrityError(f"{arm} r{r}: source/arm/repeat columns differ")
            cut = float(e["cutoff_repr"])
            if not np.array_equal(df.policy_positive.to_numpy(), df.calibrated.to_numpy() >= cut):
                raise C.IntegrityError(f"{arm} r{r}: policy bits differ from the sealed cutoff")
            order = order if order is not None else df.external_row.to_numpy()
            out.append({"arm": arm, "repeat": r, "path": C.rel(p), "sha256": h, "rows": int(len(df)),
                        "cutoff_repr": e["cutoff_repr"], "model_sha256": e["model_sha256"],
                        "calibrator_sha256": e.get("calibrator_sha256"), "physical_owner": e.get("physical_owner"),
                        "raw_digest": C.float_digest(df.raw), "calibrated_digest": C.float_digest(df.calibrated),
                        "row_order_digest": C.ids_digest(np.array([f"smart_external:{i}" for i in df.external_row],
                                                                  dtype=object))})
    return {"v4_F2_sha256": C.filehash(V4_ROOT / "freezes/F2.json"),
            "v4_index_sha256": C.filehash(V4_ROOT / "ARTIFACT_INDEX.json"),
            "export_inventory_sha256": C.filehash(inv_p), "final_inventory_sha256": C.filehash(fin_p),
            "controls": out, "method": "hash/schema/row-order/cutoff-bit verification only; no model load, "
                                       "no refit, no hgb4_bridge, no analysis loader"}


def score_transport(cfg, f1_sha: str) -> dict:


    from ecg_smart_validation_v4.external import read_predictors
    d = cfg["datasets"]["smart_transport"]
    path = C.REPO / d["evaluation_path"]
    if C.filehash(path) != d["evaluation_sha256"]:
        raise C.IntegrityError("release-test source hash differs")
    it = intake()
    names = list(it.fs("F").names)
    X, missing, header = read_predictors(path, names)
    X = np.asarray(X, np.float64)
    if X.shape != (d["evaluation_rows"], 74):
        raise C.IntegrityError(f"release predictor shape {X.shape}")
    keys = np.array([f"smart_external:{i}" for i in range(len(X))], dtype=object)
    f1 = C.read(C.ROOT / "freezes/F1_smart_transport.json")
    ctrl = {(c["arm"], c["repeat"]): c for c in f1["controls"]["controls"]}
    refs, calls = [], []
    for r in C.REPEATS:
        ctx = f"smart_transport/full/r{r}"
        store = W.ctx_dir("smart_transport", ctx)
        fz_p = store / "context_freeze.json"
        if C.filehash(fz_p) != f1["contexts"][ctx]["freeze_sha256"]:
            raise C.IntegrityError(f"{ctx}: freeze changed after F1")
        fz = C.read(fz_p)
        comp = C.read(store / "fits/ebm__main__parent/completion.json")
        mp = store / "fits/ebm__main__parent" / comp["attempt"] / "model.joblib"
        if C.filehash(mp) != fz["models"]["main_parent"]:
            raise C.IntegrityError(f"{ctx}: parent bytes differ from the freeze")
        t = time.perf_counter()
        comps = raw_components(joblib.load(mp), X)
        calls.append({"ctx": ctx, "purpose": "scientific release-test component pass", "seconds": time.perf_counter() - t})
        again = raw_components(joblib.load(mp), X)
        calls.append({"ctx": ctx, "purpose": "save/reload reproduction check (not a new evaluation)"})
        if not (np.array_equal(again["z_base"], comps["z_base"]) and np.array_equal(again["I_raw"], comps["I_raw"])):
            raise C.IntegrityError("SMART parent reload not exact")
        preds = {}
        for a, pk in zip(C.ALPHAS, C.PROFILE_KEYS):
            raw = profile_raw(comps["z_base"], comps["I_raw"], a)
            cal, nclip = apply_sigmoid(fz["finals"][pk], raw)
            preds[pk] = W._write_pred(store, pk, keys, raw, cal, fz["thresholds"][pk]["cutoff"],
                                      {"ctx": ctx, "alpha": a, "family": "main_ebm_profile",
                                       "model_sha256": fz["models"]["main_parent"],
                                       "calibrator_digest": C.digest(fz["finals"][pk]), "logit_clipped": nclip,
                                       "external_row": "row_key suffix = zero-based release CSV data-row ordinal",
                                       "score_reconstruction_max_abs": comps["score_reconstruction_max_abs"],
                                       "alpha_one_probability_max_abs": comps["alpha_one_probability_max_abs"]})
        for s in C.SELECTORS:
            pk = fz["selectors"][s]["selected_profile"]
            m = preds[pk]
            refs.append(_ref(ctx, s, pk, m, fz_p, f"selector {s} ({fz['selectors'][s]['grid']})"))
        refs.append(_ref(ctx, "GLOBAL", "alpha_1p0", preds["alpha_1p0"], fz_p, "unedited native EBM (alpha 1)"))
        for arm in CONTROLS:
            c = ctrl[(arm, r)]
            refs.append({"dataset_id": "smart_transport", "context_id": ctx, "arm": arm, "status": "complete",
                         "profile_key": f"v4:{arm}:r{r}", "prediction_path": c["path"], "prediction_sha256": c["sha256"],
                         "row_order_digest": c["row_order_digest"], "raw_digest": c["raw_digest"],
                         "calibrated_digest": c["calibrated_digest"], "cutoff": c["cutoff_repr"],
                         "selector_freeze_sha256": None,
                         "provenance": f"reused historical v4 export (tuned {arm}); unchanged, aliased by hash"})
    return {"refs": refs, "calls": calls, "missing_values_by_column_total": int(sum(missing.values())),
            "header_columns": len(header)}


def _ref(ctx, arm, pk, m, fz_p, prov):
    return {"dataset_id": "smart_transport", "context_id": ctx, "arm": arm, "status": "complete", "profile_key": pk,
            "prediction_path": m["path"], "prediction_sha256": m["sha256"], "row_order_digest": m["row_order_digest"],
            "raw_digest": m["raw_digest"], "calibrated_digest": m["calibrated_digest"], "cutoff": m["cutoff_repr"],
            "selector_freeze_sha256": C.filehash(fz_p), "provenance": prov}
