




from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .core import (FOLDS, REPEATS, REPO, V1_ROOT, V3_ROOT, V4_ROOT, IntegrityError, array_digest, digest, filehash,
                   parent_ids, parse_parent, read)

V3_CELL_FILES = ("result.json", "fits.json", "inner_scores.csv", "calibration_oof.parquet", "predictions.parquet",
                 "model.joblib")
V4_STAB_FILES = ("result.json", "fits.json", "calibration_oof.parquet", "predictions.parquet", "model.joblib",
                 "calibrator.json")
HALF_RECIPE = {"kind": "ebm", "bins": 16, "max_bins": 128, "reg_lambda": 1.0, "k": 50}


def rel(p) -> str:
    return str(Path(p).resolve().relative_to(REPO.resolve()))


class Touched:


    def __init__(self):
        self.files = {}

    def hash(self, path) -> str:
        h = filehash(path)
        k = rel(path)
        if k in self.files and self.files[k] != h:
            raise IntegrityError(f"historical file changed during intake: {k}")
        self.files[k] = h
        return h


def _check_files(d: Path, files: dict, names, touched: Touched, where: str):
    if sorted(files) != sorted(names):
        raise IntegrityError(f"{where}: completion binds {sorted(files)}, expected {sorted(names)}")
    for f, h in files.items():
        p = d / f
        if not p.exists():
            raise IntegrityError(f"{where}: bound file {f} missing")
        if touched.hash(p) != h:
            raise IntegrityError(f"{where}: bound file {f} hash differs")


def _clone_roles(traces, role_of) -> dict:
    out = {}
    for t in traces:
        r = role_of(t)
        if r in ("cal_0", "cal_1", "cal_2"):
            if r in out:
                raise IntegrityError(f"duplicate clone role {r}")
            out[r] = t
    if sorted(out) != ["cal_0", "cal_1", "cal_2"]:
        raise IntegrityError(f"clone roles {sorted(out)}")
    return out



def full_parent(intake, repeat, fold, touched: Touched) -> dict:
    alias_p = V3_ROOT / f"aliases/NAT_F_ADAPT/r{repeat}_f{fold}.json"
    touched.hash(alias_p)
    alias = read(alias_p)
    if alias["alias"] != "NAT_F_ADAPT" or alias["input"] != "F" or (alias["repeat"], alias["fold"]) != (repeat, fold):
        raise IntegrityError(f"alias identity {alias_p}")
    comp_p = V3_ROOT / alias["aliased_completion"]
    if touched.hash(comp_p) != alias["aliased_completion_sha256"]:
        raise IntegrityError("aliased completion bytes differ from alias record")
    comp = read(comp_p)
    if comp["identity"]["arm"] != alias["chosen_arm"]:
        raise IntegrityError("alias chosen arm differs from completion arm")
    if comp["files"] != alias["aliased_files"]:
        raise IntegrityError("alias bound files differ from completion files")
    attempt = comp_p.parent / comp["attempt"]
    _check_files(attempt, comp["files"], V3_CELL_FILES, touched, rel(attempt))
    res = read(attempt / "result.json")
    ident = comp["identity"]
    if res["identity"] != ident or res["arm"] != ident["arm"] or (res["repeat"], res["fold"]) != (repeat, fold):
        raise IntegrityError("v3 result identity differs from completion identity")
    spec = res["spec"]
    if spec["family"] != "native" or spec["input"] != "F" or spec["selector"] != "native":
        raise IntegrityError("v3 parent is not a native full-input EBM")
    s = intake.parent_sets(f"full/r{repeat}/f{fold}")
    if ident["train"] != array_digest(s["rows"]) or ident["eval"] != array_digest(s["eval"]):
        raise IntegrityError("v3 parent training/evaluation digests differ from the original partition")
    traces = read(attempt / "fits.json")
    roles = _clone_roles(traces, lambda t: t.get("kind"))
    sel = res["selected_params"]
    recipe = {"kind": "ebm", "k": int(spec["k"]), "bins": int(spec["interaction_bins"]),
              "max_bins": int(sel["max_bins"]), "reg_lambda": float(sel["reg_lambda"])}
    for r, t in roles.items():
        if t["candidate"] != sel or t["candidate_position"] != res["selected_position"]:
            raise IntegrityError(f"v3 {r} trace recipe differs from selected parameters")
    return {"parent_id": f"full/r{repeat}/f{fold}", "family": "full", "repeat": repeat, "fold": fold, "half": None,
            "source_campaign": "smart_capacity_alignment_v3", "source_arm": "NAT_F_ADAPT",
            "source_cell_arm": ident["arm"], "alias_path": rel(alias_p),
            "completion_path": rel(comp_p), "completion_sha256": filehash(comp_p), "attempt_path": rel(attempt),
            "model_path": rel(attempt / "model.joblib"), "model_sha256": comp["files"]["model.joblib"],
            "result_path": rel(attempt / "result.json"), "result_sha256": comp["files"]["result.json"],
            "oof_path": rel(attempt / "calibration_oof.parquet"),
            "oof_sha256": comp["files"]["calibration_oof.parquet"],
            "predictions_path": rel(attempt / "predictions.parquet"),
            "predictions_sha256": comp["files"]["predictions.parquet"],
            "fits_path": rel(attempt / "fits.json"), "source_freeze": ident["freeze"],
            "recipe": recipe, "selected_position": res["selected_position"], "selected_params": sel,
            "capacity_position": alias["capacity_position"], "historical_calibrator": res["calibrator"],
            "historical_cutoff": res["cutoff"],
            "clone_roles": {r: {"source_fits_path": rel(attempt / "fits.json"), "source_role_field": "kind",
                                "source_role": r, "fit_id": t["fit_id"]} for r, t in roles.items()},
            "_traces": roles, "pairs": res["pairs"]}


def half_parent(intake, repeat, fold, half, touched: Touched) -> dict:
    comp_p = V4_ROOT / f"private/stability/STAB_NATIVE50_F/r{repeat}/f{fold}/h{half}/completion.json"
    touched.hash(comp_p)
    comp = read(comp_p)
    if comp["state"] != "completed_verified":
        raise IntegrityError(f"v4 half completion state {comp['state']}")
    ident = comp["identity"]
    if ident["arm"] != "STAB_NATIVE50_F" or (ident["repeat"], ident["fold"], ident["half"]) != (repeat, fold, half):
        raise IntegrityError("v4 half identity")
    if ident["recipe"] != HALF_RECIPE:
        raise IntegrityError(f"v4 half recipe {ident['recipe']} differs from fixed k50/b16/bins128/lambda1")
    attempt = comp_p.parent / comp["attempt"]
    _check_files(attempt, comp["files"], V4_STAB_FILES, touched, rel(attempt))
    res = read(attempt / "result.json")
    if res["identity"] != ident:
        raise IntegrityError("v4 half result identity")
    pid = f"half/r{repeat}/f{fold}/h{half}"
    s = intake.parent_sets(pid)
    if ident["rows"] != array_digest(s["rows"]) or ident["eval"] != array_digest(s["eval"]):
        raise IntegrityError("v4 half rows/eval digests differ from original half assignments")
    if ident["cal"] != [array_digest(tr) for tr, _ in s["cal"]]:
        raise IntegrityError("v4 half calibration-fold digests differ")
    traces = read(attempt / "fits.json")
    roles = _clone_roles(traces, lambda t: t.get("role"))
    for r, t in roles.items():
        if t["recipe"] != HALF_RECIPE or t["kind"] != "stability":
            raise IntegrityError(f"v4 half {r} trace recipe/kind")
    return {"parent_id": pid, "family": "half", "repeat": repeat, "fold": fold, "half": half,
            "source_campaign": "smart_validation_v4", "source_arm": "STAB_NATIVE50_F",
            "source_cell_arm": "STAB_NATIVE50_F", "alias_path": None,
            "completion_path": rel(comp_p), "completion_sha256": filehash(comp_p), "attempt_path": rel(attempt),
            "model_path": rel(attempt / "model.joblib"), "model_sha256": comp["files"]["model.joblib"],
            "result_path": rel(attempt / "result.json"), "result_sha256": comp["files"]["result.json"],
            "oof_path": rel(attempt / "calibration_oof.parquet"),
            "oof_sha256": comp["files"]["calibration_oof.parquet"],
            "predictions_path": rel(attempt / "predictions.parquet"),
            "predictions_sha256": comp["files"]["predictions.parquet"],
            "fits_path": rel(attempt / "fits.json"), "source_freeze": ident["freeze"],
            "recipe": dict(HALF_RECIPE), "selected_position": None, "selected_params": None,
            "capacity_position": None, "historical_calibrator": res["calibration"],
            "historical_cutoff": res["cutoff"],
            "clone_roles": {r: {"source_fits_path": rel(attempt / "fits.json"), "source_role_field": "role",
                                "source_role": r, "fit_id": t["fit_id"]} for r, t in roles.items()},
            "_traces": roles, "pairs": res["terms"]["pairs"]}


def check_model(model, recipe, n_features=74) -> dict:

    if list(model.classes_) != [0, 1]:
        raise IntegrityError(f"classes {list(model.classes_)} != [0, 1]")
    if getattr(model, "link_", None) != "logit":
        raise IntegrityError(f"link {getattr(model, 'link_', None)} != logit")
    icpt = np.asarray(model.intercept_, dtype=float)
    if icpt.size != 1 or not np.isfinite(icpt).all():
        raise IntegrityError("intercept is not a finite scalar / single element")
    if int(model.n_features_in_) != n_features:
        raise IntegrityError("feature count")
    terms = [tuple(int(v) for v in t) for t in model.term_features_]
    mains = sorted(t for t in terms if len(t) == 1)
    pairs = [t for t in terms if len(t) == 2]
    if mains != [(i,) for i in range(n_features)] or any(len(t) > 2 for t in terms):
        raise IntegrityError("term inventory: mains/higher-order")
    if len(pairs) != int(recipe["k"]) or len({tuple(sorted(p)) for p in pairs}) != len(pairs):
        raise IntegrityError(f"pair inventory {len(pairs)} != k={recipe['k']}")
    for i, t in enumerate(model.term_features_):
        s = np.asarray(model.term_scores_[i])
        w = np.asarray(model.bin_weights_[i])
        if s.ndim != len(t) or s.shape != w.shape:
            raise IntegrityError(f"term {i}: score/weight tensor shape mismatch (multiclass or malformed)")
    return {"classes": [0, 1], "link": "logit", "intercept_size": 1, "n_terms": len(terms), "n_pairs": len(pairs),
            "pairs_ordered": [list(p) for p in pairs]}


def parents(intake, touched: Touched) -> tuple[list, list]:

    out, blocked = [], []
    for pid in parent_ids():
        p = parse_parent(pid)
        try:
            if p["family"] == "full":
                rec = full_parent(intake, p["repeat"], p["fold"], touched)
            else:
                rec = half_parent(intake, p["repeat"], p["fold"], p["half"], touched)
            rec["status"] = "authenticated"
            rec["block_reason"] = None
            out.append(rec)
        except Exception as exc:
            blocked.append({"parent_id": pid, "status": "blocked_integrity", "block_reason": repr(exc)})
    return out, blocked



def _pred_check(df: pd.DataFrame, ev: np.ndarray, cutoff: float, where: str):
    if list(df.columns[:4]) != ["row_index", "raw", "calibrated", "policy_positive"]:
        raise IntegrityError(f"{where}: prediction columns {list(df.columns)}")
    if not np.array_equal(df.row_index.to_numpy(), ev):
        raise IntegrityError(f"{where}: ordered evaluation rows differ")
    for c in ("raw", "calibrated"):
        v = df[c].to_numpy(float)
        if not np.isfinite(v).all() or (v < 0).any() or (v > 1).any():
            raise IntegrityError(f"{where}: invalid {c} probabilities")
    if not np.array_equal(df.policy_positive.to_numpy(bool), df.calibrated.to_numpy(float) >= cutoff):
        raise IntegrityError(f"{where}: frozen policy decisions differ from calibrated >= cutoff")


def v3_control(intake, arm, repeat, fold, touched):
    comp_p = V3_ROOT / f"cells/r{repeat}/f{fold}/{arm}/completion.json"
    touched.hash(comp_p)
    comp = read(comp_p)
    ident = comp["identity"]
    if ident["arm"] != arm or (ident["repeat"], ident["fold"]) != (repeat, fold) or ident["spec"]["input"] != "F":
        raise IntegrityError(f"v3 control identity {arm}")
    attempt = comp_p.parent / comp["attempt"]
    _check_files(attempt, comp["files"], V3_CELL_FILES, touched, rel(attempt))
    res = read(attempt / "result.json")
    if res["identity"] != ident:
        raise IntegrityError("v3 control result identity")
    s = intake.parent_sets(f"full/r{repeat}/f{fold}")
    if ident["train"] != array_digest(s["rows"]) or ident["eval"] != array_digest(s["eval"]):
        raise IntegrityError("v3 control partition digests")
    df = pd.read_parquet(attempt / "predictions.parquet")
    _pred_check(df, s["eval"], res["cutoff"], f"{arm} r{repeat} f{fold}")
    return {"arm": arm, "context": f"full/r{repeat}/f{fold}", "producer": "smart_capacity_alignment_v3",
            "producer_arm": arm, "receipt_kind": "v3 completion.json", "completion_path": rel(comp_p),
            "completion_sha256": filehash(comp_p), "attempt_path": rel(attempt),
            "predictions_path": rel(attempt / "predictions.parquet"),
            "predictions_sha256": comp["files"]["predictions.parquet"], "result_sha256": comp["files"]["result.json"],
            "model_sha256": comp["files"]["model.joblib"], "calibrator": res["calibrator"], "cutoff": res["cutoff"],
            "feature_digest": None, "train_rows_digest": ident["train"], "eval_rows_digest": ident["eval"],
            "selected_params": res.get("selected_params")}, df


def v1_hgb4(intake, repeat, fold, touched):
    bridge_p = V3_ROOT / "bridge/historical_controls.json"
    touched.hash(bridge_p)
    bridge = read(bridge_p)
    hits = [c for c in bridge["controls"] if c.get("label") == "V1_F_HGB_NATIVE" and c["repeat"] == repeat
            and c["fold"] == fold]
    if len(hits) != 1 or hits[0]["arm"] != "F_HGB_NATIVE":
        raise IntegrityError(f"bridge entries for V1_F_HGB_NATIVE r{repeat} f{fold}: {len(hits)}")
    e = hits[0]
    res_p = REPO / e["result_path"]
    if touched.hash(res_p) != e["result_sha256"]:
        raise IntegrityError("v1 HGB4 result hash differs from bridge")
    pred_p = res_p.parent / "predictions.parquet"
    if touched.hash(pred_p) != e["predictions_sha256"]:
        raise IntegrityError("v1 HGB4 predictions hash differs from bridge")
    state_p = V1_ROOT / "state/state.json"
    touched.hash(state_p)
    task = read(state_p)["tasks"][f"C|E1|r{repeat}|f{fold}|F_HGB_NATIVE"]
    res = read(res_p)
    if task["state"] != "completed" or not task["result"]["ok"]:
        raise IntegrityError("v1 state task not completed")
    if (V1_ROOT / task["result"]["dir"]).resolve() != res_p.parent.resolve():
        raise IntegrityError("v1 state result.dir differs from bridge result_path")
    if task["result"]["identity"] != res["identity"] or res["arm"] != "F_HGB_NATIVE":
        raise IntegrityError("v1 state identity differs from result identity")
    if (res["repeat"], res["fold"]) != (repeat, fold) or res["experiment"] != "E1":
        raise IntegrityError("v1 result context")
    mh = touched.hash(res_p.parent / "model.joblib")
    if mh != res["model_sha256"]:
        raise IntegrityError("v1 HGB4 model hash differs from result")
    s = intake.parent_sets(f"full/r{repeat}/f{fold}")
    if res["fit_rows_digest"] != array_digest(s["rows"]) or res["eval"]["eval_rows_digest"] != array_digest(s["eval"]):
        raise IntegrityError("v1 HGB4 partition digests differ")
    df = pd.read_parquet(pred_p)
    cutoff = res["threshold"]["cutoff"]
    _pred_check(df, s["eval"], cutoff, f"HGB4_F r{repeat} f{fold}")
    return {"arm": "HGB4_F", "context": f"full/r{repeat}/f{fold}", "producer": "smart_interactions_v1 E1",
            "producer_arm": "F_HGB_NATIVE", "receipt_kind": "v3 bridge V1_F_HGB_NATIVE + v1 state task",
            "completion_path": None, "completion_sha256": None, "attempt_path": rel(res_p.parent),
            "bridge_path": rel(bridge_p), "state_path": rel(state_p),
            "predictions_path": rel(pred_p), "predictions_sha256": e["predictions_sha256"],
            "result_sha256": e["result_sha256"], "model_sha256": mh, "calibrator": res["calibration"],
            "cutoff": cutoff, "train_rows_digest": res["fit_rows_digest"],
            "eval_rows_digest": res["eval"]["eval_rows_digest"], "selected_params": res["selected_candidate"]}, df


def v4_half_control(intake, arm, repeat, fold, half, touched):
    src_arm = {"ADD_F": "STAB_ADD_F", "HGB4_F": "STAB_HGB4_F"}[arm]
    comp_p = V4_ROOT / f"private/stability/{src_arm}/r{repeat}/f{fold}/h{half}/completion.json"
    touched.hash(comp_p)
    comp = read(comp_p)
    ident = comp["identity"]
    if comp["state"] != "completed_verified" or ident["arm"] != src_arm or \
            (ident["repeat"], ident["fold"], ident["half"]) != (repeat, fold, half):
        raise IntegrityError(f"v4 half control identity {src_arm}")
    attempt = comp_p.parent / comp["attempt"]
    _check_files(attempt, comp["files"], V4_STAB_FILES, touched, rel(attempt))
    res = read(attempt / "result.json")
    if res["identity"] != ident:
        raise IntegrityError("v4 half control result identity")
    pid = f"half/r{repeat}/f{fold}/h{half}"
    s = intake.parent_sets(pid)
    if ident["rows"] != array_digest(s["rows"]) or ident["eval"] != array_digest(s["eval"]) or \
            ident["cal"] != [array_digest(tr) for tr, _ in s["cal"]]:
        raise IntegrityError("v4 half control partition digests")
    df = pd.read_parquet(attempt / "predictions.parquet")
    _pred_check(df, s["eval"], res["cutoff"], f"{src_arm} r{repeat} f{fold} h{half}")
    return {"arm": arm, "context": pid, "producer": "smart_validation_v4", "producer_arm": src_arm,
            "receipt_kind": "v4 completion.json", "completion_path": rel(comp_p),
            "completion_sha256": filehash(comp_p), "attempt_path": rel(attempt),
            "predictions_path": rel(attempt / "predictions.parquet"),
            "predictions_sha256": comp["files"]["predictions.parquet"], "result_sha256": comp["files"]["result.json"],
            "model_sha256": comp["files"]["model.joblib"], "calibrator": res["calibration"], "cutoff": res["cutoff"],
            "train_rows_digest": ident["rows"], "eval_rows_digest": ident["eval"], "recipe": ident["recipe"]}, df


def controls(intake, touched: Touched) -> tuple[list, list]:
    out, blocked = [], []
    jobs = []
    for r in REPEATS:
        for f in FOLDS:
            jobs += [("ADD_F", lambda r=r, f=f: v3_control(intake, "ADD_F", r, f, touched)),
                     ("HGB24_F", lambda r=r, f=f: v3_control(intake, "HGB24_F", r, f, touched)),
                     ("HGB4_F", lambda r=r, f=f: v1_hgb4(intake, r, f, touched))]
    for r in REPEATS:
        for f in FOLDS:
            for h in (0, 1):
                for arm in ("ADD_F", "HGB4_F"):
                    jobs.append((arm, lambda a=arm, r=r, f=f, h=h: v4_half_control(intake, a, r, f, h, touched)))
    for arm, job in jobs:
        try:
            rec, df = job()
            rec.update(status="authenticated", block_reason=None, n_eval=int(len(df)),
                       prediction_columns_digest=digest(list(df.columns)))
            out.append(rec)
        except Exception as exc:
            blocked.append({"arm": arm, "status": "blocked_integrity", "block_reason": repr(exc)})
    return out, blocked


def load_control_predictions(rec) -> pd.DataFrame:
    p = REPO / rec["predictions_path"]
    if filehash(p) != rec["predictions_sha256"]:
        raise IntegrityError(f"control predictions changed: {rec['predictions_path']}")
    return pd.read_parquet(p)[["row_index", "raw", "calibrated", "policy_positive"]]


def load_parent_model(rec):
    import joblib
    p = REPO / rec["model_path"]
    if filehash(p) != rec["model_sha256"]:
        raise IntegrityError(f"parent model hash differs: {rec['model_path']}")
    return joblib.load(p)
