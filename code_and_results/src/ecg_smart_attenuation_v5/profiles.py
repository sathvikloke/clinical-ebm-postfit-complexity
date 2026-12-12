





from __future__ import annotations

import time
import traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

from ecg_smart_interactions.estimators import apply_sigmoid, positive_proba
from ecg_smart_reciprocal.metrics import bce, design_threshold

from . import components as K
from .core import (ALPHAS, BASES, REPO, S3, TOL, BlockedIdentity, IntegrityError, array_digest, digest, filehash,
                   profile_key, profile_keys, read, utc, write)
from .fitting import accepted_clone, clone_identity, clone_key, sigmoid_fit
from .sources import check_model, load_parent_model

STAGES = ("meta0", "meta1", "meta2", "final")


def json_roundtrip(obj):
    import json
    return json.loads(json.dumps(obj, default=S3._json_default, allow_nan=False))


def sigmoid_keys(pid: str) -> list:
    return [f"{pid}/{pk}/sig/{st}" for pk in profile_keys() for st in STAGES]


def assemble_oof(root: Path, intake, parent: dict, f0: str) -> tuple[pd.DataFrame, list]:
    pid = parent["parent_id"]
    sets = intake.parent_sets(pid)
    pieces, comps = [], []
    for j, (tr, va) in enumerate(sets["cal"]):
        ident = clone_identity(f0, parent, j, tr, va, intake.fs)
        path = root / "private/clones" / pid / f"c{j}"
        m = accepted_clone(path, ident)
        if m is None:
            raise IntegrityError(f"{clone_key(pid, j)} not accepted")
        d = path / m["attempt"]
        df = pd.read_parquet(d / "components.parquet")
        if not np.array_equal(df.row_index.to_numpy(), va) or (df.cal_fold != j).any():
            raise IntegrityError("clone component rows differ from its held calibration rows")
        pieces.append(df)
        comps.append({"clone_key": clone_key(pid, j), "completion_sha256": filehash(path / "completion.json"),
                      "components_sha256": m["files"]["components.parquet"], "attempt": m["attempt"]})
    oof = pd.concat(pieces).sort_values("row_index", kind="mergesort").reset_index(drop=True)
    exact_cover(sets["rows"], oof.row_index.to_numpy(), pid)
    return oof, comps


def exact_cover(rows, got, where=""):

    rows, got = np.asarray(rows), np.asarray(got)
    if len(got) != len(rows) or len(np.unique(got)) != len(got) or not np.array_equal(np.sort(got), np.sort(rows)):
        raise IntegrityError(f"{where}: OOF component table does not cover parent training rows exactly once")
    return True


def alignment_digest(oof: pd.DataFrame) -> str:
    return array_digest(np.stack([oof.row_index.to_numpy(np.int64), oof.cal_fold.to_numpy(np.int64)]))


def select_alpha(table: list, tol: float = TOL["selection_tie_abs"]) -> dict:


    for r in table:
        if set(r) - {"alpha", "mean_bce", "fold_bce", "profile_key"}:
            raise IntegrityError(f"selection input carries forbidden fields {sorted(set(r))}")
    vals = {float(r["alpha"]): float(r["mean_bce"]) for r in table}
    if sorted(vals) != sorted(ALPHAS) or not all(np.isfinite(list(vals.values()))):
        raise IntegrityError("selection table must hold exactly the five finite alpha means")
    mn = min(vals.values())
    eligible = sorted(a for a, v in vals.items() if v <= mn + tol)
    return {"minimum_mean_bce": mn, "eligible_tie_set": eligible, "selected_alpha": eligible[0],
            "means": {repr(a): vals[a] for a in sorted(vals)}, "tolerance": tol,
            "rule": "min mean meta-fold BCE; smallest alpha with mean <= min + 1e-12; no other tie-break"}


def profile_raw(oof_or_comp, basis, alpha):
    z = K.profile_score(np.asarray(oof_or_comp["z_base"]), np.asarray(oof_or_comp["I_raw"]),
                        np.asarray(oof_or_comp["I_pure"]), basis, alpha)
    return z, expit(z)


def normalized_policy(y, p, cutoff) -> dict:
    y = np.asarray(y).astype(np.int64)
    flag = np.asarray(p, dtype=np.float64) >= cutoff
    tp = int((flag & (y == 1)).sum()); fp = int((flag & (y == 0)).sum())
    tn = int((~flag & (y == 0)).sum()); fn = int((~flag & (y == 1)).sum())

    def ratio(a, b, why):
        return (a / b, None) if b else (None, why)
    sens, sr = ratio(tp, tp + fn, "no_events")
    spec, pr = ratio(tn, tn + fp, "no_nonevents")
    ppv, ppr = ratio(tp, tp + fp, "no_flagged_rows")
    npv, npr = ratio(tn, tn + fn, "no_unflagged_rows")
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "sensitivity": sens, "sensitivity_undefined_reason": sr,
            "specificity": spec, "specificity_undefined_reason": pr, "ppv": ppv, "ppv_undefined_reason": ppr,
            "npv": npv, "npv_undefined_reason": npr, "flagged_fraction": float(flag.mean()) if len(flag) else None}


def run_parent(root: Path, ledger, intake, parent: dict, f0: str) -> dict:
    pid = parent["parent_id"]
    pdir = root / "private/parents" / pid
    pdir.mkdir(parents=True, exist_ok=True)
    done = pdir / "evaluation_receipt.json"
    if done.exists():
        r = read(done)
        if r["f0"] != f0 or filehash(pdir / "parent_freeze.json") != r["parent_freeze_sha256"]:
            raise IntegrityError(f"{pid}: evaluation receipt lineage mismatch")
        return {"state": "reused_accepted", "parent_id": pid}
    t0 = time.perf_counter()
    timing = {}
    try:
        ds = intake.ds
        sets = intake.parent_sets(pid)
        rows = sets["rows"]
        y = ds.labels(rows)
        oof, comps = assemble_oof(root, intake, parent, f0)
        src = pd.read_parquet(REPO / parent["oof_path"]).sort_values("row_index", kind="mergesort")
        if not np.array_equal(src.row_index.to_numpy(), oof.row_index.to_numpy()) or \
                not np.array_equal(src.cal_fold.to_numpy(), oof.cal_fold.to_numpy()):
            raise IntegrityError("source OOF row/fold alignment differs")
        total_bridge = float(np.max(np.abs(src.raw_oof.to_numpy() - oof.p_native.to_numpy())))
        if total_bridge > TOL["raw_oof_bridge_abs"]:
            raise BlockedIdentity(f"{pid}: assembled raw OOF bridge {total_bridge}")
        oof_path = pdir / "component_oof.parquet"
        oof.to_parquet(oof_path, index=False)
        pd.DataFrame({"row_index": rows, "label": y.astype(np.int8)}).to_parquet(pdir / "oof_labels.parquet",
                                                                                 index=False)
        align = alignment_digest(oof)
        folds = oof.cal_fold.to_numpy()
        store = pdir / "sigmoids"
        store.mkdir(exist_ok=True)
        t1 = time.perf_counter()
        profiles, control_rows = {}, []
        for pk in profile_keys():
            basis, alpha = ("COMMON", 1.0) if pk.startswith("COMMON") else (pk.split("/")[0],
                                                                            float(pk.split("_", 1)[1].replace("p", ".")))
            _, raw = profile_raw(oof, "RAW" if basis == "COMMON" else basis, alpha)
            if not np.isfinite(raw).all():
                raise BlockedIdentity("nonfinite profile probability")
            score_d = array_digest(raw)
            fold_bce, sig = [], {}
            for j in range(3):
                fit_m, held_m = folds != j, folds == j
                key = f"{pid}/{pk}/sig/meta{j}"
                ident = {"f0": f0, "profile": pk, "parent_id": pid, "stage": f"meta{j}", "input_digest": score_d,
                         "fit_rows": array_digest(oof.row_index.to_numpy()[fit_m]), "alignment": align,
                         "labels": array_digest(y[fit_m].astype(np.int8)), "clip": 1e-15,
                         "formula": "expit(-(a_*logit(clip(p))+b_))", "solver": "sklearn 1.6.1 _SigmoidCalibration"}
                s = sigmoid_fit(ledger, key, {"parent_id": pid, "profile": pk, "stage": f"meta{j}",
                                              "relationship": "meta_fold_sigmoid"}, raw[fit_m], y[fit_m], store, ident)
                held_cal, _ = apply_sigmoid(s["calibrator"], raw[held_m])
                loss, nclip = bce(y[held_m], held_cal)
                fold_bce.append(loss)
                sig[f"meta{j}"] = {"key": key, "attempt_id": s["attempt_id"], "calibrator": s["calibrator"],
                                   "held_bce": loss, "held_bce_clipped": nclip, "n_fit": int(fit_m.sum()),
                                   "n_held": int(held_m.sum()), "held_events": int(y[held_m].sum()),
                                   "warnings": s["warnings"], "solver_status": s["solver_status"]}
            key = f"{pid}/{pk}/sig/final"
            ident = {"f0": f0, "profile": pk, "parent_id": pid, "stage": "final", "input_digest": score_d,
                     "fit_rows": array_digest(oof.row_index.to_numpy()), "alignment": align,
                     "labels": array_digest(y.astype(np.int8)), "clip": 1e-15,
                     "formula": "expit(-(a_*logit(clip(p))+b_))", "solver": "sklearn 1.6.1 _SigmoidCalibration"}
            s = sigmoid_fit(ledger, key, {"parent_id": pid, "profile": pk, "stage": "final",
                                          "relationship": "final_sigmoid"}, raw, y, store, ident)
            cal_oof, nclip = apply_sigmoid(s["calibrator"], raw)
            cutoff, _, tpol = design_threshold(y, cal_oof, 0.9)
            sig["final"] = {"key": key, "attempt_id": s["attempt_id"], "calibrator": s["calibrator"],
                            "warnings": s["warnings"], "solver_status": s["solver_status"]}
            mean_bce = float(np.mean(fold_bce))
            profiles[pk] = {"profile_key": pk, "basis": basis, "alpha": alpha, "raw_oof_digest": score_d,
                            "meta_fold_bce": fold_bce, "mean_meta_bce": mean_bce, "sigmoids": sig,
                            "cutoff": cutoff, "cutoff_repr": repr(cutoff), "train_policy": tpol,
                            "train_policy_counts": normalized_policy(y, cal_oof, cutoff),
                            "oof_calibrated_clipped": nclip, "oof_raw_clipped": int(((raw < 1e-15) |
                                                                                    (raw > 1 - 1e-15)).sum()),
                            "effective_slope": s["calibrator"]["effective_slope"],
                            "orientation_flag": s["calibrator"]["orientation_flag"],
                            "degenerate_flag": s["calibrator"]["degenerate_flag"]}
            control_rows.append({"parent_id": pid, "profile_key": pk, "basis": basis, "alpha": alpha,
                                 "meta0_bce": fold_bce[0], "meta1_bce": fold_bce[1], "meta2_bce": fold_bce[2],
                                 "mean_meta_bce": mean_bce, "label": "training_control_not_validation"})
        timing["sigmoids_and_selection"] = time.perf_counter() - t1
        selection = {}
        for basis in BASES:
            table = [{"alpha": a, "mean_bce": profiles[profile_key(basis, a)]["mean_meta_bce"]} for a in ALPHAS]
            sel = select_alpha(table)
            sel["selected_profile"] = profile_key(basis, sel["selected_alpha"])
            selection[basis] = sel

        model = load_parent_model(parent)
        guards = check_model(model, parent["recipe"], intake.fs.n)
        from .fitting import weight_membership
        guards["weight_membership"] = weight_membership(model, len(rows))
        arrays, man = K.build_sidecar(model)
        (pdir / "parent_sidecar.npz").write_bytes(K.sidecar_bytes(arrays))
        write(pdir / "parent_sidecar.json", {"model": "parent", "parent_id": pid,
                                             "model_sha256": parent["model_sha256"], **man})

        Xt = S3.matrix(ds, intake.fs, rows)
        tcomp = K.components(model, arrays, Xt)
        write(pdir / "training_controls.json", {"parent_id": pid, "rows": control_rows, "selection": selection})
        freeze = {"kind": "v5_parent_scoring_freeze", "f0": f0, "parent_id": pid, "created_utc": utc(),
                  "parent_model_sha256": parent["model_sha256"], "parent_completion_sha256":
                  parent["completion_sha256"], "clones": comps,
                  "component_oof_sha256": filehash(oof_path), "oof_alignment_digest": align,
                  "oof_labels_sha256": filehash(pdir / "oof_labels.parquet"),
                  "parent_sidecar_npz_sha256": filehash(pdir / "parent_sidecar.npz"),
                  "parent_sidecar_json_sha256": filehash(pdir / "parent_sidecar.json"),
                  "training_controls_sha256": filehash(pdir / "training_controls.json"),
                  "profiles": profiles, "selection": selection, "raw_oof_total_bridge_max_abs": total_bridge,
                  "training_reconstruction_max_abs": tcomp["score_reconstruction_max_abs"],
                  "training_alpha_one_probability_max_abs": tcomp["alpha_one_probability_max_abs"],
                  "guards": guards, "outer_rows_used": False}
        fpath = pdir / "parent_freeze.json"
        if fpath.exists():
            old = read(fpath)
            strip = lambda d: {k: v for k, v in d.items() if k != "created_utc"}
            if digest(strip(old)) != digest(strip(json_roundtrip(freeze))):
                raise IntegrityError(f"{pid}: existing parent freeze differs from recomputed frozen content")
        else:
            write(fpath, freeze)
        freeze_sha = filehash(fpath)

        fz = read(pdir / "parent_freeze.json")
        if filehash(pdir / "parent_sidecar.npz") != fz["parent_sidecar_npz_sha256"] or \
                filehash(REPO / parent["model_path"]) != fz["parent_model_sha256"]:
            raise IntegrityError("parent freeze recheck failed before scoring")
        t2 = time.perf_counter()
        ev = sets["eval"]
        Xe = S3.matrix(ds, intake.fs, ev)
        comp = K.components(model, arrays, Xe)
        p_native = positive_proba(model, Xe)
        mask = pd.DataFrame({"row_index": ev, "off_support_any": comp["off_support_any"],
                             "off_support_count": comp["off_support_count"]})
        mask.to_parquet(pdir / "support_mask.parquet", index=False)
        hist = pd.read_parquet(REPO / parent["predictions_path"])
        if not np.array_equal(hist.row_index.to_numpy(), ev):
            raise IntegrityError("historical prediction rows differ")
        preds = []
        for pk, prof in profiles.items():
            basis = "RAW" if prof["basis"] == "COMMON" else prof["basis"]
            _, raw = profile_raw(comp, basis, prof["alpha"])
            calp, nclip = apply_sigmoid(prof["sigmoids"]["final"]["calibrator"], raw)
            if not (np.isfinite(raw).all() and np.isfinite(calp).all()):
                raise BlockedIdentity("nonfinite outer probability")
            preds.append(pd.DataFrame({"profile_key": pk, "row_index": ev, "raw": raw, "calibrated": calp,
                                       "policy_positive": calp >= prof["cutoff"],
                                       "off_support_any": comp["off_support_any"]}))
        pred = pd.concat(preds, ignore_index=True)
        pred.to_parquet(pdir / "profile_predictions.parquet", index=False)
        pd.DataFrame({"row_index": ev, "z_base": comp["z_base"], "I_raw": comp["I_raw"], "I_pure": comp["I_pure"],
                      "p_native": p_native}).to_parquet(pdir / "eval_components.parquet", index=False)
        pd.DataFrame({"row_index": ev, "label": ds.labels(ev).astype(np.int8)}).to_parquet(
            pdir / "eval_labels.parquet", index=False)
        g = pred[pred.profile_key == "COMMON/alpha_1p0"]
        hist_cmp = {"alpha_one_raw_vs_historical_raw_max_abs": float(np.max(np.abs(g.raw.to_numpy() -
                                                                                   hist.raw.to_numpy()))),
                    "global_calibrated_vs_historical_calibrated_max_abs":
                        float(np.max(np.abs(g.calibrated.to_numpy() - hist.calibrated.to_numpy()))),
                    "global_policy_agreement_with_historical": float(np.mean(g.policy_positive.to_numpy() ==
                                                                             hist.policy_positive.to_numpy())),
                    "historical_calibrator": parent["historical_calibrator"],
                    "v5_global_calibrator": profiles["COMMON/alpha_1p0"]["sigmoids"]["final"]["calibrator"],
                    "historical_cutoff": parent["historical_cutoff"],
                    "v5_global_cutoff": profiles["COMMON/alpha_1p0"]["cutoff"],
                    "cause": "v5 GLOBAL refits the sigmoid on reconstructed OOF expit(decision_function) values; "
                             "historical calibrator kept as a separate receipt"}
        if hist_cmp["alpha_one_raw_vs_historical_raw_max_abs"] > TOL["alpha_one_probability_abs"]:
            raise BlockedIdentity(f"alpha-one outer raw differs from historical raw: {hist_cmp}")
        timing["outer_scoring"] = time.perf_counter() - t2
        timing["parent_wall"] = time.perf_counter() - t0
        receipt = {"parent_id": pid, "f0": f0, "parent_freeze_sha256": freeze_sha,
                   "profile_predictions_sha256": filehash(pdir / "profile_predictions.parquet"),
                   "eval_components_sha256": filehash(pdir / "eval_components.parquet"),
                   "eval_labels_sha256": filehash(pdir / "eval_labels.parquet"),
                   "support_mask_sha256": filehash(pdir / "support_mask.parquet"),
                   "n_eval": int(len(ev)), "eval_off_support_rows": int(comp["off_support_any"].sum()),
                   "outer_score_reconstruction_max_abs": comp["score_reconstruction_max_abs"],
                   "outer_alpha_one_probability_max_abs": comp["alpha_one_probability_max_abs"],
                   "historical_comparison": hist_cmp, "timing": timing, "scored_after_freeze": True,
                   "completed_utc": utc()}
        write(done, receipt)
        return {"state": "accepted", "parent_id": pid}
    except BaseException as exc:
        write(pdir / f"failure_{int(time.time())}.json", {"error": repr(exc), "trace": traceback.format_exc(),
                                                          "utc": utc()})
        raise
