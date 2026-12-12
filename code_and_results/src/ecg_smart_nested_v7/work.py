







from __future__ import annotations

import resource
import time
import traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ecg_smart_attenuation_v5.fitting import CloneRuntime, sigmoid_fit, v3_params_digest, weight_membership
from ecg_smart_attenuation_v5.profiles import exact_cover, json_roundtrip
from ecg_smart_attenuation_v5.sources import check_model
from ecg_smart_interactions.estimators import apply_sigmoid, positive_proba
from ecg_smart_recipe_v6 import sources as S6
from ecg_smart_recipe_v6.pipeline import profile_raw, raw_components
from ecg_smart_reciprocal.metrics import bce
from ecg_smart_validation_v4 import final as V4F

from . import nesting as N
from . import selectors as SEL
from .common import (ALPHA_OF, ALPHAS, FIXED_RECIPE, GRIDS, KEY_OF_ALPHA, MODEL_SEED_SCHEME, PROFILE_KEYS, REPO,
                     REUSED_SELECTORS, S3, SELECTOR_GRID, SELECTORS, BlockedIdentity, IntegrityError, array_digest,
                     digest, ebm_key, filehash, read, sigmoid_key, utc, write)

INNER_FILES = ("model.joblib", "fit_trace.json", "components.parquet", "check.json")
RULE_OF = {"RAW_BCE_MIN": "minimum", "LEGACY_CAL_MIN": "minimum", "LEGACY_CAL_ABS1SE": "absolute_1se",
           "LEGACY_CAL_PAIRED": "paired_allowance", "NEST_CAL_MIN": "minimum", "NEST_CAL_PAIRED": "paired_allowance"}


def maxrss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(r) / (1024 * 1024)



def ctx_dir(root: Path, pid: str) -> Path:
    d = root / "private/contexts" / pid
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_memberships(root: Path, pid: str) -> dict:
    d = root / "private/contexts" / pid
    meta = read(d / "nested_memberships.json")
    if filehash(d / "nested_memberships.parquet") != meta["table_sha256"]:
        raise IntegrityError(f"{pid}: nested membership table changed")
    mem = N.memberships_from_table(pd.read_parquet(d / "nested_memberships.parquet"), meta["seeds"])
    if N.membership_digests(mem) != meta["digests"]:
        raise IntegrityError(f"{pid}: nested membership digests changed")
    return mem



def inner_identity(f0, ctx, mem, j, k, fs_digest) -> dict:
    f = mem["folds"][j]
    i = f["inner"][k]
    return {"f0": f0, "context": ctx["context"], "calibration_fold": int(j), "inner_fold": int(k),
            "fit_rows": array_digest(i["A"]), "held_rows": array_digest(i["W"]),
            "calibration_complement_rows": array_digest(f["D"]), "calibration_held_rows": array_digest(f["V"]),
            "split_seed": int(f["seed"]), "split_seed_purpose": "final_calibration_assignment (v1 derive_seed)",
            "recipe": FIXED_RECIPE, "features": fs_digest, "model_seed_scheme": MODEL_SEED_SCHEME}


def accepted(path: Path, ident: dict):
    p = path / "completion.json"
    if not p.exists():
        return None
    m = read(p)
    if m["identity"] != ident:
        raise IntegrityError(f"resume identity mismatch at {path}")
    for f, h in m["files"].items():
        if filehash(path / m["attempt"] / f) != h:
            raise IntegrityError(f"accepted payload changed: {path / m['attempt'] / f}")
    return m


def _publish(path, attempt, ident, extra):
    write(path / "completion.json", {"state": "accepted", "identity": ident, "identity_digest": digest(ident),
                                     "attempt": attempt.name, "files": {f: filehash(attempt / f) for f in INNER_FILES},
                                     "published_utc": utc(), **extra})


def run_inner(root, ledger, intake, ctx, j, k, f0, settings) -> dict:
    pid = ctx["context"]
    ds, fs = intake.ds, intake.fs
    mem = load_memberships(root, pid)
    f = mem["folds"][j]
    A, W, V, D = f["inner"][k]["A"], f["inner"][k]["W"], f["V"], f["D"]
    ident = inner_identity(f0, ctx, mem, j, k, fs.digest)
    key = ebm_key(pid, j, k)
    path = root / "private/inner" / pid / f"c{j}" / f"w{k}"
    if accepted(path, ident) is not None:
        return {"state": "reused_accepted", "key": key}
    path.mkdir(parents=True, exist_ok=True)
    for a in sorted(path.glob("attempt_*")):
        if all((a / x).exists() for x in INNER_FILES) and read(a / "check.json").get("pass") and \
                read(a / "check.json").get("identity") == ident:
            m = joblib.load(a / "model.joblib")
            comp = pd.read_parquet(a / "components.parquet")
            if np.array_equal(positive_proba(m, S3.matrix(ds, fs, W)), comp.p_native.to_numpy()):
                _publish(path, a, ident, {"recovered_without_refit": True,
                                          "attempt_id": read(a / "check.json")["attempt_id"]})
                return {"state": "recovered_unpublished", "key": key}

    sets = intake.parent_sets(pid)
    forb = set(W.tolist()) | set(V.tolist()) | set(sets["eval"].tolist())
    if ctx["lane"] == "half":
        p = pid.split("/")
        forb |= set(intake.half(int(p[1][1:]), int(p[2][1:]), int(p[3][1:])).other.tolist())
    if set(A.tolist()) & forb or not set(A.tolist()) <= set(D.tolist()):
        raise IntegrityError(f"{key}: inner fit rows violate the nesting boundary")
    attempt = path / f"attempt_{len(list(path.glob('attempt_*'))) + 1:03d}"
    attempt.mkdir()
    rt = CloneRuntime(ledger, settings, key, {"context": pid, "relationship": "nested_inner_clone",
                                              "calibration_fold": j, "inner_fold": k, "fit_kind": "ebm_nested_inner"})
    t0 = time.perf_counter()
    try:
        exp = S6.expected_signature(intake, settings, ctx["repeat"], A)
        model, rec = V4F.fit_on_rows(rt, ds, fs, ctx["repeat"], A, FIXED_RECIPE, f"v7:{key}:{attempt.name}",
                                     "nested_inner", {"arm": "V7_NESTED_INNER", "input": "F"})
        rec.update(role=f"nest_c{j}_w{k}", attempt_id=rt.attempt["attempt_id"], attempt_ordinal=rt.attempt["ordinal"])
        guards = check_model(model, FIXED_RECIPE, fs.n)
        guards["weight_membership"] = weight_membership(model, len(A))
        _, params, _ = V4F.build(settings, fs, FIXED_RECIPE, rec["seed"])
        rec["params_digest_v3_style"] = v3_params_digest(params)
        rec["resolved_params"] = json_roundtrip({kk: vv for kk, vv in params.items()})
        write(attempt / "fit_trace.json", rec)
        sig = S6.signature_match(exp, rec)
        sig["params_digest_v3_style"] = rec["params_digest_v3_style"] == exp["params_digest_v3_style"]
        Xw = S3.matrix(ds, fs, W)
        t1 = time.perf_counter()
        comp = raw_components(model, Xw)
        score_s = time.perf_counter() - t1
        pd.DataFrame({"row_index": W, "cal_fold": j, "inner_fold": k, "z_base": comp["z_base"],
                      "I_raw": comp["I_raw"], "p_native": comp["p_native"]}
                     ).to_parquet(attempt / "components.parquet", index=False)
        joblib.dump(model, attempt / "model.joblib")
        ser = bool(np.array_equal(positive_proba(joblib.load(attempt / "model.joblib"), Xw), comp["p_native"]))
        chk = {"identity": ident, "key": key, "attempt_id": rt.attempt["attempt_id"],
               "attempt_ordinal": rt.attempt["ordinal"], "signature_match": sig, "guards": guards,
               "fit_rows_digest_equals_A": rec["rows_digest"] == array_digest(A),
               "bin_weight_total_equals_n_A": guards["weight_membership"]["ok"],
               "score_reconstruction_max_abs": comp["score_reconstruction_max_abs"],
               "alpha_one_probability_max_abs": comp["alpha_one_probability_max_abs"], "n_pairs": comp["n_pairs"],
               "serialization_reproduces_held_scores": ser, "n_fit": int(len(A)), "n_held": int(len(W)),
               "native_bags": rec.get("native_bags"), "fit_seconds": rec["seconds"], "cpu_seconds": rec["cpu_seconds"],
               "held_scoring_seconds": score_s, "task_seconds": time.perf_counter() - t0,
               "worker_maxrss_mb": maxrss_mb(), "n_warnings": rec.get("n_warnings"), "utc": utc()}
        chk["pass"] = bool(all(sig.values()) and ser and chk["fit_rows_digest_equals_A"])
        write(attempt / "check.json", chk)
        if not chk["pass"]:
            raise BlockedIdentity(f"{key}: signature/serialization check failed {sig}")
        _publish(path, attempt, ident, {"attempt_id": rt.attempt["attempt_id"]})
        return {"state": "accepted", "key": key, "fit_seconds": rec["seconds"], "maxrss_mb": chk["worker_maxrss_mb"]}
    except BaseException as exc:
        write(attempt / "failure.json", {"error": repr(exc), "trace": traceback.format_exc(),
                                         "fit_started": rt.attempt is not None, "utc": utc()})
        raise



def grid_records(grid: str, L: dict, src: str) -> list:
    return [{"grid": grid, "alpha": a, "held_fold": j, "loss": float(L[a][j]), "source_digest": src}
            for a in ALPHAS for j in range(3)]


def run_context(root, ledger, intake, ctx, f0) -> dict:
    pid = ctx["context"]
    cdir = ctx_dir(root, pid)
    if (cdir / "export_receipt.json").exists():
        r = read(cdir / "export_receipt.json")
        if r["selector_freeze_sha256"] != filehash(cdir / "selector_freeze.json"):
            raise IntegrityError(f"{pid}: export receipt lineage")
        return {"state": "reused_accepted", "context": pid}
    t0 = time.perf_counter()
    ds, fs = intake.ds, intake.fs
    mem = load_memberships(root, pid)
    sets = intake.parent_sets(pid)
    if filehash(REPO / ctx["component_path"]) != ctx["component_sha256"]:
        raise IntegrityError(f"{pid}: original component table changed")
    orig = pd.read_parquet(REPO / ctx["component_path"])
    other = np.array([], dtype=np.int64)
    if ctx["lane"] == "half":
        p = pid.split("/")
        other = np.sort(intake.half(int(p[1][1:]), int(p[2][1:]), int(p[3][1:])).other)
    store = cdir / "nested_sigmoids"
    store.mkdir(exist_ok=True)
    grids = {g: {a: [None] * 3 for a in ALPHAS} for g in GRIDS}
    fold_info, inner_refs, sig_meta = [], {}, {}
    for f in mem["folds"]:
        j, D, V = f["j"], f["D"], f["V"]
        pieces, producers = [], []
        for i in f["inner"]:
            path = root / "private/inner" / pid / f"c{j}" / f"w{i['k']}"
            m = accepted(path, inner_identity(f0, ctx, mem, j, i["k"], fs.digest))
            if m is None:
                raise IntegrityError(f"{pid} c{j} w{i['k']} not accepted")
            a = path / m["attempt"]
            tr = read(a / "fit_trace.json")
            if tr["rows_digest"] != array_digest(i["A"]):
                raise IntegrityError(f"{pid} c{j} w{i['k']}: fitted rows differ from A_jk")
            df = pd.read_parquet(a / "components.parquet")
            if not np.array_equal(df.row_index.to_numpy(), i["W"]):
                raise IntegrityError(f"{pid} c{j} w{i['k']}: component rows differ from W_jk")
            pieces.append(df)
            producers.append({"fit_rows": i["A"], "scored_rows": df.row_index.to_numpy()})
            inner_refs[f"c{j}/w{i['k']}"] = {"completion_sha256": filehash(path / "completion.json"),
                                             "attempt_id": m["attempt_id"]}
        viol = N.ancestry_violations(V, D, producers, forbidden=np.concatenate([sets["eval"], other]),
                                     parent=sets["rows"], groups_of=ds.groups_of)
        if viol:
            raise IntegrityError(f"{pid} c{j}: nested ancestry violations {viol}")
        oof = pd.concat(pieces).sort_values("row_index", kind="mergesort").reset_index(drop=True)
        exact_cover(D, oof.row_index.to_numpy(), f"{pid}/c{j}")
        oof.to_parquet(cdir / f"nested_oof_c{j}.parquet", index=False)
        yD = ds.labels(D)
        held = orig[orig.cal_fold == j].sort_values("row_index", kind="mergesort")
        if not np.array_equal(held.row_index.to_numpy(), V):
            raise IntegrityError(f"{pid} c{j}: original M_j held rows differ from V_j")
        yV = ds.labels(V)
        for pk in PROFILE_KEYS:
            alpha = ALPHA_OF[pk]
            rawD = profile_raw(oof.z_base.to_numpy(), oof.I_raw.to_numpy(), alpha)
            key = sigmoid_key(pid, j, pk)
            ident = {"f0": f0, "context": pid, "calibration_fold": j, "profile": pk, "alpha": alpha,
                     "fit_rows": array_digest(D), "fit_labels": array_digest(yD.astype(np.int8)),
                     "input_digest": array_digest(rawD),
                     "input_producers": [inner_refs[f"c{j}/w{k}"]["completion_sha256"] for k in range(3)],
                     "held_rows": array_digest(V), "clip": 1e-15, "formula": "expit(-(a_*logit(clip(p))+b_))",
                     "solver": "sklearn 1.6.1 _SigmoidCalibration via v5 sigmoid_fit"}
            s = sigmoid_fit(ledger, key, {"context": pid, "profile": pk, "calibration_fold": j,
                                          "relationship": "nested_meta_sigmoid"}, rawD, yD, store, ident)
            rawV = profile_raw(held.z_base.to_numpy(), held.I_raw.to_numpy(), alpha)
            calV, nclip = apply_sigmoid(s["calibrator"], rawV)
            nest, ncl2 = bce(yV, calV)
            rb, ncl3 = bce(yV, rawV)
            grids["NEST_CAL"][alpha][j] = nest
            grids["RAW_BCE"][alpha][j] = rb
            grids["LEGACY_CAL"][alpha][j] = float(ctx["legacy_grid"][pk][j])
            sig_meta[key] = {"attempt_id": s["attempt_id"], "reused": s["reused"], "a_": s["calibrator"]["a_"],
                             "b_": s["calibrator"]["b_"], "effective_slope": s["calibrator"]["effective_slope"],
                             "orientation_flag": s["calibrator"]["orientation_flag"],
                             "degenerate_flag": s["calibrator"]["degenerate_flag"],
                             "n_warnings": len(s["warnings"]), "warnings": s["warnings"],
                             "held_clip_logit": nclip, "held_bce_clipped": ncl2, "raw_bce_clipped": ncl3,
                             "seconds": s.get("seconds")}
        fold_info.append({"j": j, "n_D": int(len(D)), "n_V": int(len(V)), "events_D": int(yD.sum()),
                          "events_V": int(yV.sum()), "split_seed": f["seed"],
                          "inner_n_A": [int(len(i["A"])) for i in f["inner"]],
                          "inner_n_W": [int(len(i["W"])) for i in f["inner"]],
                          "inner_events_W": [int(ds.labels(i["W"]).sum()) for i in f["inner"]],
                          "nested_oof_sha256": filehash(cdir / f"nested_oof_c{j}.parquet"), "ancestry_violations": 0})

    rows = []
    for g in GRIDS:
        for a in ALPHAS:
            for j in range(3):
                v = grids[g][a][j]
                if v is None or not np.isfinite(v):
                    raise IntegrityError(f"{pid}: missing/nonfinite {g} cell {(a, j)}")
                rows.append({"context": pid, "grid": g, "alpha": a, "held_fold": j, "loss": float(v),
                             "n_held": fold_info[j]["n_V"],
                             "provenance": {"RAW_BCE": "original M_j held raw profile (no sigmoid), new computation",
                                            "LEGACY_CAL": "saved v6 meta-fold calibrated loss (reused, hash-verified)",
                                            "NEST_CAL": "new nested sigmoid applied to original M_j held profile"}[g]})
    lt = pd.DataFrame(rows)
    lt.to_csv(cdir / "training_control_losses.csv", index=False, float_format="%.17g")
    src = {g: digest({repr(a): grids[g][a] for a in ALPHAS}) for g in GRIDS}
    selectors = {}
    for sid in SELECTORS:
        g = SELECTOR_GRID[sid]
        L = SEL.grid_table(grid_records(g, grids[g], src[g]), g, src[g])
        res = SEL.RULES[RULE_OF[sid]](L)
        rec = {"context": pid, "selector": sid, "grid": g, "rule": RULE_OF[sid], "rule_text": SEL.RULE_TEXT[RULE_OF[sid]],
               "selected_alpha": float(res["selected_alpha"]), "selected_profile": KEY_OF_ALPHA[res["selected_alpha"]],
               "status": "reused" if sid in REUSED_SELECTORS else "new", "detail": json_roundtrip(res),
               "grid_digest": src[g]}
        if sid in REUSED_SELECTORS:
            hist = ctx["legacy_selection"][f"{REUSED_SELECTORS[sid]}_alpha"]
            rec["historical_arm"] = REUSED_SELECTORS[sid]
            rec["historical_alpha"] = hist
            if float(hist) != rec["selected_alpha"]:
                raise IntegrityError(f"{pid} {sid}: does not reproduce historical {REUSED_SELECTORS[sid]}")
            rec["selected_alpha"] = float(hist)
        selectors[sid] = rec
    arms = {sid: selectors[sid]["selected_profile"] for sid in SELECTORS}
    arms["GLOBAL"] = "COMMON/alpha_1p0"
    for c in ("ADD_F", "HGB4_F"):
        arms[c] = f"CONTROL/{c}"
    freeze = {"kind": "v7_context_selector_freeze", "f0": f0, "context": pid, "created_utc": utc(),
              "membership": {"train_rows_digest": ctx["train_rows_digest"], "eval_rows_digest": ctx["eval_rows_digest"],
                             "other_half_rows_digest": ctx["other_half_rows_digest"],
                             "nested": N.membership_digests(mem)},
              "inner_completions": inner_refs, "folds": fold_info,
              "training_control_losses_sha256": filehash(cdir / "training_control_losses.csv"),
              "grids": {g: {repr(a): grids[g][a] for a in ALPHAS} for g in GRIDS}, "grid_digests": src,
              "selectors": selectors, "arms": arms,
              "historical_sources": {k: ctx[k] for k in ("component_path", "component_sha256", "scoring_freeze_path",
                                                         "scoring_freeze_sha256", "profile_predictions_path",
                                                         "profile_predictions_sha256", "evaluation_receipt_sha256",
                                                         "parent_model_sha256")},
              "final_identities": {pk: {"final_sigmoid_key": v["final_sigmoid_key"],
                                        "final_sigmoid_attempt_id": v["final_sigmoid_attempt_id"],
                                        "final_calibrator_digest": digest(v["final_calibrator"]),
                                        "cutoff_repr": v["cutoff_repr"]} for pk, v in ctx["final"].items()},
              "controls": ctx["controls"], "selector_rule_source_sha256": filehash(Path(SEL.__file__)),
              "outer_payloads_opened": False, "outer_labels_read": False}
    fz_path = cdir / "selector_freeze.json"
    if fz_path.exists():
        old = read(fz_path)
        strip = lambda d: {k: v for k, v in d.items() if k != "created_utc"}
        if digest(strip(old)) != digest(strip(json_roundtrip(freeze))):
            raise IntegrityError(f"{pid}: existing selector freeze differs from recomputation")
    else:
        write(fz_path, freeze)
    fz_sha = filehash(fz_path)
    write(cdir / "nested_sigmoid_summary.json", sig_meta)

    exp = export_references(ctx, read(fz_path), fz_sha)
    write(cdir / "references.json", exp)
    rec = {"context": pid, "f0": f0, "selector_freeze_sha256": fz_sha,
           "references_sha256": filehash(cdir / "references.json"),
           "nested_sigmoid_summary_sha256": filehash(cdir / "nested_sigmoid_summary.json"),
           "training_control_losses_sha256": filehash(cdir / "training_control_losses.csv"),
           "freeze_before_payload_open": True, "outer_labels_read": False, "model_inference_on_outer": False,
           "new_final_fits": 0, "seconds": time.perf_counter() - t0, "worker_maxrss_mb": maxrss_mb(),
           "completed_utc": utc()}
    write(cdir / "export_receipt.json", rec)
    return {"state": "accepted", "context": pid, "seconds": rec["seconds"]}


def export_references(ctx, fz, fz_sha) -> dict:


    pp_path = REPO / ctx["profile_predictions_path"]
    if filehash(pp_path) != ctx["profile_predictions_sha256"]:
        raise IntegrityError("profile prediction payload changed")
    pp = pd.read_parquet(pp_path)
    if set(pp.columns) != {"profile_key", "row_index", "raw", "calibrated", "policy_positive"}:
        raise IntegrityError(f"unexpected prediction columns {list(pp.columns)}")
    profiles = {}
    for pk in PROFILE_KEYS:
        s = pp[pp.profile_key == pk]
        cut = float(ctx["final"][pk]["cutoff_repr"])
        if repr(cut) != ctx["final"][pk]["cutoff_repr"] or not np.array_equal(
                s.policy_positive.to_numpy(), s.calibrated.to_numpy() >= cut):
            raise IntegrityError(f"{pk}: saved policy does not follow the reused cutoff")
        if array_digest(s.row_index.to_numpy()) != ctx["eval_rows_digest"]:
            raise IntegrityError(f"{pk}: row order differs from the outer evaluation rows")
        profiles[pk] = {"profile_key": pk, "alpha": ALPHA_OF[pk], "source_path": ctx["profile_predictions_path"],
                        "source_sha256": ctx["profile_predictions_sha256"], "selector": f"profile_key == '{pk}'",
                        "n_rows": int(len(s)), "row_order_digest": array_digest(s.row_index.to_numpy()),
                        "raw_view": "raw", "calibrated_view": "calibrated",
                        "raw_digest": array_digest(s.raw.to_numpy()),
                        "calibrated_digest": array_digest(s.calibrated.to_numpy()),
                        "policy_digest": array_digest(s.policy_positive.to_numpy()),
                        "cutoff_repr": ctx["final"][pk]["cutoff_repr"],
                        "final_sigmoid_key": ctx["final"][pk]["final_sigmoid_key"],
                        "final_calibrator_digest": digest(ctx["final"][pk]["final_calibrator"])}
    arms = {}
    for arm, target in fz["arms"].items():
        if target.startswith("CONTROL/"):
            c = fz["controls"][arm]
            if filehash(REPO / c["predictions_path"]) != c["predictions_sha256"]:
                raise IntegrityError(f"{arm}: control payload changed")
            arms[arm] = {"arm": arm, "kind": "historical_control", "source_path": c["predictions_path"],
                         "source_sha256": c["predictions_sha256"], "producer": c["producer"],
                         "producer_arm": c["producer_arm"], "cutoff": c["cutoff"],
                         "eval_rows_digest": c["eval_rows_digest"], "caveat": "unchanged historical reference; "
                         "not a matched training-budget baseline"}
        else:
            pr = profiles[target]
            arms[arm] = {"arm": arm, "kind": "alias_of_existing_profile", "profile_key": target,
                         "alpha": pr["alpha"], **{k: pr[k] for k in (
                             "source_path", "source_sha256", "selector", "row_order_digest", "raw_digest",
                             "calibrated_digest", "policy_digest", "cutoff_repr", "final_sigmoid_key",
                             "final_calibrator_digest")}}
    return {"context": ctx["context"], "selector_freeze_sha256": fz_sha, "profiles": profiles, "arms": arms,
            "labels_joined": False, "utc": utc()}
