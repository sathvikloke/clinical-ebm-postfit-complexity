








from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_smart_attenuation_v5.fitting import sigmoid_fit
from ecg_smart_attenuation_v5.profiles import exact_cover, json_roundtrip
from ecg_smart_interactions.estimators import apply_sigmoid
from ecg_smart_recipe_v6.pipeline import profile_raw
from ecg_smart_reciprocal.metrics import bce

from . import nesting as N
from . import selectors as SEL
from . import work as W
from .common import (ALPHA_OF, ALPHAS, GRIDS, KEY_OF_ALPHA, PROFILE_KEYS, REPO, REUSED_SELECTORS, SELECTOR_GRID,
                     SELECTORS, IntegrityError, array_digest, digest, filehash, read, sigmoid_key, utc, write)


def run_partial_context(root, ledger, intake, ctx, f0, blocked: dict) -> dict:

    pid = ctx["context"]
    cdir = W.ctx_dir(root, pid)
    if (cdir / "export_receipt.json").exists():
        r = read(cdir / "export_receipt.json")
        if r["selector_freeze_sha256"] != filehash(cdir / "selector_freeze.json"):
            raise IntegrityError(f"{pid}: export receipt lineage")
        return {"state": "reused_accepted", "context": pid}
    t0 = time.perf_counter()
    ds, fs = intake.ds, intake.fs
    mem = W.load_memberships(root, pid)
    sets = intake.parent_sets(pid)
    if filehash(REPO / ctx["component_path"]) != ctx["component_sha256"]:
        raise IntegrityError(f"{pid}: original component table changed")
    orig = pd.read_parquet(REPO / ctx["component_path"])
    p = pid.split("/")
    other = np.sort(intake.half(int(p[1][1:]), int(p[2][1:]), int(p[3][1:])).other) if ctx["lane"] == "half" \
        else np.array([], dtype=np.int64)
    store = cdir / "nested_sigmoids"
    store.mkdir(exist_ok=True)
    grids = {g: {a: [None] * 3 for a in ALPHAS} for g in GRIDS}
    fold_info, inner_refs, sig_meta = [], {}, {}
    for f in mem["folds"]:
        j, D, V = f["j"], f["D"], f["V"]
        held = orig[orig.cal_fold == j].sort_values("row_index", kind="mergesort")
        if not np.array_equal(held.row_index.to_numpy(), V):
            raise IntegrityError(f"{pid} c{j}: original M_j held rows differ from V_j")
        yV = ds.labels(V)
        for pk in PROFILE_KEYS:
            a = ALPHA_OF[pk]
            rawV = profile_raw(held.z_base.to_numpy(), held.I_raw.to_numpy(), a)
            grids["RAW_BCE"][a][j] = bce(yV, rawV)[0]
            grids["LEGACY_CAL"][a][j] = float(ctx["legacy_grid"][pk][j])
        if j in blocked:
            for k in blocked[j]:
                path = root / "private/inner" / pid / f"c{j}" / f"w{k}"
                if (path / "completion.json").exists():
                    raise IntegrityError(f"{pid} c{j} w{k}: declared blocked but accepted")
            fold_info.append({"j": j, "n_D": int(len(D)), "n_V": int(len(V)), "split_seed": f["seed"],
                              "status": "BLOCKED", "blocked_inner": blocked[j],
                              "inner_accepted": [k for k in range(3) if
                                                 (root / "private/inner" / pid / f"c{j}" / f"w{k}" /
                                                  "completion.json").exists()]})
            continue
        pieces, producers = [], []
        for i in f["inner"]:
            path = root / "private/inner" / pid / f"c{j}" / f"w{i['k']}"
            m = W.accepted(path, W.inner_identity(f0, ctx, mem, j, i["k"], fs.digest))
            if m is None:
                raise IntegrityError(f"{pid} c{j} w{i['k']} not accepted and not declared blocked")
            a = path / m["attempt"]
            if read(a / "fit_trace.json")["rows_digest"] != array_digest(i["A"]):
                raise IntegrityError("fitted rows differ from A_jk")
            df = pd.read_parquet(a / "components.parquet")
            if not np.array_equal(df.row_index.to_numpy(), i["W"]):
                raise IntegrityError("component rows differ from W_jk")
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
            grids["NEST_CAL"][alpha][j] = nest
            sig_meta[key] = {"attempt_id": s["attempt_id"], "reused": s["reused"], "a_": s["calibrator"]["a_"],
                             "b_": s["calibrator"]["b_"], "effective_slope": s["calibrator"]["effective_slope"],
                             "orientation_flag": s["calibrator"]["orientation_flag"],
                             "degenerate_flag": s["calibrator"]["degenerate_flag"],
                             "n_warnings": len(s["warnings"]), "warnings": s["warnings"], "held_clip_logit": nclip,
                             "held_bce_clipped": ncl2, "raw_bce_clipped": bce(yV, rawV)[1],
                             "seconds": s.get("seconds")}
        fold_info.append({"j": j, "n_D": int(len(D)), "n_V": int(len(V)), "events_D": int(yD.sum()),
                          "events_V": int(yV.sum()), "split_seed": f["seed"], "status": "complete",
                          "nested_oof_sha256": filehash(cdir / f"nested_oof_c{j}.parquet"), "ancestry_violations": 0})
    rows = []
    for g in GRIDS:
        for a in ALPHAS:
            for j in range(3):
                v = grids[g][a][j]
                st = "BLOCKED" if v is None else "ok"
                if v is not None and not np.isfinite(v):
                    raise IntegrityError("nonfinite loss")
                rows.append({"context": pid, "grid": g, "alpha": a, "held_fold": j,
                             "loss": None if v is None else float(v), "n_held": fold_info[j]["n_V"],
                             "provenance": {"RAW_BCE": "original M_j held raw profile (no sigmoid), new computation",
                                            "LEGACY_CAL": "saved v6 meta-fold calibrated loss (reused, hash-verified)",
                                            "NEST_CAL": "new nested sigmoid applied to original M_j held profile"}[g],
                             "status": st})
    pd.DataFrame(rows).to_csv(cdir / "training_control_losses.csv", index=False, float_format="%.17g")
    src = {g: digest({repr(a): grids[g][a] for a in ALPHAS}) for g in GRIDS}
    selectors = {}
    for sid in SELECTORS:
        g = SELECTOR_GRID[sid]
        rec = {"context": pid, "selector": sid, "grid": g, "rule": W.RULE_OF[sid],
               "rule_text": SEL.RULE_TEXT[W.RULE_OF[sid]], "grid_digest": src[g],
               "status": "reused" if sid in REUSED_SELECTORS else "new"}
        if any(grids[g][a][j] is None for a in ALPHAS for j in range(3)):
            rec.update(status="BLOCKED", selected_alpha=None, selected_profile=None,
                       block_reason="incomplete NEST_CAL grid: blocked inner identity (frozen bag split single-class)")

            try:
                SEL.grid_table([r for r in W.grid_records(g, {a: [x if x is not None else float("nan")
                                                                    for x in grids[g][a]] for a in ALPHAS}, src[g])],
                               g, src[g])
                raise IntegrityError("selector accepted an incomplete grid")
            except SEL.SelectorError as exc:
                rec["validator_refusal"] = str(exc)
            selectors[sid] = rec
            continue
        L = SEL.grid_table(W.grid_records(g, grids[g], src[g]), g, src[g])
        res = SEL.RULES[W.RULE_OF[sid]](L)
        rec.update(selected_alpha=float(res["selected_alpha"]), selected_profile=KEY_OF_ALPHA[res["selected_alpha"]],
                   detail=json_roundtrip(res))
        if sid in REUSED_SELECTORS:
            hist = ctx["legacy_selection"][f"{REUSED_SELECTORS[sid]}_alpha"]
            rec.update(historical_arm=REUSED_SELECTORS[sid], historical_alpha=hist)
            if float(hist) != rec["selected_alpha"]:
                raise IntegrityError(f"{pid} {sid}: does not reproduce historical selection")
        selectors[sid] = rec
    arms = {sid: selectors[sid]["selected_profile"] for sid in SELECTORS if selectors[sid]["status"] != "BLOCKED"}
    arms["GLOBAL"] = "COMMON/alpha_1p0"
    for c in ("ADD_F", "HGB4_F"):
        arms[c] = f"CONTROL/{c}"
    freeze = {"kind": "v7_context_selector_freeze", "amendment": "A1_partial_context", "f0": f0, "context": pid,
              "created_utc": utc(),
              "membership": {"train_rows_digest": ctx["train_rows_digest"], "eval_rows_digest": ctx["eval_rows_digest"],
                             "other_half_rows_digest": ctx["other_half_rows_digest"],
                             "nested": N.membership_digests(mem)},
              "inner_completions": inner_refs, "folds": fold_info, "blocked": {str(k): v for k, v in blocked.items()},
              "training_control_losses_sha256": filehash(cdir / "training_control_losses.csv"),
              "grids": {g: {repr(a): grids[g][a] for a in ALPHAS} for g in GRIDS}, "grid_digests": src,
              "selectors": selectors, "arms": arms, "blocked_arms": [s for s in SELECTORS
                                                                     if selectors[s]["status"] == "BLOCKED"],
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
        raise IntegrityError(f"{pid}: partial freeze already exists without an export receipt; inspect manually")
    write(fz_path, freeze)
    fz_sha = filehash(fz_path)
    write(cdir / "nested_sigmoid_summary.json", sig_meta)
    exp = W.export_references(ctx, read(fz_path), fz_sha)
    write(cdir / "references.json", exp)
    rec = {"context": pid, "f0": f0, "amendment": "A1", "selector_freeze_sha256": fz_sha,
           "references_sha256": filehash(cdir / "references.json"),
           "nested_sigmoid_summary_sha256": filehash(cdir / "nested_sigmoid_summary.json"),
           "training_control_losses_sha256": filehash(cdir / "training_control_losses.csv"),
           "freeze_before_payload_open": True, "outer_labels_read": False, "model_inference_on_outer": False,
           "new_final_fits": 0, "blocked_arms": freeze["blocked_arms"], "seconds": time.perf_counter() - t0,
           "completed_utc": utc()}
    write(cdir / "export_receipt.json", rec)
    return {"state": "accepted_partial", "context": pid, "blocked_arms": freeze["blocked_arms"]}
