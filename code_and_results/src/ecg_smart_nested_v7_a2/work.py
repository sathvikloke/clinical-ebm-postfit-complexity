


from __future__ import annotations

import csv
import io
import json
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
from ecg_smart_nested_v7 import common as C
from ecg_smart_nested_v7 import nesting as N
from ecg_smart_nested_v7 import selectors as SEL
from ecg_smart_nested_v7 import work as W
from ecg_smart_recipe_v6.pipeline import profile_raw, raw_components
from ecg_smart_reciprocal.metrics import bce
from ecg_smart_validation_v4 import final as V4F

from . import bags as B

REPO = C.REPO
V7 = C.ROOT
A2 = REPO / "artifacts/smart_nested_selection/v7_bag_support_a2"
PORT = REPO / "docs/results/smart_nested_selection_v7_a2"
V7_PORT = REPO / "docs/results/smart_nested_selection_v7"
SPEC = REPO / "docs/CLAUDE_SMART_V7_BAG_SUPPORT_A2_2026-12-02.md"
SPEC_SHA256 = "0684e89053381e57d40e40d35a58228993bd5a58b7f165b569230b9c375f5b23"
V7_F2_SHA256 = "3a485a1e176817dbf7373d114dc159de95bcb7bffd2a70270664d6764c57b3e8"
V7_INDEX_SHA256 = "458d5f151dce6667b6aade8c040d5328da7784354d74dc16e0efbb28941d3fbc"
V7_F0_SHA256 = "10119cb1ca19df3f84ffbd3b5de7616bbaa6d668e501b97d3778e6d5f12322c3"
CONTEXT = "half/r2029/f0/h0"
J, K = 2, 1
EBM_ID = C.ebm_key(CONTEXT, J, K)
SIG_IDS = [C.sigmoid_key(CONTEXT, J, pk) for pk in C.PROFILE_KEYS]
S3 = C.S3
INNER_FILES = W.INNER_FILES
BAG_RULE = ("A2 support-aware bags: original four bag seeds and original 6-fold StratifiedGroupKFold per bag; "
            "first yielded fold whose fit and stop parts both contain both classes and share no exact-vector group; "
            "class support only; hard block if no fold qualifies")
NEW_SELECTORS = ("NEST_CAL_MIN", "NEST_CAL_PAIRED")


class V7Index:
    def __init__(self):
        if C.filehash(SPEC) != SPEC_SHA256:
            raise C.IntegrityError("A2 specification bytes differ")
        if C.filehash(V7 / "freezes/F2.json") != V7_F2_SHA256:
            raise C.IntegrityError("v7 F2 differs from the pinned hash")
        if C.filehash(V7 / "ARTIFACT_INDEX.json") != V7_INDEX_SHA256:
            raise C.IntegrityError("v7 artifact index differs from the pinned hash")
        f2 = C.read(V7 / "freezes/F2.json")
        if f2["artifact_index_sha256"] != V7_INDEX_SHA256 or f2["f0_sha256"] != V7_F0_SHA256:
            raise C.IntegrityError("v7 F2 does not bind the pinned index/F0")
        self.by = {e["path"]: e["sha256"] for e in C.read(V7 / "ARTIFACT_INDEX.json")["artifacts"]}

    def check(self, rel: str) -> str:
        h = C.filehash(V7 / rel)
        if self.by.get(rel) != h:
            raise C.IntegrityError(f"v7 payload {rel} not in its sealed index or changed")
        return h


def registry() -> dict:
    return {json.loads(x)["context"]: json.loads(x) for x in (V7 / "intake/registry.jsonl").read_text().splitlines()}



def compatibility(intake, idx: V7Index) -> dict:


    ds, fs = intake.ds, intake.fs
    settings = S3.Settings()
    reg = registry()
    rows, blocked = [], None
    for pid in C.parent_ids():
        ctx = reg[pid]
        idx.check(f"private/contexts/{pid}/nested_memberships.parquet")
        idx.check(f"private/contexts/{pid}/nested_memberships.json")
        mem = W.load_memberships(V7, pid)
        for j in range(3):
            for k in range(3):
                A = mem["folds"][j]["inner"][k]["A"]
                y, g = ds.labels(A), ds.groups_of(A)
                seeds = [S3.seed(ctx["repeat"], A, "bag", b) for b in range(4)]
                key = C.ebm_key(pid, j, k)
                try:
                    amended, rec = B.support_bags(y, g, seeds)
                except B.BagSupportBlocked as exc:
                    rows.append({"identity": key, "status": "hard_block", "reason": str(exc)})
                    continue
                first_ok = all(r["first_fold_qualifies"] for r in rec)
                path = V7 / "private/inner" / pid / f"c{j}" / f"w{k}"
                if (path / "completion.json").exists():
                    comp = C.read(path / "completion.json")
                    idx.check(str((path / "completion.json").relative_to(V7)))
                    tr_rel = str((path / comp["attempt"] / "fit_trace.json").relative_to(V7))
                    idx.check(tr_rel)
                    tr = C.read(V7 / tr_rel)
                    hist = S3.grouped_bags(y, g, ctx["repeat"], A)
                    s = S3.seed(ctx["repeat"], A, "learner")
                    _, params, _ = V4F.build(settings, fs, C.FIXED_RECIPE, s)
                    chk = {"first_folds_all_qualify": first_ok,
                           "amended_equals_historical_helper": bool(np.array_equal(amended, hist)),
                           "amended_equals_first_fold_rule": bool(np.array_equal(amended,
                                                                                 B.original_first_fold_bags(y, g, seeds))),
                           "bags_digest_matches_trace": C.array_digest(amended) == tr["bags_digest"],
                           "bag_seeds_match_trace": seeds == tr["bag_seeds"], "seed_matches_trace": s == tr["seed"],
                           "rows_digest_matches_trace": C.array_digest(A) == tr["rows_digest"],
                           "params_digest_matches_trace": V4F.digest(V4F.json_safe(
                               {kk: vv for kk, vv in params.items() if kk != "random_state"})) == tr["params_digest"]}
                    rows.append({"identity": key, "status": "accepted_reuse", "chosen": [r["chosen_index"] for r in rec],
                                 **chk, "compatible": all(chk.values())})
                else:
                    blocked = {"identity": key, "context": pid, "j": j, "k": k, "n_A": int(len(A)),
                               "events_A": int(y.sum()), "bag_seeds": seeds, "per_bag": rec,
                               "chosen": [r["chosen_index"] for r in rec],
                               "amended_bags_digest": C.array_digest(amended),
                               "original_first_fold_bags_digest": C.array_digest(B.original_first_fold_bags(y, g, seeds))}
                    orig = B.original_first_fold_bags(y, g, seeds)
                    diff = []
                    for b in range(4):
                        o, n = set(np.where(orig[:, b] == -1)[0].tolist()), set(np.where(amended[:, b] == -1)[0].tolist())
                        diff.append({"bag": b, "identical": o == n, "stop_rows_removed": len(o - n),
                                     "stop_rows_added": len(n - o), "stop_rows_kept": len(o & n)})
                    blocked["membership_difference_vs_original_first_fold"] = diff
                    rows.append({"identity": key, "status": "blocked_in_v7", "chosen": blocked["chosen"],
                                 "first_folds_all_qualify": first_ok, "compatible": None})
    acc = [r for r in rows if r["status"] == "accepted_reuse"]
    return {"rule": BAG_RULE, "identities": len(rows), "accepted_reuse": len(acc),
            "accepted_reuse_all_compatible": all(r["compatible"] for r in acc),
            "accepted_first_folds_all_qualify": all(r["first_folds_all_qualify"] for r in acc),
            "hard_blocks": [r for r in rows if r["status"] == "hard_block"], "blocked_identity": blocked, "rows": rows}



def fit_with_bags(rt, ds, fs, repeat, rows, bags, fit_id, kind, meta):


    rows = np.sort(np.asarray(rows, dtype=np.int64))
    X, y = S3.matrix(ds, fs, rows), ds.labels(rows)
    if y.min() == y.max():
        raise C.IntegrityError("single-class fitting subset")
    s = S3.seed(repeat, rows, "learner")
    model, params, family = V4F.build(rt.settings, fs, C.FIXED_RECIPE, s)
    if family != "native" or bags.shape != (len(rows), 4) or set(np.unique(bags).tolist()) != {-1, 1}:
        raise C.IntegrityError("unexpected family or bag tensor")
    rec = rt.fit(model, X, y, bags, fit_id, kind, meta)
    struct = S3.check_structure(model, fs, family, int(C.FIXED_RECIPE["k"]))
    rec.update(S3.subset_trace(ds, fs, rows, X, y))
    rec.update(recipe=C.FIXED_RECIPE, seed=s, seed_scheme="v2 seed(repeat,rows,'learner')",
               params_digest=V4F.digest(V4F.json_safe({k: v for k, v in params.items() if k != "random_state"})),
               pairs=struct["pairs"], n_pairs=struct["n_pairs"], nonzero_pairs=struct["nonzero_pairs"],
               integer_interactions=params.get("interactions"),
               bag_seeds=[S3.seed(repeat, rows, "bag", b) for b in range(bags.shape[1])],
               stopping=S3.stopping_summary(model, fs.n, struct["n_pairs"], params["max_rounds"]), bag_rule=BAG_RULE)
    return model, rec, params


def inner_identity(f0, ctx, mem, bags_digest, fs_digest) -> dict:
    base = W.inner_identity(f0, ctx, mem, J, K, fs_digest)
    return {**base, "bag_rule": BAG_RULE, "amended_bags_digest": bags_digest, "amendment": "A2"}


def run_inner(ledger, intake, f0) -> dict:
    ds, fs = intake.ds, intake.fs
    ctx = registry()[CONTEXT]
    mem = W.load_memberships(V7, CONTEXT)
    f = mem["folds"][J]
    A, Wr, V, D = f["inner"][K]["A"], f["inner"][K]["W"], f["V"], f["D"]
    seeds = [S3.seed(ctx["repeat"], A, "bag", b) for b in range(4)]
    bags, rec_bags = B.support_bags(ds.labels(A), ds.groups_of(A), seeds)
    ident = inner_identity(f0, ctx, mem, C.array_digest(bags), fs.digest)
    path = A2 / "private/inner" / CONTEXT / f"c{J}" / f"w{K}"
    if W.accepted(path, ident) is not None:
        return {"state": "reused_accepted"}
    path.mkdir(parents=True, exist_ok=True)
    sets = intake.parent_sets(CONTEXT)
    other = intake.half(2029, 0, 0).other
    forb = set(Wr.tolist()) | set(V.tolist()) | set(sets["eval"].tolist()) | set(other.tolist())
    if set(A.tolist()) & forb or not set(A.tolist()) <= set(D.tolist()):
        raise C.IntegrityError("inner fit rows violate the nesting boundary")
    attempt = path / f"attempt_{len(list(path.glob('attempt_*'))) + 1:03d}"
    attempt.mkdir()
    rt = CloneRuntime(ledger, S3.Settings(), EBM_ID, {"context": CONTEXT, "relationship": "nested_inner_clone_A2",
                                                       "calibration_fold": J, "inner_fold": K})
    t0 = time.perf_counter()
    try:
        model, rec, params = fit_with_bags(rt, ds, fs, ctx["repeat"], A, bags, f"v7a2:{EBM_ID}:{attempt.name}",
                                           "nested_inner_a2", {"arm": "V7_NESTED_INNER_A2", "input": "F"})
        rec.update(role=f"nest_c{J}_w{K}", attempt_id=rt.attempt["attempt_id"], attempt_ordinal=rt.attempt["ordinal"],
                   bag_support=rec_bags)
        guards = check_model(model, C.FIXED_RECIPE, fs.n)
        guards["weight_membership"] = weight_membership(model, len(A))
        rec["params_digest_v3_style"] = v3_params_digest(params)
        rec["resolved_params"] = json_roundtrip({kk: vv for kk, vv in params.items()})
        C.write(attempt / "fit_trace.json", rec)
        Xw = S3.matrix(ds, fs, Wr)
        comp = raw_components(model, Xw)
        pd.DataFrame({"row_index": Wr, "cal_fold": J, "inner_fold": K, "z_base": comp["z_base"], "I_raw": comp["I_raw"],
                      "p_native": comp["p_native"]}).to_parquet(attempt / "components.parquet", index=False)
        joblib.dump(model, attempt / "model.joblib")
        ser = bool(np.array_equal(positive_proba(joblib.load(attempt / "model.joblib"), Xw), comp["p_native"]))
        chk = {"identity": ident, "key": EBM_ID, "attempt_id": rt.attempt["attempt_id"],
               "attempt_ordinal": rt.attempt["ordinal"], "guards": guards,
               "fit_rows_digest_equals_A": rec["rows_digest"] == C.array_digest(A),
               "bags_digest_equals_amended": rec["bags_digest"] == C.array_digest(bags),
               "score_reconstruction_max_abs": comp["score_reconstruction_max_abs"],
               "alpha_one_probability_max_abs": comp["alpha_one_probability_max_abs"], "n_pairs": comp["n_pairs"],
               "serialization_reproduces_held_scores": ser, "n_fit": int(len(A)), "n_held": int(len(Wr)),
               "native_bags": rec.get("native_bags"), "fit_seconds": rec["seconds"], "n_warnings": rec.get("n_warnings"),
               "warnings": rec.get("warnings"), "task_seconds": time.perf_counter() - t0, "worker_maxrss_mb": W.maxrss_mb(),
               "utc": C.utc()}
        chk["pass"] = bool(ser and chk["fit_rows_digest_equals_A"] and chk["bags_digest_equals_amended"])
        C.write(attempt / "check.json", chk)
        if not chk["pass"]:
            raise C.BlockedIdentity("A2 inner check failed")
        W._publish(path, attempt, ident, {"attempt_id": rt.attempt["attempt_id"]})
        return {"state": "accepted", "fit_seconds": rec["seconds"]}
    except BaseException as exc:
        C.write(attempt / "failure.json", {"error": repr(exc), "trace": traceback.format_exc(),
                                           "fit_started": rt.attempt is not None, "utc": C.utc()})
        raise



def complete_context(ledger, intake, f0, idx: V7Index) -> dict:
    ds, fs = intake.ds, intake.fs
    ctx = registry()[CONTEXT]
    cdir = A2 / "private/contexts" / CONTEXT
    cdir.mkdir(parents=True, exist_ok=True)
    if (cdir / "export_receipt.json").exists():
        return {"state": "reused_accepted"}
    v7c = f"private/contexts/{CONTEXT}"
    pfz_sha = idx.check(f"{v7c}/selector_freeze.json")
    pfz = C.read(V7 / v7c / "selector_freeze.json")
    if pfz.get("amendment") != "A1_partial_context":
        raise C.IntegrityError("expected the A1 partial freeze")
    mem = W.load_memberships(V7, CONTEXT)
    sets = intake.parent_sets(CONTEXT)
    other = np.sort(intake.half(2029, 0, 0).other)
    f = mem["folds"][J]
    D, V = f["D"], f["V"]
    pieces, producers, refs = [], [], {}
    for i in f["inner"]:
        if i["k"] == K:
            path = A2 / "private/inner" / CONTEXT / f"c{J}" / f"w{K}"
            seeds = [S3.seed(ctx["repeat"], i["A"], "bag", b) for b in range(4)]
            bags, _ = B.support_bags(ds.labels(i["A"]), ds.groups_of(i["A"]), seeds)
            m = W.accepted(path, inner_identity(f0, ctx, mem, C.array_digest(bags), fs.digest))
            src = "A2"
        else:
            path = V7 / "private/inner" / CONTEXT / f"c{J}" / f"w{i['k']}"
            m = W.accepted(path, W.inner_identity(V7_F0_SHA256, ctx, mem, J, i["k"], fs.digest))
            idx.check(str((path / "completion.json").relative_to(V7)))
            src = "v7"
        if m is None:
            raise C.IntegrityError(f"c{J} w{i['k']} not accepted")
        a = path / m["attempt"]
        if C.read(a / "fit_trace.json")["rows_digest"] != C.array_digest(i["A"]):
            raise C.IntegrityError("fitted rows differ from A_jk")
        df = pd.read_parquet(a / "components.parquet")
        if not np.array_equal(df.row_index.to_numpy(), i["W"]):
            raise C.IntegrityError("component rows differ from W_jk")
        pieces.append(df)
        producers.append({"fit_rows": i["A"], "scored_rows": df.row_index.to_numpy()})
        refs[f"c{J}/w{i['k']}"] = {"source": src, "completion_path": C.rel(path / "completion.json"),
                                   "completion_sha256": C.filehash(path / "completion.json"),
                                   "attempt_id": m["attempt_id"]}
    viol = N.ancestry_violations(V, D, producers, forbidden=np.concatenate([sets["eval"], other]),
                                 parent=sets["rows"], groups_of=ds.groups_of)
    if viol:
        raise C.IntegrityError(f"nested ancestry violations {viol}")
    oof = pd.concat(pieces).sort_values("row_index", kind="mergesort").reset_index(drop=True)
    exact_cover(D, oof.row_index.to_numpy(), f"{CONTEXT}/c{J}")
    oof.to_parquet(cdir / f"nested_oof_c{J}.parquet", index=False)
    if C.filehash(REPO / ctx["component_path"]) != ctx["component_sha256"]:
        raise C.IntegrityError("original component table changed")
    orig = pd.read_parquet(REPO / ctx["component_path"])
    held = orig[orig.cal_fold == J].sort_values("row_index", kind="mergesort")
    if not np.array_equal(held.row_index.to_numpy(), V):
        raise C.IntegrityError("original M_j held rows differ from V_j")
    yD, yV = ds.labels(D), ds.labels(V)
    store = cdir / "nested_sigmoids"
    store.mkdir(exist_ok=True)
    grids = {g: {float(k): list(v) for k, v in pfz["grids"][g].items()} for g in C.GRIDS}
    sig_meta = {}
    for pk in C.PROFILE_KEYS:
        alpha = C.ALPHA_OF[pk]
        if grids["NEST_CAL"][alpha][J] is not None:
            raise C.IntegrityError("expected a blocked NEST cell")
        rawD = profile_raw(oof.z_base.to_numpy(), oof.I_raw.to_numpy(), alpha)
        key = C.sigmoid_key(CONTEXT, J, pk)
        ident = {"f0": f0, "context": CONTEXT, "calibration_fold": J, "profile": pk, "alpha": alpha,
                 "fit_rows": C.array_digest(D), "fit_labels": C.array_digest(yD.astype(np.int8)),
                 "input_digest": C.array_digest(rawD), "input_producers": [refs[f"c{J}/w{k}"]["completion_sha256"]
                                                                          for k in range(3)],
                 "held_rows": C.array_digest(V), "clip": 1e-15, "formula": "expit(-(a_*logit(clip(p))+b_))",
                 "solver": "sklearn 1.6.1 _SigmoidCalibration via v5 sigmoid_fit", "amendment": "A2"}
        s = sigmoid_fit(ledger, key, {"context": CONTEXT, "profile": pk, "calibration_fold": J,
                                      "relationship": "nested_meta_sigmoid_A2"}, rawD, yD, store, ident)
        rawV = profile_raw(held.z_base.to_numpy(), held.I_raw.to_numpy(), alpha)
        calV, nclip = apply_sigmoid(s["calibrator"], rawV)
        loss, ncl2 = bce(yV, calV)
        grids["NEST_CAL"][alpha][J] = loss
        sig_meta[key] = {"attempt_id": s["attempt_id"], "a_": s["calibrator"]["a_"], "b_": s["calibrator"]["b_"],
                         "effective_slope": s["calibrator"]["effective_slope"],
                         "orientation_flag": s["calibrator"]["orientation_flag"],
                         "degenerate_flag": s["calibrator"]["degenerate_flag"], "n_warnings": len(s["warnings"]),
                         "warnings": s["warnings"], "held_clip_logit": nclip, "held_bce_clipped": ncl2,
                         "seconds": s.get("seconds")}

    for j in (0, 1):
        for pk in C.PROFILE_KEYS:
            idx.check(f"{v7c}/nested_sigmoids/" + C.sigmoid_key(CONTEXT, j, pk).replace("/", "__") + ".json")
    src = {g: C.digest({repr(a): grids[g][a] for a in C.ALPHAS}) for g in C.GRIDS}
    if src["RAW_BCE"] != pfz["grid_digests"]["RAW_BCE"] or src["LEGACY_CAL"] != pfz["grid_digests"]["LEGACY_CAL"]:
        raise C.IntegrityError("non-nested grids changed")
    selectors = {sid: rec for sid, rec in pfz["selectors"].items() if sid not in NEW_SELECTORS}
    for sid in NEW_SELECTORS:
        L = SEL.grid_table(W.grid_records("NEST_CAL", grids["NEST_CAL"], src["NEST_CAL"]), "NEST_CAL", src["NEST_CAL"])
        res = SEL.RULES[W.RULE_OF[sid]](L)
        selectors[sid] = {"context": CONTEXT, "selector": sid, "grid": "NEST_CAL", "rule": W.RULE_OF[sid],
                          "rule_text": SEL.RULE_TEXT[W.RULE_OF[sid]], "selected_alpha": float(res["selected_alpha"]),
                          "selected_profile": C.KEY_OF_ALPHA[res["selected_alpha"]], "status": "new",
                          "amendment": "A2", "detail": json_roundtrip(res), "grid_digest": src["NEST_CAL"]}
    arms = {sid: selectors[sid]["selected_profile"] for sid in NEW_SELECTORS}
    freeze = {"kind": "v7_a2_context_selector_freeze", "amendment": "A2", "f0": f0, "context": CONTEXT,
              "created_utc": C.utc(), "supersedes_partial_freeze": {"path": C.rel(V7 / v7c / "selector_freeze.json"),
                                                                    "sha256": pfz_sha},
              "membership": pfz["membership"], "c2_inner_completions": refs,
              "grids": {g: {repr(a): grids[g][a] for a in C.ALPHAS} for g in C.GRIDS}, "grid_digests": src,
              "selectors": selectors, "new_selectors": list(NEW_SELECTORS), "new_arms": arms,
              "selector_rule_source_sha256": C.filehash(Path(SEL.__file__)),
              "final_identities": pfz["final_identities"], "controls": pfz["controls"],
              "outer_payloads_opened": False, "outer_labels_read": False}
    fz_path = cdir / "selector_freeze.json"
    if fz_path.exists():
        raise C.IntegrityError("A2 freeze exists without export receipt; inspect manually")
    C.write(fz_path, freeze)
    fz_sha = C.filehash(fz_path)
    C.write(cdir / "nested_sigmoid_summary.json", sig_meta)
    exp = W.export_references(ctx, {"arms": arms, "controls": pfz["controls"]}, fz_sha)
    C.write(cdir / "references.json", exp)
    C.write(cdir / "export_receipt.json", {"context": CONTEXT, "f0": f0, "selector_freeze_sha256": fz_sha,
                                           "references_sha256": C.filehash(cdir / "references.json"),
                                           "freeze_before_payload_open": True, "outer_labels_read": False,
                                           "model_inference_on_outer": False, "utc": C.utc()})
    return {"state": "accepted", "selected": {s: selectors[s]["selected_alpha"] for s in NEW_SELECTORS},
            "nest_c2": {repr(a): grids["NEST_CAL"][a][J] for a in C.ALPHAS}}



def _read_lines(p):
    return Path(p).read_text().splitlines()


def _row_line(cols, d, float_fmt="%.17g"):
    df = pd.DataFrame([{c: d.get(c, None) for c in cols}], columns=cols)
    buf = io.StringIO()
    df.to_csv(buf, index=False, header=False, float_format=float_fmt, lineterminator="\n")
    return buf.getvalue().rstrip("\n")


def combined_exports(v7_receipt: dict) -> dict:


    by = {f["path"]: f["sha256"] for f in v7_receipt["files"]}
    for n in ("arm_references.csv", "training_control_losses.csv", "selectors.csv", "profile_references.csv"):
        if C.filehash(V7_PORT / n) != by[n]:
            raise C.IntegrityError(f"v7 portable {n} differs from its package receipt")
    cdir = A2 / "private/contexts" / CONTEXT
    fz = C.read(cdir / "selector_freeze.json")
    fz_sha = C.filehash(cdir / "selector_freeze.json")
    refs = C.read(cdir / "references.json")
    ctxcols = {"context": CONTEXT, "lane": "half", "repeat": 2029, "fold": 0, "half": 0}
    out = {}

    lines = _read_lines(V7_PORT / "arm_references.csv")
    cols = next(csv.reader([lines[0]]))
    new, replaced = [lines[0]], []
    for ln in lines[1:]:
        r = dict(zip(cols, next(csv.reader([ln]))))
        if r["context"] == CONTEXT and r["arm"] in NEW_SELECTORS:
            if r["kind"] != "BLOCKED":
                raise C.IntegrityError("expected a BLOCKED arm row")
            a = refs["arms"][r["arm"]]
            d = {**ctxcols, "arm": r["arm"], "kind": a["kind"], "profile_key": a["profile_key"], "alpha": str(a["alpha"]),
                 "source_path": a["source_path"], "source_sha256": a["source_sha256"],
                 "row_order_digest": a["row_order_digest"], "raw_digest": a["raw_digest"],
                 "calibrated_digest": a["calibrated_digest"], "cutoff": a["cutoff_repr"],
                 "producer": "v6 final profile (immutable)", "selector_freeze_sha256": fz_sha, "views": "raw;calibrated"}
            new.append(_row_line(cols, d))
            replaced.append(r["arm"])
        else:
            new.append(ln)
    if sorted(replaced) != sorted(NEW_SELECTORS) or len(new) != 406:
        raise C.IntegrityError("arm reference splice")
    (A2 / "arm_references.csv").write_text("\n".join(new) + "\n")
    out["arm_references.csv"] = replaced

    lines = _read_lines(V7_PORT / "training_control_losses.csv")
    cols = next(csv.reader([lines[0]]))
    new, n = [lines[0]], 0
    for ln in lines[1:]:
        r = dict(zip(cols, next(csv.reader([ln]))))
        if r["context"] == CONTEXT and r["grid"] == "NEST_CAL" and r["status"] == "BLOCKED":
            if int(r["held_fold"]) != J:
                raise C.IntegrityError("unexpected blocked loss cell")
            v = fz["grids"]["NEST_CAL"][repr(float(r["alpha"]))][J]
            d = {**ctxcols, "grid": "NEST_CAL", "alpha": float(r["alpha"]), "held_fold": J, "loss": float(v),
                 "n_held": int(r["n_held"]), "source_digest": fz["grid_digests"]["NEST_CAL"],
                 "provenance": "new_v7_a2_computation", "status": "ok"}
            new.append(_row_line(cols, d))
            n += 1
        else:
            new.append(ln)
    if n != 5 or len(new) != 2026:
        raise C.IntegrityError("loss splice")
    (A2 / "training_control_losses.csv").write_text("\n".join(new) + "\n")

    lines = _read_lines(V7_PORT / "selectors.csv")
    cols = next(csv.reader([lines[0]]))
    new, n = [lines[0]], 0
    rule_sha = C.filehash(Path(SEL.__file__))
    for ln in lines[1:]:
        r = dict(zip(cols, next(csv.reader([ln]))))
        if r["context"] == CONTEXT and r["selector"] in NEW_SELECTORS:
            s = fz["selectors"][r["selector"]]
            dd = s["detail"]
            d = {**ctxcols, "selector": r["selector"], "grid": s["grid"], "rule": s["rule"],
                 "selected_alpha": s["selected_alpha"], "selected_profile": s["selected_profile"], "status": "new",
                 "rule_source_sha256": rule_sha, "tie_set": json.dumps(dd.get("tie_set")), "freeze_sha256": fz_sha}
            for a in C.ALPHAS:
                d[f"mean_alpha_{a}"] = dd["means"][repr(a)]
            if s["rule"] == "paired_allowance":
                d["a_best"] = dd["a_best"]
                for a in C.ALPHAS:
                    c = dd["candidates"][repr(a)]
                    d[f"paired_mean_diff_{a}"] = c["mean_difference"]
                    d[f"paired_allowance_{a}"] = c["allowance"]
                    d[f"paired_eligible_{a}"] = c["eligible"]
            new.append(_row_line(cols, d))
            n += 1
        else:
            new.append(ln)
    if n != 2 or len(new) != 271:
        raise C.IntegrityError("selector splice")
    (A2 / "selectors.csv").write_text("\n".join(new) + "\n")

    (A2 / "profile_references.csv").write_bytes((V7_PORT / "profile_references.csv").read_bytes())
    out["profile_references_identical"] = C.filehash(A2 / "profile_references.csv") == by["profile_references.csv"]
    out["repaired_selector_freeze"] = {"path": C.rel(cdir / "selector_freeze.json"), "sha256": fz_sha}
    return out
