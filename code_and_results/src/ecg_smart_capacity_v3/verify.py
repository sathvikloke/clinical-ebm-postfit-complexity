

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from ecg_smart_interactions.cells import select_candidate
from ecg_smart_interactions.core import array_digest
from ecg_smart_interactions.estimators import apply_sigmoid, ebm_reconstruct_check, fit_sigmoid, positive_proba
from ecg_smart_interactions.selectors import group_subsample, ranking_from_strength
from ecg_smart_reciprocal.metrics import design_threshold, metric_values

from . import science as S
from .analysis import partitions


def permitted_rows(op, n_candidates):
    p = {f"inner_{c}_{j}": tr for c in range(n_candidates) for j, (tr, _) in enumerate(op.inner)}
    p.update({f"cal_{j}": tr for j, (tr, _) in enumerate(op.cal)})
    p["final"] = op.train
    return p


_BAG_CACHE = {}


def check_bags(ds, rows, repeat, digest_expected):
    rows = np.sort(np.asarray(rows, dtype=np.int64))
    key = (int(repeat), array_digest(rows))
    if key not in _BAG_CACHE:
        y, g = ds.labels(rows), ds.groups_of(rows)
        bags = S.grouped_bags(y, g, repeat, rows)
        if bags.shape != (len(rows), 4) or not set(np.unique(bags)) <= {-1, 1}:
            raise S.IntegrityError("bag shape/sign")
        for b in range(4):
            tr, va = bags[:, b] == 1, bags[:, b] == -1
            if not tr.any() or not va.any() or set(g[tr]) & set(g[va]):
                raise S.IntegrityError("bag empty side or group straddles bag sign")
        _BAG_CACHE[key] = array_digest(bags)
    if _BAG_CACHE[key] != digest_expected:
        raise S.IntegrityError("bag digest differs from frozen within-subset construction")
    return _BAG_CACHE[key]


def check_trace(ds, fs, tr, rows, repeat, family):
    rows = np.sort(np.asarray(rows, dtype=np.int64))
    y = ds.labels(rows)
    if tr["rows_digest"] != array_digest(rows) or tr["labels_digest"] != array_digest(y.astype(np.int8)):
        raise S.IntegrityError(f"fit {tr['fit_id']} rows/labels differ from permitted subset")
    if tr["groups_digest"] != array_digest(ds.groups_of(rows)) or tr["feature_digest"] != fs.digest:
        raise S.IntegrityError("fit groups/feature identity")
    if tr["matrix_digest"] != array_digest(S.matrix(ds, fs, rows)) or tr["n_features_fitted"] != fs.n:
        raise S.IntegrityError("fit matrix identity / dimension")
    if family != "hgb":
        check_bags(ds, rows, repeat, tr["bags_digest"])


def expected_contexts(ds, splits, settings, frozen, root):

    fs = S.feature_set(ds, "C")
    keys = {}
    for op in partitions(splits):
        for cand in settings.reg_grid:
            for tr, _ in op.inner:
                keys[S.digest(S.context_identity(ds, fs, tr, op.repeat, cand, settings, frozen))] = (op, cand, tr)
        for arm in ("ALN_FAST_C", "ALN_FREQ_C"):
            p = root / "cells" / f"r{op.repeat}" / f"f{op.fold}" / arm / "completion.json"
            if not p.exists():
                continue
            r = S.read(p.parent / S.read(p)["attempt"] / "result.json")
            cand = r["selected_params"]
            for rows in [tr for tr, _ in op.cal] + [op.train]:
                keys[S.digest(S.context_identity(ds, fs, rows, op.repeat, cand, settings, frozen))] = (op, cand, rows)
    return keys


def verify_cell(ds, op, arm, spec, settings, root, frozen, contexts):
    fs = S.feature_set(ds, spec["input"])
    family = spec["family"]
    grid = S.candidates_for(settings, spec)
    path = root / "cells" / f"r{op.repeat}" / f"f{op.fold}" / arm
    r = S.completed_record(path, S.cell_identity(frozen, arm, spec, op))
    if r is None:
        raise S.IntegrityError("missing completion")
    d = path / S.read(path / "completion.json")["attempt"]
    pred = pd.read_parquet(d / "predictions.parquet")
    if not np.array_equal(pred.row_index.to_numpy(), op.eval):
        raise S.IntegrityError("evaluation rows differ")
    traces = S.read(d / "fits.json")
    permitted = permitted_rows(op, len(grid))
    if len(traces) != len(permitted) or sorted(t["kind"] for t in traces) != sorted(permitted):
        raise S.IntegrityError("fit coverage")
    for tr in traces:
        rows = permitted[tr["kind"]]
        check_trace(ds, fs, tr, rows, op.repeat, family)
        if tr["seed"] != S.seed(op.repeat, rows, "learner"):
            raise S.IntegrityError("learner seed")
        ci = tr["candidate_position"]
        if tr["kind"].startswith("inner_") and int(tr["kind"].split("_")[1]) != ci:
            raise S.IntegrityError("inner candidate position")
        if not tr["kind"].startswith("inner_") and ci != r["selected_position"]:
            raise S.IntegrityError("calibration/final candidate differs from selection")
        if family == "native" and tr["n_pairs"] != spec["k"]:
            raise S.IntegrityError("native pair count")
        if family == "aligned":
            key = S.digest(S.context_identity(ds, fs, rows, op.repeat, grid[ci], settings, frozen))
            if tr["selection"]["screening_key"] != key or key not in contexts:
                raise S.IntegrityError("aligned screening context mismatch")
            z = np.load(root / "screening" / key / "rankings.npz")
            exp = (S.fast_select(z["full_order"], spec["k"], fs) if spec["selector"] == "fast"
                   else S.frequency_select(list(z["sub_orders"]), spec["k"], fs)[0])
            if [list(p) for p in exp] != tr["explicit_pairs"]:
                raise S.IntegrityError("selected explicit pair list differs")
    inner = pd.read_csv(d / "inner_scores.csv")
    if len(inner) != len(grid) * len(op.inner):
        raise S.IntegrityError("inner score coverage")
    means = S.inner_means(inner)
    if select_candidate(means) != r["selected_position"]:
        raise S.IntegrityError("candidate selection differs")
    oof = pd.read_parquet(d / "calibration_oof.parquet").sort_values("row_index")
    if not np.array_equal(oof.row_index.to_numpy(), op.train):
        raise S.IntegrityError("calibration rows")
    yt = ds.labels(op.train)
    recal = fit_sigmoid(oof.raw_oof.to_numpy(), yt)
    if max(abs(recal[k] - r["calibrator"][k]) for k in ("a_", "b_")) > 1e-12:
        raise S.IntegrityError("calibrator refit differs")
    cut, _, _ = design_threshold(yt, apply_sigmoid(r["calibrator"], oof.raw_oof.to_numpy())[0], 0.9)
    if cut != r["cutoff"]:
        raise S.IntegrityError("threshold differs")
    model = joblib.load(d / "model.joblib")
    Xe = S.matrix(ds, fs, op.eval)
    raw = positive_proba(model, Xe)
    cal = apply_sigmoid(r["calibrator"], raw)[0]
    perr = float(max(np.max(np.abs(raw - pred.raw)), np.max(np.abs(cal - pred.calibrated))))
    if perr != 0.0:
        raise S.IntegrityError(f"saved predictions not reproduced (max abs {perr})")
    if not np.array_equal(pred.policy_positive.to_numpy(), cal >= r["cutoff"]):
        raise S.IntegrityError("policy flags")
    struct = S.check_structure(model, fs, family, int(spec["k"]),
                               traces[-1]["explicit_pairs"] if family == "aligned" else None)
    if struct["pairs"] != r["pairs"] or struct["nonzero_pairs"] != r["nonzero_pairs"]:
        raise S.IntegrityError("final term inventory")
    merr = 0.0
    ye = ds.labels(op.eval)
    for v, p in (("raw", raw), ("calibrated", cal)):
        m = metric_values(ye, p)
        merr = max(merr, max(abs(m[k] - r[v][k]) for k in S.METRICS))
    rec = ebm_reconstruct_check(model, Xe) if family != "hgb" else 0.0
    return {"prediction_error": perr, "metric_error": merr, "fits": len(traces), "reconstruction": rec,
            "zero_pair_model": bool(r["n_pairs"] > 0 and r["nonzero_pairs"] == 0),
            "zero_pair_fits": int(sum(t["n_pairs"] > 0 and t["nonzero_pairs"] == 0 for t in traces))}


def verify_screen(ds, key, info, root, settings):
    op, cand, rows = info
    fs = S.feature_set(ds, "C")
    path = root / "screening" / key
    m = S.read(path / "manifest.json")
    if any(S.filehash(path / f) != h for f, h in m["files"].items()):
        raise S.IntegrityError("screen payload changed")
    z = np.load(path / "rankings.npz")
    mem = np.load(path / "members.npz")
    rows = np.sort(np.asarray(rows, dtype=np.int64))
    if not np.array_equal(mem["rows_-1"], rows) or len(m["fits"]) != settings.subsamples + 1:
        raise S.IntegrityError("screen rows/fit count")
    if not np.array_equal(z["full_order"], ranking_from_strength(z["full_strength"])):
        raise S.IntegrityError("full order")
    for b in range(settings.subsamples):
        mask = group_subsample(ds.groups_of(rows), ds.labels(rows), S.seed(op.repeat, rows, "subsample", b),
                               settings.fraction)
        if not np.array_equal(mem[f"rows_{b}"], rows[mask]):
            raise S.IntegrityError("subsample membership")
        if not np.array_equal(z["sub_orders"][b], ranking_from_strength(z["sub_strengths"][b])):
            raise S.IntegrityError("sub order")
    for b, f in zip(range(-1, settings.subsamples), m["fits"]):
        r = mem[f"rows_{b}"]
        check_trace(ds, fs, f, r, op.repeat, "aligned")
        purpose, si = ("reference", 0) if b == -1 else ("subreference", b)
        if f["seed"] != S.seed(op.repeat, r, purpose, si):
            raise S.IntegrityError("reference seed")
        if f["scoring"] != settings.scoring_params(cand):
            raise S.IntegrityError("scoring arguments")
    return {"fits": len(m["fits"]), "zero_full": bool(np.all(z["full_strength"] == 0)),
            "zero_sub": int(np.all(z["sub_strengths"] == 0, axis=1).sum())}


def verify_all(root, ds, splits, settings, frozen, workers=4) -> dict:
    arms = S.arm_registry(settings)
    errors, totals = [], {"prediction_error": 0.0, "metric_error": 0.0, "reconstruction": 0.0}
    base_fits = 0
    zero_models = zero_fits = 0
    contexts = expected_contexts(ds, splits, settings, frozen, root)
    complete_cells = 0
    for op in partitions(splits):
        for arm, spec in arms.items():
            try:
                v = verify_cell(ds, op, arm, spec, settings, root, frozen, contexts)
                complete_cells += 1
                base_fits += v["fits"]
                zero_models += v["zero_pair_model"]
                zero_fits += v["zero_pair_fits"]
                for k in totals:
                    totals[k] = max(totals[k], v[k])
            except Exception as exc:
                errors.append({"cell": f"{op.repeat}/{op.fold}/{arm}", "error": repr(exc)})
    present = {p.parent.name for p in (root / "screening").glob("*/manifest.json")}
    if present != set(contexts):
        errors.append({"screen_missing": len(set(contexts) - present), "screen_extra": len(present - set(contexts))})
    screen_fits = zero_full = zero_sub = 0
    keys = sorted(set(contexts) & present)
    for key, v in zip(keys, _parallel_screens(keys, contexts, root, workers)):
        if "error" in v:
            errors.append({"screen": key[:16], "error": v["error"]})
            continue
        screen_fits += v["fits"]
        zero_full += v["zero_full"]
        zero_sub += v["zero_sub"]
    probes = sorted((root / "probes").glob("*/completion.json"))
    for p in probes:
        try:
            m = S.read(p)
            d = p.parent / m["attempt"]
            if any(S.filehash(d / f) != h for f, h in m["files"].items()):
                raise S.IntegrityError("probe payload")
            z = np.load(d / "strengths.npz")
            if not (np.array_equal(z["order0"], ranking_from_strength(z["lambda0"])) and
                    np.array_equal(z["order1"], ranking_from_strength(z["lambda1"]))):
                raise S.IntegrityError("probe order")
            r = S.read(d / "result.json")
            if r["outer_scoring"] is not False:
                raise S.IntegrityError("probe outer scoring")
        except Exception as exc:
            errors.append({"probe": p.parent.name, "error": repr(exc)})
    alias_ok = 0
    for iid in ("C", "F"):
        for op in partitions(splits):
            try:
                a = S.read(root / "aliases" / f"NAT_{iid}_ADAPT" / f"r{op.repeat}_f{op.fold}.json")
                caps = []
                for arm in S.capacity_arms(settings, iid):
                    p = root / "cells" / f"r{op.repeat}" / f"f{op.fold}" / arm / "completion.json"
                    caps.append({"arm": arm, "inner_means": S.read(p.parent / S.read(p)["attempt"] / "result.json")["inner_means"]})
                c = S.adaptive_choice(caps)
                if c["arm"] != a["chosen_arm"] or S.filehash(root / a["aliased_completion"]) != a["aliased_completion_sha256"]:
                    raise S.IntegrityError("adaptive alias differs")
                alias_ok += 1
            except Exception as exc:
                errors.append({"alias": f"{iid} r{op.repeat} f{op.fold}", "error": repr(exc)})
    if totals["prediction_error"] > 0 or totals["metric_error"] > 1e-12 or totals["reconstruction"] > 1e-9:
        errors.append({"numeric": totals})
    exp = settings.cfg["matrix"]
    complete = (not errors and complete_cells == exp["new_core_evaluations"] and base_fits == exp["new_base_fit_cap"]
                and len(probes) == exp["new_diagnostic_fit_cap"] and alias_ok == exp["adaptive_aliases_not_new_fits"]
                and screen_fits == len(contexts) * 13)
    return {"complete": complete, "errors": errors[:200], "n_errors": len(errors), "cells_verified": complete_cells,
            "base_fit_records": base_fits, "screen_contexts": len(present), "expected_screen_contexts": len(contexts),
            "screen_fit_records": screen_fits, "probes": len(probes), "aliases_verified": alias_ok,
            "zero_pair_final_models": zero_models, "zero_pair_fits": zero_fits, "zero_full_rankings": zero_full,
            "zero_sub_rankings": zero_sub, **{f"max_{k}": v for k, v in totals.items()}, "freeze": frozen,
            "external_access": False, "scope": "development-only producer verification; no fits; no interpretation"}


_VCTX = {}


def _screen_init(v1cfg, root):
    from ecg_smart_interactions.data import load_dataset
    _VCTX.update(ds=load_dataset(v1cfg), settings=S.Settings(), root=root)


def _screen_job(args):
    key, info = args
    try:
        return verify_screen(_VCTX["ds"], key, info, _VCTX["root"], _VCTX["settings"])
    except Exception as exc:
        return {"error": repr(exc)}


def _parallel_screens(keys, contexts, root, workers):

    if not keys:
        return []
    import concurrent.futures as cf
    import multiprocessing as mp
    with cf.ProcessPoolExecutor(max_workers=max(1, workers), mp_context=mp.get_context("spawn"),
                                initializer=_screen_init, initargs=(S.read(S.V1_CONFIG), root)) as pool:
        return list(pool.map(_screen_job, [(k, contexts[k]) for k in keys], chunksize=4))
