#!/usr/bin/env python3







from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
import hashlib
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import expit, logit  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.calibration import _SigmoidCalibration  # noqa: E402
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score  # noqa: E402

from ecg_smart_interactions.data import load_dataset, load_splits, outer_partition  # noqa: E402

ROOT = REPO / "artifacts/smart_capacity_alignment/v3"
OUT = ROOT / "independent_check"
V2 = REPO / "artifacts/smart_interactions_diagnosis/2026-11-27/repair_dev_v2"
V1 = REPO / "artifacts/smart_interactions/v1"
CFG = REPO / "configs/smart_capacity_alignment_v3.json"
METRICS = ("pauc", "ap", "auroc", "bce", "brier")
TOL = 1e-12


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def adigest(a):
    a = np.ascontiguousarray(np.asarray(a))
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def metrics(y, p):
    q = np.clip(p, 1e-15, 1 - 1e-15)
    return {"pauc": float(roc_auc_score(y, p, max_fpr=.1)), "ap": float(average_precision_score(y, p)),
            "auroc": float(roc_auc_score(y, p)), "bce": float(-np.mean(y * np.log(q) + (1 - y) * np.log1p(-q))),
            "brier": float(brier_score_loss(y, p))}


def calibrate(p, c):
    return expit(-(c["a_"] * logit(np.clip(p, 1e-15, 1 - 1e-15)) + c["b_"]))


def threshold(y, p, target=.9):
    cuts = np.unique(p)
    cuts = np.append(cuts, np.nextafter(cuts[-1], np.inf))
    neg = np.sort(p[y == 0])
    for c in cuts:
        if np.searchsorted(neg, c, side="left") / neg.size >= target:
            return float(c)
    raise AssertionError("no cutoff")


def choose(rows, tol=TOL):

    keep = [r for r in rows if r["pauc"] >= max(x["pauc"] for x in rows) - tol]
    keep = [r for r in keep if r["ap"] >= max(x["ap"] for x in keep) - tol]
    keep = [r for r in keep if r["bce"] <= min(x["bce"] for x in keep) + tol]
    return min(r["position"] for r in keep)


def order_from_strength(s):
    return sorted(range(len(s)), key=lambda i: (-s[i], i))


def universe(n):
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def freq_select(sub_strengths, k, pairs):
    orders = [order_from_strength(list(s)) for s in sub_strengths]
    m = len(pairs)
    counts = np.zeros(m)
    ranks = np.zeros(m)
    for o in orders:
        for pos, p in enumerate(o):
            ranks[p] += pos + 1
            if pos < k:
                counts[p] += 1
    ranks /= len(orders)
    sel = sorted(range(m), key=lambda p: (-counts[p], ranks[p], p))[:k]
    return [list(pairs[p]) for p in sel]


def main():
    cfg = read(CFG)
    comp = read(ROOT / "completion.json")
    assert comp["status"] == "DEVELOPMENT_READY_FOR_CODEX", "package not complete; checker refuses"
    freeze = read(ROOT / "freeze.json")
    checks, notes = {}, []

    for name, h in freeze["identity"]["hashes"].items():
        assert sha(REPO / name) == h, (name, "frozen v3 scientific source/input changed")
    checks["frozen_scientific_sources_unchanged"] = len(freeze["identity"]["hashes"])
    base = read(ROOT / "preservation_baseline.json")
    changed = [p for p, h in base["hashes"].items() if not (REPO / p).exists() or sha(REPO / p) != h]
    assert not changed, ("v1/v2 artifacts changed", changed[:5])
    checks["v1_v2_files_unchanged_since_baseline"] = base["n_files"]
    for name, h in read(V2 / "freeze.json")["identity"]["hashes"].items():
        assert sha(REPO / name) == h, (name, "v2 frozen source changed")
    v1old = read(REPO / "artifacts/smart_interactions_diagnosis/2026-11-27/saved_model_checks/provenance.json")
    v1h = {n: h for n, h in v1old["input_hashes"].items() if n.startswith("artifacts/smart_interactions/v1/")}
    for n, h in v1h.items():
        assert sha(REPO / n) == h, (n, "v1 evidence changed")
    checks["v1_prior_checked_files_unchanged"] = len(v1h)

    old = read(REPO / "configs/smart_interactions_v1.json")
    ds = load_dataset(old)
    splits = load_splits(old, ds)
    man = read(REPO / old["inputs"]["feature_source"])
    names = {"C": list(man["compact_predictors"]), "F": list(man["full_predictors"])}
    assert names["C"] == list(ds.compact) and names["F"] == list(ds.full)
    pair_u = {i: universe(len(v)) for i, v in names.items()}
    assert len(pair_u["C"]) == 300 and len(pair_u["F"]) == 2701
    checks["pair_universes"] = {"C": 300, "F": 2701}
    col_index = {i: [list(ds.full).index(c) for c in names[i]] for i in names}

    def X(rows, iid):
        pos = np.searchsorted(ds.row_index, rows)
        return np.ascontiguousarray(ds.X[pos][:, col_index[iid]])

    def Y(rows):
        return ds.y[np.searchsorted(ds.row_index, rows)].astype(np.int64)

    caps = [(k, b) for k in (10, 25, 50) for b in (16, 32)]
    arms = {f"NAT_{i}_K{k}_B{b}": ("native", i, k) for i in "CF" for k, b in caps}
    arms.update({"ADD_F": ("additive", "F", 0), "HGB24_C": ("hgb", "C", 0), "HGB24_F": ("hgb", "F", 0),
                 "ALN_FAST_C": ("fast", "C", 10), "ALN_FREQ_C": ("freq", "C", 10)})
    ncand = {"native": 4, "additive": 4, "hgb": 24, "fast": 4, "freq": 4}
    hgb_grid = [(a, b, c) for a in (7, 15, 31) for b in (0.0, 1.0, 10.0, 100.0) for c in (10, 20)]
    values, model_rows = [], []
    n_cells = n_fits = 0
    max_pred = max_metric = 0.0
    zero_pair = 0
    results = {}
    for repeat in (2027, 2028, 2029):
        for fold in range(5):
            op = outer_partition(splits, repeat, fold)
            permitted = {}
            for arm, (fam, iid, k) in arms.items():
                path = ROOT / "cells" / f"r{repeat}" / f"f{fold}" / arm
                c = read(path / "completion.json")
                d = path / c["attempt"]
                for f, h in c["files"].items():
                    assert sha(d / f) == h, (arm, f)
                r = read(d / "result.json")
                results[(arm, repeat, fold)] = r
                pred = pd.read_parquet(d / "predictions.parquet")
                assert np.array_equal(pred.row_index.to_numpy(), op.eval), "eval keyset"

                fits = read(d / "fits.json")
                nc = ncand[fam]
                expect = {f"inner_{ci}_{j}": op.inner[j][0] for ci in range(nc) for j in range(3)}
                expect.update({f"cal_{j}": op.cal[j][0] for j in range(3)})
                expect["final"] = op.train
                assert sorted(f["kind"] for f in fits) == sorted(expect), (arm, "fit coverage")
                for f in fits:
                    rows = expect[f["kind"]]
                    assert f["rows_digest"] == adigest(rows) and f["n"] == len(rows), (arm, f["kind"], "rows")
                    assert f["labels_digest"] == adigest(Y(rows).astype(np.int8))
                    assert f["n_features_fitted"] == len(names[iid])
                    assert not set(rows.tolist()) & set(op.eval.tolist())
                n_fits += len(fits)

                inner = pd.read_csv(d / "inner_scores.csv")
                assert len(inner) == 3 * nc
                g = inner.groupby("candidate_position")[["pauc", "ap", "bce"]].mean()
                pos = choose([{"position": int(p), **row} for p, row in g.to_dict("index").items()])
                assert pos == r["selected_position"], (arm, "selection")
                if fam == "hgb":
                    a_, b_, c_ = hgb_grid[pos]
                    assert r["selected_params"] == {"max_leaf_nodes": a_, "l2_regularization": b_, "min_samples_leaf": c_}

                oof = pd.read_parquet(d / "calibration_oof.parquet").sort_values("row_index")
                assert np.array_equal(oof.row_index.to_numpy(), op.train)
                z = logit(np.clip(oof.raw_oof.to_numpy(), 1e-15, 1 - 1e-15))
                sc = _SigmoidCalibration().fit(z, Y(op.train))
                assert abs(sc.a_ - r["calibrator"]["a_"]) < 1e-10 and abs(sc.b_ - r["calibrator"]["b_"]) < 1e-10
                assert threshold(Y(op.train), calibrate(oof.raw_oof.to_numpy(), r["calibrator"])) == r["cutoff"]

                model = joblib.load(d / "model.joblib")
                assert list(model.classes_) == [0, 1]
                Xe = X(op.eval, iid)
                raw = np.asarray(model.predict_proba(Xe)[:, 1], dtype=float)
                cal = calibrate(raw, r["calibrator"])
                max_pred = max(max_pred, float(np.max(np.abs(raw - pred.raw))), float(np.max(np.abs(cal - pred.calibrated))))
                assert np.array_equal(pred.policy_positive.to_numpy(), cal >= r["cutoff"])
                ye = Y(op.eval)
                for view, p in (("raw", raw), ("calibrated", cal)):
                    m = metrics(ye, p)
                    max_metric = max(max_metric, max(abs(m[x] - r[view][x]) for x in METRICS))
                    for x in METRICS:
                        values.append({"arm": arm, "repeat": repeat, "fold": fold, "view": view, "metric": x, "value": m[x]})

                info = {"arm": arm, "repeat": repeat, "fold": fold, "n_features": int(model.n_features_in_)}
                assert model.n_features_in_ == len(names[iid])
                if fam != "hgb":
                    terms = [tuple(int(v) for v in t) for t in model.term_features_]
                    mains = sorted(t for t in terms if len(t) == 1)
                    pairs = sorted(tuple(sorted(t)) for t in terms if len(t) == 2)
                    assert mains == [(i,) for i in range(len(names[iid]))] and len(terms) == len(mains) + len(pairs)
                    assert len(set(pairs)) == len(pairs) == k, (arm, "pair count")
                    assert all(p in set(map(tuple, pair_u[iid])) for p in pairs)
                    nz = sum(bool(np.any(np.asarray(s) != 0)) for t, s in zip(model.term_features_, model.term_scores_)
                             if len(t) == 2)
                    zero_pair += int(k > 0 and nz == 0)
                    info.update(n_pairs=len(pairs), nonzero_pairs=nz)
                    assert nz == r["nonzero_pairs"]
                    if fam in ("fast", "freq"):
                        for f in fits:
                            key = f["selection"]["screening_key"]
                            zz = np.load(ROOT / "screening" / key / "rankings.npz")
                            if fam == "fast":
                                o = order_from_strength(list(zz["full_strength"]))
                                expected_pairs = [list(pair_u["C"][p]) for p in o[:10]]
                            else:
                                expected_pairs = freq_select(zz["sub_strengths"], 10, pair_u["C"])
                            assert f["explicit_pairs"] == expected_pairs, (arm, f["kind"], "pair selection")
                            mem = np.load(ROOT / "screening" / key / "members.npz")
                            assert adigest(mem["rows_-1"]) == f["rows_digest"], "screen context rows"
                            for kk in mem.files:
                                assert set(mem[kk].tolist()) <= set(mem["rows_-1"].tolist())
                        assert sorted(map(list, pairs)) == sorted(fits[-1]["explicit_pairs"])
                model_rows.append(info)
                n_cells += 1
    assert n_cells == cfg["matrix"]["new_core_evaluations"], n_cells
    assert n_fits == cfg["matrix"]["new_base_fit_cap"], n_fits
    assert max_pred == 0.0 and max_metric < 1e-12, (max_pred, max_metric)
    checks.update(new_cells=n_cells, base_fit_records=n_fits, max_prediction_error=max_pred,
                  max_metric_error=max_metric, zero_pair_final_models=zero_pair)

    alias_rows = []
    for iid in "CF":
        for repeat in (2027, 2028, 2029):
            for fold in range(5):
                winners = []
                for pos, (k, b) in enumerate(caps):
                    arm = f"NAT_{iid}_K{k}_B{b}"
                    d = ROOT / "cells" / f"r{repeat}" / f"f{fold}" / arm
                    inner = pd.read_csv(d / read(d / "completion.json")["attempt"] / "inner_scores.csv")
                    g = inner.groupby("candidate_position")[["pauc", "ap", "bce"]].mean()
                    rows = [{"position": int(p), **row} for p, row in g.to_dict("index").items()]
                    w = choose(rows)
                    wr = next(x for x in rows if x["position"] == w)
                    winners.append({"position": pos, "pauc": wr["pauc"], "ap": wr["ap"], "bce": wr["bce"], "arm": arm})
                chosen = winners[choose(winners)]["arm"]
                a = read(ROOT / "aliases" / f"NAT_{iid}_ADAPT" / f"r{repeat}_f{fold}.json")
                assert a["chosen_arm"] == chosen and a["new_fits"] == 0, (iid, repeat, fold)
                assert sha(ROOT / a["aliased_completion"]) == a["aliased_completion_sha256"]
                r = results[(chosen, repeat, fold)]
                for view in ("raw", "calibrated"):
                    for x in METRICS:
                        values.append({"arm": f"NAT_{iid}_ADAPT", "repeat": repeat, "fold": fold, "view": view,
                                       "metric": x, "value": [v for v in values if v["arm"] == chosen and v["repeat"] == repeat
                                                              and v["fold"] == fold and v["view"] == view and v["metric"] == x][0]["value"]})
                alias_rows.append({"alias": f"NAT_{iid}_ADAPT", "repeat": repeat, "fold": fold, "chosen": chosen})
    checks["aliases"] = len(alias_rows)

    for repeat in (2027, 2028, 2029):
        for fold in range(5):
            op = outer_partition(splits, repeat, fold)
            ye = Y(op.eval)
            for arm, label in (("REG_NONE", "ADD_C"), ("REG_FAST", "V2_REG_FAST"), ("REG_FREQ", "V2_REG_FREQ"),
                               ("REG_MEAN", "V2_REG_MEAN")):
                p = V2 / "cells" / f"r{repeat}" / f"f{fold}" / arm
                c = read(p / "completion.json")
                d = p / c["attempt"]
                for f, h in c["files"].items():
                    assert sha(d / f) == h
                r = read(d / "result.json")
                pred = pd.read_parquet(d / "predictions.parquet")
                assert np.array_equal(pred.row_index.to_numpy(), op.eval)
                raw = np.asarray(joblib.load(d / "model.joblib").predict_proba(X(op.eval, "C"))[:, 1], dtype=float)
                cal = calibrate(raw, r["calibrator"])
                assert np.max(np.abs(raw - pred.raw)) == 0 and np.max(np.abs(cal - pred.calibrated)) == 0
                for view, pp in (("raw", raw), ("calibrated", cal)):
                    m = metrics(ye, pp)
                    for x in METRICS:
                        values.append({"arm": label, "repeat": repeat, "fold": fold, "view": view, "metric": x, "value": m[x]})
            for arm in ("C_HGB_NATIVE", "F_HGB_NATIVE"):
                res = list((V1 / "cells/E1" / f"r{repeat}" / f"f{fold}" / arm).glob("*/attempt_*/result.json"))
                assert len(res) == 1
                pred = pd.read_parquet(res[0].parent / "predictions.parquet").sort_values("row_index")
                assert np.array_equal(pred.row_index.to_numpy(), op.eval)
                for view in ("raw", "calibrated"):
                    m = metrics(ye, pred[view].to_numpy())
                    for x in METRICS:
                        values.append({"arm": "V1_" + arm, "repeat": repeat, "fold": fold, "view": view, "metric": x, "value": m[x]})
    checks["reused_and_historical_cells"] = 15 * 6

    fv = pd.DataFrame(values)
    reps = fv.groupby(["arm", "view", "metric", "repeat"]).value.mean().reset_index()
    over = reps.groupby(["arm", "view", "metric"]).value.mean().reset_index()
    tab = pd.read_csv(ROOT / "tables" / "overall_metrics.csv")
    mm = over.merge(tab, on=["arm", "view", "metric"], suffixes=("_check", "_table"), how="outer", indicator=True)
    assert (mm["_merge"] == "both").all(), mm[mm["_merge"] != "both"][["arm", "view", "metric", "_merge"]].head()
    agg_err = float(np.max(np.abs(mm.value_check - mm.value_table)))
    assert agg_err < 1e-12, agg_err
    ct = pd.read_csv(ROOT / "tables" / "overall_contrasts.csv")
    rep_idx = reps.set_index(["arm", "view", "metric", "repeat"]).value
    cerr = 0.0
    for q in ct.itertuples():
        d = np.mean([rep_idx[(q.a, q.view, q.metric, r)] - rep_idx[(q.b, q.view, q.metric, r)] for r in (2027, 2028, 2029)])
        cerr = max(cerr, abs(d - q.difference))
    assert cerr < 1e-12, cerr
    checks.update(overall_metric_rows=len(tab), max_aggregate_error=agg_err, contrast_rows=len(ct),
                  max_contrast_error=cerr)

    ms = list((ROOT / "screening").glob("*/manifest.json"))
    for mp in ms:
        m = read(mp)
        for f, h in m["files"].items():
            assert sha(mp.parent / f) == h
        assert len(m["fits"]) == 13
    checks["screen_contexts"] = len(ms)
    checks["screen_fit_records"] = 13 * len(ms)
    probes = sorted((ROOT / "probes").glob("*/completion.json"))
    assert len(probes) == 8
    pt = pd.read_csv(ROOT / "tables" / "diagnostics" / "rank_probes.csv").set_index("probe")
    perr = 0.0
    for p in probes:
        m = read(p)
        z = np.load(p.parent / m["attempt"] / "strengths.npz")
        r = read(p.parent / m["attempt"] / "result.json")
        assert r["outer_scoring"] is False
        o0, o1 = order_from_strength(list(z["lambda0"])), order_from_strength(list(z["lambda1"]))
        perr = max(perr, abs(float(spearmanr(z["lambda0"], z["lambda1"]).statistic) - pt.loc[r["probe"], "spearman_strength"]))
        assert len(set(o0[:10]) & set(o1[:10])) == pt.loc[r["probe"], "top10_overlap"]
    assert perr < 1e-12
    checks["probes"] = len(probes)

    ev = [json.loads(x) for x in (ROOT / "fit_events.jsonl").read_text().splitlines() if x.strip()]
    starts = sum(e["event"] == "start" for e in ev)
    assert starts <= cfg["operations"]["absolute_fit_attempt_cap"]
    st = read(ROOT / "run_state.json")
    assert st["active_seconds"] / 3600 <= cfg["operations"]["active_wall_cap_hours"]
    checks.update(fit_start_events=starts, active_hours=st["active_seconds"] / 3600)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(model_rows).to_csv(OUT / "model_checks.csv", index=False)
    over.to_csv(OUT / "recomputed_overall_metrics.csv", index=False)
    result = {"status": "PASS", "checked_utc": datetime.now(timezone.utc).isoformat(), "checks": checks,
              "performed": ["frozen v3 source/input hashes", "v1/v2 snapshot and frozen-source preservation",
                            "manifest-bound 25/74 inputs and 300/2701 pair universes",
                            "255 new cells: receipts, eval keysets, nested fit row/label identities, no outer rows",
                            "inner-only candidate selection recomputed", "sigmoid refit and formula, threshold rule",
                            "saved-model raw/calibrated reproduction and policy flags", "all five metrics recomputed",
                            "EBM term inventories (main, unique pairs, k, nonzero) and fitted dimensions",
                            "aligned FAST/Frequency pair lists recomputed from saved strengths",
                            "two-stage adaptive aliases recomputed independently",
                            "reused v2 and historical v1 controls reproduced", "fold->repeat->overall aggregation and contrasts",
                            "probe rankings and summary values", "attempt ceiling and active cap"],
              "not_performed": ["refitting any model", "bag/subsample regeneration (needs the frozen v2 seed helper; "
                                "done by the producer verifier)", "latency re-measurement", "external data",
                                "statistical inference, clinical or contribution interpretation"],
              "external_access": False, "training_performed": False, "notes": notes}
    (OUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "verification.json").write_text(json.dumps({"status": "FAIL", "trace": traceback.format_exc()}, indent=2))
        traceback.print_exc()
        raise SystemExit(1)
