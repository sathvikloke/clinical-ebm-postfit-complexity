













from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import json
import os
import time
import traceback
import warnings
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ecg_smart_interactions.cells import TIE_TOL, select_candidate
from ecg_smart_interactions.core import REPO, array_digest
from ecg_smart_interactions.estimators import (apply_sigmoid, ebm_common, ebm_reconstruct_check, fit_sigmoid,
                                               positive_proba)
from ecg_smart_interactions.selectors import group_subsample, ordinal_ranks, ranking_from_strength
from ecg_smart_reciprocal.metrics import apply_policy, design_threshold, metric_values

CONFIG = REPO / "configs/smart_capacity_alignment_v3.json"
V2_CONFIG = REPO / "configs/smart_repair_dev_v2.json"
V1_CONFIG = REPO / "configs/smart_interactions_v1.json"
V2_SCRIPT = REPO / "scripts/smart_repair_dev_v2.py"
V2_ROOT = REPO / "artifacts/smart_interactions_diagnosis/2026-11-27/repair_dev_v2"
METRICS = ("pauc", "ap", "auroc", "bce", "brier")
SCORING_BOUND = {"min_samples_leaf": 20, "min_hessian": 0.0001, "reg_alpha": 0.0, "max_delta_step": 0.0,
                 "objective": "log_loss"}

INPUT_SPECS = {
    "C": {"dataset_name": "compact", "manifest_key": "compact_predictors", "config_label": "compact_predictors25",
          "n": 25, "pairs": 300},
    "F": {"dataset_name": "full", "manifest_key": "full_predictors", "config_label": "full_predictors74",
          "n": 74, "pairs": 2701},
}


class BudgetExceeded(RuntimeError):
    pass


class IntegrityError(RuntimeError):
    pass



def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def filehash(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False, default=_json_default) + "\n")
    os.replace(tmp, path)


def _json_default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.bool_,)):
        return bool(x)
    raise TypeError(type(x))



_V2 = None


def v2_helpers():

    global _V2
    if _V2 is None:
        expected = read(V2_ROOT / "freeze.json")["identity"]["hashes"]["scripts/smart_repair_dev_v2.py"]
        if filehash(V2_SCRIPT) != expected:
            raise IntegrityError("frozen v2 runner bytes changed; seed bridge refused")
        spec = importlib.util.spec_from_file_location("smart_repair_dev_v2_frozen", V2_SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _V2 = mod
    return _V2


def seed(repeat, rows, purpose, index=0) -> int:
    return int(v2_helpers().seed(repeat, rows, purpose, index))


def grouped_bags(y, groups, repeat, rows, count=4):
    return v2_helpers().grouped_bags(y, groups, repeat, rows, count)



@dataclass(frozen=True)
class FeatureSet:
    input_id: str
    dataset_name: str
    names: tuple
    pairs: tuple

    @property
    def n(self) -> int:
        return len(self.names)

    @property
    def digest(self) -> str:
        return digest({"input": self.input_id, "names": list(self.names)})

    def pair_index(self) -> dict:
        return {p: k for k, p in enumerate(self.pairs)}

    def pair_names(self, pairs) -> list:
        return [[self.names[i], self.names[j]] for i, j in pairs]


def pair_universe(n: int) -> tuple:

    return tuple((i, j) for i in range(n) for j in range(i + 1, n))


def feature_set(ds, input_id: str) -> FeatureSet:
    if input_id not in INPUT_SPECS:
        raise ValueError(f"unknown input identifier {input_id!r}")
    spec = INPUT_SPECS[input_id]
    names = tuple(ds.compact if spec["dataset_name"] == "compact" else ds.full)
    if len(names) != spec["n"] or len(set(names)) != spec["n"]:
        raise IntegrityError(f"{input_id}: expected {spec['n']} distinct predictors, found {len(names)}")
    pairs = pair_universe(len(names))
    if len(pairs) != spec["pairs"]:
        raise IntegrityError(f"{input_id}: pair universe {len(pairs)} != {spec['pairs']}")
    return FeatureSet(input_id, spec["dataset_name"], names, pairs)


def matrix(ds, fs: FeatureSet, rows) -> np.ndarray:
    if fs.dataset_name not in ("compact", "full"):
        raise ValueError("unknown dataset input")
    X = ds.matrix(rows, fs.dataset_name)
    if X.shape[1] != fs.n:
        raise IntegrityError(f"matrix has {X.shape[1]} columns, feature set {fs.input_id} requires {fs.n}")
    return X


def validate_pairs(pairs, fs: FeatureSet, k=None) -> list:
    out = [tuple(int(v) for v in p) for p in pairs]
    for p in out:
        if len(p) != 2 or not (0 <= p[0] < p[1] < fs.n):
            raise ValueError(f"invalid pair {p} for {fs.input_id} ({fs.n} predictors)")
    if len(set(out)) != len(out):
        raise ValueError("duplicate pairs")
    if k is not None and len(out) != k:
        raise ValueError(f"expected {k} pairs, got {len(out)}")
    return out


def normalize_fast(result, fs: FeatureSet) -> np.ndarray:

    index = fs.pair_index()
    strength = np.full(len(fs.pairs), np.nan)
    seen = set()
    for term, value in result:
        p = tuple(sorted(int(v) for v in term))
        if p not in index or p in seen:
            raise ValueError(f"unexpected or duplicate FAST term {term}")
        seen.add(p)
        strength[index[p]] = float(value)
    if len(seen) != len(fs.pairs) or not np.isfinite(strength).all():
        raise ValueError("FAST ranking incomplete or non-finite")
    return strength


def fast_select(order, k: int, fs: FeatureSet) -> list:
    return validate_pairs([fs.pairs[p] for p in np.asarray(order)[:k]], fs, k)


def frequency_select(orders, k: int, fs: FeatureSet) -> tuple[list, dict]:

    orders = [np.asarray(o) for o in orders]
    m = len(fs.pairs)
    counts = np.zeros(m, dtype=np.int64)
    for o in orders:
        counts[o[:k]] += 1
    mean_rank = np.mean([ordinal_ranks(o) for o in orders], axis=0)
    sel = np.lexsort((np.arange(m), mean_rank, -counts))[:k]
    boundary = counts[sel[-1]]
    info = {"counts": counts[sel].tolist(), "mean_rank": mean_rank[sel].tolist(),
            "boundary_count": int(boundary), "pairs_at_boundary_count": int((counts == boundary).sum()),
            "selected_at_boundary_count": int((counts[sel] == boundary).sum())}
    return validate_pairs([fs.pairs[p] for p in sel], fs, k), info


def mean_rank_select(orders, k: int, fs: FeatureSet) -> tuple[list, dict]:
    mean_rank = np.mean([ordinal_ranks(np.asarray(o)) for o in orders], axis=0)
    sel = np.lexsort((np.arange(len(fs.pairs)), mean_rank))[:k]
    return validate_pairs([fs.pairs[p] for p in sel], fs, k), {"mean_rank": mean_rank[sel].tolist()}



class Settings:


    def __init__(self, cfg=None, v2cfg=None, v1cfg=None, overrides=None, hgb_overrides=None):
        self.cfg = cfg if cfg is not None else read(CONFIG)
        self.v2 = v2cfg if v2cfg is not None else read(V2_CONFIG)
        self.v1 = v1cfg if v1cfg is not None else read(V1_CONFIG)
        self.overrides = dict(overrides or {})
        self.hgb_overrides = dict(hgb_overrides or {})
        self.synthetic = bool(self.overrides or self.hgb_overrides)
        e = self.cfg["ebm"]
        self.reg_grid = [dict(c) for c in e["grid_order"]]
        if self.reg_grid != [dict(c) for c in self.v2["families"]["REG"]["grid"]]:
            raise IntegrityError("v3 REG grid differs from inherited v2 REG grid")
        h = self.cfg["expanded_hgb"]
        self.hgb_grid = [{"max_leaf_nodes": int(a), "l2_regularization": float(b), "min_samples_leaf": int(c)}
                         for a in h["max_leaf_nodes_order"] for b in h["l2_regularization_order"]
                         for c in h["min_samples_leaf_order"]]
        if len(self.hgb_grid) != h["candidates"]:
            raise IntegrityError("expanded HGB grid size")
        n = self.cfg["native_capacity"]
        self.capacities = [(int(k), int(b)) for k in n["k_order"] for b in n["interaction_bins_order"]]
        al = self.cfg["aligned_selectors"]
        self.aligned_k, self.aligned_bins = int(al["k"]), int(al["max_interaction_bins"])
        self.subsamples, self.fraction = int(al["subsamples"]), float(al["subsample_fraction"])

    def reg_params(self, n_features: int, candidate: dict, interactions, interaction_bins: int, model_seed: int):


        p = ebm_common(self.v1, n_features)
        p.update(max_rounds=100, max_leaves=2, random_state=int(model_seed), interactions=interactions)
        p.update(self.v2["families"]["REG"]["common_overrides"])
        p.update({"max_bins": int(candidate["max_bins"]), "reg_lambda": float(candidate["reg_lambda"])})
        p["max_interaction_bins"] = int(interaction_bins)
        e = self.cfg["ebm"]
        expected = {"max_rounds": e["max_rounds"], "early_stopping_rounds": e["early_stopping_rounds"],
                    "learning_rate": e["learning_rate"], "max_leaves": e["max_leaves"],
                    "min_samples_leaf": e["min_samples_leaf"], "min_hessian": e["min_hessian"],
                    "smoothing_rounds": e["smoothing_rounds"],
                    "interaction_smoothing_rounds": e["interaction_smoothing_rounds"], "missing": e["missing"],
                    "outer_bags": e["outer_bags"]}
        for key, value in expected.items():
            if p[key] != value:
                raise IntegrityError(f"inherited REG {key}={p[key]} differs from v3 config {value}")
        p.update(self.overrides)
        return p

    def hgb_params(self, candidate: dict, model_seed: int):
        h = self.cfg["expanded_hgb"]
        p = dict(max_iter=h["max_iter"], learning_rate=h["learning_rate"], early_stopping=h["early_stopping"],
                 min_samples_leaf=int(candidate["min_samples_leaf"]), max_leaf_nodes=int(candidate["max_leaf_nodes"]),
                 l2_regularization=float(candidate["l2_regularization"]), class_weight=None,
                 random_state=int(model_seed))
        p.update(self.hgb_overrides)
        return p

    def scoring_params(self, candidate: dict) -> dict:
        return {**SCORING_BOUND, "reg_lambda": float(candidate["reg_lambda"]),
                "max_interaction_bins": self.aligned_bins}


def build_ebm(params):
    from interpret.glassbox import ExplainableBoostingClassifier
    return ExplainableBoostingClassifier(**params)


def build_hgb(params):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(**params)


def resolved_parameter_maps(settings: Settings) -> dict:


    out = {}
    for iid in ("C", "F"):
        n = INPUT_SPECS[iid]["n"]
        for ci, cand in enumerate(settings.reg_grid):
            for k, b in settings.capacities:
                out[f"NATIVE_{iid}_k{k}_b{b}_cand{ci}"] = build_ebm(settings.reg_params(n, cand, k, b, 0)).get_params()
            out[f"ADDITIVE_{iid}_cand{ci}"] = build_ebm(settings.reg_params(n, cand, 0, 16, 0)).get_params()
            if iid == "C":
                out[f"ALIGNED_REFERENCE_C_cand{ci}"] = build_ebm(
                    settings.reg_params(n, cand, 0, settings.aligned_bins, 0)).get_params()
                out[f"ALIGNED_LEARNER_C_cand{ci}"] = build_ebm(
                    settings.reg_params(n, cand, [(0, 1)], settings.aligned_bins, 0)).get_params()
                out[f"ALIGNED_SCORING_C_cand{ci}"] = settings.scoring_params(cand)
    for ci, cand in enumerate(settings.hgb_grid):
        out[f"HGB24_cand{ci}"] = build_hgb(settings.hgb_params(cand, 0)).get_params()
    for key, value in out.items():
        for name, v in list(value.items()):
            if callable(v) and not isinstance(v, type):
                value[name] = repr(v)
    return json.loads(json.dumps(out, default=str))



def arm_registry(settings: Settings) -> dict:
    arms = {}
    for iid in settings.cfg["native_capacity"]["inputs"]:
        for k, b in settings.capacities:
            arms[f"NAT_{iid}_K{k}_B{b}"] = {"family": "native", "input": iid, "k": k, "interaction_bins": b,
                                            "grid": "reg", "selector": "native"}
    arms["ADD_F"] = {"family": "additive", "input": "F", "k": 0, "interaction_bins": 16, "grid": "reg",
                     "selector": "none"}
    for iid in settings.cfg["expanded_hgb"]["inputs"]:
        arms[f"HGB24_{iid}"] = {"family": "hgb", "input": iid, "k": 0, "interaction_bins": None, "grid": "hgb",
                                "selector": "none"}
    for sel in settings.cfg["aligned_selectors"]["selectors"]:
        short = {"ALIGNED_FAST": "fast", "ALIGNED_FREQ": "freq"}[sel]
        arms[f"ALN_{short.upper()}_C"] = {"family": "aligned", "input": "C", "k": settings.aligned_k,
                                          "interaction_bins": settings.aligned_bins, "grid": "reg",
                                          "selector": short}
    return arms


def candidates_for(settings: Settings, spec: dict) -> list:
    return settings.reg_grid if spec["grid"] == "reg" else settings.hgb_grid


def capacity_arms(settings: Settings, input_id: str) -> list:
    return [f"NAT_{input_id}_K{k}_B{b}" for k, b in settings.capacities]



class Runtime:
    def __init__(self, root: Path, frozen: str, deadline: float, settings: Settings, max_attempts: int = 2,
                 attempt_cap: int | None = None):
        self.root, self.frozen, self.deadline, self.settings = Path(root), frozen, deadline, settings
        self.max_attempts = max_attempts
        self.attempt_cap = attempt_cap if attempt_cap is not None else settings.cfg["operations"][
            "absolute_fit_attempt_cap"]
        self.root.mkdir(parents=True, exist_ok=True)

    def event(self, payload: dict):

        lockp = self.root / "fit_events.lock"
        with lockp.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                if payload["event"] == "start":
                    cp = self.root / "fit_attempt_counter.json"
                    count = read(cp)["started"] if cp.exists() else 0
                    if count >= self.attempt_cap:
                        raise BudgetExceeded(f"absolute fit-attempt ceiling {self.attempt_cap} reached")
                    write(cp, {"started": count + 1})
                with (self.root / "fit_events.jsonl").open("a") as f:
                    f.write(json.dumps(payload, sort_keys=True, default=_json_default) + "\n")
                    f.flush()
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def fit(self, model, X, y, bags, fit_id: str, kind: str, meta: dict) -> dict:
        if time.time() >= self.deadline:
            raise BudgetExceeded("cumulative active execution cap reached")
        self.event({"event": "start", "fit_id": fit_id, "kind": kind, "pid": os.getpid(), "utc": time.time(),
                    **{k: meta[k] for k in ("arm", "input") if k in meta}})
        t = time.perf_counter()
        try:
            with warnings.catch_warnings(record=True) as ws:
                warnings.simplefilter("always")
                if bags is not None:
                    model.fit(X, y, bags=bags)
                else:
                    model.fit(X, y)
            seconds = time.perf_counter() - t
        except BaseException as exc:
            self.event({"event": "failed", "fit_id": fit_id, "kind": kind, "pid": os.getpid(),
                        "error": type(exc).__name__, "seconds": time.perf_counter() - t})
            raise
        bags_n = int(getattr(model, "outer_bags", 0) or 0) if bags is not None else 0
        self.event({"event": "complete", "fit_id": fit_id, "kind": kind, "pid": os.getpid(), "seconds": seconds,
                    "native_bags": bags_n, "utc": time.time()})
        rec = {"fit_id": fit_id, "kind": kind, "seconds": seconds, "native_bags": bags_n,
               "n_features_fitted": int(model.n_features_in_),
               "warnings": sorted({str(w.message)[:200] for w in ws}), "n_warnings": len(ws)}
        if bags is not None:
            rec["bags_digest"] = array_digest(bags)
            rec["bag_support"] = [{"bag": b, "train_rows": int((bags[:, b] == 1).sum()),
                                   "validation_rows": int((bags[:, b] == -1).sum()),
                                   "train_events": int(y[bags[:, b] == 1].sum()),
                                   "validation_events": int(y[bags[:, b] == -1].sum())} for b in range(bags.shape[1])]
        else:
            rec["bags_digest"] = None
            rec["bag_support"] = []
        return rec


def subset_trace(ds, fs: FeatureSet, rows, X, y) -> dict:
    return {"rows_digest": array_digest(rows), "labels_digest": array_digest(y.astype(np.int8)),
            "groups_digest": array_digest(ds.groups_of(rows)), "feature_digest": fs.digest,
            "matrix_digest": array_digest(X), "n": int(len(rows)), "events": int(y.sum()), "input": fs.input_id}


def ebm_terms(model) -> dict:
    terms = [tuple(int(v) for v in t) for t in model.term_features_]
    mains = [t for t in terms if len(t) == 1]
    pairs = [tuple(sorted(t)) for t in terms if len(t) == 2]
    higher = [t for t in terms if len(t) > 2]
    nonzero = [bool(np.any(np.asarray(s) != 0)) for t, s in zip(model.term_features_, model.term_scores_)
               if len(t) == 2]
    nonzero_main = [bool(np.any(np.asarray(s) != 0)) for t, s in zip(model.term_features_, model.term_scores_)
                    if len(t) == 1]
    return {"mains": mains, "pairs": pairs, "higher": higher, "nonzero_pairs": int(sum(nonzero)),
            "nonzero_mains": int(sum(nonzero_main))}


def check_structure(model, fs: FeatureSet, family: str, k: int, explicit_pairs=None) -> dict:
    if int(model.n_features_in_) != fs.n:
        raise IntegrityError(f"fitted model has {model.n_features_in_} features, {fs.input_id} requires {fs.n}")
    if family == "hgb":
        return {"n_pairs": 0, "nonzero_pairs": 0, "pairs": []}
    t = ebm_terms(model)
    if sorted(t["mains"]) != [(i,) for i in range(fs.n)] or t["higher"]:
        raise IntegrityError("EBM main/higher-order term inventory differs")
    if len(set(t["pairs"])) != len(t["pairs"]):
        raise IntegrityError("duplicate fitted pair terms")
    validate_pairs(t["pairs"], fs)
    if family == "native" and len(t["pairs"]) != k:
        raise IntegrityError(f"native model has {len(t['pairs'])} unique pairs, requested {k}")
    if family == "additive" and t["pairs"]:
        raise IntegrityError("additive model has pair terms")
    if family == "aligned" and sorted(t["pairs"]) != sorted(tuple(sorted(p)) for p in explicit_pairs):
        raise IntegrityError("aligned fitted pairs differ from the explicit selected list")
    return {"n_pairs": len(t["pairs"]), "nonzero_pairs": t["nonzero_pairs"], "nonzero_mains": t["nonzero_mains"],
            "pairs": [list(p) for p in t["pairs"]]}


def stopping_summary(model, n_main: int, n_pairs: int, max_rounds: int) -> list:

    bi = np.asarray(getattr(model, "best_iteration_", []), dtype=np.int64)
    out = []
    for stage, row in enumerate(np.atleast_2d(bi) if bi.size else []):
        terms = n_main if stage == 0 else n_pairs
        cap = max_rounds * terms
        out.append({"stage": "main" if stage == 0 else "pairs", "steps": row.tolist(), "terms": terms,
                    "step_cap": cap, "equivalent_rounds": [float(s / terms) if terms else None for s in row],
                    "hit_step_cap": [bool(s >= cap) for s in row]})
    return out



def context_identity(ds, fs: FeatureSet, rows, repeat: int, candidate: dict, settings: Settings, frozen: str) -> dict:
    rows = np.sort(np.asarray(rows, dtype=np.int64))
    ref = settings.reg_params(fs.n, candidate, 0, settings.aligned_bins, 0)
    ref.pop("random_state")
    return {"freeze": frozen, "input": fs.input_id, "names": fs.digest, "repeat": int(repeat),
            "rows": array_digest(rows), "labels": array_digest(ds.labels(rows).astype(np.int8)),
            "groups": array_digest(ds.groups_of(rows)), "candidate": {k: candidate[k] for k in sorted(candidate)},
            "reference_recipe": digest(json.loads(json.dumps(ref, default=str))),
            "scoring": settings.scoring_params(candidate),
            "seed_policy": "v2 seed(repeat,rows,'reference',0); subsample b: seed(repeat,rows,'subsample',b); "
                           "subreference: seed(repeat,subrows,'subreference',b); bags grouped_bags per fitted rows",
            "subsamples": settings.subsamples, "fraction": settings.fraction, "synthetic": settings.synthetic}


def reference_fit(rt: Runtime, ds, fs: FeatureSet, rows, repeat, candidate, purpose, index, fit_id, kind, meta):
    rows = np.sort(np.asarray(rows, dtype=np.int64))
    X, y = matrix(ds, fs, rows), ds.labels(rows)
    s = seed(repeat, rows, purpose, index)
    params = rt.settings.reg_params(fs.n, candidate, 0, rt.settings.aligned_bins, s)
    model = build_ebm(params)
    bags = grouped_bags(y, ds.groups_of(rows), repeat, rows)
    rec = rt.fit(model, X, y, bags, fit_id, kind, meta)
    check_structure(model, fs, "additive", 0)
    rec.update(subset_trace(ds, fs, rows, X, y))
    rec.update(seed=s, seed_purpose=purpose, seed_index=index,
               bag_seeds=[seed(repeat, rows, "bag", b) for b in range(bags.shape[1])],
               stopping=stopping_summary(model, fs.n, 0, params["max_rounds"]))
    return model, X, y, rec


def fast_strength(model, X, y, fs: FeatureSet, scoring: dict):
    from interpret.utils import measure_interactions
    t = time.perf_counter()
    res = measure_interactions(X, y, interactions=list(fs.pairs), init_score=model,
                               feature_types=["continuous"] * fs.n, **scoring)
    return normalize_fast(res, fs), time.perf_counter() - t


def screen(rt: Runtime, ds, fs: FeatureSet, rows, repeat: int, candidate: dict) -> dict:

    rows = np.sort(np.asarray(rows, dtype=np.int64))
    ident = context_identity(ds, fs, rows, repeat, candidate, rt.settings, rt.frozen)
    key = digest(ident)
    path = rt.root / "screening" / key
    path.mkdir(parents=True, exist_ok=True)
    scoring = rt.settings.scoring_params(candidate)
    with (path / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = path / "manifest.json"
        if manifest.exists():
            m = read(manifest)
            if m["identity"] != ident:
                raise IntegrityError("screen identity mismatch")
            if any(filehash(path / f) != h for f, h in m["files"].items()):
                raise IntegrityError("screen payload hash mismatch")
            z = np.load(path / "rankings.npz")
            return {"key": key, "full_order": z["full_order"], "sub_orders": list(z["sub_orders"]),
                    "cache_hit": True, "seconds": 0.0}
        tries = sorted(path.glob("attempt_*"))
        if len(tries) >= rt.max_attempts:
            raise IntegrityError("screen attempt limit reached")
        attempt = path / f"attempt_{len(tries) + 1:03d}"
        attempt.mkdir()
        t0 = time.perf_counter()
        records, strengths, members = [], [], {}
        y_all = ds.labels(rows)
        try:
            for b in range(-1, rt.settings.subsamples):
                if b == -1:
                    r, purpose, si = rows, "reference", 0
                else:
                    mask = group_subsample(ds.groups_of(rows), y_all, seed(repeat, rows, "subsample", b),
                                           rt.settings.fraction)
                    r, purpose, si = rows[mask], "subreference", b
                members[f"rows_{b}"] = r
                fid = f"screen:{key}:{attempt.name}:reference{b}"
                model, X, y, rec = reference_fit(rt, ds, fs, r, repeat, candidate, purpose, si, fid, "screen",
                                                 {"input": fs.input_id})
                st, secs = fast_strength(model, X, y, fs, scoring)
                rec.update(measure_seconds=secs, nonzero_strengths=int((st > 0).sum()), scoring=scoring,
                           subsample_seed=seed(repeat, rows, "subsample", b) if b >= 0 else None)
                records.append(rec)
                strengths.append(st)
                write(attempt / "fits.json", records)
            np.savez(attempt / "rankings.npz", full_strength=strengths[0], full_order=ranking_from_strength(strengths[0]),
                     sub_strengths=np.vstack(strengths[1:]),
                     sub_orders=np.vstack([ranking_from_strength(s) for s in strengths[1:]]))
            np.savez(attempt / "members.npz", **members)
            for f in ("rankings.npz", "members.npz"):
                os.replace(attempt / f, path / f)
            seconds = time.perf_counter() - t0
            write(manifest, {"identity": ident, "key": key, "fits": records, "attempt": attempt.name,
                             "seconds": seconds, "files": {f: filehash(path / f) for f in ("rankings.npz", "members.npz")}})
            z = np.load(path / "rankings.npz")
            return {"key": key, "full_order": z["full_order"], "sub_orders": list(z["sub_orders"]),
                    "cache_hit": False, "seconds": seconds}
        except BaseException as exc:
            write(attempt / "failure.json", {"error": repr(exc), "trace": traceback.format_exc()})
            raise



def cell_identity(frozen, arm, spec, op) -> dict:
    return {"freeze": frozen, "arm": arm, "spec": spec, "repeat": int(op.repeat), "fold": int(op.fold),
            "train": array_digest(op.train), "eval": array_digest(op.eval)}


def completed_record(path: Path, expected: dict):
    p = path / "completion.json"
    if not p.exists():
        return None
    m = read(p)
    if m["identity"] != expected:
        raise IntegrityError("cell resume identity mismatch")
    d = path / m["attempt"]
    for f, h in m["files"].items():
        if not (d / f).exists():
            raise IntegrityError(f"completed receipt points to missing {f}")
        if filehash(d / f) != h:
            raise IntegrityError(f"completed artifact hash differs: {f}")
    return read(d / "result.json")


CELL_FILES = ("result.json", "fits.json", "inner_scores.csv", "calibration_oof.parquet", "predictions.parquet",
              "model.joblib")


def inner_means(inner: pd.DataFrame) -> pd.DataFrame:
    return (inner.groupby("candidate_position")
            .agg(mean_pauc=("pauc", "mean"), mean_ap=("ap", "mean"), mean_bce=("bce", "mean"),
                 n_folds=("pauc", "size")).reset_index())


def tie_summary(means: pd.DataFrame, tol: float = TIE_TOL) -> dict:
    t = means.sort_values("candidate_position")
    a = t[t.mean_pauc >= t.mean_pauc.max() - tol]
    b = a[a.mean_ap >= a.mean_ap.max() - tol]
    c = b[b.mean_bce <= b.mean_bce.min() + tol]
    return {"within_pauc_tol": int(len(a)), "within_ap_tol": int(len(b)), "within_bce_tol": int(len(c)),
            "order_tiebreak_used": bool(len(c) > 1)}


def run_cell(rt: Runtime, ds, op, arm: str, spec: dict, verbose=True) -> dict:



    settings = rt.settings
    fs = feature_set(ds, spec["input"])
    family = spec["family"]
    grid = candidates_for(settings, spec)
    ident = cell_identity(rt.frozen, arm, spec, op)
    path = rt.root / "cells" / f"r{op.repeat}" / f"f{op.fold}" / arm
    path.mkdir(parents=True, exist_ok=True)
    prior = completed_record(path, ident)
    if prior is not None:
        return prior
    attempts = sorted(path.glob("attempt_*"))
    if len(attempts) >= rt.max_attempts:
        raise IntegrityError(f"cell attempt limit reached for {arm} r{op.repeat} f{op.fold}")
    attempt = path / f"attempt_{len(attempts) + 1:03d}"
    attempt.mkdir()
    prefix = f"{op.repeat}:{op.fold}:{arm}:{attempt.name}"
    traces = []
    t_cell = time.perf_counter()

    def dofit(rows, ci, kind):
        rows = np.sort(np.asarray(rows, dtype=np.int64))
        cand = grid[ci]
        X, y = matrix(ds, fs, rows), ds.labels(rows)
        if y.min() == y.max():
            raise IntegrityError(f"single-class fitting subset {kind}")
        s = seed(op.repeat, rows, "learner")
        sel = {"selector": spec["selector"]}
        explicit = None
        t_sel = 0.0
        if family == "hgb":
            params = settings.hgb_params(cand, s)
            model, bags = build_hgb(params), None
        else:
            if family == "native":
                inter, bins = int(spec["k"]), int(spec["interaction_bins"])
            elif family == "additive":
                inter, bins = 0, int(spec["interaction_bins"])
            elif family == "aligned":
                ctx = screen(rt, ds, fs, rows, op.repeat, cand)
                if spec["selector"] == "fast":
                    explicit, info = fast_select(ctx["full_order"], spec["k"], fs), {}
                else:
                    explicit, info = frequency_select(ctx["sub_orders"], spec["k"], fs)
                inter, bins = [tuple(p) for p in explicit], int(spec["interaction_bins"])
                sel.update(screening_key=ctx["key"], cache_hit=ctx["cache_hit"], **info)
                t_sel = ctx["seconds"]
            else:
                raise ValueError(f"unknown family {family}")
            params = settings.reg_params(fs.n, cand, inter, bins, s)
            model = build_ebm(params)
            bags = grouped_bags(y, ds.groups_of(rows), op.repeat, rows)
        rec = rt.fit(model, X, y, bags, f"{prefix}:{kind}", "base", {"arm": arm, "input": fs.input_id})
        struct = check_structure(model, fs, family, int(spec["k"]), explicit)
        rec.update(subset_trace(ds, fs, rows, X, y))
        rec.update(kind=kind, candidate_position=ci, candidate=cand, seed=s, selection=sel, select_seconds=t_sel,
                   params_digest=digest(json.loads(json.dumps({k: v for k, v in params.items() if k != "random_state"},
                                                              default=str))),
                   pairs=struct["pairs"], n_pairs=struct["n_pairs"], nonzero_pairs=struct["nonzero_pairs"],
                   explicit_pairs=[list(p) for p in explicit] if explicit is not None else None)
        if family != "hgb":
            rec["stopping"] = stopping_summary(model, fs.n, struct["n_pairs"], params["max_rounds"])
            rec["bag_seeds"] = [seed(op.repeat, rows, "bag", b) for b in range(bags.shape[1])]
        traces.append(rec)
        write(attempt / "fits.json", traces)
        return model

    try:
        scores = []
        t_inner = time.perf_counter()
        for ci in range(len(grid)):
            for j, (tr, va) in enumerate(op.inner):
                model = dofit(tr, ci, f"inner_{ci}_{j}")
                m = metric_values(ds.labels(va), positive_proba(model, matrix(ds, fs, va)))
                scores.append({"candidate_position": ci, "inner_fold": j, "n_val": len(va),
                               **{k: m[k] for k in METRICS}})
        inner = pd.DataFrame(scores)
        inner.to_csv(attempt / "inner_scores.csv", index=False)
        means = inner_means(inner)
        if (means.n_folds != len(op.inner)).any() or len(means) != len(grid):
            raise IntegrityError("incomplete inner candidate grid")
        position = select_candidate(means)
        inner_seconds = time.perf_counter() - t_inner
        t_cal = time.perf_counter()
        pieces = []
        for j, (tr, va) in enumerate(op.cal):
            model = dofit(tr, position, f"cal_{j}")
            pieces.append(pd.DataFrame({"row_index": va, "raw_oof": positive_proba(model, matrix(ds, fs, va)),
                                        "cal_fold": j}))
        oof = pd.concat(pieces).sort_values("row_index").reset_index(drop=True)
        if not np.array_equal(oof.row_index.to_numpy(), op.train):
            raise IntegrityError("calibration OOF row coverage")
        cal = fit_sigmoid(oof.raw_oof.to_numpy(), ds.labels(op.train))
        oof["calibrated_oof"] = apply_sigmoid(cal, oof.raw_oof.to_numpy())[0]
        cutoff, _, policy = design_threshold(ds.labels(op.train), oof.calibrated_oof.to_numpy(), 0.9)
        oof.to_parquet(attempt / "calibration_oof.parquet", index=False)
        cal_seconds = time.perf_counter() - t_cal
        t_final = time.perf_counter()
        model = dofit(op.train, position, "final")
        final_seconds = time.perf_counter() - t_final
        t_score = time.perf_counter()
        Xe = matrix(ds, fs, op.eval)
        raw = positive_proba(model, Xe)
        calibrated, n_clip = apply_sigmoid(cal, raw)
        Xt = matrix(ds, fs, op.train)
        trp = positive_proba(model, Xt)
        trc = apply_sigmoid(cal, trp)[0]
        pd.DataFrame({"row_index": op.eval, "raw": raw, "calibrated": calibrated,
                      "policy_positive": calibrated >= cutoff}).to_parquet(attempt / "predictions.parquet", index=False)
        joblib.dump(model, attempt / "model.joblib")
        if not np.array_equal(positive_proba(joblib.load(attempt / "model.joblib"), Xe), raw):
            raise IntegrityError("serialization does not reproduce predictions exactly")
        ye, yt = ds.labels(op.eval), ds.labels(op.train)
        final_rec = traces[-1]
        result = {"arm": arm, "spec": spec, "repeat": op.repeat, "fold": op.fold, "identity": ident,
                  "input": fs.input_id, "n_features": fs.n, "selected_position": position,
                  "selected_params": grid[position], "inner_means": means.to_dict("records"),
                  "selection_ties": tie_summary(means), "calibrator": cal, "cutoff": cutoff,
                  "policy": apply_policy(ye, calibrated, cutoff), "train_policy": policy,
                  "n_train": len(op.train), "train_events": int(yt.sum()), "n_eval": len(op.eval),
                  "eval_events": int(ye.sum()), "raw": metric_values(ye, raw), "calibrated": metric_values(ye, calibrated),
                  "calibrated_clipped": int(n_clip), "train_raw": metric_values(yt, trp),
                  "train_calibrated": metric_values(yt, trc),
                  "train_extreme_low_fraction": float(np.mean(trp < 1e-4)),
                  "pairs": final_rec["pairs"], "pair_names": fs.pair_names(final_rec["pairs"]),
                  "n_pairs": final_rec["n_pairs"], "nonzero_pairs": final_rec["nonzero_pairs"],
                  "stopping": final_rec.get("stopping"),
                  "reconstruction_error": ebm_reconstruct_check(model, Xe) if family != "hgb" else None,
                  "model_bytes": (attempt / "model.joblib").stat().st_size, "fits": len(traces),
                  "fit_seconds": float(sum(x["seconds"] for x in traces)),
                  "screen_seconds": float(sum(x["select_seconds"] for x in traces)),
                  "timing": {"inner_stage": inner_seconds, "calibration_stage": cal_seconds,
                             "final_fit_stage": final_seconds, "scoring_and_save": time.perf_counter() - t_score,
                             "cell_wall": time.perf_counter() - t_cell},
                  "synthetic": settings.synthetic}
        expected_fits = len(grid) * len(op.inner) + len(op.cal) + 1
        if len(traces) != expected_fits:
            raise IntegrityError("wrong base-fit count")
        write(attempt / "result.json", result)
        write(path / "completion.json", {"identity": ident, "attempt": attempt.name,
                                         "files": {f: filehash(attempt / f) for f in CELL_FILES}})
        if verbose:
            print(f"COMPLETE {arm} r{op.repeat} f{op.fold} pAUC={result['calibrated']['pauc']:.4f}", flush=True)
        return result
    except BaseException as exc:
        write(attempt / "failure.json", {"error": repr(exc), "trace": traceback.format_exc(),
                                         "fits_completed": len(traces)})
        raise



def adaptive_choice(stage1_rows: list, tol: float = TIE_TOL) -> dict:



    winners = []
    for pos, cap in enumerate(stage1_rows):
        means = pd.DataFrame(cap["inner_means"])
        w = select_candidate(means, tol)
        row = means[means.candidate_position == w].iloc[0]
        winners.append({"candidate_position": pos, "arm": cap["arm"], "winner_candidate": int(w),
                        "mean_pauc": float(row.mean_pauc), "mean_ap": float(row.mean_ap),
                        "mean_bce": float(row.mean_bce)})
    table = pd.DataFrame(winners)
    chosen = select_candidate(table, tol)
    return {"capacity_position": int(chosen), "arm": stage1_rows[chosen]["arm"], "stage2_table": winners,
            "stage2_ties": tie_summary(table, tol)}



def run_probe(rt: Runtime, ds, op, context: str, input_id: str, candidate: dict) -> dict:

    fs = feature_set(ds, input_id)
    rows = op.train if context == "outer_train" else op.inner[0][0]
    rows = np.sort(np.asarray(rows, dtype=np.int64))
    name = f"{context}_{input_id}_bins{candidate['max_bins']}_lam{candidate['reg_lambda']:g}"
    ident = {"freeze": rt.frozen, "probe": name, "repeat": int(op.repeat), "fold": int(op.fold),
             "rows": array_digest(rows), "input": fs.input_id, "names": fs.digest, "candidate": candidate}
    path = rt.root / "probes" / name
    path.mkdir(parents=True, exist_ok=True)
    p = path / "completion.json"
    if p.exists():
        m = read(p)
        if m["identity"] != ident:
            raise IntegrityError("probe identity mismatch")
        d = path / m["attempt"]
        if any(filehash(d / f) != h for f, h in m["files"].items()):
            raise IntegrityError("probe payload changed")
        return read(d / "result.json")
    attempts = sorted(path.glob("attempt_*"))
    if len(attempts) >= rt.max_attempts:
        raise IntegrityError("probe attempt limit")
    attempt = path / f"attempt_{len(attempts) + 1:03d}"
    attempt.mkdir()
    try:
        model, X, y, rec = reference_fit(rt, ds, fs, rows, op.repeat, candidate, "reference", 0,
                                         f"probe:{name}:{attempt.name}", "probe", {"input": fs.input_id})
        scoring = {**SCORING_BOUND, "max_interaction_bins": rt.settings.aligned_bins}
        s0, t0 = fast_strength(model, X, y, fs, {**scoring, "reg_lambda": 0.0})
        s1, t1 = fast_strength(model, X, y, fs, {**scoring, "reg_lambda": 1.0})
        np.savez(attempt / "strengths.npz", lambda0=s0, lambda1=s1, order0=ranking_from_strength(s0),
                 order1=ranking_from_strength(s1))
        result = {"probe": name, "context": context, "input": fs.input_id, "candidate": candidate,
                  "repeat": op.repeat, "fold": op.fold, "identity": ident, "fit": rec,
                  "scoring_bound": scoring, "measure_seconds": [t0, t1], "n_pairs": len(fs.pairs),
                  "outer_scoring": False}
        write(attempt / "result.json", result)
        write(p, {"identity": ident, "attempt": attempt.name,
                  "files": {f: filehash(attempt / f) for f in ("result.json", "strengths.npz")}})
        return result
    except BaseException as exc:
        write(attempt / "failure.json", {"error": repr(exc), "trace": traceback.format_exc()})
        raise
