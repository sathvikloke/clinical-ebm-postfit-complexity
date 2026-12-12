

from __future__ import annotations

import fcntl
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np

from .core import ROOT, derive_seed, digest_json, read_json, sha256_file, write_json
from .data import Dataset, context_payload
from .estimators import build_ebm, fit_quiet
from .selectors import PAIRS, group_subsample, normalize_fast, ranking_from_strength

SCREEN_DIR = ROOT / "screening"


class CacheError(RuntimeError):
    pass


def screening_payload(ds: Dataset, cfg, repeat: int, rows, runtime_key: str, code_digest: str, config_sha: str) -> dict:
    p = context_payload(ds, repeat, rows, role="")
    p.pop("role")
    p.update({"config_sha256": config_sha, "runtime_key": runtime_key, "screening_code": code_digest,
              "reference_recipe": cfg["selector"]["reference_additive"], "subsamples": cfg["selector"]["subsamples"],
              "subsample_fraction": cfg["selector"]["subsample_fraction"], "seed_schema_version": 1,
              "ebm_common": {k: v for k, v in cfg["ebm"].items() if k not in ("grid_order", "half_sample_recipe")}})
    return p


def context_key(payload: dict) -> str:
    return digest_json(payload)


def _fast(X, y, ref, cfg):
    from interpret.utils import measure_interactions
    res = measure_interactions(X, y, interactions=list(PAIRS), init_score=ref,
                               feature_types=["continuous"] * X.shape[1],
                               max_interaction_bins=cfg["ebm"]["max_interaction_bins"],
                               min_samples_leaf=cfg["ebm"]["min_samples_leaf"], objective="log_loss")
    return normalize_fast(res)


def build_context(ds: Dataset, cfg, repeat: int, rows, runtime_key: str, code_digest: str, config_sha: str,
                  producer: str) -> dict:
    rows = np.sort(np.asarray(rows, dtype=np.int64))
    payload = screening_payload(ds, cfg, repeat, rows, runtime_key, code_digest, config_sha)
    key = context_key(payload)
    final = SCREEN_DIR / key
    if (final / "manifest.json").exists():
        verify_context(final, payload)
        return {"key": key, "built": False}
    lockdir = SCREEN_DIR / ".locks"
    lockdir.mkdir(parents=True, exist_ok=True)
    with open(lockdir / f"{key}.lock", "a+") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if (final / "manifest.json").exists():
            verify_context(final, payload)
            return {"key": key, "built": False}
        tmp = Path(tempfile.mkdtemp(dir=SCREEN_DIR, prefix=f".{key[:16]}."))
        try:
            ref_cfg = cfg["selector"]["reference_additive"]
            X = ds.matrix(rows, "compact")
            y = ds.labels(rows)
            g = ds.groups_of(rows)
            fits = []
            t = time.perf_counter()
            ref = build_ebm(cfg, 25, None, ref_cfg["max_rounds"], ref_cfg["max_leaves"],
                            derive_seed(repeat, rows, "full_reference"))
            warn = fit_quiet(ref, X, y)
            full_strength = _fast(X, y, ref, cfg)
            fits.append({"kind": "screen_full_reference", "seconds": time.perf_counter() - t, "n_rows": int(rows.size),
                         "events": int(y.sum()), "model_hash": joblib.hash(ref), "warnings": len(warn)})
            sub_orders, sub_strengths, members = [], [], {}
            for b in range(cfg["selector"]["subsamples"]):
                t = time.perf_counter()
                mask = group_subsample(g, y, derive_seed(repeat, rows, "subsample_selection", b),
                                       cfg["selector"]["subsample_fraction"])
                sr = rows[mask]
                Xs, ys = X[mask], y[mask]
                if ys.min() == ys.max():
                    raise CacheError(f"single-class subsample {b}")
                m = build_ebm(cfg, 25, None, ref_cfg["max_rounds"], ref_cfg["max_leaves"],
                              derive_seed(repeat, sr, "subsample_reference", b))
                w = fit_quiet(m, Xs, ys)
                s = _fast(Xs, ys, m, cfg)
                sub_strengths.append(s)
                sub_orders.append(ranking_from_strength(s))
                members[f"sub{b}"] = sr
                fits.append({"kind": "screen_subsample_reference", "subsample": b, "seconds": time.perf_counter() - t,
                             "n_rows": int(sr.size), "events": int(ys.sum()), "n_groups": int(np.unique(g[mask]).size),
                             "rows_digest": digest_json(sr.tolist()), "model_hash": joblib.hash(m),
                             "warnings": len(w)})
            np.savez(tmp / "rankings.npz", full_strength=full_strength, full_order=ranking_from_strength(full_strength),
                     sub_strengths=np.vstack(sub_strengths), sub_orders=np.vstack(sub_orders))
            np.savez(tmp / "members.npz", context_rows=rows, **members)
            files = {f: sha256_file(tmp / f) for f in ("rankings.npz", "members.npz")}
            write_json(tmp / "manifest.json", {"key": key, "payload": payload, "files": files, "fits": fits,
                                               "producer": producer, "pid": os.getpid(),
                                               "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
            os.replace(tmp, final)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
    return {"key": key, "built": True, "fits": fits}


def verify_context(path: Path, payload: dict) -> dict:
    man = read_json(path / "manifest.json")
    if man["payload"] != json.loads(json.dumps(payload)):
        raise CacheError("screening payload mismatch for cache entry")
    for f, h in man["files"].items():
        if sha256_file(path / f) != h:
            raise CacheError(f"screening file hash mismatch {f}")
    return man


def load_context(ds: Dataset, cfg, repeat: int, rows, runtime_key: str, code_digest: str, config_sha: str) -> dict:
    payload = screening_payload(ds, cfg, repeat, rows, runtime_key, code_digest, config_sha)
    key = context_key(payload)
    path = SCREEN_DIR / key
    if not (path / "manifest.json").exists():
        raise CacheError(f"missing screening context {key[:16]}")
    man = verify_context(path, payload)
    z = np.load(path / "rankings.npz")
    return {"key": key, "full_order": z["full_order"], "sub_orders": list(z["sub_orders"]),
            "producer": man["producer"], "rows_digest": payload["rows_digest"],
            "labels_digest": payload["labels_digest"]}
