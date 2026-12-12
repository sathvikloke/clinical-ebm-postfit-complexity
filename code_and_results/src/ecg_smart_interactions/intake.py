
from __future__ import annotations

import subprocess

import numpy as np
import pandas as pd

from ecg_smart_reciprocal import protect

from .core import (ANALYSIS_PATH, ARMS, CONFIG_PATH, MASTER_PATH, MASTER_SHA256, REPO, ROOT, array_digest,
                   digest_json, load_config, module_digests, now, read_json, runtime_identity, runtime_key,
                   scientific_code_digest, sha256_file, write_json, write_parquet)
from .data import final_partitions, half_partitions, load_dataset, load_splits, outer_partition
from .estimators import build_ebm, build_hgb
from .selectors import PAIRS, random_pairs

BI1 = ("BI-1: during the previous literature audit a public GitHub header range request had an unlogged actual "
       "response byte count, and an author notebook preview exposed approximately five external rows; whether "
       "outcome values were visible is unknown. No project-specific external model performance is documented. "
       "The external source is not described as wholly unseen.")
PROTECTED = ("artifacts/public_omi", "artifacts/public_omi_analysis/v1", "artifacts/public_omi_aux_pair_dev/v1",
             "artifacts/smart_reciprocal/v1", "artifacts/smart_reciprocal_review/2026-11-26",
             "artifacts/contribution_audit/2026-11-26/v1", "artifacts/public_readiness/acs")


def _git(*a):
    return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True).stdout.strip()


def run_intake() -> dict:
    cfg = load_config()
    if sha256_file(MASTER_PATH) != MASTER_SHA256:
        raise RuntimeError("master prompt hash mismatch")
    ds = load_dataset(cfg)
    splits = load_splits(cfg, ds)
    priv = ROOT / "intake" / "private"
    receipt_path = ROOT / "intake" / "pre_execution_receipt.json"
    if receipt_path.exists():
        return read_json(receipt_path)

    hrows, frows, hsum = [], [], []
    for r in (2027, 2028, 2029):
        for f in range(5):
            op = outer_partition(splits, r, f)
            hp = half_partitions(ds, op)
            for h in hp["halves"]:
                for k, (_, va) in enumerate(h["cal"]):
                    hrows.append(pd.DataFrame({"repeat": r, "fold": f, "half": h["half"], "row_index": va,
                                               "cal_fold": k}))
                y = ds.labels(h["rows"])
                hsum.append({"repeat": r, "fold": f, "half": h["half"], "n_rows": int(h["rows"].size),
                             "events": int(y.sum()), "n_groups": int(np.unique(ds.groups_of(h["rows"])).size),
                             "assignment_seed": hp["seed"], "calibration_seed": h["cal_seed"],
                             "rows_digest": array_digest(h["rows"])})
        fp = final_partitions(ds, r)
        inner = np.full(ds.row_index.size, -1)
        cal = np.full(ds.row_index.size, -1)
        for k, (_, va) in enumerate(fp["inner"]):
            inner[ds.positions(va)] = k
        for k, (_, va) in enumerate(fp["cal"]):
            cal[ds.positions(va)] = k
        frows.append(pd.DataFrame({"repeat": r, "row_index": ds.row_index, "inner_fold": inner, "cal_fold": cal}))
    half = pd.concat(hrows).sort_values(["repeat", "fold", "half", "row_index"]).reset_index(drop=True)
    final = pd.concat(frows).reset_index(drop=True)
    write_parquet(priv / "half_assignments.parquet", half)
    write_parquet(priv / "final_assignments.parquet", final)
    rand = {a: {"seed": ARMS[a]["random_seed"], "pairs": [list(p) for p in random_pairs(ARMS[a]["random_seed"])]}
            for a in ARMS if ARMS[a]["selector"] == "random"}
    for v in rand.values():
        v["sha256"] = digest_json(v["pairs"])
    write_json(ROOT / "intake" / "random_pairs.json", rand)
    rt = runtime_identity()
    ebm_params = {f"cand{i}": build_ebm(cfg, 25, [(0, 1)] if i else None, c["max_rounds"], c["max_leaves"], 0).get_params()
                  for i, c in enumerate(cfg["ebm"]["grid_order"])}
    hgb_params = build_hgb(cfg, 7, 1.0, 0).get_params()
    groups_path = REPO / cfg["inputs"]["group_source"]
    splits_path = REPO / cfg["inputs"]["split_source"]
    oof_index = read_json(REPO / "artifacts/smart_reciprocal/v1/tables/oof_index.json")
    hist = [o for o in oof_index if o["arm"] in ("C_GAM", "C_HGB", "F_HGB")]
    hist_check = [{"arm": o["arm"], "repeat": o["repeat"], "sha256": o["sha256"],
                   "verified": sha256_file(o["path"]) == o["sha256"]} for o in hist]
    receipt = {
        "utc": now(), "campaign": cfg["study_id"], "master_sha256": MASTER_SHA256,
        "master_words": len(MASTER_PATH.read_text().split()),
        "config_sha256": sha256_file(CONFIG_PATH), "analysis_sha256": sha256_file(ANALYSIS_PATH),
        "head": _git("rev-parse", "HEAD"), "branch": _git("branch", "--show-current"),
        "git_status": _git("status", "--porcelain"),
        "inputs": {"derivation_sha256": ds.source_sha256, "feature_manifest_sha256": ds.feature_manifest_sha256,
                   "external_sha256_bytes_only": sha256_file(REPO / cfg["inputs"]["external"]),
                   "groups_sha256": sha256_file(groups_path), "splits_sha256": sha256_file(splits_path),
                   "groups_logical": array_digest(ds.group), "splits_logical": digest_json(
                       pd.read_parquet(splits_path).sort_values(["repeat", "fold", "row_index"]).to_dict("list"))},
        "support": {"rows": int(ds.row_index.size), "events": int(ds.y.sum()),
                    "groups": int(np.unique(ds.group).size),
                    "compact_rows_with_missing": int(np.isnan(ds.matrix(ds.row_index, "compact")).any(axis=1).sum())},
        "features": {"full": list(ds.full), "compact": list(ds.compact), "full_digest": digest_json(list(ds.full)),
                     "compact_digest": digest_json(list(ds.compact)), "pairs": len(PAIRS),
                     "pair_universe_digest": digest_json([list(p) for p in PAIRS])},
        "loader": "ecg_smart_reciprocal.data.load_derivation (verified historical strict numeric parser; '' -> NaN)",
        "runtime": rt, "runtime_key": runtime_key(rt), "modules": module_digests(),
        "scientific_code_digest": scientific_code_digest(),
        "resolved_ebm_params": ebm_params, "resolved_hgb_params": hgb_params,
        "class_weighting": "none (EBM no sample weights; HGB class_weight=None)",
        "random_pairs": rand, "half_support": hsum,
        "half_assignments_sha256": sha256_file(priv / "half_assignments.parquet"),
        "final_assignments_sha256": sha256_file(priv / "final_assignments.parquet"),
        "historical_references": hist_check, "bi1": BI1,
        "protected_snapshot": protect.snapshot(PROTECTED, base=REPO),
        "note": "derived split manifests use development labels for stratification (grouped, nested); not label blind",
    }
    write_json(receipt_path, receipt)
    write_json(ROOT / "intake" / "feature_manifest.json", receipt["features"])
    return receipt
