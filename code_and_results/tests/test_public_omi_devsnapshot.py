
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from ecg_public import devsnapshot
from ecg_public.common import digest_json, read_json, write_json
from ecg_public.inventory import build_cells

N_VAL = 40
RNG = np.random.default_rng(0)


@pytest.fixture()
def root(tmp_path):
    write_json(tmp_path / "queue" / "inventory.json", {"cells": build_cells()})
    rng = np.random.default_rng(0)
    rows = [{"record_id": f"v{i:03d}", "partition": "val", "is_representative": True, "omi": int(i % 5 == 0),
             "patient_id": f"pv{i}", "stemi": 0, "cache_index": i, "source_row": i, "component_id": f"cv{i}"}
            for i in range(N_VAL)]
    rows += [{"record_id": "v999", "partition": "val", "is_representative": False, "omi": 1, "patient_id": "pv0",
              "stemi": 0, "cache_index": 99, "source_row": 99, "component_id": "cv0"}]
    rows += [{"record_id": f"t{i}", "partition": "train", "is_representative": True, "omi": 0, "patient_id": f"pt{i}",
              "stemi": 0, "cache_index": 100 + i, "source_row": 100 + i, "component_id": f"ct{i}"} for i in range(10)]
    (tmp_path / "data").mkdir()
    pd.DataFrame(rows).to_parquet(tmp_path / "data" / "training_control.parquet")
    write_json(tmp_path / "data" / "dataset_manifest.json", {"d": 1})
    write_json(tmp_path / "data" / "split_summary.json", {"s": 1})
    pd.DataFrame({"record_id": ["x"], "omi": [1]}).to_parquet(tmp_path / "data" / "locked_labels.parquet")

    return tmp_path


def _fit(root, cell_id, quality, keys=None, method=None):
    d = root / "runs" / cell_id
    d.mkdir(parents=True, exist_ok=True)
    keys = keys or [f"v{i:03d}" for i in range(N_VAL)]
    y = np.array([int(int(k[1:]) % 5 == 0) for k in keys])
    logit = quality * (2 * y - 1) + RNG.normal(0, 1, len(keys))
    pd.DataFrame({"record_id": keys, "logit": logit}).to_parquet(d / "val_logits_selected.parquet")
    from sklearn.metrics import average_precision_score
    ap = float(average_precision_score(y, logit))
    bce = float(np.mean(np.maximum(logit, 0) - logit * y + np.log1p(np.exp(-np.abs(logit)))))
    (d / "selected.pt").write_bytes(cell_id.encode())
    sha = hashlib.sha256(cell_id.encode()).hexdigest()
    hp = {"learning_rate": 0.0003 if quality < 1.5 else 0.001}
    write_json(d / "recipe.json", {"spec": {"cell_id": cell_id, "hyperparameters": hp},
                                   "dataset_manifest_sha256": __import__("ecg_public.common").common.sha256_file(root / "data" / "dataset_manifest.json"),
                                   "split_summary_sha256": __import__("ecg_public.common").common.sha256_file(root / "data" / "split_summary.json"),
                                   "training_source_sha256": "abc", "recipe_config_sha256": "r", "torch": "2.10.0"})
    hist = [{"epoch": e, "val_ap": ap, "val_bce": bce, "seconds": 10.0, "pair_anchors": 5,
             "gathered_unique_records": 100} for e in range(1, 4)]
    write_json(d / "result.json", {"status": "completed", "cell_id": cell_id, "recipe_hash": "h",
                                   "stop_reason": "early_stopping_patience", "epochs": 3, "updates": 30,
                                   "inference_checkpoint": {"policy": "best_validation_checkpoint",
                                                            "checkpoint": "selected.pt", "checkpoint_sha256": sha,
                                                            "epoch": 2, "updates": 20, "val_ap": ap, "val_bce": bce},
                                   "history": hist, "wall_seconds": 30.0, "device": "mps",
                                   "validation_representatives": len(keys), "parameter_count": 1,
                                   "driver_allocated_bytes": 123})
    with open(d / "events.jsonl", "w") as f:
        f.write(json.dumps({"event": "start", "epoch": 0, "time": 1000.0}) + "\n")
        f.write(json.dumps({"event": "completed", "time": 1030.0}) + "\n")


def _method(root, method, quality, seeds=(2028, 2029)):
    for k in range(4):
        _fit(root, f"E1__{method}__t{k}__s2027", quality + (4.0 if k == 1 else 0))
    for s in seeds:
        _fit(root, f"E1__{method}__sel__s{s}", quality + 0.5)


def test_snapshot_readiness_and_matched_comparisons(root):
    _method(root, "M_FULL", 2.0)
    _method(root, "C_BCE", 1.0)
    before = sorted(p.name for p in (root / "selection").glob("*")) if (root / "selection").exists() else []
    man = devsnapshot.build_snapshot(root, label="test", now=2_000_000_000.0)
    out = root / "development" / f"{man['created_utc']}_test"
    assert man["scope"] == "validation_representatives_only"
    assert man["purpose"] == "development_review_not_confirmatory"
    assert man["locked_data_read"] is False and man["selection_files_written"] is False
    assert man["n_validation_representatives"] == N_VAL
    assert man["readiness"]["M_vs_C_BCE_complete"] and not man["readiness"]["final_bstar_selected"]
    assert man["final_bstar"] is None and "pending" in man["bstar_status"]
    after = sorted(p.name for p in (root / "selection").glob("*")) if (root / "selection").exists() else []
    assert before == after
    assert not any("locked" in p or "clinical" in p for p in man["inputs_read_patterns"])
    comps = pd.read_csv(out / "comparisons.csv")
    mc = comps[comps.comparison == "M_FULL_vs_C_BCE"]
    assert set(mc.seed.astype(str)) == {"2027", "2028", "2029", "mean_3seed"}
    per = mc[mc.seed.astype(str) != "mean_3seed"]
    assert np.allclose(per.diff_val_ap, per.m_val_ap - per.comparator_val_ap)
    assert np.isclose(mc[mc.seed.astype(str) == "mean_3seed"].diff_val_ap.iloc[0], per.diff_val_ap.mean())
    other = comps[(comps.comparison == "M_FULL_vs_C_FOCAL") & (comps.seed.astype(str) == "mean_3seed")]
    assert other.diff_val_ap.isna().all() and other.status.iloc[0] == "incomplete_0_of_3_pairs"
    sel = pd.read_csv(out / "selected_fits.csv")
    m27 = sel[(sel.method == "M_FULL") & (sel.seed == 2027)].iloc[0]
    assert m27.status == "selected_after_complete_grid" and m27.source_cell == "E1__M_FULL__t1__s2027"
    assert not m27.adds_independent_fit
    assert (sel[sel.method == "C_SUPCON_JOINT"].status == "incomplete_grid").all()
    fits = pd.read_csv(out / "all_fits.csv")
    assert len(fits) == 12 and fits.artifact_valid.all()
    assert (fits.logits_recomputed_ap_absdiff < 1e-9).all()
    labels = pd.read_parquet(out / "validation_labels.parquet")
    assert list(labels.columns) == ["record_id", "omi"] and len(labels) == N_VAL
    for name, sha in man["files"].items():
        assert __import__("ecg_public.common").common.sha256_file(out / name) == sha
    assert read_json(root / "development" / "LATEST.json")["snapshot_dir"] == str(out)


def test_missing_seed_stays_missing_not_zero(root):
    _method(root, "M_FULL", 2.0)
    _method(root, "C_BCE", 1.0, seeds=(2028,))
    man = devsnapshot.build_snapshot(root, label="miss", now=2_000_000_100.0)
    out = root / "development" / f"{man['created_utc']}_miss"
    comps = pd.read_csv(out / "comparisons.csv")
    mean = comps[(comps.comparison == "M_FULL_vs_C_BCE") & (comps.seed.astype(str) == "mean_3seed")].iloc[0]
    assert pd.isna(mean.diff_val_ap) and mean.status == "incomplete_2_of_3_pairs"
    s29 = comps[(comps.comparison == "M_FULL_vs_C_BCE") & (comps.seed.astype(str) == "2029")].iloc[0]
    assert s29.status == "missing" and pd.isna(s29.diff_val_ap) and "C_BCE seed 2029" in s29.missing
    sel = pd.read_csv(out / "selected_fits.csv")
    assert sel[(sel.method == "C_BCE") & (sel.seed == 2029)].status.iloc[0] == "selected_seed_pending"
    assert "E1__C_BCE__sel__s2029" in man["missing_by_question"]["M_vs_C_BCE"]
    summ = pd.read_csv(out / "method_summary.csv")
    assert pd.isna(summ[summ.method_or_arm == "C_BCE"].val_ap_mean_3seed.iloc[0])


def test_wrong_keyset_is_invalid_artifact(root):
    _method(root, "M_FULL", 2.0)
    _fit(root, "E1__M_FULL__sel__s2029", 2.0, keys=[f"v{i:03d}" for i in range(N_VAL - 1)])
    man = devsnapshot.build_snapshot(root, label="bad", now=2_000_000_200.0)
    out = root / "development" / f"{man['created_utc']}_bad"
    sel = pd.read_csv(out / "selected_fits.csv")
    assert sel[(sel.method == "M_FULL") & (sel.seed == 2029)].status.iloc[0] == "invalid_artifact"
    assert man["counts"]["invalid_artifacts"] == 1 and not man["readiness"]["M_FULL_selected_seeds_complete"]


def test_reader_refuses_locked_and_clinical_tables(root):
    reader = devsnapshot._Reader(root)
    for name in ("locked_labels.parquet", "clinical_labels.parquet", "analysis_masks.parquet"):
        with pytest.raises(PermissionError):
            reader.parquet(root / "data" / name)
    with pytest.raises(PermissionError):
        reader.json(root / "freeze" / "analysis_freeze.json")


def test_recorded_selection_disagreement_is_an_error(root):
    _method(root, "M_FULL", 2.0)
    write_json(root / "selection" / "trial_M_FULL.json", {"selected_trial": "t3"})
    with pytest.raises(AssertionError):
        devsnapshot.build_snapshot(root, label="sel", now=2_000_000_300.0)


def test_milestone_refresh_builds_once(root):
    assert devsnapshot.refresh_on_milestones(root, log=lambda m: None) == []
    _method(root, "M_FULL", 2.0, seeds=())
    assert devsnapshot.refresh_on_milestones(root, log=lambda m: None) == ["M_FULL_tuning_complete"]
    assert devsnapshot.refresh_on_milestones(root, log=lambda m: None) == []
    rec = read_json(root / "development" / "milestones.json")
    assert set(rec) == {"M_FULL_tuning_complete"}


def test_e2_e3_arms_come_from_inventory_not_recipe_metadata(root):

    recipe = read_json(devsnapshot.RECIPE)
    assert {"configuration", "stopping", "contrasts_declared_for_codex"} <= set(recipe["factorial"])
    cells = read_json(root / "queue" / "inventory.json")["cells"]
    arms, ids = devsnapshot.control_cells(cells, "E2")
    assert arms == ["F00", "F10", "F01", "F11"] and sum(len(v) for v in ids.values()) == 12
    e2 = sum(ids.values(), [])
    e3 = sum(devsnapshot.control_cells(cells, "E3")[1].values(), [])
    assert len(e3) == 9
    for cid in e2[:11]:
        _fit(root, cid, 1.0)
    man = devsnapshot.build_snapshot(root, label="e2part", now=2_000_000_400.0)
    assert man["missing_by_question"]["E2_factorial"] == [e2[11]] and not man["readiness"]["E2_complete"]
    assert not any("configuration" in c or "stopping" in c or "contrasts" in c
                   for v in man["missing_by_question"].values() for c in v)
    _fit(root, e2[11], 1.0)
    man = devsnapshot.build_snapshot(root, label="e2full", now=2_000_000_500.0)
    assert man["readiness"]["E2_complete"] and man["missing_by_question"]["E2_factorial"] == []
    summ = pd.read_csv(root / "development" / f"{man['created_utc']}_e2full" / "method_summary.csv")
    assert sorted(summ[summ.family == "E2"].method_or_arm) == ["F00", "F01", "F10", "F11"]
    assert (summ[summ.family == "E2"].seeds_complete == 3).all()
    assert not devsnapshot.milestones(root)["attribution_controls_complete"]
    for cid in e3:
        _fit(root, cid, 1.0)
    assert devsnapshot.milestones(root)["attribution_controls_complete"]
