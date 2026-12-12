
import inspect
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import public_omi_aux_pair_dev as dev  # noqa: E402
from ecg_public import train as train_mod  # noqa: E402
from ecg_public.model import OMINet  # noqa: E402

CONFIG = ROOT / "configs" / "public_omi_aux_pair_dev.json"




def test_cli_grammar_global_config_precedes_verb():
    parser = dev.build_parser()
    for verb in ("run", "status", "verify"):
        assert parser.parse_args(["--config", "c.json", verb]).verb == verb
    with pytest.raises(SystemExit):
        parser.parse_args(["run", "--config", "c.json"])
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "public_omi_aux_pair_dev.py"), "--help"],
                          capture_output=True, text=True, env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"})
    assert proc.returncode == 0 and "{run,status,verify}" in proc.stdout


def test_fixed_spec_is_exactly_the_assigned_objective():
    cfg = dev.load_config(CONFIG)
    assert [int(s) for s in cfg["seeds"]] == [2027, 2028, 2029]
    for seed in (2027, 2028, 2029):
        assert dev.build_spec(cfg, seed) == {
            "cell_id": f"DEV_AUX_PAIR__s{seed}", "family": "DEV_AUX_PAIR", "method": "AUX_PLUS_PAIR",
            "mode": "core", "seed": seed, "input_contract": "primary",
            "method_cfg": {"loss": "bce", "sampler": "uniform", "aux": True,
                           "pair": {"positive": "across_stemi_same_omi", "negative": "same_stemi_opposite_omi"}},
            "hyperparameters": {"learning_rate": 0.0003, "aux_weight": 0.5, "pair_weight": 0.05}}
    assert cfg["comparator"]["cells"] == {"2027": "E1__C_AUX_STEMI__t1__s2027", "2028": "E1__C_AUX_STEMI__sel__s2028",
                                          "2029": "E1__C_AUX_STEMI__sel__s2029"}




def test_shared_components_initialize_identically_and_inference_takes_only_ecg():
    record = dev.initialization_record([2027, 2028, 2029])
    for seed, rec in record.items():
        assert rec["shared_backbone_equal"] and rec["shared_aux_head_equal"]
        assert rec["aux_only"]["projector"] is None and rec["aux_plus_pair"]["projector"] is not None
    assert record["2027"]["aux_plus_pair"]["backbone_and_omi_head"] != record["2028"]["aux_plus_pair"]["backbone_and_omi_head"]
    assert list(inspect.signature(OMINet.forward).parameters) == ["self", "x"]


def _trainer_style_loss(model, x_all, anchors, pair_anchor, pair_pos, pair_neg, y, s, aux_w, pair_w):

    members = [anchors]
    if pair_anchor is not None:
        members += [pair_anchor, pair_pos, pair_neg[pair_neg >= 0]]
    unique, inverse = np.unique(np.concatenate(members), return_inverse=True)
    dev_ = x_all.device
    h = model.features(x_all[torch.as_tensor(unique, device=dev_)])
    ai = torch.as_tensor(inverse[:len(anchors)], device=dev_)
    sup = train_mod.bce(model.logit(h[ai]), y)
    aux = train_mod.bce(model.aux(h[ai]).squeeze(-1), s)
    loss = sup + aux_w * aux
    pair = None
    if pair_anchor is not None:
        lookup = {int(u): i for i, u in enumerate(unique)}
        za = model.project(h[torch.as_tensor([lookup[int(a)] for a in pair_anchor], device=dev_)])
        zp = model.project(h[torch.as_tensor([lookup[int(p)] for p in pair_pos], device=dev_)])
        mask = pair_neg >= 0
        neg_idx = np.where(mask, np.vectorize(lambda v: lookup.get(int(v), 0))(pair_neg), 0)
        zn = model.project(h[torch.as_tensor(neg_idx.reshape(-1), device=dev_)]).reshape(len(pair_anchor), pair_neg.shape[1], -1)
        pair = train_mod.info_nce(za, zp, zn, torch.as_tensor(mask, device=dev_))
        loss = loss + pair_w * pair
    return loss, sup, aux, pair


def _fixture():
    g = torch.Generator().manual_seed(7)
    x = torch.randn(10, 12, 256, generator=g)
    anchors = np.arange(6)
    y = torch.tensor([1., 0., 1., 0., 0., 1.])
    s = torch.tensor([1., 0., 0., 1., 0., 1.])
    pair_anchor = np.array([0, 1, 2, 3])
    pair_pos = np.array([6, 7, 5, 8])
    pair_neg = np.array([[1, 9, -1, -1], [0, 2, 8, -1], [3, 9, 1, 4], [5, 6, -1, -1]])
    return x, anchors, y, s, pair_anchor, pair_pos, pair_neg


def _grads(model, prefix):
    return {n: (p.grad.clone() if p.grad is not None else torch.zeros_like(p))
            for n, p in model.named_parameters() if n.startswith(prefix)}


def test_zero_pair_weight_preserves_supervised_and_auxiliary_computation_with_extra_partners():
    x, anchors, y, s, pa, pp, pn = _fixture()
    aux_model = OMINet(2027, projector=False, aux_head=True)
    combined = OMINet(2027, projector=True, aux_head=True)
    l1, sup1, a1, _ = _trainer_style_loss(aux_model, x, anchors, None, None, None, y, s, 0.5, 0.0)
    l2, sup2, a2, _ = _trainer_style_loss(combined, x, anchors, pa, pp, pn, y, s, 0.5, 0.0)
    l1.backward()
    l2.backward()
    for t1, t2 in ((sup1, sup2), (a1, a2), (l1, l2)):
        torch.testing.assert_close(t1, t2, rtol=1e-5, atol=1e-6)
    for prefix in ("backbone", "head", "aux"):
        g1, g2 = _grads(aux_model, prefix), _grads(combined, prefix)
        assert g1.keys() == g2.keys() and g1
        for k in g1:
            torch.testing.assert_close(g1[k], g2[k], rtol=1e-5, atol=1e-6)
    assert all(float(g.abs().max()) == 0.0 for g in _grads(combined, "projector").values())


def test_pair_weight_adds_finite_nonzero_projector_and_encoder_gradient():
    x, anchors, y, s, pa, pp, pn = _fixture()
    base = OMINet(2028, projector=True, aux_head=True)
    paired = OMINet(2028, projector=True, aux_head=True)
    l0, *_ = _trainer_style_loss(base, x, anchors, pa, pp, pn, y, s, 0.5, 0.0)
    l5, _, _, pair = _trainer_style_loss(paired, x, anchors, pa, pp, pn, y, s, 0.5, 0.05)
    l0.backward()
    l5.backward()
    assert torch.isfinite(pair) and float(pair.detach()) > 0
    proj = _grads(paired, "projector")
    assert all(torch.isfinite(g).all() for g in proj.values()) and max(float(g.abs().max()) for g in proj.values()) > 0
    enc0, enc5 = _grads(base, "backbone"), _grads(paired, "backbone")
    assert all(torch.isfinite(g).all() for g in enc5.values())
    assert max(float((enc5[k] - enc0[k]).abs().max()) for k in enc0) > 0




@pytest.mark.parametrize("y,z", [
    ([0, 0, 1, 1], [0.0, 1.0, 2.0, 3.0]),
    ([0, 0, 1, 1], [3.0, 2.0, 1.0, 0.0]),
    ([0, 1, 0, 1, 0, 1, 0], [0.5, 0.5, 0.1, 0.9, 0.5, 0.2, 0.3]),
])
def test_metrics_match_sklearn_definitions(y, z):
    m = dev.development_metrics(np.array(y), np.array(z))
    assert m["ap"] == average_precision_score(y, z)
    assert m["pauc"] == roc_auc_score(y, z, max_fpr=0.10)
    assert m["auroc"] == roc_auc_score(y, z)


def test_stable_bce_and_brier():
    m = dev.development_metrics(np.array([0, 1, 1, 0]), np.array([-1000.0, 1000.0, 0.0, 0.0]))
    assert np.isfinite(m["bce"]) and m["bce"] == pytest.approx(2 * np.log(2) / 4)
    assert m["brier"] == pytest.approx((0 + 0 + 0.25 + 0.25) / 4)
    with pytest.raises(ValueError):
        dev.development_metrics(np.array([0, 1]), np.array([np.nan, 1.0]))
    with pytest.raises(ValueError):
        dev.development_metrics(np.array([1, 1]), np.array([0.0, 1.0]))


def _metric(v):
    return {m: v + i for i, m in enumerate(dev.METRICS)}


def test_mean_of_within_seed_differences_and_category():
    new = {2027: _metric(0.30), 2028: _metric(0.40), 2029: _metric(0.20)}
    base = {2027: _metric(0.25), 2028: _metric(0.45), 2029: _metric(0.10)}
    means = dev.mean_differences(new, base, [2027, 2028, 2029])
    ap = next(r for r in means if r["metric"] == "ap")
    assert ap["mean_difference"] == pytest.approx((0.05 - 0.05 + 0.10) / 3)
    assert ap["min_difference"] == pytest.approx(-0.05) and ap["max_difference"] == pytest.approx(0.10)
    assert dev.mechanical_category(means) == "COMPLETE_DEV_GAINS_BOTH"
    assert len(dev.paired_differences(new, base, [2027, 2028, 2029])) == 15


def test_category_zero_is_not_positive_and_mixed():
    def rows(ap, pauc):
        return [{"metric": m, "complete": True, "mean_difference": {"ap": ap, "pauc": pauc}.get(m, 0.0)} for m in dev.METRICS]
    assert dev.mechanical_category(rows(0.0, 0.0)) == "COMPLETE_NO_DEV_GAIN"
    assert dev.mechanical_category(rows(1e-12, 0.0)) == "COMPLETE_MIXED"
    assert dev.mechanical_category(rows(-0.01, 0.02)) == "COMPLETE_MIXED"


def test_two_completed_seeds_cannot_produce_a_complete_category():
    new = {2027: _metric(0.3), 2028: _metric(0.4)}
    base = {2027: _metric(0.2), 2028: _metric(0.3)}
    means = dev.mean_differences(new, base, [2027, 2028, 2029])
    assert all(not r["complete"] and r["mean_difference"] is None for r in means)
    assert dev.mechanical_category(means) == "INCOMPLETE"


def test_metric_mean_is_not_an_ensemble_score():
    y = np.array([0, 0, 0, 1, 1, 0, 1, 0])
    z1 = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.4, 0.7, 0.0])
    z2 = np.array([0.9, 0.1, 0.3, 0.2, 0.95, 0.5, 0.6, 0.1])
    mean_of_metrics = np.mean([dev.development_metrics(y, z)["ap"] for z in (z1, z2)])
    ensemble = dev.development_metrics(y, (z1 + z2) / 2)["ap"]
    assert abs(mean_of_metrics - ensemble) > 1e-3
    new = {1: dev.development_metrics(y, z1), 2: dev.development_metrics(y, z2)}
    base = {1: dev.development_metrics(y, np.zeros(8) + np.arange(8) * 1e-3),
            2: dev.development_metrics(y, np.zeros(8) + np.arange(8) * 1e-3)}
    ap = next(r for r in dev.mean_differences(new, base, [1, 2]) if r["metric"] == "ap")
    assert ap["new_mean"] == pytest.approx(mean_of_metrics)




def _val():
    return pd.DataFrame({"record_id": ["007", "010", "003"], "patient_id": ["p07", "p10", "p03"],
                         "omi": [1, 0, 0], "is_representative": [True, True, True]})


def test_validation_join_preserves_order_and_leading_zeros():
    pred = pd.DataFrame({"record_id": ["003", "007", "010"], "logit": [0.1, 0.9, -0.2]})
    out = dev.join_validation(pred, _val())
    assert out["record_id"].tolist() == ["007", "010", "003"]
    assert out["logit"].tolist() == [0.9, -0.2, 0.1]


@pytest.mark.parametrize("pred", [
    pd.DataFrame({"record_id": ["007", "010"], "logit": [0.1, 0.2]}),
    pd.DataFrame({"record_id": ["007", "010", "003", "003"], "logit": [0.1, 0.2, 0.3, 0.4]}),
    pd.DataFrame({"record_id": ["007", "010", "999"], "logit": [0.1, 0.2, 0.3]}),
    pd.DataFrame({"record_id": [7, 10, 3], "logit": [0.1, 0.2, 0.3]}),
    pd.DataFrame({"record_id": ["007", "010", "003"], "logit": [0.1, np.inf, 0.3]}),
])
def test_validation_join_rejects_defects(pred):
    with pytest.raises(dev.DevError):
        dev.join_validation(pred, _val())


def _baseline_recipe(seed, cell):
    return {"spec": {"cell_id": cell, "method": "C_AUX_STEMI", "seed": seed, "mode": "core", "input_contract": "primary",
                     "method_cfg": {"aux": True, "pair": None, "loss": "bce", "sampler": "uniform"},
                     "hyperparameters": {"learning_rate": 0.0003, "aux_weight": 0.5}},
            "recipe_hash": "h", "training_source_sha256": "t", "dataset_manifest_sha256": "d", "split_summary_sha256": "s"}


def test_baseline_mapping_and_identity_checks():
    cfg = dev.load_config(CONFIG)
    current = {"training_source_sha256": "t", "dataset_manifest_sha256": "d", "split_summary_sha256": "s"}
    result = {"recipe_hash": "h", "status": "completed", "inference_checkpoint": {"policy": "best_validation_checkpoint"}}
    dev.check_baseline_recipe(_baseline_recipe(2028, "E1__C_AUX_STEMI__sel__s2028"), result, 2028, cfg, current)
    with pytest.raises(dev.DevError, match="seed"):
        dev.check_baseline_recipe(_baseline_recipe(2029, "E1__C_AUX_STEMI__sel__s2028"), result, 2028, cfg, current)
    with pytest.raises(dev.DevError, match="cell id"):
        dev.check_baseline_recipe(_baseline_recipe(2027, "E1__C_AUX_STEMI__sel__s2027"), result, 2027, cfg, current)
    bad = _baseline_recipe(2028, "E1__C_AUX_STEMI__sel__s2028")
    bad["spec"]["hyperparameters"]["aux_weight"] = 0.1
    with pytest.raises(dev.DevError, match="hyperparameters"):
        dev.check_baseline_recipe(bad, result, 2028, cfg, current)
    with pytest.raises(dev.DevError, match="training_source"):
        dev.check_baseline_recipe(_baseline_recipe(2028, "E1__C_AUX_STEMI__sel__s2028"), result, 2028, cfg,
                                  {**current, "training_source_sha256": "other"})




def test_guarded_waves_rejects_forbidden_rows(tmp_path):
    cache = tmp_path / "w.npy"
    np.save(cache, np.zeros((8, 12, 16), dtype=np.float32))
    train = pd.DataFrame({"cache_index": [0, 1, 2]})
    val = pd.DataFrame({"cache_index": [4, 5]})
    mask = dev.development_allowed_mask(8, train, val)
    waves = dev.guarded_waves_class(mask)(cache)
    assert waves.batch([0, 5, 2], "cpu").shape == (3, 12, 16)
    for forbidden in ([3], [6, 0], [7], [-1], [8]):
        with pytest.raises(dev.DevBoundaryError):
            waves.batch(forbidden, "cpu")
    with pytest.raises(dev.DevBoundaryError):
        dev.development_allowed_mask(8, train, pd.DataFrame({"cache_index": [2]}))




def _synthetic_root(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    idx = 0
    for p in range(40):
        omi, stemi = p % 2, (p // 2) % 2
        for r in range(1 + (p % 5 == 0)):
            rows.append({"partition": "train", "patient_id": f"tp{p:03d}", "record_id": f"tr{idx:04d}",
                         "cache_index": idx, "omi": omi, "stemi": stemi, "is_representative": r == 0})
            idx += 1
    for p in range(16):
        rows.append({"partition": "val", "patient_id": f"vp{p:03d}", "record_id": f"vr{idx:04d}",
                     "cache_index": idx, "omi": int(p % 4 == 0), "stemi": int(p % 3 == 0), "is_representative": True})
        idx += 1
    n_dev = idx
    root = tmp_path / "input"
    (root / "data").mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(root / "data" / "training_control.parquet")
    waves = rng.normal(0, 0.1, size=(n_dev + 6, 12, 2500)).astype(np.float32)
    np.save(root / "data" / "waveforms_250hz.npy", waves)
    (root / "data" / "dataset_manifest.json").write_text('{"synthetic": true}')
    (root / "data" / "split_summary.json").write_text('{"synthetic": true}')
    frame = pd.DataFrame(rows)
    train = frame[frame.partition == "train"]
    val = frame[frame.partition == "val"].sort_values("record_id").reset_index(drop=True)
    return root, train, val, n_dev + 6


@pytest.fixture
def short_recipe(monkeypatch):
    recipe = json.loads((ROOT / "configs" / "public_omi_recipe.json").read_text())
    recipe["max_epochs"] = 3
    original = train_mod.read_json

    def patched(path):
        return recipe if Path(path).name == "public_omi_recipe.json" else original(path)
    monkeypatch.setattr(train_mod, "read_json", patched)
    monkeypatch.setattr(dev, "recipe_config", lambda: recipe)
    return recipe


def test_fit_cell_recovery_edges_on_synthetic_root(tmp_path, short_recipe):
    root, train, val, n_rows = _synthetic_root(tmp_path)
    cfg = dev.load_config(CONFIG, output_root=tmp_path / "out", input_root=root)
    (tmp_path / "out").mkdir()
    spec = dev.build_spec(cfg, 2027)
    out = tmp_path / "out" / "runs" / "attempt_001"
    mask = dev.development_allowed_mask(n_rows, train, val)
    counter = {}
    with dev.guarded_trainer(mask, counter):
        assert train_mod.fit_cell(spec, root, out, device="cpu", log=lambda m: None,
                                  stop_after_epochs=1)["status"] == "interrupted"
    assert counter["rows"] > 0 and train_mod.Waves.__name__ == "Waves"
    info = dev.inspect_attempt(out)
    assert info["condition"] == "partial" and info["durable_epoch"] == 1


    shutil.copy(out / "last.pt", out / "selected.pt")
    info = dev.inspect_attempt(out)
    assert info["condition"] == "selected_ahead_of_durable_state"
    receipt = dev.preserve_files(cfg, out, ["selected.pt", "val_logits_selected.parquet"], info["condition"], info)
    assert {p["file"] for p in receipt["preserved"]} == {"selected.pt", "val_logits_selected.parquet"}
    assert Path(dev.REPO / receipt["preserved_to"]).exists() or Path(receipt["preserved_to"]).exists()
    after = dev.inspect_attempt(out)
    assert after["condition"] == "selected_missing" and not after["completed"]


    with dev.guarded_trainer(mask):
        result = train_mod.fit_cell(spec, root, out, device="cpu", log=lambda m: None)
    assert result["status"] == "completed" and result["stop_reason"] == "max_epochs"
    state = dev.inspect_attempt(out)
    assert state["condition"] in ("completed", "selected_missing")


def test_completed_checkpoint_without_result_is_finalized_from_metadata_only(tmp_path, short_recipe):
    root, train, val, n_rows = _synthetic_root(tmp_path)
    cfg = dev.load_config(CONFIG, output_root=tmp_path / "out", input_root=root)
    (tmp_path / "out").mkdir()
    spec = dev.build_spec(cfg, 2029)
    out = tmp_path / "out" / "runs" / "attempt_001"
    with dev.guarded_trainer(dev.development_allowed_mask(n_rows, train, val)):
        train_mod.fit_cell(spec, root, out, device="cpu", log=lambda m: None)
    assert dev.inspect_attempt(out)["condition"] == "completed"
    original = json.loads((out / "result.json").read_text())
    last_sha = dev.sha256_file(out / "last.pt")
    (out / "result.json").rename(out / "result.original.json")
    assert dev.inspect_attempt(out)["condition"] == "completed_missing_result"
    rebuilt = dev.finalize_completed_without_result(cfg, out, spec, {"patients": 40, "records": len(train)}, len(val))
    for key in ("recipe_hash", "stop_reason", "epochs", "updates", "inference_checkpoint", "history",
                "parameter_count", "training_patients", "training_records", "validation_representatives",
                "steps_per_epoch", "cosine_horizon_updates", "wall_seconds"):
        assert rebuilt[key] == original[key], key
    assert rebuilt["driver_allocated_bytes"] is None and rebuilt["driver_allocated_bytes_null_reason"]
    assert dev.sha256_file(out / "last.pt") == last_sha
    assert json.loads((out / "finalization_receipt.json").read_text())["training_updates_performed"] == 0
    assert dev.inspect_attempt(out)["condition"] == "completed"

    assert train_mod.fit_cell(spec, root, out, device="cpu", log=lambda m: None)["epochs"] == original["epochs"]


def test_trainer_validation_access_stays_inside_development_rows(tmp_path, short_recipe):
    root, train, val, n_rows = _synthetic_root(tmp_path)
    mask = dev.development_allowed_mask(n_rows, train, val)
    mask_without_val = mask.copy()
    mask_without_val[val["cache_index"].to_numpy()] = False
    cfg = dev.load_config(CONFIG, output_root=tmp_path / "out", input_root=root)
    with dev.guarded_trainer(mask_without_val), pytest.raises(dev.DevBoundaryError):
        train_mod.fit_cell(dev.build_spec(cfg, 2028), root, tmp_path / "o2", device="cpu", log=lambda m: None,
                           stop_after_epochs=1)
