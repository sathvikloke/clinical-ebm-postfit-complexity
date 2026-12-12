
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from ecg_as.data import make_synthetic_bundle, save_bundle

spec = importlib.util.spec_from_file_location("public_logistic_diagnostic",
    Path(__file__).resolve().parents[1]/"scripts/public_logistic_diagnostic.py")
diagnostic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostic)


def test_scaling_isolated_from_validation_and_test_features():
    bundle = make_synthetic_bundle(n_train=60, n_val=20, n_test=20)
    x, scaler = diagnostic.train_only_scale(bundle)
    bundle.features[bundle.split != "train"] += 1e5
    other, changed = diagnostic.train_only_scale(bundle)
    assert scaler == changed
    np.testing.assert_equal(x[bundle.split == "train"], other[bundle.split == "train"])


def test_convex_fit_converges_and_selection_uses_validation():
    rng = np.random.default_rng(19)
    x = rng.normal(size=(100, 6))
    y = (x[:, 0] + .3*x[:, 1] > 0).astype(float)
    ids = np.asarray([f"synthetic-{i}" for i in range(100)])
    model, trials, selected = diagnostic.fit_select(x[:60], y[:60], ids[:60],
                                                    x[60:80], y[60:80], ids[60:80])
    assert len(trials) == 4
    assert all(0 < r["n_iter"] < 10000 for r in trials)
    assert model.predict_proba(x[80:]).shape == (20, 2)
    assert trials[selected]["train"]["log_loss"] < .65
    assert trials[selected]["validation"]["primary_sensitivity"] == max(
        r["validation"]["primary_sensitivity"] for r in trials)


def test_unknown_and_single_class_training_rejected():
    x = np.ones((20, 3)); ids = np.asarray([f"synthetic-{i}" for i in range(20)])
    for y in [np.zeros(20), np.r_[np.nan, np.tile([0, 1], 10)[:19]]]:
        with pytest.raises(ValueError, match="both classes"):
            diagnostic.fit_select(x, y, ids, x, np.tile([0, 1], 10), ids)


def test_site_capture_reuses_global_capacity():
    y = np.array([1, 1, 0, 0, 0, 1, 1, 0, 0, 0])
    scores = np.array([.9, .8, .7, .6, .5, .4, .3, .2, .1, 0])
    ids = np.array([f"synthetic-{i}" for i in range(10)])
    sites = np.repeat(["a", "b"], 5)
    result = diagnostic.site_metrics(y, scores, ids, sites)
    assert result["a"]["selected_count"] == 2
    assert result["a"]["primary_sensitivity"] == 1
    assert result["b"]["selected_count"] == 0
    assert result["b"]["primary_sensitivity"] == 0
    assert result["a"]["within_site_auroc"] == 1
    assert result["a"]["selection_policy"] == "reuse_global_top_K"


def test_history_budget_comes_from_saved_recipes(tmp_path):
    fold = tmp_path / "fold_0"
    save_bundle(make_synthetic_bundle(n_train=60, n_val=20, n_test=20), fold / "split_bundle.npz")
    for method in ("B0_linear_AS", "M_conditional_pair_residual"):
        run = fold / "fits" / method / "tune_00"
        run.mkdir(parents=True)
        (run / "recipe.json").write_text(json.dumps({"study": {"optimization": {
            "max_epochs": 300, "anchor_batch_size": 16}}}))
        (run / "result.json").write_text(json.dumps({"epochs_run": 300, "best_epoch": 300,
            "history": [{"train_bce": .7}, {"train_bce": .6}]}))
    result = diagnostic.prior_history_summary(tmp_path)
    for value in result.values():
        assert value["max_optimizer_updates_per_fit"] == 1200
        assert value["configured_epoch_caps"] == [300]
        assert value["fits_reaching_epoch_cap"] == 1
        assert value["best_epoch_at_cap"] == 1
        assert value["fits_with_at_least_five_history_entries"] == 0
