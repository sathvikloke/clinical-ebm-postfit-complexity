

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ecg_as import pilot
from ecg_as.config import METHODS, load_study
from ecg_as.data import load_bundle, make_synthetic_bundle, validate_bundle


def pilot_fixture():
    bundle = make_synthetic_bundle(seed=56, n_train=80, n_val=0, n_test=0, d=6)
    bundle.y = (np.arange(80) % 2).astype(np.float32)
    bundle.severe[:] = 0
    bundle.site = np.repeat(["synthetic-site-a", "synthetic-site-b"], 40)
    bundle.features[:, 0] += 2 * bundle.y - 1
    study = load_study(Path(__file__).parents[1] / "configs" / "study.json")
    study["optimization"].update(max_epochs=2, core_seeds=[2027], anchor_batch_size=16)
    study["model"].update(projection_hidden_dim=12, projection_dim=6)
    return validate_bundle(bundle), study


@pytest.mark.parametrize("fraction", [.2, .3])
def test_two_fold_nested_pilot_has_complete_unseen_predictions_and_inner_selection(tmp_path, monkeypatch, fraction):
    torch.set_num_threads(1)
    bundle, study = pilot_fixture()
    study["endpoint"]["referral_fraction"] = fraction
    study["optimization"]["selection_metric"] = f"validation_sensitivity_at_{fraction:.2f}"
    real_suite, real_predict = pilot.run_suite, pilot.predict
    calls, current = [], {}
    def capture_suite(split_bundle, study_arg, folder, **kwargs):
        patients = {split: set(split_bundle.patients[split_bundle.split == split]) for split in ("train", "val", "test")}
        assert not patients["train"] & patients["val"]
        assert not patients["train"] & patients["test"]
        assert not patients["val"] & patients["test"]
        assert {k: len(v) for k, v in patients.items()} == {"train": 30, "val": 10, "test": 40}
        calls.append(patients)
        current["folder"] = Path(folder).parent
        return real_suite(split_bundle, study_arg, folder, **kwargs)
    def capture_predict(model, x, device):

        assert (current["folder"] / "selection_freeze.json").exists()
        assert len(x) == 40
        return real_predict(model, x, device)
    monkeypatch.setattr(pilot, "run_suite", capture_suite)
    monkeypatch.setattr(pilot, "predict", capture_predict)
    result = pilot.public_pilot(bundle, study, tmp_path, n_splits=2, bootstrap_replicates=12, trial_limit=1)
    assert len(calls) == 2
    assert calls[0]["test"] | calls[1]["test"] == set(bundle.patients)
    assert not calls[0]["test"] & calls[1]["test"]
    assert result["N"] == 80 and result["n_outer_folds"] == 2
    assert result["clinical_contribution_established"] is False
    assert result["main_12_lead_study_validated"] is False
    assert result["evidence_level"] == "exploratory_cross_validation_only"
    assert set(result["methods"]) == set(METHODS)
    recipe = json.loads((tmp_path / "pilot_recipe.json").read_text())
    assert recipe["primary_summary"] == f"pooled_out_of_fold_sensitivity_at_{100*fraction:g}_percent"
    assert result["methods"][METHODS[0]]["per_seed"][0]["selected_count"] == int(fraction * 80)
    with np.load(tmp_path / "oof_predictions.npz", allow_pickle=False) as predictions:
        assert np.array_equal(predictions["y"], bundle.y)
        for method in METHODS:
            assert predictions[method].shape == (1, 80)
            assert np.isfinite(predictions[method]).all()
        for fold in range(2):
            folder = tmp_path / f"fold_{fold}"
            frozen = json.loads((folder / "selection_freeze.json").read_text())
            assert frozen["comparator"] in study["baselines"]["eligible_primary_comparators"]
            test = predictions["fold"] == fold
            assert test.sum() == 40
            assert np.array_equal(predictions["selected_baseline"][:, test], predictions[frozen["comparator"]][:, test])
            split = load_bundle(folder / "split_bundle.npz")
            assert np.array_equal(test, split.split == "test")
            scaler = json.loads((folder / "fits" / "scaler.json").read_text())
            train_features = bundle.features[split.split == "train"]
            assert np.allclose(scaler["center"], train_features.mean(0))
            assert np.allclose(scaler["scale"], train_features.std(0))
            for index in np.flatnonzero(test):
                development_site = ~test & (bundle.site == bundle.site[index])
                expected = (bundle.y[development_site].sum()+1)/(development_site.sum()+2)
                assert predictions["site_only"][index] == pytest.approx(expected)
    before = (tmp_path / "pilot_recipe.json").read_bytes()
    altered = copy.deepcopy(study)
    altered["optimization"]["max_epochs"] += 1
    with pytest.raises(ValueError, match="recipe mismatch"):
        pilot.public_pilot(bundle, altered, tmp_path, n_splits=2, resume=True, bootstrap_replicates=12, trial_limit=1)
    assert (tmp_path / "pilot_recipe.json").read_bytes() == before
    source_before = (tmp_path / "source_bundle.npz").read_bytes()
    predictions_before = (tmp_path / "oof_predictions.npz").read_bytes()
    altered_bundle = copy.deepcopy(bundle)
    altered_bundle.features[0, 0] += .01
    with pytest.raises(ValueError, match="recipe mismatch"):
        pilot.public_pilot(altered_bundle, study, tmp_path, n_splits=2, resume=True,
                           bootstrap_replicates=12, trial_limit=1)
    assert (tmp_path / "source_bundle.npz").read_bytes() == source_before
    assert (tmp_path / "oof_predictions.npz").read_bytes() == predictions_before
    real_environment = pilot.environment
    monkeypatch.setattr(pilot, "environment", lambda: {**real_environment(), "source_sha256": "changed-source"})
    with pytest.raises(ValueError, match="recipe mismatch"):
        pilot.public_pilot(bundle, study, tmp_path, n_splits=2, resume=True,
                           bootstrap_replicates=12, trial_limit=1)
    assert (tmp_path / "source_bundle.npz").read_bytes() == source_before


def test_pilot_rejects_repeat_people_and_insufficient_site_label_cells(tmp_path):
    bundle, study = pilot_fixture()
    bundle.subject_id[1] = bundle.subject_id[0]
    with pytest.raises(ValueError, match="one record per patient"):
        pilot.public_pilot(bundle, study, tmp_path / "repeat", n_splits=2)
    bundle, study = pilot_fixture()
    bundle.site[0] = "unique-site"
    with pytest.raises(ValueError, match="site/label stratum"):
        pilot.public_pilot(bundle, study, tmp_path / "small-site", n_splits=2)


@pytest.mark.parametrize("replicates", [0, -1, True, 1.5])
def test_invalid_bootstrap_rejected_before_training_or_writing(tmp_path, monkeypatch, replicates):
    bundle, study = pilot_fixture()
    monkeypatch.setattr(pilot, "run_suite", lambda *a, **k: pytest.fail("training reached"))
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match="bootstrap_replicates"):
        pilot.public_pilot(bundle, study, output, n_splits=2, bootstrap_replicates=replicates)
    assert not output.exists()


def test_later_fold_resume_preflight_precedes_all_pilot_writes(tmp_path, monkeypatch):
    bundle, study = pilot_fixture()
    calls = []
    def preflight(split, study_arg, folder, **kwargs):
        calls.append(Path(folder).parent.name)
        if calls[-1] == "fold_1":
            raise ValueError("synthetic later-fold mismatch")
    monkeypatch.setattr(pilot, "preflight_suite", preflight)
    output = tmp_path / "preflight"
    with pytest.raises(ValueError, match="later-fold mismatch"):
        pilot.public_pilot(bundle, study, output, n_splits=2, bootstrap_replicates=2)
    assert calls == ["fold_0", "fold_1"]
    assert not output.exists()
