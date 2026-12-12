

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ecg_as import train as training
from ecg_as.config import METHODS, load_study, trials
from ecg_as.data import FeatureBundle, make_synthetic_bundle, validate_bundle
from ecg_as.models import LinearAS


def small_study(epochs=3):
    study = load_study(Path(__file__).parents[1] / "configs" / "study.json")
    study["optimization"].update(max_epochs=epochs, core_seeds=[2027], anchor_batch_size=16)
    study["model"].update(projection_hidden_dim=12, projection_dim=6)
    return study


def engineering_bundle(repeats=True):
    bundle = make_synthetic_bundle(seed=31, n_train=48, n_val=24, n_test=24, d=6)
    bundle.y = (np.arange(len(bundle.y)) % 2).astype(np.float32)
    bundle.severe = np.zeros(len(bundle.y), dtype=np.float32)
    bundle.features[:, 0] += 2 * bundle.y - 1
    if repeats:
        bundle = bundle.take(np.r_[np.arange(len(bundle.y)), np.arange(6)])
        bundle.record_id = bundle.record_id.astype("U64")
        bundle.record_id[-6:] = [f"repeat-{i}" for i in range(6)]
        bundle.features[-6:] += .13
    return validate_bundle(bundle)


def fit_inputs(bundle):
    scaled, _ = training.standardized_split(bundle)
    return scaled.take(np.flatnonzero(scaled.split == "train")), scaled.take(np.flatnonzero(scaled.split == "val"))


def assert_nested_equal(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_nested_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_nested_equal(a, b)
    else:
        assert left == right


@pytest.fixture(autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def suite(tmp_path_factory):
    torch.set_num_threads(1)
    bundle, study = engineering_bundle(), small_study()
    folder = tmp_path_factory.mktemp("all_methods")
    models, result, scaled = training.run_suite(bundle, study, folder, trial_limit=1)
    return bundle, study, folder, models, result, scaled


def test_all_eight_methods_train_with_shared_patient_draws_and_frozen_b0(suite):
    bundle, study, _, models, result, _ = suite
    assert set(result["results"]) == set(METHODS)
    assert result["evaluation_partition"] == "validation"
    assert result["synthetic"] is True
    base = models[METHODS[0]][2027]
    expected_draws = None
    for method in METHODS:
        details = result["results"][method]
        assert len(details["tuning_trials"]) == 1
        fit = details["seed_results"][2027]
        assert fit["completed"] is True and fit["epochs_run"] == 3
        draws = [row["patient_draw_sha256"] for row in fit["history"]]
        if expected_draws is None:
            expected_draws = draws
        assert draws == expected_draws
        if method != METHODS[0]:
            residual = models[method][2027]
            assert_nested_equal(residual.base.state_dict(), base.state_dict())
            assert all(not p.requires_grad and p.grad is None for p in residual.base.parameters())
            assert not residual.base.training
    assert len(set(expected_draws)) == 3
    train = bundle.take(np.flatnonzero(bundle.split == "train"))
    for epoch in range(3):
        draw = training.patient_draw(train.patients, 2027, epoch)
        assert len(draw) == len(np.unique(train.patients)) == len(np.unique(train.patients[draw]))


@pytest.mark.parametrize("method", METHODS)
def test_exact_cpu_resume_restores_model_optimizer_rng_and_predictions(method, tmp_path):
    train, val = fit_inputs(engineering_bundle())
    study = small_study()
    torch.manual_seed(101)
    base = None if method == METHODS[0] else LinearAS(train.features.shape[1])
    params = trials(study, method)[0]
    full_model, full_result = training.fit(train, val, study, method, params, 2027,
                                         tmp_path / "full", base=base)
    _, partial = training.fit(train, val, study, method, params, 2027,
                             tmp_path / "partial", base=base, stop_after_epochs=1)
    assert not partial["completed"] and partial["epochs_run"] == 1

    torch.manual_seed(999)
    np.random.seed(555)
    resumed, result = training.fit(train, val, study, method, params, 2027,
                                  tmp_path / "partial", base=base, resume=True)
    assert_nested_equal(full_model.state_dict(), resumed.state_dict())
    assert full_result["history"] == result["history"]
    assert np.array_equal(training.predict(full_model, val.features), training.predict(resumed, val.features))
    full = torch.load(tmp_path / "full" / "checkpoint.pt", weights_only=True)
    restored = torch.load(tmp_path / "partial" / "checkpoint.pt", weights_only=True)
    for key in ("model", "optimizer", "torch_rng", "best_state", "history", "best", "epoch", "stale", "completed", "recipe_hash"):
        assert_nested_equal(full[key], restored[key])
    before = (tmp_path / "partial" / "checkpoint.pt").read_bytes()
    again, result_again = training.fit(train, val, study, method, params, 2027,
                                      tmp_path / "partial", base=base, resume=True)
    assert result_again["epochs_run"] == 3
    assert_nested_equal(resumed.state_dict(), again.state_dict())
    assert (tmp_path / "partial" / "checkpoint.pt").read_bytes() == before


@pytest.mark.parametrize("change", ["features", "ef", "ivs", "severe", "ids", "study", "source", "device"])
def test_resume_rejects_changed_inputs_recipe_and_source(change, tmp_path, monkeypatch):
    train, val = fit_inputs(engineering_bundle())
    study = small_study()
    params = trials(study, METHODS[0])[0]
    training.fit(train, val, study, METHODS[0], params, 2027, tmp_path, stop_after_epochs=1)
    checkpoint_before = (tmp_path / "checkpoint.pt").read_bytes()
    device = "cpu"
    if change == "features":
        train.features[0, 0] += .01
    elif change == "ef":
        train.ef[0] = 70
    elif change == "ivs":
        train.ivs[0] = 9
    elif change == "severe":
        val.severe[1] = 1
    elif change == "ids":
        train.record_id = train.record_id.astype("U64")
        train.record_id[0] = "changed-record"
    elif change == "study":
        study["optimization"]["anchor_batch_size"] += 1
    elif change == "device":
        device = "cuda:999"
    else:
        real_environment = training.environment
        monkeypatch.setattr(training, "environment", lambda: {**real_environment(), "source_sha256": "changed-source"})
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        training.fit(train, val, study, METHODS[0], params, 2027, tmp_path, resume=True, device=device)
    assert (tmp_path / "checkpoint.pt").read_bytes() == checkpoint_before


def test_fit_and_suite_reject_patient_leakage(tmp_path):
    bundle = engineering_bundle()
    train, val = fit_inputs(bundle)
    val.subject_id[0] = train.subject_id[0]
    study = small_study(1)
    with pytest.raises(ValueError, match="overlap"):
        training.fit(train, val, study, METHODS[0], trials(study, METHODS[0])[0], 2027, tmp_path / "fit")
    for other_split in ("train", "val"):
        leaking = copy.deepcopy(bundle)
        test_index = np.flatnonzero(leaking.split == "test")[0]
        other_index = np.flatnonzero(leaking.split == other_split)[0]
        leaking.subject_id[test_index] = leaking.subject_id[other_index]
        with pytest.raises(ValueError, match="leakage"):
            training.run_suite(leaking, study, tmp_path / f"suite-{other_split}", trial_limit=1)
    train, val = fit_inputs(bundle)
    val.subject_id[1] = val.subject_id[0]
    with pytest.raises(ValueError, match="one record per patient"):
        training.fit(train, val, study, METHODS[0], trials(study, METHODS[0])[0], 2027, tmp_path / "duplicate-val")


def test_ecg_scaler_uses_only_train_and_equal_patient_weights():
    bundle = engineering_bundle(repeats=False).take(np.arange(5))
    bundle.features = np.array([[0, 2], [10, 6], [20, 6], [10000, -10000], [-10000, 10000]], dtype=np.float32)
    bundle.split = np.array(["train", "train", "train", "val", "test"])
    bundle.subject_id[1] = bundle.subject_id[0]
    scaled, stats = training.standardized_split(bundle)
    assert stats["fit_partition"] == "train_only"
    assert np.array_equal(stats["center"], [12.5, 5])
    expected_scale = np.sqrt([68.75, 3])
    assert np.allclose(stats["scale"], expected_scale)
    assert np.allclose(scaled.features, (bundle.features - [12.5, 5]) / expected_scale)


def test_b5_phenotype_scaler_ignores_validation_measurements(tmp_path, monkeypatch):
    train, val = fit_inputs(engineering_bundle())
    val.ef[:] = 99
    val.ivs[:], val.lvpw[:] = 50, 49
    values = np.column_stack([train.ef, train.wall])[train.complete].astype(float)
    patients = train.patients[train.complete]
    weights = np.array([1 / np.sum(patients == p) for p in patients])
    expected_mean = np.average(values, axis=0, weights=weights)
    expected_std = np.sqrt(np.average((values - expected_mean)**2, axis=0, weights=weights))
    expected_std[expected_std < 1e-8] = 1
    observed = []
    original = training.phenotype_soft_loss
    def capture(z, y, ef, wall, patients, complete, mean, std, **kwargs):
        observed.append((mean.copy(), std.copy()))
        return original(z, y, ef, wall, patients, complete, mean, std, **kwargs)
    monkeypatch.setattr(training, "phenotype_soft_loss", capture)
    study = small_study(1)
    training.fit(train, val, study, METHODS[5], trials(study, METHODS[5])[0], 2027,
                 tmp_path, base=LinearAS(train.features.shape[1]))
    assert observed
    for mean, std in observed:
        assert np.allclose(mean, expected_mean)
        assert np.allclose(std, expected_std)


def test_bce_uses_only_uniform_anchors_and_models_receive_no_echo_features(tmp_path, monkeypatch):
    train, val = fit_inputs(engineering_bundle())
    study = small_study(1)
    expected = train.y[training.patient_draw(train.patients, 2027, 0)]
    original_bce = training.nn.functional.binary_cross_entropy_with_logits
    original_factory = training._new_model
    targets, model_inputs = [], []
    def capture_bce(logits, target, **kwargs):
        if logits.requires_grad:
            targets.append(target.detach().cpu().numpy().copy())
        return original_bce(logits, target, **kwargs)
    def capture_factory(*args, **kwargs):
        model = original_factory(*args, **kwargs)
        model.register_forward_pre_hook(lambda module, inputs: model_inputs.append(inputs[0].detach().cpu().numpy().copy()))
        return model
    monkeypatch.setattr(training.nn.functional, "binary_cross_entropy_with_logits", capture_bce)
    monkeypatch.setattr(training, "_new_model", capture_factory)
    for method in (METHODS[0], METHODS[4], METHODS[6], METHODS[7]):
        targets.clear()
        training.fit(train, val, study, method, trials(study, method)[0], 2027,
                     tmp_path / method, base=None if method == METHODS[0] else LinearAS(train.features.shape[1]))
        assert np.array_equal(np.concatenate(targets), expected)
    allowed = {row.tobytes() for row in np.vstack([train.features, val.features])}
    assert model_inputs
    for x in model_inputs:
        assert x.shape[1] == train.features.shape[1]
        assert all(row.tobytes() in allowed for row in x)


def test_comparator_selection_and_all_fits_ignore_test_labels(suite, tmp_path, monkeypatch):
    bundle, study, _, models, result, _ = suite
    changed = copy.deepcopy(bundle)
    test = changed.split == "test"
    changed.y[test] = 1 - changed.y[test]
    changed.severe[test] = 0
    original = training.evaluate_predictions
    allowed_ids = set(bundle.ids[bundle.split == "val"])
    evaluation_calls = []
    def capture(y, scores, ids, **kwargs):
        evaluation_calls.append(set(ids))
        assert set(ids) == allowed_ids
        return original(y, scores, ids, **kwargs)
    monkeypatch.setattr(training, "evaluate_predictions", capture)
    changed_models, changed_result, _ = training.run_suite(changed, study, tmp_path, trial_limit=1)
    assert evaluation_calls
    assert changed_result["selected_comparator"] == result["selected_comparator"]
    assert changed_result["selected_hyperparameters"] == result["selected_hyperparameters"]
    for method in METHODS:
        assert_nested_equal(models[method][2027].state_dict(), changed_models[method][2027].state_dict())
        assert changed_result["results"][method]["seed_results"][2027]["history"] == result["results"][method]["seed_results"][2027]["history"]


def test_scaler_keeps_within_patient_variation_and_avoids_rebuilding_ids(monkeypatch):
    bundle = engineering_bundle(repeats=False).take(np.arange(4))
    bundle.features = np.array([[0], [10], [10], [20]], dtype=np.float32)
    bundle.subject_id[:2] = "a"
    bundle.subject_id[2:] = "b"
    original = FeatureBundle.patients.fget
    accesses = []
    monkeypatch.setattr(FeatureBundle, "patients", property(lambda self: (accesses.append(1), original(self))[1]))
    scaled, stats = training.standardized_split(bundle)
    assert stats["center"] == [10]
    assert stats["scale"] == pytest.approx([np.sqrt(50)])
    assert np.var(scaled.features) == pytest.approx(1)
    assert len(accesses) <= 2

    larger = make_synthetic_bundle(n_train=200, n_val=0, n_test=0, d=2)
    accesses.clear()
    training.standardized_split(larger)
    assert len(accesses) <= 2


def test_selection_uses_true_logit_bce_when_float32_probabilities_saturate():
    y = torch.tensor([1., 0., 0., 0., 0.])
    worse = torch.tensor([25., 24., -1., -2., -3.])
    better = torch.tensor([25., 20., -1., -2., -3.])
    assert torch.equal(worse.sigmoid(), better.sigmoid())
    loss = torch.nn.functional.binary_cross_entropy_with_logits
    metrics = {"primary_sensitivity": 0., "log_loss": 7.306486090290418}
    assert training._better({**metrics, "validation_bce": float(loss(better, y))},
                            {**metrics, "validation_bce": float(loss(worse, y))})


def test_fit_records_raw_logit_validation_bce(tmp_path, monkeypatch):
    train, val = fit_inputs(engineering_bundle())
    study = small_study(1)
    def make_saturated(*args, **kwargs):
        model = LinearAS(train.features.shape[1])
        with torch.no_grad():
            model.linear.weight.zero_()
            model.linear.bias.fill_(30)
        return model
    monkeypatch.setattr(training, "_new_model", make_saturated)
    model, result = training.fit(train, val, study, METHODS[0], trials(study, METHODS[0])[0],
                                 2027, tmp_path)
    with torch.no_grad():
        expected = torch.nn.functional.binary_cross_entropy_with_logits(
            model(torch.as_tensor(val.features)).double(), torch.as_tensor(val.y).double()).item()
    assert result["validation"]["validation_bce"] == pytest.approx(expected)
    assert result["history"][0]["validation_bce"] == pytest.approx(expected)
    assert abs(expected - result["validation"]["log_loss"]) > 1


def test_b3_full_pool_reports_ineffective_matched_sampling(tmp_path):
    train, val = fit_inputs(engineering_bundle())
    study = small_study(1)
    study["optimization"]["anchor_batch_size"] = 256
    with pytest.warns(RuntimeWarning, match="entire patient pool"):
        _, result = training.fit(train, val, study, METHODS[3], trials(study, METHODS[3])[0],
                                 2027, tmp_path, base=LinearAS(train.features.shape[1]))
    assert result["matched_sampling_effective"] is False
    diagnostics = result["history"][0]["matched_sampling"]
    assert diagnostics["changed_batches"] == 0
    assert diagnostics["unique_supervised_patients"] == len(np.unique(train.patients))
    assert diagnostics["successful_matches"] + diagnostics["uniform_backfills"] == diagnostics["requested_matches"]


@pytest.mark.parametrize("changed", ["study", "features", "methods", "trial_limit", "device", "runtime"])
def test_suite_rejected_resume_preserves_all_files(changed, tmp_path, monkeypatch):
    bundle, study = engineering_bundle(), small_study(1)
    training.run_suite(bundle, study, tmp_path, methods=[METHODS[0]], trial_limit=1)
    before = {str(p.relative_to(tmp_path)): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    kwargs = {"methods": [METHODS[0]], "trial_limit": 1}
    if changed == "study":
        study["optimization"]["max_epochs"] += 1
    elif changed == "features":
        bundle.features[0, 0] += .5
    elif changed == "methods":
        kwargs["methods"].append(METHODS[1])
    elif changed == "trial_limit":
        kwargs["trial_limit"] = 2
    elif changed == "device":
        kwargs["device"] = "mps"
    else:
        original = training.environment
        monkeypatch.setattr(training, "environment", lambda: {**original(), "runtime_identity": {"changed": True}})
    with pytest.raises(ValueError, match="[Ss]uite.*(fingerprint|manifest)"):
        training.run_suite(bundle, study, tmp_path, resume=True, **kwargs)
    after = {str(p.relative_to(tmp_path)): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert before == after


def test_suite_resume_can_start_a_missing_trial_and_rejects_legacy_outputs(tmp_path):
    bundle, study = engineering_bundle(), small_study(1)

    new = tmp_path / "new"
    _, _, manifest, _ = training.preflight_suite(bundle, study, new,
                                                 methods=[METHODS[0]], trial_limit=1)
    new.mkdir()
    (new / "suite_recipe.json").write_text(json.dumps(manifest))
    _, summary, _ = training.run_suite(bundle, study, new, resume=True,
                                       methods=[METHODS[0]], trial_limit=1)
    assert summary["status"] == "completed"
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    preserved = legacy / "scaler.json"
    preserved.write_text('{"original":true}')
    with pytest.raises(ValueError, match="Suite manifest missing"):
        training.run_suite(bundle, study, legacy, resume=True, methods=[METHODS[0]], trial_limit=1)
    assert preserved.read_text() == '{"original":true}'
    assert sorted(p.name for p in legacy.iterdir()) == ["scaler.json"]


def test_epoch_pair_loss_is_weighted_by_valid_anchors_not_bce_rows(tmp_path, monkeypatch):
    train, val = fit_inputs(engineering_bundle())
    study = small_study(1)
    original_sample = training.PairSampler.sample
    requested = iter([1, 2, 4])
    values = iter([2., 10., 100.])
    def sample(self, *args, **kwargs):
        result = original_sample(self, *args, **kwargs)
        n = next(requested)
        assert len(result["anchor"]) >= n
        for key in ("anchor", "positive", "negative", "negative_mask"):
            result[key] = result[key][:n]
        return result
    monkeypatch.setattr(training.PairSampler, "sample", sample)
    monkeypatch.setattr(training, "pair_infonce", lambda anchor, *args: anchor.sum()*0 + next(values))
    _, result = training.fit(train, val, study, METHODS[4], trials(study, METHODS[4])[0],
                             2027, tmp_path, base=LinearAS(train.features.shape[1]))
    row = result["history"][0]
    assert row["valid_pair_anchors"] == 7
    assert row["requested_pair_anchors"] == 48
    assert row["train_pair_loss"] == pytest.approx((1*2 + 2*10 + 4*100) / 7)


def test_b5_records_active_pair_anchor_coverage(tmp_path):
    train, val = fit_inputs(engineering_bundle())
    study = small_study(1)
    draw = training.patient_draw(train.patients, 2027, 0)
    complete = train.complete[draw]
    expected = sum(int(part.sum()) if part.sum() >= 2 else 0
                   for part in np.array_split(complete, 3))
    _, result = training.fit(train, val, study, METHODS[5], trials(study, METHODS[5])[0],
                             2027, tmp_path, base=LinearAS(train.features.shape[1]))
    row = result["history"][0]
    assert row["valid_pair_anchors"] == expected
    assert row["requested_pair_anchors"] == len(draw)


@pytest.mark.parametrize("invalid", ["unknown", "missing", "off_grid", "nan", "bool"])
def test_fit_rejects_hyperparameters_outside_declared_grid_before_writes(invalid, tmp_path):
    train, val = fit_inputs(engineering_bundle())
    study = small_study(1)
    params = trials(study, METHODS[0])[0].copy()
    if invalid == "unknown":
        params["learning_rae"] = .001
    elif invalid == "missing":
        del params["weight_decay"]
    elif invalid == "off_grid":
        params["learning_rate"] = .123
    elif invalid == "nan":
        params["learning_rate"] = np.nan
    else:
        params["weight_decay"] = False
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match="declared.*grid"):
        training.fit(train, val, study, METHODS[0], params, 2027, output)
    assert not output.exists()


def test_fit_validates_direct_feature_bundles_before_writes(tmp_path):
    train, val = fit_inputs(engineering_bundle())
    train.features[0, 0] = np.inf
    study = small_study(1)
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match="finite.*numeric"):
        training.fit(train, val, study, METHODS[0], trials(study, METHODS[0])[0], 2027, output)
    assert not output.exists()


@pytest.mark.parametrize("partition,wrong_split", [
    ("train", "test"), ("val", "test"), ("val", "train"),
])
def test_fit_rejects_wrong_partition_before_writes(partition, wrong_split, tmp_path):
    train, val = fit_inputs(engineering_bundle())
    bundle = train if partition == "train" else val
    bundle.split[:] = wrong_split
    study = small_study(1)
    output = tmp_path / "invalid_partition"
    with pytest.raises(ValueError, match="explicit train and val partitions"):
        training.fit(train, val, study, METHODS[0], trials(study, METHODS[0])[0], 2027, output)
    assert not output.exists()


def test_scaler_avoids_float32_overflow_for_finite_features():
    bundle = engineering_bundle(repeats=False).take(np.arange(4))
    bundle.features = np.array([[1e38], [1e38], [-1e38], [-1e38]], dtype=np.float32)
    scaled, stats = training.standardized_split(bundle)
    assert np.isfinite(stats["center"]).all() and np.isfinite(stats["scale"]).all()
    assert stats["scale"][0] == pytest.approx(float(np.float32(1e38)))
    assert np.isfinite(scaled.features).all()
    assert np.var(scaled.features) == pytest.approx(1)
