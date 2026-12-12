
import json

import numpy as np
import pytest

from ecg_as.data import (load_bundle, make_synthetic_bundle, save_bundle,
                         validate_bundle)


def test_roundtrip_preserves_missing_labels_and_units(tmp_path):
    b = make_synthetic_bundle()
    b.y[0] = np.nan
    b.severe[1] = np.nan
    b.ivs[2] = np.nan
    saved = save_bundle(b, tmp_path / "synthetic.npz")
    c = load_bundle(saved)
    assert c.features.dtype == np.float32
    assert np.isnan(c.y[0]) and np.isnan(c.severe[1])
    assert np.isnan(c.wall[2]) and not c.complete[2]
    np.testing.assert_equal(b.y, c.y)
    np.testing.assert_equal(b.ef, c.ef)
    assert c.metadata["synthetic"] is True


def test_patient_leakage_rejected():
    b = make_synthetic_bundle(n_train=4, n_val=4, n_test=4)
    b.subject_id[4] = b.subject_id[0]
    with pytest.raises(ValueError, match="patient leakage"):
        validate_bundle(b)


def test_duplicate_record_rejected_even_with_different_subject():
    b = make_synthetic_bundle()
    b.record_id[1] = b.record_id[0]
    with pytest.raises(ValueError, match="duplicate"):
        validate_bundle(b)


@pytest.mark.parametrize("name,value", [("features", np.nan), ("y", 2),
                                       ("ef", 1000), ("ivs", 0)])
def test_invalid_values_rejected(name, value):
    b = make_synthetic_bundle()
    getattr(b, name)[0] = value
    with pytest.raises(ValueError):
        validate_bundle(b)


def test_unassigned_public_pool_requires_explicit_opt_in(tmp_path):
    b = make_synthetic_bundle()
    b.split = np.full(len(b.y), "external_unassigned")
    p = save_bundle(b, tmp_path / "pool.npz")
    with pytest.raises(ValueError, match="split"):
        load_bundle(p)
    assert len(load_bundle(p, require_splits=False).y) == len(b.y)


def test_identity_encoding_is_collision_safe():
    b = make_synthetic_bundle(n_train=2, n_val=0, n_test=0)
    b.dataset_id = np.asarray(["a|b", "a"])
    b.subject_id = np.asarray(["c", "b|c"])
    assert len(set(b.patients)) == 2
    assert json.loads(b.ids[0]) == ["a|b", "c", b.record_id[0]]


def test_take_copies_rows_and_metadata():
    b = make_synthetic_bundle()
    c = b.take(np.array([4, 2]))
    np.testing.assert_equal(c.features, b.features[[4, 2]])
    c.features[0, 0] = 100
    c.metadata["seed"] = -1
    assert b.features[4, 0] != 100
    assert b.metadata["seed"] == 2027


def test_severe_positive_cannot_contradict_as_negative():
    b = make_synthetic_bundle()
    b.y[0] = 0
    b.severe[0] = 1
    with pytest.raises(ValueError, match="conflicts"):
        validate_bundle(b)


def test_float32_overflow_cannot_publish_an_unreadable_bundle(tmp_path):
    b = make_synthetic_bundle(n_train=2, n_val=0, n_test=0)
    b.features = b.features.astype(np.float64)
    b.features[0, 0] = 1e100
    output = tmp_path / "overflow.npz"
    with pytest.raises(ValueError, match="float32"):
        save_bundle(b, output)
    assert not output.exists()


def test_complex_features_cannot_silently_discard_information():
    b = make_synthetic_bundle(n_train=2, n_val=0, n_test=0)
    b.features = b.features.astype(np.complex128) + 2j
    with pytest.raises(ValueError, match="real"):
        validate_bundle(b)


@pytest.mark.parametrize("field", ["dataset_id", "subject_id", "record_id"])
@pytest.mark.parametrize("value", [None, np.nan, "", " \t ", 123])
def test_identity_fields_require_nonmissing_strings(field, value):
    b = make_synthetic_bundle(n_train=2, n_val=0, n_test=0)
    column = getattr(b, field).astype(object)
    column[0] = value
    setattr(b, field, column)
    with pytest.raises(ValueError, match=field):
        validate_bundle(b)


@pytest.mark.parametrize("value", [None, "false", "true", 0, 1])
def test_synthetic_provenance_flag_must_be_a_boolean(value):
    b = make_synthetic_bundle(n_train=2, n_val=0, n_test=0)
    b.metadata["synthetic"] = value
    with pytest.raises(ValueError, match="synthetic"):
        validate_bundle(b)


def test_missing_synthetic_flag_cannot_default_to_real_data():
    b = make_synthetic_bundle(n_train=2, n_val=0, n_test=0)
    del b.metadata["synthetic"]
    with pytest.raises(ValueError, match="synthetic"):
        validate_bundle(b)


@pytest.mark.parametrize("field", ["y", "severe", "ef", "ivs", "lvpw"])
def test_targets_and_measurements_reject_complex_values_before_cast(field):
    b = make_synthetic_bundle(n_train=2, n_val=0, n_test=0)
    column = getattr(b, field).astype(np.complex128)
    column[0] = (1 if field in ("y", "severe") else 10) + 4j
    setattr(b, field, column)
    with pytest.raises(ValueError, match="real"):
        validate_bundle(b)


@pytest.mark.parametrize("field", ["y", "severe"])
@pytest.mark.parametrize("value", [1.00000001, -1e-50])
def test_binary_labels_cannot_be_rounded_into_valid_labels(field, value):
    b = make_synthetic_bundle(n_train=2, n_val=0, n_test=0)
    column = getattr(b, field).astype(np.float64)
    column[0] = value
    setattr(b, field, column)
    with pytest.raises(ValueError, match="binary"):
        validate_bundle(b)


@pytest.mark.parametrize("value", [-1e-50, 100.00000001])
def test_ef_cannot_be_rounded_into_the_valid_range(value):
    b = make_synthetic_bundle(n_train=2, n_val=0, n_test=0)
    b.ef = b.ef.astype(np.float64)
    b.ef[0] = value
    with pytest.raises(ValueError, match="EF"):
        validate_bundle(b)


@pytest.mark.parametrize("field", ["ivs", "lvpw"])
@pytest.mark.parametrize("value", [1e100, 1e-100])
def test_wall_conversion_must_preserve_finite_positive_measurements(field, value):
    b = make_synthetic_bundle(n_train=2, n_val=0, n_test=0)
    column = getattr(b, field).astype(np.float64)
    column[0] = value
    setattr(b, field, column)
    with pytest.raises(ValueError):
        validate_bundle(b)
