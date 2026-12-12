

import pandas as pd
import pytest

from ecg_public_analysis.io import align_prediction_labels, select_prediction_scope


def fixture_frames():
    predictions = pd.DataFrame({
        "record_key": ["010", "001", "002"],
        "patient_key": ["P02", "P01", "P01"],
        "dataset_id": ["source_v1"] * 3,
        "scope": ["locked_all_records"] * 3,
        "is_representative": [True, True, False],
        "logit": [0.5, -0.5, 1.5],
    })
    labels = pd.DataFrame({
        "record_id": ["002", "010", "001"],
        "patient_id": ["P01", "P02", "P01"],
        "dataset_id": ["source_v1"] * 3,
        "is_representative": [False, True, True],
        "omi": [1, 0, 1],
    })
    return predictions, labels


def test_primary_scope_excludes_validation_and_repeat_without_mutation():
    frame, _ = fixture_frames()
    val = frame.iloc[[0]].assign(record_key="V01", scope="validation_representative")
    frame = pd.concat([frame, val], ignore_index=True)
    primary = select_prediction_scope(frame, "locked_representative")
    assert primary.record_key.tolist() == ["010", "001"]
    assert select_prediction_scope(frame, "locked_all_records").shape[0] == 3
    assert select_prediction_scope(frame, "validation_representative").record_key.tolist() == ["V01"]
    primary.loc[:, "logit"] = -99
    assert frame.logit.tolist() == [0.5, -0.5, 1.5, 0.5]
    with pytest.raises(ValueError, match="scope"):
        select_prediction_scope(frame, "test")


def test_alignment_is_identity_based_sorted_and_preserves_string_keys():
    predictions, labels = fixture_frames()
    aligned = align_prediction_labels(predictions, labels)
    assert aligned.record_key.tolist() == ["001", "002", "010"]
    assert aligned.logit.tolist() == [-0.5, 1.5, 0.5]
    assert aligned.omi.tolist() == [1, 1, 0]
    shuffled = align_prediction_labels(predictions.iloc[::-1], labels.iloc[::-1])
    pd.testing.assert_frame_equal(aligned, shuffled)
    assert predictions.record_key.tolist() == ["010", "001", "002"]


def test_primary_alignment_requires_independently_selected_representative_labels():
    predictions, labels = fixture_frames()
    primary = select_prediction_scope(predictions, "locked_representative")
    with pytest.raises(ValueError, match="keysets"):
        align_prediction_labels(primary, labels)
    aligned = align_prediction_labels(primary, labels[labels.is_representative])
    assert aligned.record_key.tolist() == ["001", "010"]


@pytest.mark.parametrize("side", ["prediction", "label"])
def test_duplicate_record_identity_is_rejected(side):
    predictions, labels = fixture_frames()
    if side == "prediction":
        predictions = pd.concat([predictions, predictions.iloc[[0]]])
    else:
        labels = pd.concat([labels, labels.iloc[[0]]])
    with pytest.raises(ValueError, match="duplicate"):
        align_prediction_labels(predictions, labels)


@pytest.mark.parametrize("side", ["prediction", "label"])
def test_missing_record_identity_is_rejected(side):
    predictions, labels = fixture_frames()
    if side == "prediction":
        predictions.loc[0, "record_key"] = None
    else:
        labels.loc[0, "record_id"] = None
    with pytest.raises(ValueError, match="Missing"):
        align_prediction_labels(predictions, labels)


@pytest.mark.parametrize("side", ["prediction", "label"])
def test_dropped_record_is_not_silently_inner_joined(side):
    predictions, labels = fixture_frames()
    if side == "prediction":
        predictions = predictions.iloc[:-1]
    else:
        labels = labels.iloc[:-1]
    with pytest.raises(ValueError, match="keysets"):
        align_prediction_labels(predictions, labels)


def test_numeric_record_keys_cannot_erase_leading_zero_identity():
    predictions, labels = fixture_frames()
    predictions["record_key"] = predictions.record_key.astype(int)
    labels["record_id"] = labels.record_id.astype(int)
    with pytest.raises(ValueError, match="strings"):
        align_prediction_labels(predictions, labels)


def test_patient_mismatch_cannot_be_concealed_by_matching_record():
    predictions, labels = fixture_frames()
    labels.loc[labels.record_id.eq("001"), "patient_id"] = "WRONG"
    with pytest.raises(ValueError, match="Patient"):
        align_prediction_labels(predictions, labels)


def test_numeric_patient_keys_are_rejected_even_when_equal():
    predictions, labels = fixture_frames()
    predictions["patient_key"] = [2, 1, 1]
    labels["patient_id"] = [1, 2, 1]
    with pytest.raises(ValueError, match="strings"):
        align_prediction_labels(predictions, labels)


def test_representative_flag_mismatch_is_rejected():
    predictions, labels = fixture_frames()
    labels.loc[labels.record_id.eq("002"), "is_representative"] = True
    with pytest.raises(ValueError, match="Representative"):
        align_prediction_labels(predictions, labels)


def test_dataset_namespace_mismatch_is_rejected():
    predictions, labels = fixture_frames()
    labels.loc[labels.record_id.eq("010"), "dataset_id"] = "other_source"
    with pytest.raises(ValueError, match="namespace"):
        align_prediction_labels(predictions, labels)


def test_timing_subsetting_does_not_replace_frozen_representative():
    predictions, labels = fixture_frames()
    primary = align_prediction_labels(select_prediction_scope(predictions, "locked_representative"), labels[labels.is_representative])

    masks = pd.DataFrame({
        "record_id": ["001", "002", "010", "TRAIN01", "VAL01"],
        "window_le_360min": [False, True, True, True, True],
    })
    joined = primary.merge(masks, on="record_id", validate="one_to_one")
    selected = joined[joined.window_le_360min]
    assert selected.record_id.tolist() == ["010"]
    assert selected.patient_id.tolist() == ["P02"]
    assert not set(selected.record_id) & {"002", "TRAIN01", "VAL01"}
