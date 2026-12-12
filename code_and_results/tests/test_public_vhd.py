
from datetime import time, timedelta
import hashlib
import zipfile

import numpy as np
import pytest

from ecg_as.public_vhd import (FEATURE_NAMES, _seconds, extract_ecg_features,
                               extract_verified_archive, SOURCE_FILES,
                               map_echo_and_target, normalized_segment,
                               source_sampling_rate)


def synthetic_ecg(fs=256, seconds=70):
    t = np.arange(fs * seconds) / fs
    phase = np.mod(t, .8)
    return (np.exp(-((phase-.2)/.018)**2) - .2*np.exp(-((phase-.24)/.025)**2)
            + .15*np.exp(-((phase-.45)/.08)**2) + .01*np.sin(2*np.pi*.25*t))


def test_feature_inputs_are_scale_and_offset_invariant():
    ecg = synthetic_ecg()
    features = extract_ecg_features(ecg, 256, 2)
    transformed = extract_ecg_features(ecg * 7 + 123, 256, 2)
    assert features.shape == (len(FEATURE_NAMES),) == (48,)
    assert np.isfinite(features).all()
    np.testing.assert_allclose(features, transformed, atol=1e-5, rtol=1e-4)


def test_synthetic_rhythm_recovered_at_both_source_rates():
    for fs in [256, 512]:
        f = extract_ecg_features(synthetic_ecg(fs), fs, 2)
        assert abs(f[FEATURE_NAMES.index("rr_median_seconds")] - .8) < .02
        assert abs(f[FEATURE_NAMES.index("detected_beats_per_minute")] - 75) <= 1
        assert f[FEATURE_NAMES.index("valid_beat_template")] == 1


def test_wall_missingness_never_replaced_with_other_wall():
    row = {"Moderate or greater AS": None, "Ejection fraction (%)": 60,
           "IVS (mm)": 1, "LVPW (mm)": 12}
    y, ef, ivs, lvpw = map_echo_and_target(row)
    assert np.isnan(y) and np.isnan(ivs)
    assert ef == 60 and lvpw == 12


@pytest.mark.parametrize("value", ["unknown", 2, -1, None])
def test_unknown_as_not_negative(value):
    row = {"Moderate or greater AS": value, "Ejection fraction (%)": None,
           "IVS (mm)": None, "LVPW (mm)": None}
    assert np.isnan(map_echo_and_target(row)[0])


def test_documented_sampling_rate_not_fractional_spreadsheet_values():
    assert source_sampling_rate("CP-70") == 256
    assert source_sampling_rate("UP-21") == 256
    assert source_sampling_rate("UP-22") == 512
    assert source_sampling_rate("UP-30") == 512
    with pytest.raises(ValueError):
        source_sampling_rate("UP-31")


@pytest.mark.parametrize("wave", [np.zeros(256*60), np.full(256*60, np.nan),
                                  synthetic_ecg(seconds=20)])
def test_unusable_waveform_rejected_instead_of_filled(wave):
    with pytest.raises(ValueError):
        normalized_segment(wave, 256)


def test_release_time_formats_have_explicit_seconds_conversion():
    assert _seconds(time(0, 1, 2)) == 62
    assert _seconds(timedelta(seconds=61)) == 61
    with pytest.raises(ValueError):
        _seconds("00:01:02")


def test_archive_lookup_never_selects_a_stale_nested_vector(tmp_path, monkeypatch):
    archive = tmp_path / "MAT_Files.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("MAT_Files/CP-01-Vectors.mat", b"verified synthetic vector")
    monkeypatch.setitem(SOURCE_FILES, archive.name,
                        hashlib.md5(archive.read_bytes()).hexdigest())
    stale = tmp_path / "MAT_Files/backup/CP-01-Vectors.mat"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"wrong synthetic vector")

    vector_paths = extract_verified_archive(tmp_path)

    assert vector_paths is not None, "Extraction must return its trusted member manifest"
    assert vector_paths["CP-01"].read_bytes() == b"verified synthetic vector"
    assert vector_paths["CP-01"] != stale


def test_archive_rejects_ambiguous_vector_ids_before_extraction(tmp_path, monkeypatch):
    archive = tmp_path / "MAT_Files.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("MAT_Files/CP-01-Vectors.mat", b"first synthetic vector")
        zipped.writestr("MAT_Files/other/CP-01-Vectors.mat", b"other synthetic vector")
    monkeypatch.setitem(SOURCE_FILES, archive.name,
                        hashlib.md5(archive.read_bytes()).hexdigest())

    with pytest.raises(ValueError, match="duplicate.*vector"):
        extract_verified_archive(tmp_path)
    assert not (tmp_path / "MAT_Files").exists()
