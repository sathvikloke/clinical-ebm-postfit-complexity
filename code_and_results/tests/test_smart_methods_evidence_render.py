
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location(
    "render", Path(__file__).resolve().parents[1] / "scripts/smart_methods_evidence/render.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)


def frame(**over):
    row = {"family": "full", "candidate": "RAW_ADAPT", "comparator": "GLOBAL", "view": "calibrated", "metric": "bce",
           "point": -0.001, "band_lower": -0.002, "band_upper": 0.0002, "band_status": "available",
           "interval_label": R.STORED_LABEL}
    row.update(over)
    return pd.DataFrame([row])


KEY = {"family": "full", "candidate": "RAW_ADAPT", "comparator": "GLOBAL", "view": "calibrated", "metric": "bce"}


def test_selects_exact_row():
    assert R.one(frame(), "x.csv", KEY).point == -0.001


def test_missing_key():
    with pytest.raises(R.SourceError, match="no row"):
        R.one(frame(family="half"), "x.csv", KEY)


def test_duplicate_key():
    with pytest.raises(R.SourceError, match="duplicate"):
        R.one(pd.concat([frame(), frame()]), "x.csv", KEY)


def test_unavailable_band():
    with pytest.raises(R.SourceError, match="band_status"):
        R.one(frame(band_status="unavailable"), "x.csv", KEY)


def test_unexpected_comparator_not_substituted():
    with pytest.raises(R.SourceError, match="no row"):
        R.one(frame(comparator="ADD_F"), "x.csv", KEY)


def test_unexpected_interval_label():
    with pytest.raises(R.SourceError, match="interval label"):
        R.one(frame(interval_label="95% CI"), "x.csv", KEY)


def test_unordered_endpoints():
    with pytest.raises(R.SourceError, match="ordered"):
        R.one(frame(band_lower=0.001), "x.csv", KEY)


def test_percent_transformation_consistent():
    r = R.one(frame(point=0.007, band_lower=-0.0015, band_upper=0.016), "x.csv", KEY)
    rec = R.record("tables/relative_bce_bands.csv", {"tables/relative_bce_bands.csv": {"sha256": "s"}}, KEY, r,
                   "fraction × 100 (percent)", 100.0)
    assert rec["display_values"] == {k: 100.0 * v for k, v in rec["original_values"].items()}
    assert rec["display_values"]["point"] > 0
