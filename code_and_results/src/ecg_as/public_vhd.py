
from __future__ import annotations

import argparse
from datetime import time as datetime_time, timedelta
import hashlib
import json
from pathlib import Path
import platform
import re
import time
import urllib.request
import zipfile

import numpy as np
import openpyxl
import scipy
from scipy import io, signal, stats

from .data import FeatureBundle, save_bundle, validate_bundle

SOURCE_URL = "https://zenodo.org/records/5279448"
SOURCE_FILES = {
    "MAT_Files.zip": "7183432c11821139c8d938280186fc05",
    "Read_ME.txt": "61a8ab2fd7e4ee7f47d918ff81d2d6db",
    "Summary_Pub_Deidentified.xlsx": "db5cae472d456fd7ba0a9a5c43d5d607",
}
BANDS = [(0.8, 3), (3, 5), (5, 8), (8, 12), (12, 20), (20, 30)]
FEATURE_NAMES = [
    "abs_mean", "p95_minus_p05", "skewness", "excess_kurtosis",
    "difference_rms", "zero_crossing_proportion",
] + [f"relative_power_{lo:g}_{hi:g}_hz" for lo, hi in BANDS] + [
    "spectral_entropy", "median_power_frequency_hz", "autocorrelation_peak",
    "autocorrelation_period_seconds", "rr_median_seconds", "rr_iqr_seconds",
    "rr_rmssd_seconds", "rr_coefficient_variation", "rr_pnn50",
    "detected_beats_per_minute", "valid_beat_template",
] + [f"median_beat_{i:02d}" for i in range(25)]
RECIPE_ID = "vhd100_lead_I_first60s_fixed48_v1"


def file_hash(path: Path, algorithm: str = "sha256") -> str:
    h = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sources(raw_root: Path) -> dict[str, dict[str, str | int]]:
    result = {}
    for name, expected in SOURCE_FILES.items():
        path = raw_root / name
        if not path.is_file() or file_hash(path, "md5") != expected:
            raise ValueError(f"missing or checksum-invalid source archive: {name}")
        result[name] = {"md5": expected, "sha256": file_hash(path),
                        "bytes": path.stat().st_size}
    return result


def download_sources(raw_root: str | Path, retries: int = 3) -> None:
    root = Path(raw_root)
    root.mkdir(parents=True, exist_ok=True)
    for name, expected in SOURCE_FILES.items():
        target = root / name
        if target.is_file() and file_hash(target, "md5") == expected:
            continue
        for attempt in range(retries):
            try:
                request = urllib.request.Request(
                    f"{SOURCE_URL}/files/{name}?download=1",
                    headers={"User-Agent": "ecg-as-public-research/1.0"},
                )
                partial = target.with_name(target.name + ".part")
                with urllib.request.urlopen(request, timeout=45) as response, partial.open("wb") as out:
                    for chunk in iter(lambda: response.read(1024 * 1024), b""):
                        out.write(chunk)
                if file_hash(partial, "md5") != expected:
                    raise ValueError(f"download checksum mismatch: {name}")
                partial.replace(target)
                break
            except (OSError, ValueError):
                if attempt == retries - 1:
                    raise
                time.sleep(2 * (attempt + 1))


def extract_verified_archive(raw_root: Path) -> dict[str, Path]:

    archive = raw_root / "MAT_Files.zip"
    if file_hash(archive, "md5") != SOURCE_FILES[archive.name]:
        raise ValueError("MAT archive checksum mismatch")
    with zipfile.ZipFile(archive) as zipped:
        vector_paths: dict[str, Path] = {}
        for info in zipped.infolist():
            target = (raw_root / info.filename).resolve()
            if raw_root.resolve() not in target.parents:
                raise ValueError("unsafe ZIP path")
            match = re.fullmatch(r"((?:CP|UP)-\d{2})-Vectors\.mat", Path(info.filename).name)
            if match and not info.is_dir():
                subject = match.group(1)
                if subject in vector_paths:
                    raise ValueError("duplicate source vector ID in verified archive")
                vector_paths[subject] = target

        zipped.extractall(raw_root)
    return vector_paths


def source_sampling_rate(subject: str) -> int:
    if not re.fullmatch(r"(?:CP|UP)-\d{2}", subject):
        raise ValueError("unrecognized source subject namespace")
    prefix, number = subject.split("-")
    if not (1 <= int(number) <= (70 if prefix == "CP" else 30)):
        raise ValueError("source subject outside release range")
    return 512 if prefix == "UP" and int(number) >= 22 else 256


def _seconds(value: object) -> float:
    if isinstance(value, timedelta):
        return value.total_seconds()
    if isinstance(value, datetime_time):
        return value.hour * 3600 + value.minute * 60 + value.second + value.microsecond / 1e6
    raise ValueError("unresolved clean-segment time format")


def _finite_number(value: object) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return number if np.isfinite(number) else float("nan")


def map_echo_and_target(row: dict) -> tuple[float, float, float, float]:
    raw_y = _finite_number(row["Moderate or greater AS"])
    y = raw_y if raw_y in (0, 1) else float("nan")
    ef = _finite_number(row["Ejection fraction (%)"])
    ivs = _finite_number(row["IVS (mm)"])
    lvpw = _finite_number(row["LVPW (mm)"])
    return (y, ef if 0 < ef <= 100 else float("nan"),
            ivs if 3 <= ivs <= 30 else float("nan"),
            lvpw if 3 <= lvpw <= 30 else float("nan"))


def normalized_segment(ecg: np.ndarray, fs: int, start_seconds: float = 0,
                       duration_seconds: float = 60) -> np.ndarray:

    x = np.asarray(ecg, dtype=np.float64).reshape(-1)
    if fs not in (256, 512) or start_seconds < 0 or duration_seconds != 60:
        raise ValueError("unsupported sampling rate or fixed segment bounds")
    if not len(x) or not np.isfinite(x).all() or np.std(x) < 1e-10:
        raise ValueError("ECG must be finite and nonconstant")
    start = int(round(start_seconds * fs))
    stop = start + int(duration_seconds * fs)
    if stop > len(x):
        raise ValueError("clean ECG does not contain the fixed 60-second segment")
    high = signal.butter(2, .8, btype="highpass", fs=fs, output="sos")
    low = signal.butter(4, 30, btype="lowpass", fs=fs, output="sos")
    filtered = signal.sosfiltfilt(low, signal.sosfiltfilt(high, x))
    segment = filtered[start:stop]
    if fs == 512:
        segment = signal.resample_poly(segment, up=1, down=2)
    scale = float(np.std(segment))
    if scale < 1e-10:
        raise ValueError("fixed ECG segment is constant after filtering")
    return np.clip((segment - np.median(segment)) / scale, -10, 10)


def extract_ecg_features(ecg: np.ndarray, fs: int, start_seconds: float = 0) -> np.ndarray:
    x = normalized_segment(ecg, fs, start_seconds)
    rate = 256
    values = [np.mean(np.abs(x)), np.diff(np.percentile(x, [5, 95]))[0],
              stats.skew(x), stats.kurtosis(x), np.sqrt(np.mean(np.diff(x) ** 2)),
              np.mean(np.diff(np.signbit(x)))]
    freq, power = signal.welch(x, fs=rate, nperseg=rate * 4)
    keep = (freq >= .8) & (freq <= 30)
    f, p = freq[keep], power[keep]
    total = float(p.sum())
    if total <= 0:
        raise ValueError("ECG has no power in analysis band")
    probability = p / total
    for lo, hi in BANDS:
        mask = (f >= lo) & ((f <= hi) if hi == 30 else (f < hi))
        values.append(float(p[mask].sum() / total))
    values.extend([-np.sum(probability * np.log(np.maximum(probability, 1e-12))) /
                   np.log(len(probability)), f[np.searchsorted(np.cumsum(probability), .5)]])
    centered = x - x.mean()
    ac = signal.correlate(centered, centered, mode="full", method="fft")[len(x)-1:]
    ac /= ac[0]
    lags = np.arange(int(.4 * rate), int(1.5 * rate) + 1)
    best = lags[np.argmax(ac[lags])]
    values.extend([ac[best], best / rate])

    qrs = signal.sosfiltfilt(signal.butter(2, [5, 20], fs=rate, btype="bandpass",
                                         output="sos"), x)
    energy = np.convolve(np.diff(qrs, prepend=qrs[0]) ** 2,
                         np.ones(int(.08 * rate)) / int(.08 * rate), mode="same")
    q25, q75, q95 = np.percentile(energy, [25, 75, 95])
    threshold = float(np.median(energy) + .5 * (q95 - np.median(energy)))
    candidates, _ = signal.find_peaks(energy, height=threshold,
                                      prominence=max(.3 * (q75 - q25), 1e-12),
                                      distance=int(.3 * rate))

    radius = int(.08 * rate)
    peaks = []
    for candidate in candidates:
        left, right = max(0, candidate-radius), min(len(x), candidate+radius+1)
        peak = left + int(np.argmax(np.abs(x[left:right])))
        if not peaks or peak - peaks[-1] >= int(.25 * rate):
            peaks.append(peak)
    peaks = np.asarray(peaks, dtype=int)
    before, after = round(.2 * rate), round(.5 * rate)
    complete_peaks = peaks[(peaks >= before) & (peaks + after < len(x))]
    valid = len(complete_peaks) >= 3
    if valid:
        rr = np.diff(peaks) / rate
        delta = np.diff(rr)
        rhythm = [np.median(rr), np.percentile(rr, 75)-np.percentile(rr, 25),
                  np.sqrt(np.mean(delta**2)) if len(delta) else 0,
                  np.std(rr)/np.mean(rr), np.mean(np.abs(delta)>.05) if len(delta) else 0]
        template = np.median(np.stack([x[p-before:p+after+1] for p in complete_peaks]), axis=0)
        template = np.interp(np.linspace(0, len(template)-1, 25),
                             np.arange(len(template)), template)
    else:
        rhythm, template = [0.] * 5, np.zeros(25)
    values.extend(rhythm + [len(peaks), float(valid)])
    values.extend(template)
    result = np.asarray(values, dtype=np.float32)
    if result.shape != (len(FEATURE_NAMES),) or not np.isfinite(result).all():
        raise ValueError("invalid extracted ECG feature vector")
    return result


def build_public_bundle(raw_root: str | Path, output: str | Path) -> FeatureBundle:
    root, out = Path(raw_root), Path(output)
    hashes = verify_sources(root)
    vector_paths = extract_verified_archive(root)
    workbook = openpyxl.load_workbook(root / "Summary_Pub_Deidentified.xlsx", data_only=True)
    sheet = workbook["Sheet1"]
    records = list(sheet.values)
    header = records[0]
    table = [(i, dict(zip(header, row))) for i, row in enumerate(records[1:], start=1)
             if isinstance(row[0], str) and re.fullmatch(r"(?:CP|UP)-\d{2}", row[0])]
    if len(table) != 100 or len({row["Patient ID"] for _, row in table}) != 100:
        raise ValueError("unexpected public cohort size or duplicate subject")
    if set(vector_paths) != {row["Patient ID"] for _, row in table}:
        raise ValueError("verified vector members do not match the metadata cohort")
    features, ids, sites, mapped, provenance = [], [], [], [], []
    for index, row in table:
        subject = row["Patient ID"]
        path = vector_paths[subject]
        arrays = io.loadmat(path)
        leads = [k for k in arrays if "ECG_LARA_24BIT_CAL" in k]
        if len(leads) != 1:
            raise ValueError("common ECG lead is absent or ambiguous")
        fs = source_sampling_rate(subject)
        start = _seconds(row["Start"])
        if _seconds(row["Duration"]) < 60:
            raise ValueError("released clean segment shorter than fixed input")
        features.append(extract_ecg_features(arrays[leads[0]], fs, start))
        ids.append(subject)
        sites.append("China" if subject.startswith("CP-") else "US")
        mapped.append(map_echo_and_target(row))
        provenance.append({"source_row_index": index, "subject_id": subject,
                           "vector_sha256": file_hash(path), "lead_field": leads[0],
                           "sampling_rate_hz": fs,
                           "spreadsheet_sampling_rate_hz": _finite_number(row["Sampling rate(Hz)"]),
                           "start_seconds": start, "input_seconds": 60,
                           "raw_ivs_mm": _finite_number(row["IVS (mm)"]),
                           "ivs_usable": bool(np.isfinite(mapped[-1][2]))})
    labels = np.asarray(mapped, dtype=np.float32)
    bundle = FeatureBundle(
        features=np.stack(features), dataset_id=np.full(100, "vhd100"),
        subject_id=np.asarray(ids), record_id=np.asarray([f"v1.0-{v}" for v in ids]),
        split=np.full(100, "external_unassigned"), y=labels[:, 0],
        severe=np.full(100, np.nan, dtype=np.float32), ef=labels[:, 1],
        ivs=labels[:, 2], lvpw=labels[:, 3], site=np.asarray(sites),
        metadata={"synthetic": False, "source_url": SOURCE_URL, "source_version": "1.0",
                  "paper_doi": "10.3389/fphys.2021.750221", "source_files": hashes,
                  "recipe_id": RECIPE_ID, "feature_names": FEATURE_NAMES,
                  "prediction_inputs": ["ECG_lead_I"], "source_waveform_units": "unknown",
                  "feature_units": "mixed_dimensionless_seconds_hz",
                  "target": "released_cardiologist_moderate_or_greater_AS_binary",
                  "severe_target": "unknown_no_explicit_grade",
                  "echo_bounds": {"ef_percent": [0, 100], "ef_lower_exclusive": True,
                                  "ivs_mm": [3, 30], "lvpw_mm": [3, 30]},
                  "sampling_rate_precedence": "paper_and_release_MAT_conversion_scripts",
                  "sampling_rate_spreadsheet_fractional_progression_count": 8,
                  "clean_window_seconds": 60,
                  "learned_preprocessing_before_split": False,
                  "source_provenance_row_index": "zero_based_including_header",
                  "limitations": ["n=100", "extreme_site_label_confounding",
                                  "single_limb_lead_fixed_features", "severe_unknown",
                                  "no_external_validation", "amplitude_calibration_unverified"],
                  "versions": {"python": platform.python_version(), "numpy": np.__version__,
                               "scipy": scipy.__version__, "openpyxl": openpyxl.__version__}},
    )
    validate_bundle(bundle, require_splits=False)
    bundle.metadata["aggregate"] = {
        "patients": 100, "records": 100, "positive": int(np.sum(bundle.y == 1)),
        "negative": int(np.sum(bundle.y == 0)), "target_unknown": int(np.isnan(bundle.y).sum()),
        "severe_observed": 0, "conditioning_complete": int(bundle.complete.sum()),
        "ivs_masked": int(np.isnan(bundle.ivs).sum()),
        "template_detection_failures": int(np.sum(bundle.features[:, 22] == 0)),
        "sites": {site: {"patients": int(np.sum(bundle.site == site)),
                         "positive": int(np.sum((bundle.site == site) & (bundle.y == 1)))}
                  for site in sorted(set(sites))},
    }
    save_bundle(bundle, out)
    out.with_suffix(".provenance.json").write_text(json.dumps(provenance, indent=2, allow_nan=False)+"\n")
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("artifacts/public_vhd/raw"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/public_vhd/features_v1.npz"))
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.download:
        download_sources(args.raw_root)
    bundle = build_public_bundle(args.raw_root, args.output)
    print(json.dumps({"output": str(args.output), "shape": list(bundle.features.shape),
                      "aggregate": bundle.metadata["aggregate"]}, indent=2))


def prepare_public_vhd(output_dir: str | Path) -> dict:

    root = Path(output_dir)
    download_sources(root / "raw")
    bundle_path = root / "features_v1.npz"
    bundle = build_public_bundle(root / "raw", bundle_path)
    return {"bundle_path": str(bundle_path), "shape": list(bundle.features.shape),
            "aggregate": bundle.metadata["aggregate"]}


if __name__ == "__main__":
    main()
