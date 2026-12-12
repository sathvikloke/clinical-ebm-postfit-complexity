




from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from .common import (append_jsonl, digest_json, read_json, sha256_bytes, sha256_file,
                     source_identity, write_json, write_parquet)

DATASET_ID = "acs_ecg_figshare_29925314_v1"
CANONICAL_LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
LEAD_ALIASES = {name: name for name in CANONICAL_LEADS}
SOURCE_FS, SOURCE_SAMPLES, TARGET_FS = 500, 5000, 250
ARCHIVES = {
    "CSV.zip": {"file_id": 62951134, "bytes": 296769, "md5": "1cb46279c0e68e6512bd39214fc56528"},
    "ECG_row_data.zip": {"file_id": 62951395, "bytes": 1277577332,
                         "md5": "acea6ca86a2d0b937ecfe7d1df6d30a2",
                         "sha256": "9a5a1bf1655b28d09de152bd4bf443c491cef4a1adff108b40938ee90e6693c4"},
    "ECG_median_data.zip": {"file_id": 62951137, "bytes": 140340429,
                            "md5": "4da1650cdbfb9817aa66df58c66564e1",
                            "sha256": "0e93483d352be641781caa95b5ba0bdcc6c3635433a9db31ecb7c39f4615524d"},
}
LABEL_COLUMNS = ("AMI", "OMI", "CTO", "PCI", "NSTEMI", "STEMI", "UA", "LM", "PLAD", "MLAD", "DLAD",
                 "DB", "PLCX", "MLCX", "DLCX", "OM", "PRCA", "MRCA", "DRCA", "VF_VT", "Paced",
                 "Prior_PCI")
BINARY_COLUMNS = ("AMI", "OMI", "CTO", "PCI", "NSTEMI", "STEMI", "UA", "VF_VT", "Paced", "Prior_PCI")
VESSEL_COLUMNS = ("LM", "PLAD", "MLAD", "DLAD", "DB", "PLCX", "MLCX", "DLCX", "OM", "PRCA", "MRCA",
                  "DRCA")
RESAMPLE = {"function": "scipy.signal.resample_poly", "up": 1, "down": 2,
            "window": ["kaiser", 5.0], "padtype": "constant", "axis": "time"}


class SourceError(ValueError):
    pass




def verify_archives(source_dir, out_path):

    source_dir = Path(source_dir)
    rows = []
    for name, expected in ARCHIVES.items():
        path = source_dir / name
        row = {"file": name, "file_id": expected["file_id"],
               "url": f"https://ndownloader.figshare.com/files/{expected['file_id']}",
               "expected_bytes": expected["bytes"], "expected_md5": expected["md5"],
               "present": path.is_file()}
        if path.is_file():
            row.update(local_bytes=path.stat().st_size, local_md5=sha256_file(path, "md5"),
                       local_sha256=sha256_file(path))
            with open(path, "rb") as stream:
                row["zip_magic"] = stream.read(4) == b"PK\x03\x04"
            row["verified_local"] = (row["local_bytes"] == expected["bytes"]
                                     and row["local_md5"] == expected["md5"] and row["zip_magic"]
                                     and row["local_sha256"] == expected.get("sha256", row["local_sha256"]))
        else:
            row["verified_local"] = False
        rows.append(row)
    manifest = {"dataset_id": DATASET_ID, "figshare_article": 29925314, "version": 1,
                "license": "CC0 (Figshare release metadata)", "checked_at_unix": time.time(),
                "archives": rows,
                "note": "verified_local requires locally recomputed byte count, MD5 and SHA256"}
    write_json(out_path, manifest)
    required = [r for r in rows if r["file"] in ("CSV.zip", "ECG_row_data.zip")]
    if not all(r["verified_local"] for r in required):
        raise SourceError("Required archive missing or failed local verification: "
                          + ", ".join(r["file"] for r in required if not r["verified_local"]))
    return manifest


def _safe_members(archive: zipfile.ZipFile, prefix: str, suffixes):
    members, seen = [], set()
    for info in archive.infolist():
        path = PurePosixPath(info.filename)
        if path.is_absolute() or ".." in path.parts or "\\" in info.filename:
            raise SourceError(f"Unsafe archive member: {info.filename!r}")
        if info.is_dir():
            continue
        if info.filename in seen:
            raise SourceError(f"Duplicate archive member: {info.filename!r}")
        seen.add(info.filename)
        if not info.filename.startswith(prefix) or path.suffix not in suffixes:
            raise SourceError(f"Unexpected archive member: {info.filename!r}")
        members.append(info)
    return members


def extract_raw(archive_path, destination, inventory_path):

    destination = Path(destination)
    if destination.exists():
        inventory = read_json(inventory_path)
        if inventory.get("complete") and inventory.get("archive_sha256") == ARCHIVES["ECG_row_data.zip"]["sha256"]:
            return inventory
        raise SourceError(f"Existing extraction without complete inventory: {destination}")
    staging = destination.with_name(destination.name + ".staging")
    if staging.exists():
        import shutil
        shutil.rmtree(staging)
    rows = []
    with zipfile.ZipFile(archive_path) as archive:
        members = _safe_members(archive, "row_data/", {".hea", ".dat"})
        for info in members:
            data = archive.read(info)
            target = staging / info.filename
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            rows.append({"member": info.filename, "bytes": info.file_size,
                         "crc32": f"{info.CRC:08x}", "crc_verified": True})
    staging.rename(destination)
    counts = {s: sum(r["member"].endswith(s) for r in rows) for s in (".hea", ".dat")}
    inventory = {"archive": "ECG_row_data.zip", "archive_sha256": sha256_file(archive_path),
                 "member_count": len(rows), "suffix_counts": counts, "complete": True,
                 "members_sha256": digest_json(rows)}
    write_json(inventory_path, inventory)
    write_json(Path(inventory_path).with_name("raw_extraction_members.json"), rows)
    return inventory




def parse_header(text: str):
    lines = [line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")]
    head = lines[0].split()
    if len(head) < 4:
        raise SourceError("record line lacks sampling information")
    record, nsig, fs, nsamp = head[0], int(head[1]), float(head[2]), int(head[3])
    signals = []
    for line in lines[1:1 + nsig]:
        parts = line.split()
        if len(parts) < 9:
            raise SourceError(f"malformed signal line: {line!r}")
        gain_spec = parts[2]
        gain_text, _, rest = gain_spec.partition("(")
        baseline_text, _, units = rest.partition(")")
        signals.append({"file": parts[0], "format": parts[1], "gain": float(gain_text),
                        "baseline": int(baseline_text), "units": units.lstrip("/"),
                        "adc_resolution": int(parts[3]), "adc_zero": int(parts[4]),
                        "initial_value": int(parts[5]), "checksum": int(parts[6]),
                        "block_size": int(parts[7]), "lead": " ".join(parts[8:])})
    if len(signals) != nsig:
        raise SourceError("signal line count differs from header")
    return {"record": record, "n_signals": nsig, "fs": fs, "n_samples": nsamp, "signals": signals}


def decode_record(header: dict, dat: bytes):




    if header["n_signals"] != 12 or header["fs"] != SOURCE_FS or header["n_samples"] != SOURCE_SAMPLES:
        raise SourceError(f"unsupported layout {header['n_signals']}x{header['n_samples']}@{header['fs']}")
    signals = header["signals"]
    if any(s["format"] != "16" for s in signals) or len({s["file"] for s in signals}) != 1:
        raise SourceError("only single-file WFDB format 16 is supported")
    if any(s["units"] != "mV" or s["gain"] <= 0 for s in signals):
        raise SourceError("unsupported units or gain")
    leads = [LEAD_ALIASES.get(s["lead"]) for s in signals]
    if None in leads or sorted(leads) != sorted(CANONICAL_LEADS):
        raise SourceError(f"missing/duplicate/unexpected leads: {[s['lead'] for s in signals]}")
    expected = 12 * SOURCE_SAMPLES * 2
    if len(dat) != expected:
        raise SourceError(f"signal file has {len(dat)} bytes, expected {expected}")
    digital = np.frombuffer(dat, dtype="<i2").reshape(SOURCE_SAMPLES, 12).T.astype(np.int64)
    flags = {"checksum_mismatch": 0, "initial_value_mismatch": 0}
    for i, s in enumerate(signals):
        wrapped = int(((int(digital[i].sum()) + 32768) % 65536) - 32768)
        flags["checksum_mismatch"] += int(wrapped != s["checksum"])
        flags["initial_value_mismatch"] += int(int(digital[i, 0]) != s["initial_value"])
    gain = np.asarray([s["gain"] for s in signals])[:, None]
    baseline = np.asarray([s["baseline"] for s in signals])[:, None]
    physical = ((digital - baseline) / gain).astype(np.float32)
    order = [leads.index(name) for name in CANONICAL_LEADS]
    physical = np.ascontiguousarray(physical[order])
    digital = digital[order]
    flags.update(
        constant_leads=int(np.sum(digital.max(axis=1) == digital.min(axis=1))),
        saturated_samples=int(np.sum((digital >= 32767) | (digital <= -32768))),
        nonfinite=int((~np.isfinite(physical)).sum()),
        lead_order_permuted=bool(order != list(range(12))))
    return physical, flags


def waveform_hash(physical: np.ndarray, fs: float) -> str:
    header = f"float32|{physical.shape[0]}x{physical.shape[1]}|{fs:g}|".encode()
    return sha256_bytes(header + np.ascontiguousarray(physical, dtype=np.float32).tobytes())


def resample_250(physical_500: np.ndarray) -> np.ndarray:
    from scipy.signal import resample_poly
    out = resample_poly(physical_500.astype(np.float64), RESAMPLE["up"], RESAMPLE["down"], axis=-1,
                        window=tuple(RESAMPLE["window"]), padtype=RESAMPLE["padtype"])
    return np.ascontiguousarray(out, dtype=np.float32)




def read_release_csv(csv_zip, member):
    with zipfile.ZipFile(csv_zip) as archive:
        raw = archive.read(member)
    frame = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False, na_filter=False)
    frame.insert(0, "source_row", np.arange(len(frame), dtype=np.int64))
    return frame, sha256_bytes(raw)


def _validate_labeled(frame):
    for column in ("Patient_id", "ecg_row_record", "ecg_med_record"):
        if (frame[column].str.strip() == "").any():
            raise SourceError(f"blank identifier in {column}")
    if frame["ecg_row_record"].duplicated().any():
        raise SourceError("duplicate raw-record reference in labeled metadata")
    for column in BINARY_COLUMNS:
        if not frame[column].isin(["0", "1"]).all():
            raise SourceError(f"{column} is not strictly binary")
    for column in VESSEL_COLUMNS:
        if not frame[column].isin(["0", "1", "2"]).all():
            raise SourceError(f"{column} has values outside the inspected 0/1/2 code set")


def build_dataset(source_dir, root, log=print):

    source_dir, root = Path(source_dir), Path(root)
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    events = data_dir / "data_events.jsonl"
    append_jsonl(events, {"event": "build_start", "time": time.time()})
    archives = verify_archives(source_dir, data_dir / "download_manifest.json")
    log("archives verified locally")
    raw_dir = root / "source" / "acs_v1_row_data"
    extraction = extract_raw(source_dir / "ECG_row_data.zip", raw_dir, data_dir / "raw_extraction_inventory.json")
    log(f"extraction complete: {extraction['suffix_counts']}")
    labeled, labeled_sha = read_release_csv(source_dir / "CSV.zip", "CSV/train.csv")
    official, official_sha = read_release_csv(source_dir / "CSV.zip", "CSV/test.csv")
    _validate_labeled(labeled)
    overlap = set(labeled["Patient_id"]) & set(official["Patient_id"])
    if overlap:
        raise SourceError(f"{len(overlap)} patient IDs overlap labeled and official unlabeled files")
    row_dir = raw_dir / "row_data"
    n = len(labeled)
    cache500 = np.lib.format.open_memmap(data_dir / "waveforms_500hz.npy.tmp", mode="w+",
                                         dtype=np.float32, shape=(n, 12, SOURCE_SAMPLES))
    cache250 = np.lib.format.open_memmap(data_dir / "waveforms_250hz.npy.tmp", mode="w+",
                                         dtype=np.float32, shape=(n, 12, SOURCE_SAMPLES // 2))
    records, failures = [], []
    for i, row in enumerate(labeled.itertuples(index=False)):
        stem = row.ecg_row_record[:-4] if row.ecg_row_record.endswith(".dat") else None
        hea, dat = (row_dir / f"{stem}.hea", row_dir / f"{stem}.dat") if stem else (None, None)
        entry = {"dataset_id": DATASET_ID, "source_version": "figshare_29925314_v1",
                 "source_csv": "CSV/train.csv", "source_csv_sha256": labeled_sha,
                 "source_row": int(row.source_row), "patient_id": row.Patient_id,
                 "record_id": row.ecg_row_record, "raw_record_ref": row.ecg_row_record,
                 "median_record_ref": row.ecg_med_record, "cache_index": i}
        try:
            if stem is None or not hea.is_file() or not dat.is_file():
                raise SourceError("raw header/signal pair not found")
            header_text = hea.read_text()
            header = parse_header(header_text)
            if header["record"] != stem or header["signals"][0]["file"] != f"{stem}.dat":
                raise SourceError("header record name does not match metadata reference")
            dat_bytes = dat.read_bytes()
            physical, flags = decode_record(header, dat_bytes)
        except SourceError as exc:
            failures.append({**entry, "reason": str(exc)})
            entry.update(eligible=False, exclusion_reason=str(exc))
            records.append(entry)
            cache500[i] = np.nan
            cache250[i] = np.nan
            continue
        cache500[i] = physical
        cache250[i] = resample_250(physical)
        entry.update(eligible=True, exclusion_reason="",
                     waveform_members=f"row_data/{stem}.hea;row_data/{stem}.dat",
                     header_sha256=sha256_bytes(header_text.encode()), signal_sha256=sha256_bytes(dat_bytes),
                     waveform_sha256=waveform_hash(physical, SOURCE_FS),
                     decoded_shape="12x5000", fs=SOURCE_FS, units="mV",
                     source_lead_order=",".join(s["lead"] for s in header["signals"]),
                     canonical_lead_order=",".join(CANONICAL_LEADS),
                     gain=float(header["signals"][0]["gain"]) if len({s["gain"] for s in header["signals"]}) == 1 else -1.0,
                     baseline=int(header["signals"][0]["baseline"]) if len({s["baseline"] for s in header["signals"]}) == 1 else -1,
                     **flags)
        records.append(entry)
        if (i + 1) % 2000 == 0:
            log(f"decoded {i + 1}/{n}")
    cache500.flush(); cache250.flush()
    del cache500, cache250
    for name in ("waveforms_500hz.npy", "waveforms_250hz.npy"):
        (data_dir / (name + ".tmp")).rename(data_dir / name)
    source_records = pd.DataFrame(records)

    official_rows = []
    for row in official.itertuples(index=False):
        stem = row.ecg_row_record[:-4]
        official_rows.append({"release_partition": "official_unlabeled_test", "source_row": int(row.source_row),
                              "patient_id": row.Patient_id, "record_id": row.ecg_row_record,
                              "header_present": (row_dir / f"{stem}.hea").is_file(),
                              "signal_present": (row_dir / f"{stem}.dat").is_file()})
    official_table = pd.DataFrame(official_rows)
    clinical = labeled[["source_row", "Patient_id", "ecg_row_record", "gender", "age",
                        "Time_Interval", *LABEL_COLUMNS]].rename(
        columns={"Patient_id": "patient_id", "ecg_row_record": "record_id"})
    clinical.insert(0, "dataset_id", DATASET_ID)
    clinical["omi"] = clinical["OMI"].astype(np.int8)
    clinical["stemi"] = clinical["STEMI"].astype(np.int8)
    clinical["time_interval_min"] = pd.to_numeric(clinical["Time_Interval"], errors="coerce")
    clinical["time_interval_parse_ok"] = clinical["time_interval_min"].notna()
    clinical["label_definitions"] = "omi=released OMI (record-level target); stemi=released STEMI (training-only stratum)"
    hashes = {}
    hashes["source_records"] = write_parquet(source_records, data_dir / "source_records.parquet")
    hashes["clinical_labels"] = write_parquet(clinical, data_dir / "clinical_labels.parquet")
    hashes["official_unlabeled_inventory"] = write_parquet(official_table, data_dir / "official_unlabeled_inventory.parquet")
    if failures:
        write_parquet(pd.DataFrame(failures), data_dir / "decode_failures.parquet")
    eligible = source_records["eligible"].to_numpy()
    flag_summary = {k: int(source_records[k].fillna(0).astype(int).gt(0).sum())
                    for k in ("checksum_mismatch", "initial_value_mismatch", "constant_leads",
                              "saturated_samples", "nonfinite")} if eligible.any() else {}
    manifest = {
        "schema_version": 1, "dataset_id": DATASET_ID, "labeled_csv_sha256": labeled_sha,
        "official_csv_sha256": official_sha, "archives": archives["archives"],
        "raw_extraction": extraction, "n_labeled_records": n,
        "n_labeled_patients": int(labeled["Patient_id"].nunique()),
        "n_eligible_records": int(eligible.sum()), "n_decode_failures": len(failures),
        "n_official_unlabeled_records": len(official_table),
        "official_unlabeled_waveforms_present": int((official_table.header_present & official_table.signal_present).sum()),
        "integrity_flag_record_counts": flag_summary,
        "integrity_rules": {"exclude": ["unsupported layout/units/leads", "missing file", "byte-count mismatch"],
                            "document_only": ["checksum_mismatch", "initial_value_mismatch", "constant_leads",
                                              "saturated_samples"]},
        "waveform_contract": {"orientation": "[record, lead, time]", "lead_order": list(CANONICAL_LEADS),
                              "units": "mV (physical = (digital - baseline) / gain)", "dtype": "float32",
                              "primary": {"file": "waveforms_250hz.npy", "fs": TARGET_FS, "samples": 2500,
                                          "resampling": RESAMPLE},
                              "full_resolution": {"file": "waveforms_500hz.npy", "fs": SOURCE_FS, "samples": 5000},
                              "fitted_statistics": "none (fixed 1 mV scale, no normalization, no augmentation)"},
        "cache_sha256": {name: sha256_file(data_dir / name) for name in ("waveforms_250hz.npy", "waveforms_500hz.npy")},
        "table_sha256": hashes, "source_identity": source_identity(),
        "row_alignment": "cache_index == labeled CSV source_row order",
    }
    write_json(data_dir / "dataset_manifest.json", manifest)
    append_jsonl(events, {"event": "build_complete", "time": time.time(),
                          "manifest_sha256": sha256_file(data_dir / "dataset_manifest.json")})
    return manifest
