










from __future__ import annotations

import hashlib
import math

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

from .common import read_json, sha256_file, source_identity, write_json, write_parquet

REP_SALT = "acs_omi_public_v1_eval_record"
BUDGET_SALT = "acs_omi_label_budget_v1|2033|"
SPLIT_SEED = 2027


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def representative_digest(patient_id: str, record_ref: str) -> str:
    return _sha(f"{REP_SALT}|{patient_id}|{record_ref}")


def duplicate_components(patients, waveform_hashes):

    parent = {p: p for p in patients}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    first = {}
    for p, h in zip(patients, waveform_hashes):
        if h in first:
            a, b = find(first[h]), find(p)
            if a != b:
                parent[max(a, b)] = min(a, b)
        else:
            first[h] = p
    groups = {}
    for p in parent:
        groups.setdefault(find(p), []).append(p)
    return {p: min(members) for members in groups.values() for p in members}


def two_stage_split(unit_ids, strata, seed=SPLIT_SEED):

    order = np.argsort(np.asarray(unit_ids, dtype=str), kind="stable")
    units = np.asarray(unit_ids, dtype=str)[order]
    strata = np.asarray(strata)[order]
    rest, locked, rest_strata, _ = train_test_split(units, strata, test_size=0.2, stratify=strata,
                                                     random_state=seed, shuffle=True)
    train, val = train_test_split(rest, test_size=1 / 8, stratify=rest_strata,
                                  random_state=seed, shuffle=True)
    result = {u: "train" for u in train}
    result.update({u: "val" for u in val})
    result.update({u: "test" for u in locked})
    return result


def budget_subsets(unit_ids, masks, fractions=(0.50, 0.25)):

    frame = pd.DataFrame({"unit": np.asarray(unit_ids, dtype=str), "mask": np.asarray(masks)})
    frame["key"] = [_sha(BUDGET_SALT + u) for u in frame["unit"]]
    keep = {f: set() for f in fractions}
    for _, group in frame.groupby("mask", sort=True):
        ordered = group.sort_values(["key", "unit"], kind="stable")["unit"].tolist()
        for f in fractions:
            keep[f].update(ordered[:math.floor(f * len(ordered))])
    return keep


def build_splits(root):
    from pathlib import Path
    root = Path(root)
    data = root / "data"
    dataset_manifest = read_json(data / "dataset_manifest.json")
    records = pd.read_parquet(data / "source_records.parquet")
    labels = pd.read_parquet(data / "clinical_labels.parquet")
    if not (records["source_row"].to_numpy() == labels["source_row"].to_numpy()).all():
        raise ValueError("source/clinical tables are not row-aligned")
    eligible = records["eligible"].to_numpy(bool)
    rec = records.loc[eligible, ["source_row", "cache_index", "patient_id", "record_id", "waveform_sha256"]].copy()
    lab = labels.loc[eligible, ["source_row", "omi", "stemi"]]
    rec = rec.merge(lab, on="source_row", validate="one_to_one")
    patients = sorted(rec["patient_id"].unique())
    component = duplicate_components(rec["patient_id"].tolist(), rec["waveform_sha256"].tolist())
    rec["component_id"] = rec["patient_id"].map(component)
    dup_hashes = rec.groupby("waveform_sha256")["patient_id"].nunique()
    within_patient_dups = rec.groupby("waveform_sha256").size()
    per_patient = rec.groupby("patient_id").agg(ever_omi=("omi", "max"), ever_stemi=("stemi", "max"),
                                                n_records=("record_id", "size"),
                                                component_id=("component_id", "first")).reset_index()
    per_component = per_patient.groupby("component_id").agg(ever_omi=("ever_omi", "max"),
                                                            ever_stemi=("ever_stemi", "max")).reset_index()
    per_component["profile"] = 2 * per_component["ever_omi"] + per_component["ever_stemi"]
    strata = per_component["profile"].to_numpy()
    stratification = "component_profile_ever_omi_x_ever_stemi"
    if np.bincount(strata, minlength=4).min() < 3:
        strata = per_component["ever_omi"].to_numpy()
        stratification = "fallback_ever_omi_only"
        if np.bincount(strata, minlength=2).min() < 3:
            raise ValueError("cohort-design block: an ever-OMI class has fewer than three components")
    assignment = two_stage_split(per_component["component_id"].tolist(), strata)
    per_patient["partition"] = per_patient["component_id"].map(assignment)
    rec["partition"] = rec["component_id"].map(assignment)

    rec["rep_digest"] = [representative_digest(p, r) for p, r in zip(rec["patient_id"], rec["record_id"])]
    reps = rec.sort_values(["patient_id", "rep_digest", "record_id"], kind="stable").groupby("patient_id").head(1)
    rec["is_representative"] = rec["source_row"].isin(set(reps["source_row"]))

    train = rec[rec["partition"] == "train"].copy()
    train["cell_bit"] = np.left_shift(1, 2 * train["omi"].to_numpy(int) + train["stemi"].to_numpy(int))
    unit_masks = train.groupby("component_id")["cell_bit"].agg(lambda s: int(np.bitwise_or.reduce(s.to_numpy())))
    kept = budget_subsets(unit_masks.index.tolist(), unit_masks.to_numpy())
    per_patient["in_budget_50"] = per_patient["component_id"].isin(kept[0.50]) & (per_patient["partition"] == "train")
    per_patient["in_budget_25"] = per_patient["component_id"].isin(kept[0.25]) & (per_patient["partition"] == "train")
    if not set(kept[0.25]).issubset(kept[0.50]):
        raise AssertionError("label-budget subsets are not nested")

    if rec.groupby("patient_id")["partition"].nunique().max() != 1:
        raise AssertionError("patient crosses partitions")
    if rec.groupby("component_id")["partition"].nunique().max() != 1:
        raise AssertionError("duplicate component crosses partitions")
    if rec.groupby("waveform_sha256")["partition"].nunique().max() != 1:
        raise AssertionError("identical waveform crosses partitions")
    if reps["patient_id"].nunique() != len(patients) or len(reps) != len(patients):
        raise AssertionError("representative count mismatch")
    partition_records = records[["source_row", "cache_index", "patient_id", "record_id", "eligible",
                                 "exclusion_reason"]].merge(
        rec[["source_row", "component_id", "partition", "is_representative", "rep_digest"]],
        on="source_row", how="left", validate="one_to_one")
    partition_records["partition"] = partition_records["partition"].fillna("excluded")
    partition_records["is_representative"] = partition_records["is_representative"].fillna(False).astype(bool)
    control = rec[rec["partition"].isin(["train", "val"])][
        ["source_row", "cache_index", "patient_id", "component_id", "record_id", "partition",
         "is_representative", "omi", "stemi"]].reset_index(drop=True)
    locked_rows = set(rec.loc[rec["partition"] == "test", "source_row"])
    locked = labels[labels["source_row"].isin(locked_rows)].merge(
        partition_records[["source_row", "component_id", "is_representative"]], on="source_row")
    masks = labels[["dataset_id", "source_row", "patient_id", "record_id", "Time_Interval",
                    "time_interval_min"]].copy()
    masks["window_full"] = True
    masks["window_le_1440min"] = masks["time_interval_min"] <= 1440
    masks["window_le_360min"] = masks["time_interval_min"] <= 360
    masks = masks.merge(partition_records[["source_row", "partition", "is_representative"]], on="source_row")
    hashes = {
        "patient_split": write_parquet(per_patient, data / "patient_split.parquet"),
        "representative_records": write_parquet(reps[["patient_id", "record_id", "source_row", "cache_index",
                                                      "rep_digest", "partition", "component_id"]],
                                                data / "representative_records.parquet"),
        "partition_records": write_parquet(partition_records, data / "partition_records.parquet"),
        "training_control": write_parquet(control, data / "training_control.parquet"),
        "locked_labels": write_parquet(locked, data / "locked_labels.parquet"),
        "analysis_masks": write_parquet(masks, data / "analysis_masks.parquet"),
    }

    def counts(frame):
        out = {"records": int(len(frame)), "patients": int(frame["patient_id"].nunique()),
               "components": int(frame["component_id"].nunique())}
        for o in (0, 1):
            for s in (0, 1):
                out[f"records_OMI{o}_STEMI{s}"] = int(((frame.omi == o) & (frame.stemi == s)).sum())
        return out

    public_counts = {}
    for part in ("train", "val", "test"):
        frame = rec[rec["partition"] == part]
        public_counts[part] = {"all_records": counts(frame),
                               "representatives": counts(frame[frame["is_representative"]])}
    train_patients = per_patient[per_patient["partition"] == "train"]
    public_counts["label_budget"] = {
        "train_patients": int(len(train_patients)),
        "budget_50_patients": int(train_patients["in_budget_50"].sum()),
        "budget_25_patients": int(train_patients["in_budget_25"].sum())}
    public_counts["duplicates"] = {
        "waveform_hashes_shared_across_patients": int((dup_hashes > 1).sum()),
        "waveform_hashes_repeated_within_dataset": int((within_patient_dups > 1).sum()),
        "multi_patient_components": int((per_patient.groupby("component_id").size() > 1).sum())}
    summary = {
        "schema_version": 1, "dataset_manifest_sha256": sha256_file(data / "dataset_manifest.json"),
        "split_seed": SPLIT_SEED, "design": "two-stage stratified: 20% locked; 1/8 of remainder validation",
        "stratification": stratification, "unit": "patient_or_exact_duplicate_component",
        "sklearn_version": sklearn.__version__,
        "rounding": "sklearn train_test_split: test count = ceil(test_size * n)",
        "representative_rule": f"min sha256('{REP_SALT}|Patient_id|ecg_row_record'); tie: raw reference",
        "label_budget_rule": f"within 4-bit OMIxSTEMI cell-membership strata, sort sha256('{BUDGET_SALT}'+component_id), keep floor(f*n)",
        "file_sha256": hashes, "public_safe_counts": public_counts,
        "source_identity": source_identity(),
    }
    write_json(data / "split_summary.json", summary)
    return summary
