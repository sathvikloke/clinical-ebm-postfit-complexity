

from __future__ import annotations

import json

import numpy as np

from ecg_smart_attenuation_v5 import sources as S5
from ecg_smart_recipe_v6 import sources as S6

from .common import (ALPHA_OF, CONTROL_ARMS, PROFILE_KEYS, REPO, V5_ROOT, V6_F2_SHA256, V6_ROOT, IntegrityError,
                     array_digest, filehash, read)

Touched = S5.Touched


class V6Index:


    def __init__(self, touched):
        if filehash(V6_ROOT / "freezes/F2.json") != V6_F2_SHA256:
            raise IntegrityError("v6 F2 differs from the pinned hash")
        f2 = read(V6_ROOT / "freezes/F2.json")
        if f2["artifact_index_sha256"] != filehash(V6_ROOT / "ARTIFACT_INDEX.json"):
            raise IntegrityError("v6 F2 does not bind its artifact index")
        if f2.get("disposition") != "EXECUTION_READY_FOR_CODEX" or f2.get("external_access") is not False:
            raise IntegrityError("v6 F2 disposition")
        self.by = {e["path"]: e["sha256"] for e in read(V6_ROOT / "ARTIFACT_INDEX.json")["artifacts"]}
        self.touched = touched
        self.f0_sha256 = f2["f0_sha256"]

    def check(self, relpath: str) -> str:
        h = self.touched.hash(V6_ROOT / relpath)
        if self.by.get(relpath) != h:
            raise IntegrityError(f"v6 payload {relpath} not in sealed index or changed")
        return h


def _rel(p):
    return str(p.relative_to(REPO))


def registry(intake, touched) -> list:

    v6 = V6Index(touched)
    v5 = S6.V5Index(touched)
    v6.check("intake/source_manifest.jsonl")
    v6.check("intake/control_inventory.jsonl")
    man = {json.loads(x)["parent_id"]: json.loads(x) for x in
           (V6_ROOT / "intake/source_manifest.jsonl").read_text().splitlines()}
    ctl = {}
    for x in (V6_ROOT / "intake/control_inventory.jsonl").read_text().splitlines():
        c = json.loads(x)
        ctl[(c["context"], c["arm"])] = c
    out = []
    for pid in S6.parent_ids():
        row = man[pid]
        if row.get("status") == "blocked_integrity":
            raise IntegrityError(f"{pid} blocked in v6 manifest")
        sets = intake.parent_sets(pid)
        T, E = sets["rows"], sets["eval"]
        m = row["membership"]
        if array_digest(T) != m["train_rows_digest"] or array_digest(E) != m["eval_rows_digest"]:
            raise IntegrityError(f"{pid}: training/eval membership differs from the v6 manifest")
        if array_digest(intake.ds.groups_of(T)) != m["train_groups_digest"]:
            raise IntegrityError(f"{pid}: training group digest differs")
        if array_digest(intake.ds.labels(T).astype(np.int8)) != m["train_labels_digest"]:
            raise IntegrityError(f"{pid}: training label digest differs")
        for j, (tr, va) in enumerate(sets["cal"]):
            cm = row["cal_membership"][j]
            if array_digest(tr) != cm["fit_rows_digest"] or array_digest(va) != cm["held_rows_digest"]:
                raise IntegrityError(f"{pid}: calibration fold {j} differs from the v6 manifest")
        p = pid.split("/")
        other = np.array([], dtype=np.int64)
        if p[0] == "half":
            other = np.sort(intake.half(int(p[1][1:]), int(p[2][1:]), int(p[3][1:])).other)
        cdir = f"private/contexts/{pid}"
        fz_h = v6.check(f"{cdir}/scoring_freeze.json")
        pp_h = v6.check(f"{cdir}/profile_predictions.parquet")
        ev_h = v6.check(f"{cdir}/evaluation_receipt.json")
        if row["category"] == "reuse_parent_reuse_v5_clones_and_profiles":
            cpath = V5_ROOT / row["v5_parent_dir"] / "component_oof.parquet"
            ch = v5.check(f"{row['v5_parent_dir']}/component_oof.parquet")
            if ch != row["v5_files"]["component_oof.parquet"]:
                raise IntegrityError(f"{pid}: inherited v5 component table differs from the v6 manifest")
            csrc = "v5 parent component_oof (bound by v5 ARTIFACT_INDEX / F2 and v6 manifest)"
        else:
            cpath = V6_ROOT / cdir / "component_oof.parquet"
            ch = v6.check(f"{cdir}/component_oof.parquet")
            csrc = "v6 context component_oof (bound by v6 ARTIFACT_INDEX / F2)"
        fz = read(V6_ROOT / cdir / "scoring_freeze.json")
        ev = read(V6_ROOT / cdir / "evaluation_receipt.json")
        if ev["scoring_freeze_sha256"] != fz_h or ev["profile_predictions_sha256"] != pp_h:
            raise IntegrityError(f"{pid}: v6 evaluation receipt lineage")
        if fz["parent_id"] != pid or fz.get("outer_rows_used") is not False:
            raise IntegrityError(f"{pid}: scoring freeze identity")
        legacy, final = {}, {}
        for pk in PROFILE_KEYS:
            pr = fz["profiles"][pk]
            if float(pr["alpha"]) != ALPHA_OF[pk]:
                raise IntegrityError(f"{pid}: profile alpha {pk}")
            fb = [float(x) for x in pr["meta_fold_bce"]]
            if len(fb) != 3 or float(np.mean(fb)) != float(pr["mean_meta_bce"]):
                raise IntegrityError(f"{pid}: legacy meta-fold losses inconsistent with stored mean")
            for j in range(3):
                if float(pr["sigmoids"][f"meta{j}"]["held_bce"]) != fb[j]:
                    raise IntegrityError(f"{pid}: legacy meta{j} sigmoid receipt loss differs")
            legacy[pk] = fb
            fs = pr["sigmoids"]["final"]
            final[pk] = {"final_sigmoid_key": fs["key"], "final_sigmoid_attempt_id": fs["attempt_id"],
                         "final_calibrator": fs["calibrator"], "cutoff_repr": pr["cutoff_repr"],
                         "meta_calibrators": [pr["sigmoids"][f"meta{j}"]["calibrator"] for j in range(3)]}
        sel = fz["selector"]
        controls = {}
        for arm in CONTROL_ARMS:
            c = ctl[(pid, arm)]
            if c.get("status") != "authenticated" or c["eval_rows_digest"] != m["eval_rows_digest"]:
                raise IntegrityError(f"{pid} {arm}: control not authenticated for this outer fold")
            if touched.hash(REPO / c["predictions_path"]) != c["predictions_sha256"]:
                raise IntegrityError(f"{pid} {arm}: control prediction payload changed")
            controls[arm] = {k: c.get(k) for k in ("arm", "producer", "producer_arm", "predictions_path",
                                                   "predictions_sha256", "completion_path", "completion_sha256",
                                                   "model_sha256", "cutoff", "eval_rows_digest", "n_eval",
                                                   "train_rows_digest", "receipt_kind")}
        out.append({"context": pid, "lane": p[0], "repeat": int(p[1][1:]), "fold": int(p[2][1:]),
                    "half": int(p[3][1:]) if p[0] == "half" else None, "category": row["category"],
                    "n_train": int(len(T)), "n_eval": int(len(E)), "train_rows_digest": m["train_rows_digest"],
                    "eval_rows_digest": m["eval_rows_digest"], "other_half_rows_digest": array_digest(other),
                    "n_other_half": int(len(other)), "cal_membership": row["cal_membership"],
                    "component_path": _rel(cpath), "component_sha256": ch, "component_source": csrc,
                    "scoring_freeze_path": _rel(V6_ROOT / cdir / "scoring_freeze.json"), "scoring_freeze_sha256": fz_h,
                    "profile_predictions_path": _rel(V6_ROOT / cdir / "profile_predictions.parquet"),
                    "profile_predictions_sha256": pp_h, "evaluation_receipt_sha256": ev_h,
                    "legacy_grid": legacy, "legacy_selection": {"RAW_ADAPT_alpha": float(sel["RAW_ADAPT_alpha"]),
                                                                "RAW_1SE_BASELINE_alpha": float(
                                                                    sel["RAW_1SE_BASELINE_alpha"]),
                                                                "arms": fz["arms"]},
                    "final": final, "controls": controls, "parent_model_sha256": fz["parent_model_sha256"]})
    if len(out) != 45:
        raise IntegrityError("registry size")
    return out
