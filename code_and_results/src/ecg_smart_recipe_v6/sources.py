




from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ecg_smart_attenuation_v5 import sources as S5
from ecg_smart_attenuation_v5.core import (FOLDS, HALVES, REPEATS, REPO, S3, IntegrityError, array_digest, digest,
                                           filehash, read)
from ecg_smart_attenuation_v5.fitting import v3_params_digest

CONFIG = REPO / "configs/smart_recipe_shrinkage_v6.json"
CONFIG_SHA256 = "571784e17b68e5de3de19e459be9ca9d99a27de59a00c47e331c5d35c8cc3a70"
MASTER = REPO / "docs/superpowers/plans/2026-11-29-claude-smart-recipe-shrinkage-v6.md"
MASTER_SHA256 = "55cdc1ee1ae3e851fd56e16b9487d58f77fc8fdacb8659012b4ef1be7c69ffb9"
ROOT = REPO / "artifacts/smart_recipe_shrinkage/v6"
TRACKED = REPO / "docs/results/smart_recipe_shrinkage_v6"
V3_ROOT = REPO / "artifacts/smart_capacity_alignment/v3"
V4_ROOT = REPO / "artifacts/smart_validation/v4"
V5_ROOT = REPO / "artifacts/smart_interaction_attenuation/v5"
FIXED_RECIPE = {"kind": "ebm", "k": 50, "bins": 16, "max_bins": 128, "reg_lambda": 1.0}
RAW_KEYS = ("RAW/alpha_0p0", "RAW/alpha_0p25", "RAW/alpha_0p5", "RAW/alpha_0p75", "COMMON/alpha_1p0")
ALPHA_OF = {"RAW/alpha_0p0": 0.0, "RAW/alpha_0p25": 0.25, "RAW/alpha_0p5": 0.5, "RAW/alpha_0p75": 0.75,
            "COMMON/alpha_1p0": 1.0}
EXACT_FULL = ("full/r2028/f0", "full/r2028/f3", "full/r2028/f4")
V5_PROFILE_FULL = ("full/r2028/f0", "full/r2028/f3")


def load_config() -> dict:
    if filehash(CONFIG) != CONFIG_SHA256:
        raise IntegrityError("v6 configuration bytes differ from the handoff hash")
    if filehash(MASTER) != MASTER_SHA256:
        raise IntegrityError("v6 master bytes differ from the handoff hash")
    cfg = read(CONFIG)
    if cfg["study_id"] != "smart_recipe_shrinkage_v6" or cfg["data"]["external_scoring"] is not False:
        raise IntegrityError("unexpected v6 configuration identity")
    return cfg


def parent_ids():
    return ([f"full/r{r}/f{f}" for r in REPEATS for f in FOLDS] +
            [f"half/r{r}/f{f}/h{h}" for r in REPEATS for f in FOLDS for h in HALVES])


def require_fixed(recipe: dict, where: str):


    r = {k: recipe.get(k) for k in FIXED_RECIPE}
    if r != FIXED_RECIPE or float(recipe.get("reg_lambda")) != 1.0 or int(recipe.get("max_bins")) != 128:
        raise IntegrityError(f"{where}: recipe {recipe} is not the fixed k50/bins16/max_bins128/lambda1 target")
    return True


class V5Index:


    def __init__(self, touched):
        self.idx = read(V5_ROOT / "ARTIFACT_INDEX.json")
        f2 = read(V5_ROOT / "freezes/F2.json")
        if f2["artifact_index_sha256"] != filehash(V5_ROOT / "ARTIFACT_INDEX.json"):
            raise IntegrityError("v5 F2 does not bind its artifact index")
        self.f2_sha256 = filehash(V5_ROOT / "freezes/F2.json")
        self.f0_sha256 = filehash(V5_ROOT / "freezes/F0.json")
        self.by = {e["path"]: e["sha256"] for e in self.idx["artifacts"]}
        self.touched = touched

    def check(self, rel: str) -> str:
        h = self.touched.hash(V5_ROOT / rel)
        if self.by.get(rel) != h:
            raise IntegrityError(f"v5 payload {rel} not in sealed index or changed")
        return h


def expected_signature(intake, settings, repeat, rows) -> dict:

    from ecg_smart_validation_v4 import final as V4F
    rows = np.sort(np.asarray(rows, dtype=np.int64))
    fs = intake.fs
    X, y = S3.matrix(intake.ds, fs, rows), intake.ds.labels(rows)
    s = S3.seed(repeat, rows, "learner")
    _, params, _ = V4F.build(settings, fs, FIXED_RECIPE, s)
    bags = S3.grouped_bags(y, intake.ds.groups_of(rows), repeat, rows)
    return {"rows_digest": array_digest(rows), "labels_digest": array_digest(y.astype(np.int8)),
            "groups_digest": array_digest(intake.ds.groups_of(rows)), "feature_digest": fs.digest,
            "matrix_digest": array_digest(X), "seed": s,
            "bag_seeds": [S3.seed(repeat, rows, "bag", b) for b in range(bags.shape[1])],
            "bags_digest": array_digest(bags), "params_digest_v3_style": v3_params_digest(params),
            "params_digest_v4_style": digest(json.loads(json.dumps({k: v for k, v in params.items()
                                                                     if k != "random_state"},
                                                                    default=S3._json_default))),
            "integer_interactions": int(params["interactions"]), "max_interaction_bins":
                int(params["max_interaction_bins"]), "max_bins": int(params["max_bins"]),
            "reg_lambda": float(params["reg_lambda"])}


def signature_match(sig: dict, trace: dict) -> dict:
    out = {}
    for k in ("rows_digest", "labels_digest", "groups_digest", "feature_digest", "matrix_digest", "seed",
              "bag_seeds", "bags_digest"):
        out[k] = trace.get(k) == sig[k]
    out["params_digest"] = trace.get("params_digest") in (sig["params_digest_v3_style"], sig["params_digest_v4_style"])
    return out


def resolve(intake, settings, touched) -> tuple[list, list]:

    v5 = V5Index(touched)
    v5inv = {json.loads(x)["parent_id"]: json.loads(x) for x in
             (V5_ROOT / "intake/source_parent_inventory.jsonl").read_text().splitlines()}
    rows, blocked = [], []
    for pid in parent_ids():
        fam, r, f = pid.split("/")[0], int(pid.split("/")[1][1:]), int(pid.split("/")[2][1:])
        h = int(pid.split("/")[3][1:]) if fam == "half" else None
        try:
            mem = intake.membership_receipt(pid)
            sets = intake.parent_sets(pid)
            base = {"parent_id": pid, "lane": fam, "repeat": r, "fold": f, "half": h,
                    "fixed_recipe": FIXED_RECIPE, "membership": {k: mem[k] for k in (
                        "train_rows_digest", "train_groups_digest", "train_labels_digest", "train_matrix_digest",
                        "eval_rows_digest", "n_train", "train_events", "n_eval", "eval_events")},
                    "cal_membership": mem["cal"]}
            if fam == "half" or pid in V5_PROFILE_FULL:
                if fam == "half":
                    rec = S5.half_parent(intake, r, f, h, touched)
                    src_trace = rec["_traces"]
                    final_trace = [t for t in read(REPO / rec["fits_path"]) if t.get("role") == "final"][0]
                else:
                    rec = _v3_fixed_parent(intake, r, f, touched)
                    final_trace = rec["_final_trace"]
                require_fixed(rec["recipe"], pid)
                inv = v5inv[pid]
                if inv["model_sha256"] != rec["model_sha256"]:
                    raise IntegrityError("v5 parent model differs from the fixed-recipe source parent")
                require_fixed(inv["recipe"], f"{pid} v5 inventory")
                pdir = f"private/parents/{pid}"
                v5files = {n: v5.check(f"{pdir}/{n}") for n in (
                    "parent_freeze.json", "profile_predictions.parquet", "eval_labels.parquet",
                    "evaluation_receipt.json", "component_oof.parquet", "oof_labels.parquet", "eval_components.parquet")}
                clones = {}
                for j in range(3):
                    cp = f"private/clones/{pid}/c{j}/completion.json"
                    comp = read(V5_ROOT / cp)
                    v5.check(cp)
                    ad = f"private/clones/{pid}/c{j}/{comp['attempt']}"
                    for fn in comp["files"]:
                        v5.check(f"{ad}/{fn}")
                    b = read(V5_ROOT / ad / "bridge.json")
                    require_fixed(comp["identity"]["recipe"], f"{pid} v5 clone c{j}")
                    if not (b["bridge_pass"] and b["trace_ok"]):
                        raise IntegrityError(f"{pid} v5 clone c{j} bridge not passed")
                    clones[f"c{j}"] = {"completion": cp, "completion_sha256": filehash(V5_ROOT / cp),
                                       "raw_oof_bridge_max_abs": b["raw_oof_bridge_max_abs"]}
                fz = read(V5_ROOT / pdir / "parent_freeze.json")
                if sorted(set(RAW_KEYS) - set(fz["profiles"])):
                    raise IntegrityError("v5 freeze lacks RAW profiles")
                sig = expected_signature(intake, settings, r, sets["rows"])
                sm = signature_match(sig, final_trace)
                if not all(sm.values()):
                    raise IntegrityError(f"{pid}: reused parent fitting signature differs {sm}")
                rows.append({**base, "category": "reuse_parent_reuse_v5_clones_and_profiles",
                             "source_campaign": rec["source_campaign"], "source_completion": rec["completion_path"],
                             "source_completion_sha256": rec["completion_sha256"], "model_path": rec["model_path"],
                             "model_sha256": rec["model_sha256"], "parent_signature_match": sm,
                             "v5_parent_dir": pdir, "v5_files": v5files, "v5_clones": clones,
                             "v5_F2_sha256": v5.f2_sha256, "v5_F0_sha256": v5.f0_sha256,
                             "new_ebm_identities": [], "new_sigmoid_identities": 0, "profile_source": "v5"})
            elif pid in EXACT_FULL:
                rec = _v3_fixed_parent(intake, r, f, touched)
                sig = expected_signature(intake, settings, r, sets["rows"])
                sm = signature_match(sig, rec["_final_trace"])
                if not all(sm.values()):
                    raise IntegrityError(f"{pid}: reused parent fitting signature differs {sm}")
                rows.append({**base, "category": "reuse_parent_new_clones_new_profiles",
                             "source_campaign": "smart_capacity_alignment_v3", "source_completion":
                             rec["completion_path"], "source_completion_sha256": rec["completion_sha256"],
                             "model_path": rec["model_path"], "model_sha256": rec["model_sha256"],
                             "parent_signature_match": sm, "historical_oof_path": rec["oof_path"],
                             "historical_oof_sha256": rec["oof_sha256"], "historical_fits_path": rec["fits_path"],
                             "new_ebm_identities": [f"{pid}/calibration/c{j}" for j in range(3)],
                             "new_sigmoid_identities": 20, "profile_source": "v6_new"})
            else:
                rows.append({**base, "category": "new_parent_new_clones_new_profiles", "source_campaign": None,
                             "model_path": None, "model_sha256": None,
                             "new_ebm_identities": [f"{pid}/parent"] + [f"{pid}/calibration/c{j}" for j in range(3)],
                             "new_sigmoid_identities": 20, "profile_source": "v6_new",
                             "expected_new_parent_signature": expected_signature(intake, settings, r, sets["rows"])})
        except Exception as exc:
            blocked.append({"parent_id": pid, "status": "blocked_integrity", "block_reason": repr(exc)})
    return rows, blocked


def _v3_fixed_parent(intake, r, f, touched) -> dict:

    comp_p = V3_ROOT / f"cells/r{r}/f{f}/NAT_F_K50_B16/completion.json"
    touched.hash(comp_p)
    comp = read(comp_p)
    att = comp_p.parent / comp["attempt"]
    S5._check_files(att, comp["files"], S5.V3_CELL_FILES, touched, S5.rel(att))
    res = read(att / "result.json")
    if res["identity"] != comp["identity"]:
        raise IntegrityError("v3 result identity")
    recipe = {"kind": "ebm", "k": int(res["spec"]["k"]), "bins": int(res["spec"]["interaction_bins"]),
              "max_bins": int(res["selected_params"]["max_bins"]),
              "reg_lambda": float(res["selected_params"]["reg_lambda"])}
    require_fixed(recipe, f"v3 r{r} f{f} NAT_F_K50_B16")
    s = intake.parent_sets(f"full/r{r}/f{f}")
    if comp["identity"]["train"] != array_digest(s["rows"]) or comp["identity"]["eval"] != array_digest(s["eval"]):
        raise IntegrityError("v3 parent partition digests")
    fits = read(att / "fits.json")
    roles = {t["kind"]: t for t in fits if t["kind"] in ("cal_0", "cal_1", "cal_2", "final")}
    if sorted(roles) != ["cal_0", "cal_1", "cal_2", "final"]:
        raise IntegrityError("v3 parent trace roles")
    return {"source_campaign": "smart_capacity_alignment_v3", "recipe": recipe, "completion_path": S5.rel(comp_p),
            "completion_sha256": filehash(comp_p), "model_path": S5.rel(att / "model.joblib"),
            "model_sha256": comp["files"]["model.joblib"], "oof_path": S5.rel(att / "calibration_oof.parquet"),
            "oof_sha256": comp["files"]["calibration_oof.parquet"], "fits_path": S5.rel(att / "fits.json"),
            "predictions_path": S5.rel(att / "predictions.parquet"),
            "_traces": {k: roles[k] for k in ("cal_0", "cal_1", "cal_2")}, "_final_trace": roles["final"]}


def controls(intake, touched) -> tuple[list, list]:


    out, blocked = [], []
    for r in REPEATS:
        for f in FOLDS:
            for arm, fn in (("ADD_F", lambda r=r, f=f: S5.v3_control(intake, "ADD_F", r, f, touched)),
                            ("HGB4_F", lambda r=r, f=f: S5.v1_hgb4(intake, r, f, touched))):
                try:
                    rec, df = fn()
                    out.append({**rec, "status": "authenticated", "n_eval": int(len(df))})
                except Exception as exc:
                    blocked.append({"context": f"full/r{r}/f{f}", "arm": arm, "block_reason": repr(exc)})
            for h in HALVES:
                for arm in ("ADD_F", "HGB4_F"):
                    try:
                        rec, df = S5.v4_half_control(intake, arm, r, f, h, touched)
                        out.append({**rec, "status": "authenticated", "n_eval": int(len(df))})
                    except Exception as exc:
                        blocked.append({"context": f"half/r{r}/f{f}/h{h}", "arm": arm, "block_reason": repr(exc)})
    return out, blocked
