






from __future__ import annotations

import fcntl
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ecg_public_selection_v8 import common as C
from ecg_smart_interactions.estimators import apply_sigmoid
from ecg_smart_nested_v7 import selectors as SEL
from ecg_smart_reciprocal.metrics import bce, design_threshold

from . import inputs as I
from . import solver as S

REPO = C.REPO
ORIG = REPO / "artifacts/public_selection/v8"
ROOT = REPO / "artifacts/public_selection/v8_diabetes_numerical_sensitivity_a2"
TRACKED = REPO / "docs/results/public_selection_v8_diabetes_a2"
CONFIG = REPO / "configs/public_selection_v8_diabetes_a2.json"
CONFIG_SHA256 = "f498df30ceb828c3b75874c2cc3e9afff3f5cdf436b140121c3cd41f11f0b3ef"
MASTER = REPO / "docs/superpowers/plans/2026-12-03-claude-diabetes-calibration-sensitivity-a2.md"
MASTER_SHA256 = "76670c567c217fae44e66ddd171b805f0c75cb287eeaf6f979ed96450dbab404"
PRODUCER_SOURCES = ["src/ecg_public_selection_v8_diabetes_a2/__init__.py", "src/ecg_public_selection_v8_diabetes_a2/solver.py",
                    "src/ecg_public_selection_v8_diabetes_a2/inputs.py", "src/ecg_public_selection_v8_diabetes_a2/runner.py",
                    "scripts/public_selection_v8_diabetes_a2.py", "tests/test_public_selection_v8_diabetes_a2.py",
                    "src/ecg_public_selection_v8/common.py", "src/ecg_smart_interactions/estimators.py",
                    "src/ecg_smart_nested_v7/selectors.py", "src/ecg_smart_nested_v7/common.py",
                    "src/ecg_smart_reciprocal/metrics.py"]
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMEXPR_NUM_THREADS")
WORKERS = 2
SCHEMA = pa.schema([("row_key", pa.string()), ("raw", pa.float64()), ("calibrated", pa.float64()),
                    ("policy_positive", pa.bool_())])


class A2Error(RuntimeError):
    pass


def flat(s: str) -> str:
    return s.replace("/", "__")


def jwrite(path: Path, obj, mode=None):
    return C.write(path, obj, mode)


def runtime() -> dict:
    import scipy
    import sklearn
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "pandas": pd.__version__, "pyarrow": pa.__version__, "sklearn": sklearn.__version__,
            "platform": platform.platform(), "threads": {k: os.environ.get(k) for k in THREAD_ENV}}


def ack() -> dict:
    return C.read(ROOT / "acknowledgment.json")


def check_clock(cleanup_ok=False):
    a = ack()
    now = time.time()
    if now >= a["deadline_epoch"]:
        raise A2Error("A2 hard deadline passed")
    if not cleanup_ok and now >= a["cleanup_start_epoch"]:
        raise A2Error("inside the 15-minute cleanup reserve: no new optimization or export work")


class OwnerLock:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.fh = None

    def acquire(self, info: dict):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(self.path, "a+")
        try:
            fcntl.flock(self.fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise A2Error("another A2 coordinator holds the owner lock") from exc
        self.fh.seek(0); self.fh.truncate(); self.fh.write(json.dumps(info)); self.fh.flush()
        return self

    def release(self):
        if self.fh:
            fcntl.flock(self.fh, fcntl.LOCK_UN); self.fh.close(); self.fh = None



def source_hashes() -> dict:
    return {p: C.filehash(REPO / p) for p in PRODUCER_SOURCES}


def inventory(intake: I.Intake) -> dict:
    rows, held = [], {}
    for ctx in intake.contexts():
        ci = I.context_inputs(intake, ORIG, ctx)
        for k, v in sorted(ci["ids"].items()):
            rows.append({"key": k, "ctx": ctx, "kind": v["kind"], "n": int(v["y"].size), "n1": int(v["y"].sum()),
                         "raw_digest": v["raw_digest"], "y_digest": v["y_digest"], "rows_digest": v["rows_digest"],
                         "sigmoid_path": v["sigmoid_path"], "sigmoid_sha256": v["sigmoid_sha256"],
                         "a0": v["a0"], "b0": v["b0"]})
        for p in ci["held_provenance"]:
            held[p["path"]] = p["sha256"]
    return {"identities": rows, "held_files": held}


def freeze(test_receipt: dict) -> dict:
    p = ROOT / "freeze/A2_FREEZE.json"
    if p.exists():
        raise A2Error("A2 implementation freeze already exists (immutable)")
    if C.filehash(CONFIG) != CONFIG_SHA256 or C.filehash(MASTER) != MASTER_SHA256:
        raise A2Error("A2 config/master bytes differ from the assignment hashes")
    cfg = C.read(CONFIG)
    for rel, h in cfg["source_sha256"].items():
        if C.filehash(REPO / rel) != h:
            raise A2Error(f"source hash mismatch {rel}")
    if test_receipt.get("exit_code") != 0:
        raise A2Error("synthetic tests did not pass; refusing to freeze")
    intake = I.Intake(ORIG, {"cohort": cfg["source_sha256"]["artifacts/public_selection/v8/intake/diabetes/private/cohort.parquet"],
                             "memberships": cfg["source_sha256"]["artifacts/public_selection/v8/intake/diabetes/private/memberships.parquet"]})
    inv = inventory(intake)
    kinds = pd.Series([r["kind"] for r in inv["identities"]]).value_counts().to_dict()
    exp = cfg["scope"]
    want = {"legacy": exp["legacy_calibrators"], "nest": exp["nested_calibrators"], "final": exp["final_alpha_calibrators"],
            "add": exp["additive_calibrators"], "hgb": exp["hgb_calibrators"]}
    if len(inv["identities"]) != exp["calibration_identities"] or kinds != want:
        raise A2Error(f"inventory counts differ from scope: {len(inv['identities'])} {kinds}")
    if len(inv["held_files"]) != exp["training_held_files"]:
        raise A2Error(f"held-file count {len(inv['held_files'])} != {exp['training_held_files']}")
    jwrite(ROOT / "freeze/input_inventory.json", inv, mode=0o444)
    body = {"kind": "v8_diabetes_a2_implementation_freeze", "utc": C.utc(),
            "config": {"path": C.rel(CONFIG), "sha256": CONFIG_SHA256},
            "master": {"path": C.rel(MASTER), "sha256": MASTER_SHA256},
            "acknowledgment_sha256": C.filehash(ROOT / "acknowledgment.json"),
            "config_source_hashes_verified": cfg["source_sha256"], "producer_sources": source_hashes(),
            "runtime": runtime(), "workers": WORKERS,
            "solver": {"target": S.TARGET, "original_gate": S.ORIGINAL_GATE, "max_iter": S.MAX_ITER,
                       "max_trials": S.MAX_TRIALS, "c1": S.C1, "factor": S.FACTOR, "slack_eps_mult": S.SLACK_EPS_MULT,
                       "clip": S.CLIP, "scale_threshold": S.SCALE_THRESHOLD},
            "synthetic_tests": test_receipt,
            "inventory": {"path": C.rel(ROOT / "freeze/input_inventory.json"),
                          "sha256": C.filehash(ROOT / "freeze/input_inventory.json"),
                          "identities": len(inv["identities"]), "by_kind": kinds, "held_files": len(inv["held_files"])},
            "intake": {"cohort_sha256": intake.cohort_sha256, "memberships_sha256": intake.memberships_sha256}}
    jwrite(p, body, mode=0o444)
    return body


def load_freeze() -> dict:
    fz = C.read(ROOT / "freeze/A2_FREEZE.json")
    now = source_hashes()
    amend = ROOT / "freeze/amendments.json"
    allowed = C.read(amend)["current_sources"] if amend.exists() else fz["producer_sources"]
    if now != allowed:
        raise A2Error(f"producer sources differ from the freeze/amendment: "
                      f"{sorted(k for k in now if now[k] != allowed.get(k))}")
    return fz



def solve_identity(odir: Path, ident: dict, meta: dict) -> dict:


    odir = Path(odir)
    rp = odir / f"{flat(ident['key'])}.json"
    lp = odir / "attempts" / f"{flat(ident['key'])}.jsonl"
    if rp.exists():
        r = C.read(rp)
        if (r["input"]["raw_digest"], r["input"]["y_digest"]) != (ident["raw_digest"], ident["y_digest"]):
            raise A2Error(f"receipt input mismatch {ident['key']}")
        return r
    lp.parent.mkdir(parents=True, exist_ok=True)
    prior = [json.loads(x) for x in lp.read_text().splitlines()] if lp.exists() else []
    starts = sum(e["event"] == "start" for e in prior) + 1
    with open(lp, "a") as f:
        f.write(json.dumps({"event": "start", "n": starts, "utc": C.utc(), "pid": os.getpid()}) + "\n")
    out = S.solve(ident["raw"], ident["y"], ident["a0"], ident["b0"])
    rec = {"key": ident["key"], "ctx": ident["ctx"], "kind": ident["kind"],
           "fold": ident.get("fold"), "profile": ident.get("profile"),
           "input": {"raw_digest": ident["raw_digest"], "y_digest": ident["y_digest"], "rows_digest": ident["rows_digest"],
                     "sigmoid_path": ident["sigmoid_path"], "sigmoid_sha256": ident["sigmoid_sha256"]},
           "original": {"a_": ident["a0"], "b_": ident["b0"]},
           "a2": {"a_": out["final"]["a_"], "b_": out["final"]["b_"]},
           "coefficient_digest": C.digest({"a_": out["final"]["a_"], "b_": out["final"]["b_"]}),
           "solve": out, "meta": meta, "attempts": {"starts": starts, "interrupted": starts - 1},
           "pid": os.getpid(), "utc": C.utc()}
    jwrite(rp, rec)
    with open(lp, "a") as f:
        f.write(json.dumps({"event": "finish", "n": starts, "termination": out["termination"], "utc": C.utc()}) + "\n")
    return rec


def _summ(r):
    s = r["solve"]
    return {"key": r["key"], "kind": r["kind"], "termination": s["termination"], "iterations": s["iterations"],
            "trials": s["line_search_trials"], "initial_gradient_inf": s["initial"]["gradient_inf"],
            "final_gradient_inf": s["final"]["gradient_inf"], "a0": r["original"]["a_"], "b0": r["original"]["b_"],
            "a_": r["a2"]["a_"], "b_": r["a2"]["b_"], "initial_objective": s["initial"]["objective"],
            "final_objective": s["final"]["objective"], "n": s["n"], "scale": s["scale"],
            "starts": r["attempts"]["starts"]}


def optimize_context(ctx: str) -> dict:

    check_clock()
    fz = load_freeze()
    intake = I.Intake(ORIG, {"cohort": fz["intake"]["cohort_sha256"], "memberships": fz["intake"]["memberships_sha256"]})
    ci = I.context_inputs(intake, ORIG, ctx)
    inv = {r["key"]: r for r in C.read(ROOT / "freeze/input_inventory.json")["identities"] if r["ctx"] == ctx}
    if set(inv) != set(ci["ids"]):
        raise A2Error(f"{ctx}: identities differ from frozen inventory")
    for k, v in ci["ids"].items():
        f = inv[k]
        if (f["raw_digest"], f["y_digest"], f["rows_digest"], f["sigmoid_sha256"], f["a0"], f["b0"]) != \
                (v["raw_digest"], v["y_digest"], v["rows_digest"], v["sigmoid_sha256"], v["a0"], v["b0"]):
            raise A2Error(f"{k}: input differs from frozen inventory")
    meta = {"freeze_sha256": C.filehash(ROOT / "freeze/A2_FREEZE.json"), "solver_sha256": C.filehash(Path(S.__file__))}
    odir = ROOT / "optim" / flat(ctx)
    recs = [solve_identity(odir, v, meta) for k, v in sorted(ci["ids"].items())]
    out = {"ctx": ctx, "n": len(recs), "terminations": pd.Series([r["solve"]["termination"] for r in recs]).value_counts().to_dict(),
           "identities": [_summ(r) for r in recs], "utc": C.utc()}
    jwrite(odir / "context_optimization.json", out)
    return {"ctx": ctx, "n": len(recs), "terminations": out["terminations"]}



def select_all(grids: dict, src: dict) -> dict:


    out = {}
    for s in C.SELECTORS:
        g = C.SELECTOR_GRID[s]
        recs = [{"grid": g, "alpha": a, "held_fold": j, "loss": float(grids[g][a][j]), "source_digest": src[g]}
                for a in C.ALPHAS for j in range(3)]
        L = SEL.grid_table(recs, g, src[g])
        r = SEL.RULES[C.SELECTOR_RULE[s]](L)
        out[s] = {**r, "grid": g, "grid_source_digest": src[g], "selected_profile": C.KEY_OF_ALPHA[r["selected_alpha"]]}
    return out


def jsonable(x):
    return json.loads(json.dumps(x, default=C._default))


def _cal(a, b):
    return {"a_": float(a), "b_": float(b)}


def training_context(ctx: str, intake: I.Intake) -> dict:
    ci = I.context_inputs(intake, ORIG, ctx)
    fz = ci["freeze"]
    odir = ROOT / "optim" / flat(ctx)
    rec = {k: C.read(odir / f"{flat(k)}.json") for k in ci["ids"]}
    failed = sorted(k for k, r in rec.items() if r["solve"]["termination"] != "TARGET_REACHED")
    P = ci["P"]
    yP = intake.y[P]
    pos = {int(r): i for i, r in enumerate(P)}
    zb, Ir = ci["main"].z_base.to_numpy(np.float64), ci["main"].I_raw.to_numpy(np.float64)
    orig_cal = {k: _cal(r["original"]["a_"], r["original"]["b_"]) for k, r in rec.items()}
    new_cal = {k: _cal(r["a2"]["a_"], r["a2"]["b_"]) for k, r in rec.items()}
    src = {g: C.digest({"grid": g, "ctx": ctx, "oof": C.float_digest(ci["main"][["z_base", "I_raw"]].to_numpy()),
                        "y": C.digest([int(v) for v in yP])}) for g in C.GRIDS}
    checks = {"grid_source_digests_reproduced": src == fz["grid_source_digests"]}
    go = {g: {a: [None] * 3 for a in C.ALPHAS} for g in C.GRIDS}
    gn = {g: {a: [None] * 3 for a in C.ALPHAS} for g in C.GRIDS}
    for j in range(3):
        iv = np.array([pos[int(r)] for r in ci["V"][j]])
        yV = yP[iv]
        for a, pk in zip(C.ALPHAS, C.PROFILE_KEYS):
            pV = I.profile_raw(zb[iv], Ir[iv], a)
            go["RAW_BCE"][a][j] = gn["RAW_BCE"][a][j] = bce(yV, pV)[0]
            for g, t in (("LEGACY_CAL", "legacy"), ("NEST_CAL", "nest")):
                k = f"{ctx}/sig/{t}/c{j}/{pk}"
                go[g][a][j] = bce(yV, apply_sigmoid(orig_cal[k], pV)[0])[0]
                gn[g][a][j] = bce(yV, apply_sigmoid(new_cal[k], pV)[0])[0]
    fg = {g: {C.ALPHA_OF[pk]: v for pk, v in L.items()} for g, L in fz["grids"].items()}
    diff_orig = max(abs(go[g][a][j] - fg[g][a][j]) for g in C.GRIDS for a in C.ALPHAS for j in range(3))
    checks["raw_grid_exactly_unchanged"] = all(gn["RAW_BCE"][a][j] == fg["RAW_BCE"][a][j] for a in C.ALPHAS for j in range(3))
    checks["original_grids_reproduced_max_abs"] = diff_orig
    checks["original_grids_reproduced"] = diff_orig <= C.TOL["training_grid_loss_recomputation_atol"]
    a2src = dict(src)
    for g, t in (("LEGACY_CAL", "legacy"), ("NEST_CAL", "nest")):
        a2src[g] = C.digest({"original_source": src[g], "a2_calibrators": {k: new_cal[k] for k in sorted(new_cal)
                                                                           if f"/sig/{t}/" in k}})
    sel_o = select_all(go, src)
    checks["original_selectors_reproduced"] = jsonable(sel_o) == fz["selectors"]
    sel_n = select_all(gn, a2src)
    checks["raw_selector_unchanged"] = sel_n["RAW_BCE_MIN"]["selected_alpha"] == sel_o["RAW_BCE_MIN"]["selected_alpha"] \
        == C.ALPHA_OF[fz["selectors"]["RAW_BCE_MIN"]["selected_profile"]]

    prof = {}
    raw_train = {pk: I.profile_raw(zb, Ir, C.ALPHA_OF[pk]) for pk in C.PROFILE_KEYS}
    keys = {pk: f"{ctx}/sig/final/{pk}" for pk in C.PROFILE_KEYS}
    from scipy.special import expit
    raw_train["ADD_FIXED"] = expit(ci["add"].z_base.to_numpy(np.float64)); keys["ADD_FIXED"] = f"{ctx}/sig/add/final"
    for c, t in ci["hgb"].items():
        raw_train[f"HGB_cand{c}"] = t.p.to_numpy(np.float64); keys[f"HGB_cand{c}"] = f"{ctx}/sig/hgb/cand{c}/final"
    fth = dict(fz["thresholds"]); fth["ADD_FIXED"] = fz["additive"]["threshold"]
    for c in fz["hgb"]["distinct"]:
        fth[f"HGB_cand{c}"] = fz["hgb"]["finals"][str(c)]["threshold"]
    thr_repro = True
    for pid, raw in raw_train.items():
        k = keys[pid]
        co, _ = apply_sigmoid(orig_cal[k], raw)
        cut_o, _, _ = design_threshold(yP, co, 0.9)
        thr_repro &= repr(cut_o) == fth[pid]["cutoff_repr"]
        cn, _ = apply_sigmoid(new_cal[k], raw)
        cut_n, _, info = design_threshold(yP, cn, 0.9)
        prof[pid] = {"calibrator_key": k, "a2_calibrator": new_cal[k], "original_calibrator": orig_cal[k],
                     "a2_calibrator_digest": C.digest(new_cal[k]), "original_calibrator_digest": C.digest(orig_cal[k]),
                     "cutoff_repr": repr(cut_n), "threshold_info": info, "original_cutoff_repr": fth[pid]["cutoff_repr"],
                     "cutoff_changed": repr(cut_n) != fth[pid]["cutoff_repr"],
                     "train_calibrated_max_abs_change": float(np.max(np.abs(cn - co))),
                     "blocked": k in failed}
    checks["original_cutoffs_reproduced"] = bool(thr_repro)

    hsel = {"HGB4": fz["hgb"]["HGB4"]["selected_candidate"], "HGB4_BCE": fz["hgb"]["HGB4_BCE"]["selected_candidate"]}
    arms = {}
    for arm in C.PUBLIC_ARMS:
        if arm in C.SELECTORS:
            o, n = sel_o[arm]["selected_profile"], sel_n[arm]["selected_profile"]
            grid_keys = [k for k in failed if (C.SELECTOR_GRID[arm] == "LEGACY_CAL" and "/sig/legacy/" in k) or
                         (C.SELECTOR_GRID[arm] == "NEST_CAL" and "/sig/nest/" in k)]
        elif arm == "GLOBAL":
            o = n = "alpha_1p0"; grid_keys = []
        elif arm == "ADD_FIXED":
            o = n = "ADD_FIXED"; grid_keys = []
        else:
            o = n = f"HGB_cand{hsel[arm]}"; grid_keys = []
        blockers = grid_keys + ([prof[n]["calibrator_key"]] if prof[n]["blocked"] else [])
        arms[arm] = {"original_profile": o, "a2_profile": n, "selection_changed": o != n, "blocked_by": blockers}
    ok = all(v is True for k, v in checks.items() if not k.endswith("_max_abs"))
    return {"ctx": ctx, "status": ("complete" if not failed else "partial_numerical_failure") if ok else "reconstruction_failed",
            "failed_identities": failed, "checks": checks,
            "grids": {"a2": {g: {C.KEY_OF_ALPHA[a]: v for a, v in L.items()} for g, L in gn.items()},
                      "original_recomputed": {g: {C.KEY_OF_ALPHA[a]: v for a, v in L.items()} for g, L in go.items()},
                      "a2_source_digests": a2src},
            "selectors": {"a2": jsonable(sel_n), "original": fz["selectors"]},
            "selector_changes": {s: [sel_o[s]["selected_profile"], sel_n[s]["selected_profile"]] for s in C.SELECTORS
                                 if sel_o[s]["selected_profile"] != sel_n[s]["selected_profile"]},
            "profiles": prof, "arms": arms, "hgb_selection": {"HGB4": fz["hgb"]["HGB4"], "HGB4_BCE": fz["hgb"]["HGB4_BCE"],
                                                              "distinct": fz["hgb"]["distinct"]},
            "original_context_freeze": {"path": C.rel(ci["store"] / "context_freeze.json"), "sha256": ci["freeze_sha256"]},
            "coefficient_digests": {k: rec[k]["coefficient_digest"] for k in sorted(rec)},
            "optimizer_receipts": {k: C.filehash(odir / f"{flat(k)}.json") for k in sorted(rec)}}


def training_freeze(intake: I.Intake) -> dict:
    p = ROOT / "training_freeze.json"
    if p.exists():
        return {"sha256": C.filehash(p), "content": C.read(p)}
    ctxs = {}
    for ctx in intake.contexts():
        t = training_context(ctx, intake)
        jwrite(ROOT / "training" / f"{flat(ctx)}.json", t)
        ctxs[ctx] = t
    body = {"kind": "v8_diabetes_a2_training_selection_freeze", "utc": C.utc(),
            "a2_freeze_sha256": C.filehash(ROOT / "freeze/A2_FREEZE.json"),
            "statement": "Written before any saved evaluation raw profile was opened by A2. Training roles only.",
            "contexts": {c: {k: v for k, v in t.items() if k not in ("grids",)} | {"grids": t["grids"]}
                         for c, t in ctxs.items()}}
    jwrite(p, body, mode=0o444)
    return {"sha256": C.filehash(p), "content": C.read(p)}



def _orig_refs() -> pd.DataFrame:
    return pd.read_csv(ORIG / "recovery_a1/lanes/diabetes/exports/arm_references.csv", dtype=str)


def write_profile(path: Path, keys, raw, cal, cutoff_repr: str) -> dict:
    cut = float(cutoff_repr)
    if repr(cut) != cutoff_repr:
        raise A2Error("cutoff_repr is not round-trip safe")
    dec = np.asarray(cal, np.float64) >= cut
    tab = pa.table({"row_key": pa.array([str(k) for k in keys], pa.string()), "raw": pa.array(raw, pa.float64()),
                    "calibrated": pa.array(cal, pa.float64()), "policy_positive": pa.array(dec, pa.bool_())},
                   schema=SCHEMA)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    pq.write_table(tab, tmp)
    os.replace(tmp, path)
    back = pq.read_table(path)
    if back.schema != SCHEMA:
        raise A2Error("prediction schema differs after reread")
    b = back.to_pandas()
    bc = b.calibrated.to_numpy(np.float64)
    if not (list(b.row_key) == [str(k) for k in keys] and np.array_equal(b.raw.to_numpy(np.float64), raw)
            and np.array_equal(bc, cal) and np.array_equal(b.policy_positive.to_numpy(bool), bc >= float(cutoff_repr))
            and np.array_equal(b.policy_positive.to_numpy(bool), dec)):
        raise A2Error("prediction save/reread not exact")
    return {"sha256": C.filehash(path), "rows": int(len(b)), "positives_by_policy": int(dec.sum())}


def export_all(tfz: dict) -> dict:

    check_clock()
    tf = tfz["content"]
    orefs = _orig_refs()
    prof_rows, arm_rows = [], []
    for ctx, t in sorted(tf["contexts"].items()):
        st = I.store_of(ORIG, ctx)
        odir = ROOT / "exports" / flat(ctx)
        metas = {}
        for pid, pr in sorted(t["profiles"].items()):
            om = C.read(st / "predictions" / f"{pid}.json")
            op = REPO / om["path"]
            h0 = C.filehash(op)
            if h0 != om["sha256"]:
                raise A2Error(f"{ctx}/{pid}: original prediction file hash differs from its metadata")
            if pr["blocked"]:
                metas[pid] = {"profile_id": pid, "ctx": ctx, "status": "blocked_numerical", "blocked_by": pr["calibrator_key"]}
                prof_rows.append(metas[pid]); continue
            df = pd.read_parquet(op)
            if list(df.columns) != ["row_key", "raw", "calibrated", "policy_positive"]:
                raise A2Error(f"{ctx}/{pid}: unexpected original columns")
            keys = df.row_key.to_numpy(dtype=object)
            raw = df.raw.to_numpy(np.float64)
            if C.float_digest(raw) != om["raw_digest"] or C.ids_digest(keys) != om["row_order_digest"]:
                raise A2Error(f"{ctx}/{pid}: original raw/row-order digest mismatch")
            if pd.Index(keys).duplicated().any():
                raise A2Error(f"{ctx}/{pid}: duplicate row keys")
            cal, nclip = apply_sigmoid(pr["a2_calibrator"], raw)
            if not (np.isfinite(cal).all() and (cal >= 0).all() and (cal <= 1).all()):
                raise A2Error(f"{ctx}/{pid}: nonfinite or out-of-range calibrated probability")
            path = odir / f"{pid}.parquet"
            w = write_profile(path, keys, raw, cal, pr["cutoff_repr"])
            if C.filehash(op) != h0:
                raise A2Error(f"{ctx}/{pid}: original prediction file changed during export")
            ocal = df.calibrated.to_numpy(np.float64)
            dcal = np.abs(cal - ocal)
            m = {"profile_id": pid, "ctx": ctx, "status": "complete", "path": C.rel(path), "sha256": w["sha256"],
                 "rows": w["rows"], "row_order_digest": om["row_order_digest"], "raw_digest": C.float_digest(raw),
                 "calibrated_digest": C.float_digest(cal), "cutoff_repr": pr["cutoff_repr"],
                 "positives_by_policy": w["positives_by_policy"], "logit_clipped": nclip,
                 "a2_calibrator": pr["a2_calibrator"], "a2_calibrator_digest": pr["a2_calibrator_digest"],
                 "original_prediction_path": om["path"], "original_prediction_sha256": om["sha256"],
                 "original_calibrated_digest": om["calibrated_digest"], "original_cutoff_repr": om["cutoff_repr"],
                 "original_calibrator_digest": om["calibrator_digest"],
                 "label_free_comparison": {"calibrated_max_abs_change": float(dcal.max()),
                                           "calibrated_median_abs_change": float(np.median(dcal)),
                                           "calibrated_identical": bool(np.array_equal(cal, ocal)),
                                           "cutoff_changed": pr["cutoff_repr"] != om["cutoff_repr"],
                                           "policy_decisions_changed": int((((cal >= float(pr["cutoff_repr"])))
                                                                            != df.policy_positive.to_numpy(bool)).sum())},
                 "training_freeze_sha256": tfz["sha256"]}
            jwrite(odir / f"{pid}.json", m)
            metas[pid] = m
            prof_rows.append({k: v for k, v in m.items() if k not in ("a2_calibrator", "label_free_comparison")}
                             | {f"cmp_{k}": v for k, v in m["label_free_comparison"].items()})
        o = orefs[orefs.context_id == ctx].set_index("arm")
        for arm in C.PUBLIC_ARMS:
            a = t["arms"][arm]
            if o.loc[arm, "profile_key"] != a["original_profile"]:
                raise A2Error(f"{ctx}/{arm}: original arm reference disagrees with original selection")
            m = metas[a["a2_profile"]]
            base = {"dataset_id": "diabetes", "context_id": ctx, "arm": arm}
            if a["blocked_by"] or m.get("status") != "complete":
                arm_rows.append(base | {"status": "blocked_numerical", "profile_key": a["a2_profile"],
                                        "blocked_by": ";".join(a["blocked_by"])})
                continue
            prov = o.loc[arm, "provenance"]
            arm_rows.append(base | {"status": "complete", "profile_key": a["a2_profile"], "prediction_path": m["path"],
                                    "prediction_sha256": m["sha256"], "row_order_digest": m["row_order_digest"],
                                    "raw_digest": m["raw_digest"], "calibrated_digest": m["calibrated_digest"],
                                    "cutoff": m["cutoff_repr"], "selector_freeze_sha256": tfz["sha256"],
                                    "provenance": f"A2 calibration sensitivity: {prov}",
                                    "original_profile_key": a["original_profile"],
                                    "original_prediction_path": o.loc[arm, "prediction_path"],
                                    "original_prediction_sha256": o.loc[arm, "prediction_sha256"],
                                    "original_cutoff": o.loc[arm, "cutoff"], "selection_changed": a["selection_changed"],
                                    "a2_profile_meta_path": C.rel(ROOT / "exports" / flat(ctx) / f"{a['a2_profile']}.json"),
                                    "blocked_by": ""})
    pr_df, ar_df = pd.DataFrame(prof_rows), pd.DataFrame(arm_rows)
    (ROOT / "exports").mkdir(parents=True, exist_ok=True)
    pr_df.to_csv(ROOT / "exports/profile_references.csv", index=False)
    ar_df.to_csv(ROOT / "exports/arm_references.csv", index=False)
    summ = {"profiles": len(pr_df), "profiles_complete": int((pr_df.status == "complete").sum()),
            "arm_references": len(ar_df), "arm_references_complete": int((ar_df.status == "complete").sum()),
            "training_freeze_sha256": tfz["sha256"], "utc": C.utc()}
    jwrite(ROOT / "exports/export_summary.json", summ)
    return summ
