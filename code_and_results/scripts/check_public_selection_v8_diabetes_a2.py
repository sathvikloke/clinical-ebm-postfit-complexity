#!/usr/bin/env python









from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from scipy.special import expit, logit  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from ecg_public_selection_v8 import common as C  # noqa: E402
from ecg_smart_interactions.estimators import apply_sigmoid  # noqa: E402
from ecg_smart_nested_v7 import selectors as SEL  # noqa: E402
from ecg_smart_reciprocal.metrics import bce, design_threshold  # noqa: E402

O_REL = "artifacts/public_selection/v8"
A_REL = "artifacts/public_selection/v8_diabetes_numerical_sensitivity_a2"
SCHEMA = pa.schema([("row_key", pa.string()), ("raw", pa.float64()), ("calibrated", pa.float64()),
                    ("policy_positive", pa.bool_())])
ALPHA = {"alpha_0p0": 0.0, "alpha_0p25": 0.25, "alpha_0p5": 0.5, "alpha_0p75": 0.75, "alpha_1p0": 1.0}
PK = list(ALPHA)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def rd(p):
    return json.loads(Path(p).read_text())


class Check:
    def __init__(self, orig: Path, a2: Path, contexts=None, full=True):
        self.O, self.A, self.only, self.full = Path(orig), Path(a2), contexts, full
        self.fail = []
        self.read = {}

    def res(self, rel: str) -> Path:
        if rel.startswith(A_REL + "/"):
            return self.A / rel[len(A_REL) + 1:]
        if rel.startswith(O_REL + "/"):
            return self.O / rel[len(O_REL) + 1:]
        return REPO / rel

    def bad(self, check, detail):
        self.fail.append({"check": check, "detail": str(detail)[:400]})

    def h(self, p: Path) -> str:
        v = sha(p)
        self.read[str(p)] = v
        return v


    def held(self, st, role, rows, cols):
        parts = []
        for r in role:
            d = st / "fits" / r.replace("/", "__")
            comp = rd(d / "completion.json")
            f = d / comp["attempt"] / "held.parquet"
            if self.h(f) != comp["files"]["held.parquet"]:
                self.bad("held_hash", f"{r}")
                raise KeyError("held hash")
            parts.append(pd.read_parquet(f)[["row", *cols]])
        df = pd.concat(parts, ignore_index=True)
        rows = np.asarray(rows, np.int64)
        if df.row.duplicated().any() or set(df.row.tolist()) != set(rows.tolist()) or len(df) != len(rows):
            self.bad("rows", f"{role[0]}: duplicate, missing or foreign rows")
            raise KeyError("rows")
        return df.set_index("row").loc[rows]

    def ctx_raw(self, ctx, y, mem):
        st = self.O / "private/diabetes/contexts" / ctx.split("/", 1)[1]
        m = mem[mem.ctx == ctx]
        P = np.sort(m.row[m.role == "train"].to_numpy(np.int64))
        V = {j: np.sort(m.row[m.cal_fold == j].to_numpy(np.int64)) for j in range(3)}
        D = {j: np.sort(m.row[(m.role == "train") & (m.cal_fold != j)].to_numpy(np.int64)) for j in range(3)}
        main = self.held(st, [f"ebm/main/clone/c{j}" for j in range(3)], P, ["z_base", "I_raw"])
        add = self.held(st, [f"ebm/add/clone/c{j}" for j in range(3)], P, ["z_base"])
        nest = {j: self.held(st, [f"ebm/main/nest/c{j}/w{k}" for k in range(3)], D[j], ["z_base", "I_raw"]) for j in range(3)}
        fz = rd(st / "context_freeze.json")
        hgb = {c: self.held(st, [f"hgb/cand{c}/clone/c{j}" for j in range(3)], P, ["p"]) for c in fz["hgb"]["distinct"]}

        def prof(z, I, a):
            return expit(np.array(z, dtype=np.float64, copy=True) if a == 1.0 else z + (a - 1.0) * I)
        zb, Ir = main.z_base.to_numpy(), main.I_raw.to_numpy()
        ix = {int(r): i for i, r in enumerate(P)}
        out = {}
        for j in range(3):
            dd = np.array([ix[int(r)] for r in D[j]])
            for pk, a in ALPHA.items():
                out[f"{ctx}/sig/legacy/c{j}/{pk}"] = (prof(zb[dd], Ir[dd], a), D[j])
                out[f"{ctx}/sig/nest/c{j}/{pk}"] = (prof(nest[j].z_base.to_numpy(), nest[j].I_raw.to_numpy(), a), D[j])
        for pk, a in ALPHA.items():
            out[f"{ctx}/sig/final/{pk}"] = (prof(zb, Ir, a), P)
        out[f"{ctx}/sig/add/final"] = (expit(add.z_base.to_numpy()), P)
        for c, t in hgb.items():
            out[f"{ctx}/sig/hgb/cand{c}/final"] = (t.p.to_numpy(np.float64), P)
        return {"st": st, "fz": fz, "P": P, "V": V, "D": D, "zb": zb, "Ir": Ir, "ids": out,
                "add_raw": out[f"{ctx}/sig/add/final"][0], "hgb_raw": {c: t.p.to_numpy(np.float64) for c, t in hgb.items()},
                "main_digest": C.float_digest(main[["z_base", "I_raw"]].to_numpy())}

    @staticmethod
    def platt(raw, y, a, b):
        F = logit(np.clip(np.asarray(raw, np.float64), 1e-15, 1 - 1e-15))
        m = float(np.max(np.abs(F)))
        s = m if m >= 30 else 1.0
        X = np.column_stack([F / s, np.ones(F.size)])
        th = np.array([a * s, b])
        n1 = int(y.sum()); n0 = y.size - n1
        T = np.where(y == 1, (n1 + 1) / (n1 + 2), 1 / (n0 + 2))
        r = -(X @ th)
        L = float(np.sum(T * np.logaddexp(0, -r) + (1 - T) * np.logaddexp(0, r)))
        g = -(X.T @ (expit(r) - T))
        return L, float(np.max(np.abs(g))), s, th


    def run(self) -> dict:
        t0 = time.time()
        A, O = self.A, self.O
        fz = rd(A / "freeze/A2_FREEZE.json")
        inv = {r["key"]: r for r in rd(A / "freeze/input_inventory.json")["identities"]}
        self.h(A / "freeze/A2_FREEZE.json"); self.h(A / "freeze/input_inventory.json")
        if fz["inventory"]["sha256"] != sha(A / "freeze/input_inventory.json"):
            self.bad("freeze", "inventory hash differs from freeze")
        tfp = A / "training_freeze.json"
        tf = rd(tfp)
        tf_sha = self.h(tfp)
        if tf["a2_freeze_sha256"] != sha(A / "freeze/A2_FREEZE.json"):
            self.bad("freeze", "training freeze not bound to the implementation freeze")
        if self.full:
            for p, hv in fz["producer_sources"].items():
                amend = A / "freeze/amendments.json"
                allowed = rd(amend)["current_sources"] if amend.exists() else fz["producer_sources"]
                if sha(REPO / p) != allowed[p]:
                    self.bad("source_drift", p)
            for p, hv in fz["config_source_hashes_verified"].items():
                if sha(REPO / p) != hv:
                    self.bad("original_changed", p)
        y = pd.read_parquet(O / "intake/diabetes/private/cohort.parquet", columns=["y"]).y.to_numpy(np.int64)
        mem = pd.read_parquet(O / "intake/diabetes/private/memberships.parquet")
        ctxs = sorted(mem.ctx.unique()) if self.only is None else self.only
        idr, n_sel, n_cut, n_grid, n_prof = [], 0, 0, 0, 0
        refs = pd.read_csv(A / "exports/arm_references.csv", dtype=str, keep_default_na=False)
        orefs = pd.read_csv(O / "recovery_a1/lanes/diabetes/exports/arm_references.csv", dtype=str)
        n_arm = 0
        for ctx in ctxs:
            try:
                cr = self.ctx_raw(ctx, y, mem)
            except KeyError:
                continue
            t = tf["contexts"][ctx]
            flat = ctx.replace("/", "__")

            cal = {}
            for k, (raw, rows) in cr["ids"].items():
                yy = y[rows]
                iv = inv.get(k)
                rec_p = A / "optim" / flat / f"{k.replace('/', '__')}.json"
                if iv is None or not rec_p.exists():
                    self.bad("identity_missing", k); continue
                rdig, ydig = C.float_digest(raw), C.digest([int(v) for v in yy])
                sg = rd(self.res(iv["sigmoid_path"]))
                if rdig != iv["raw_digest"] or rdig != sg["identity"]["raw"]:
                    self.bad("raw_digest", k)
                if ydig != iv["y_digest"] or ydig != sg["identity"]["y"]:
                    self.bad("label_digest", k)
                if self.h(self.res(iv["sigmoid_path"])) != iv["sigmoid_sha256"]:
                    self.bad("original_changed", iv["sigmoid_path"])
                r = rd(rec_p); self.h(rec_p)
                a, b = r["a2"]["a_"], r["a2"]["b_"]
                if (r["original"]["a_"], r["original"]["b_"]) != (sg["calibrator"]["a_"], sg["calibrator"]["b_"]):
                    self.bad("original_coefficient", k)
                if r["coefficient_digest"] != C.digest({"a_": a, "b_": b}) or t["coefficient_digests"][k] != r["coefficient_digest"]:
                    self.bad("coefficient", f"{k}: digest mismatch")
                if (r["solve"]["final"]["a_"], r["solve"]["final"]["b_"]) != (a, b):
                    self.bad("coefficient", f"{k}: receipt fields disagree")
                L, gi, s, th = self.platt(raw, yy, a, b)
                L0, g0, _, _ = self.platt(raw, yy, r["original"]["a_"], r["original"]["b_"])
                th_rec = np.array(r["solve"]["final"]["theta"])
                rt = bool(np.array_equal(np.array([th_rec[0] / s, th_rec[1]]), np.array([a, b])))
                ok = gi <= 1e-8 and r["solve"]["termination"] == "TARGET_REACHED"
                if not ok:
                    self.bad("coefficient" if gi > 1e-8 else "termination", f"{k}: gradient {gi:.3e}")
                if not rt or s != r["solve"]["scale"]:
                    self.bad("scaling", k)
                if r["solve"]["iterations"] > 100 or r["solve"]["line_search_trials"] > 32 * max(1, r["solve"]["iterations"]):
                    self.bad("caps", k)
                cal[k] = {"a_": a, "b_": b}
                idr.append({"key": k, "ctx": ctx, "kind": k.split("/sig/")[1].split("/")[0], "n": int(yy.size),
                            "gradient_inf_a2": gi, "gradient_inf_a2_producer": r["solve"]["final"]["gradient_inf"],
                            "objective_a2": L, "objective_a2_producer": r["solve"]["final"]["objective"],
                            "gradient_inf_original": g0, "objective_original": L0, "passes_target": gi <= 1e-8,
                            "passes_original_gate_a2": gi <= 1e-5, "original_failed_gate": g0 > 1e-5,
                            "termination": r["solve"]["termination"], "iterations": r["solve"]["iterations"],
                            "trials": r["solve"]["line_search_trials"], "scale": s, "round_trip_exact": rt,
                            "delta_a": a - r["original"]["a_"], "delta_b": b - r["original"]["b_"]})
            if len(cal) != len(cr["ids"]):
                continue

            P, yP = cr["P"], y[cr["P"]]
            ix = {int(r): i for i, r in enumerate(P)}
            ofz = cr["fz"]
            src = {g: C.digest({"grid": g, "ctx": ctx, "oof": cr["main_digest"], "y": C.digest([int(v) for v in yP])})
                   for g in C.GRIDS}
            src2 = dict(src)
            for g, tg in (("LEGACY_CAL", "legacy"), ("NEST_CAL", "nest")):
                src2[g] = C.digest({"original_source": src[g], "a2_calibrators": {k: cal[k] for k in sorted(cal) if f"/sig/{tg}/" in k}})
            grid = {g: {} for g in C.GRIDS}
            for j in range(3):
                iv = np.array([ix[int(r)] for r in cr["V"][j]])
                for pk, a in ALPHA.items():
                    pV = expit(cr["zb"][iv] if a == 1.0 else cr["zb"][iv] + (a - 1.0) * cr["Ir"][iv])
                    grid["RAW_BCE"][(a, j)] = bce(yP[iv], pV)[0]
                    if grid["RAW_BCE"][(a, j)] != ofz["grids"]["RAW_BCE"][pk][j]:
                        self.bad("raw_grid_changed", f"{ctx} {pk} {j}")
                    grid["LEGACY_CAL"][(a, j)] = bce(yP[iv], apply_sigmoid(cal[f"{ctx}/sig/legacy/c{j}/{pk}"], pV)[0])[0]
                    grid["NEST_CAL"][(a, j)] = bce(yP[iv], apply_sigmoid(cal[f"{ctx}/sig/nest/c{j}/{pk}"], pV)[0])[0]
                    for g in C.GRIDS:
                        n_grid += 1
                        if grid[g][(a, j)] != t["grids"]["a2"][g][pk][j]:
                            self.bad("grid", f"{ctx} {g} {pk} {j}")
            sels = {}
            for s in C.SELECTORS:
                g = C.SELECTOR_GRID[s]
                recs = [{"grid": g, "alpha": a, "held_fold": j, "loss": grid[g][(a, j)], "source_digest": src2[g]}
                        for a in C.ALPHAS for j in range(3)]
                rr = SEL.RULES[C.SELECTOR_RULE[s]](SEL.grid_table(recs, g, src2[g]))
                sels[s] = C.KEY_OF_ALPHA[rr["selected_alpha"]]
                n_sel += 1
                if sels[s] != t["selectors"]["a2"][s]["selected_profile"] or \
                        rr["selected_alpha"] != t["selectors"]["a2"][s]["selected_alpha"]:
                    self.bad("selector", f"{ctx} {s}")
            if sels["RAW_BCE_MIN"] != ofz["selectors"]["RAW_BCE_MIN"]["selected_profile"]:
                self.bad("raw_selector_changed", ctx)

            trn = {pk: (expit(cr["zb"] if a == 1.0 else cr["zb"] + (a - 1.0) * cr["Ir"]), f"{ctx}/sig/final/{pk}")
                   for pk, a in ALPHA.items()}
            trn["ADD_FIXED"] = (cr["add_raw"], f"{ctx}/sig/add/final")
            for c, v in cr["hgb_raw"].items():
                trn[f"HGB_cand{c}"] = (v, f"{ctx}/sig/hgb/cand{c}/final")
            if set(trn) != set(t["profiles"]):
                self.bad("profiles", ctx)
            cuts = {}
            for pid, (raw, k) in trn.items():
                cut, _, _ = design_threshold(yP, apply_sigmoid(cal[k], raw)[0], 0.9)
                cuts[pid] = repr(cut)
                n_cut += 1
                if repr(cut) != t["profiles"][pid]["cutoff_repr"] or t["profiles"][pid]["a2_calibrator"] != cal[k]:
                    self.bad("cutoff", f"{ctx} {pid}")

            for pid in trn:
                m = rd(A / "exports" / flat / f"{pid}.json")
                p = self.res(m["path"])
                n_prof += 1
                if self.h(p) != m["sha256"]:
                    self.bad("export_hash", f"{ctx} {pid}"); continue
                if pq.read_schema(p) != SCHEMA:
                    self.bad("schema", f"{ctx} {pid}")
                df = pd.read_parquet(p)
                om = rd(cr["st"] / "predictions" / f"{pid}.json")
                op = self.res(om["path"])
                if self.h(op) != om["sha256"] or m["original_prediction_sha256"] != om["sha256"]:
                    self.bad("original_export", f"{ctx} {pid}: original file hash changed"); continue
                od = pd.read_parquet(op)
                oraw = od.raw.to_numpy(np.float64)
                if C.float_digest(oraw) != om["raw_digest"] or C.ids_digest(od.row_key.to_numpy(dtype=object)) != om["row_order_digest"]:
                    self.bad("original_export", f"{ctx} {pid}: original raw/row digest")
                raw = df.raw.to_numpy(np.float64)
                c2 = df.calibrated.to_numpy(np.float64)
                if list(df.row_key) != list(od.row_key) or not np.array_equal(raw, oraw):
                    self.bad("export_raw", f"{ctx} {pid}")
                if df.row_key.duplicated().any():
                    self.bad("export_rows", f"{ctx} {pid}")
                exp_c = apply_sigmoid(cal[trn[pid][1]], raw)[0]
                if not np.array_equal(c2, exp_c) or not (np.isfinite(c2).all() and (c2 >= 0).all() and (c2 <= 1).all()):
                    self.bad("export_calibrated", f"{ctx} {pid}")
                if m["cutoff_repr"] != cuts[pid] or repr(float(m["cutoff_repr"])) != m["cutoff_repr"]:
                    self.bad("export_cutoff", f"{ctx} {pid}")
                if not np.array_equal(df.policy_positive.to_numpy(bool), c2 >= float(m["cutoff_repr"])):
                    self.bad("policy", f"{ctx} {pid}")
                if (m["raw_digest"], m["calibrated_digest"], m["row_order_digest"]) != \
                        (C.float_digest(raw), C.float_digest(c2), om["row_order_digest"]):
                    self.bad("export_digest", f"{ctx} {pid}")

            hs = {"HGB4": ofz["hgb"]["HGB4"]["selected_candidate"], "HGB4_BCE": ofz["hgb"]["HGB4_BCE"]["selected_candidate"]}
            rc = refs[refs.context_id == ctx].set_index("arm")
            oc = orefs[orefs.context_id == ctx].set_index("arm")
            if sorted(rc.index) != sorted(C.PUBLIC_ARMS) or len(rc) != 10:
                self.bad("arm_alias", f"{ctx}: arm set"); continue
            for arm in C.PUBLIC_ARMS:
                n_arm += 1
                want = sels[arm] if arm in C.SELECTORS else ("alpha_1p0" if arm == "GLOBAL" else "ADD_FIXED" if arm == "ADD_FIXED"
                                                             else f"HGB_cand{hs[arm]}")
                r = rc.loc[arm]
                m = rd(A / "exports" / flat / f"{want}.json")
                if r.profile_key != want or r.prediction_path != m["path"] or r.prediction_sha256 != m["sha256"] or \
                        r.calibrated_digest != m["calibrated_digest"] or r.cutoff != m["cutoff_repr"] or r.status != "complete":
                    self.bad("arm_alias", f"{ctx} {arm}")
                if r.selector_freeze_sha256 != tf_sha:
                    self.bad("arm_alias", f"{ctx} {arm}: freeze binding")
                if r.original_profile_key != oc.loc[arm, "profile_key"] or \
                        (r.selection_changed == "True") != (oc.loc[arm, "profile_key"] != want):
                    self.bad("arm_alias", f"{ctx} {arm}: original fields")

        if self.full:
            idx = rd(O / "recovery_a1/closures/diabetes/gen_2/ARTIFACT_INDEX.json")
            n_idx = 0
            for e in idx["artifacts"]:
                n_idx += 1
                if sha(REPO / e["path"]) != e["sha256"]:
                    self.bad("original_changed", e["path"])
            for p, hv in rd(A / "freeze/input_inventory.json")["held_files"].items():
                if sha(REPO / p) != hv:
                    self.bad("original_changed", p)
        else:
            n_idx = None
        d = pd.DataFrame(idr)
        res = {"identities_checked": len(d), "grid_cells": n_grid, "selector_records": n_sel, "cutoffs": n_cut,
               "prediction_profiles": n_prof, "arm_references": n_arm, "contexts": len(ctxs),
               "original_index_files_rechecked": n_idx,
               "pass_target_1e-8": int(d.passes_target.sum()) if len(d) else 0,
               "pass_original_gate_1e-5_a2": int(d.passes_original_gate_a2.sum()) if len(d) else 0,
               "original_gate_failures_reproduced": int(d.original_failed_gate.sum()) if len(d) else 0,
               "max_gradient_inf_a2": float(d.gradient_inf_a2.max()) if len(d) else None,
               "max_abs_checker_vs_producer_gradient": float((d.gradient_inf_a2 - d.gradient_inf_a2_producer).abs().max()) if len(d) else None,
               "max_abs_checker_vs_producer_objective": float((d.objective_a2 - d.objective_a2_producer).abs().max()) if len(d) else None,
               "failures": self.fail, "integrity_pass": not self.fail, "seconds": time.time() - t0}
        return res, d


def manifest(A: Path) -> dict:
    files = sorted(p for p in A.rglob("*") if p.is_file() and not any(x in p.parts for x in ("verification", "seal", "logs", "aggregate"))
                   and p.name != "owner.lock")
    ents = [{"path": str(p.relative_to(A)), "sha256": sha(p)} for p in files]
    return {"files": ents, "digest": hashlib.sha256(json.dumps(ents, sort_keys=True).encode()).hexdigest()}


def fresh(receipt: dict, A: Path) -> bool:
    return manifest(A)["digest"] == receipt["input_manifest"]["digest"]



def _mirror(tmp: Path, ctx: str):
    O, A = REPO / O_REL, REPO / A_REL
    o, a = tmp / "orig", tmp / "a2"
    (o / "intake/diabetes").mkdir(parents=True)
    os.symlink(O / "intake/diabetes/private", o / "intake/diabetes/private")
    sub = ctx.split("/", 1)[1]
    src = O / "private/diabetes/contexts" / sub
    dst = o / "private/diabetes/contexts" / sub
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("model.joblib", "encoder.json", "trace.json"))
    (o / "recovery_a1/lanes/diabetes/exports").mkdir(parents=True)
    oref = pd.read_csv(O / "recovery_a1/lanes/diabetes/exports/arm_references.csv", dtype=str)
    oref[oref.context_id == ctx].to_csv(o / "recovery_a1/lanes/diabetes/exports/arm_references.csv", index=False)
    flat = ctx.replace("/", "__")
    (a / "freeze").mkdir(parents=True)
    for n in ("A2_FREEZE.json", "input_inventory.json"):
        shutil.copy(A / "freeze" / n, a / "freeze" / n)
    shutil.copy(A / "training_freeze.json", a / "training_freeze.json")
    shutil.copytree(A / "optim" / flat, a / "optim" / flat)
    shutil.copytree(A / "exports" / flat, a / "exports" / flat)
    ref = pd.read_csv(A / "exports/arm_references.csv", dtype=str, keep_default_na=False)
    ref[ref.context_id == ctx].to_csv(a / "exports/arm_references.csv", index=False)
    for p in list(a.rglob("*")) + list(o.rglob("*")):
        if p.is_file() and not p.is_symlink():
            os.chmod(p, 0o644)
    return o, a


def _rehash(compp: Path, held: Path):
    c = rd(compp); c["files"]["held.parquet"] = sha(held); compp.write_text(json.dumps(c))


def corruption() -> dict:
    ctx = "diabetes/full/r2027/f0"
    sub = ctx.split("/", 1)[1]
    flat = ctx.replace("/", "__")

    def held_of(o):
        d = o / "private/diabetes/contexts" / sub / "fits/ebm__main__clone__c0"
        return d / rd(d / "completion.json")["attempt"] / "held.parquet", d / "completion.json"

    def c_coef(o, a):
        p = a / "optim" / flat / f"{flat}__sig__final__alpha_0p5.json"
        r = rd(p); r["a2"]["a_"] += 1e-6; r["solve"]["final"]["a_"] = r["a2"]["a_"]; p.write_text(json.dumps(r))

    def c_input(o, a):
        h, _ = held_of(o); df = pd.read_parquet(h); df.loc[0, "z_base"] += 1e-3; df.to_parquet(h, index=False)

    def c_input_rehashed(o, a):
        h, cp = held_of(o); df = pd.read_parquet(h); df.loc[0, "z_base"] += 1e-3; df.to_parquet(h, index=False); _rehash(cp, h)

    def c_missing(o, a):
        h, cp = held_of(o); df = pd.read_parquet(h); df.iloc[1:].to_parquet(h, index=False); _rehash(cp, h)

    def c_dup(o, a):
        h, cp = held_of(o); df = pd.read_parquet(h); pd.concat([df, df.iloc[:1]]).to_parquet(h, index=False); _rehash(cp, h)

    def c_raw_export(o, a):
        p = o / "private/diabetes/contexts" / sub / "predictions/alpha_0p5.parquet"
        df = pd.read_parquet(p); df.loc[0, "raw"] = float(np.nextafter(df.loc[0, "raw"], 1)); df.to_parquet(p, index=False)

    def c_alias(o, a):
        p = a / "exports/arm_references.csv"
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
        i = df.index[df.arm == "GLOBAL"][0]
        m = rd(a / "exports" / flat / "alpha_0p0.json")
        df.loc[i, ["profile_key", "prediction_path", "prediction_sha256", "calibrated_digest", "cutoff"]] = \
            ["alpha_0p0", m["path"], m["sha256"], m["calibrated_digest"], m["cutoff_repr"]]
        df.to_csv(p, index=False)

    cases = [("changed_calibration_coefficient", c_coef, {"coefficient"}),
             ("modified_training_input", c_input, {"held_hash"}),
             ("modified_training_input_with_rehashed_completion", c_input_rehashed, {"raw_digest"}),
             ("missing_training_row", c_missing, {"rows"}),
             ("duplicate_training_row", c_dup, {"rows"}),
             ("changed_original_raw_export", c_raw_export, {"original_export"}),
             ("wrong_selected_alias", c_alias, {"arm_alias"})]
    out = []
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
        o, a = _mirror(Path(td) / "clean", ctx)
        ck = Check(o, a, [ctx], full=False)
        ck.A_REL_OVERRIDE = True
        res, _ = _mirrored(ck, o, a)
        clean = res["integrity_pass"]
        out.append({"case": "clean_control", "rejected": not clean, "reasons": [f["check"] for f in res["failures"]],
                    "as_intended": clean})
        for name, fn, want in cases:
            o, a = _mirror(Path(td) / name, ctx)
            fn(o, a)
            ck = Check(o, a, [ctx], full=False)
            res, _ = _mirrored(ck, o, a)
            got = {f["check"] for f in res["failures"]}
            out.append({"case": name, "rejected": bool(got), "reasons": sorted(got), "expected": sorted(want),
                        "as_intended": bool(got) and want <= got})

        o, a = _mirror(Path(td) / "stale", ctx)
        rec = {"input_manifest": manifest(a)}
        p = a / "exports" / flat / "alpha_0p5.json"; m = rd(p); m["note"] = "edited after check"; p.write_text(json.dumps(m))
        st = not fresh(rec, a)
        out.append({"case": "stale_receipt", "rejected": st, "reasons": ["stale_input_manifest"] if st else [],
                    "expected": ["stale_input_manifest"], "as_intended": st})
    return {"context": ctx, "clean_control_pass": out[0]["as_intended"],
            "all_rejected_as_intended": all(c["as_intended"] for c in out), "cases": out}


def _mirrored(ck: Check, o: Path, a: Path):

    return ck.run()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corruption", action="store_true")
    a = ap.parse_args()
    A = REPO / A_REL
    (A / "verification").mkdir(parents=True, exist_ok=True)
    me = sha(Path(__file__))
    if a.corruption:
        r = corruption()
        r |= {"checker_sha256": me, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        (A / "verification/corruption.json").write_text(json.dumps(r, indent=1))
        print(json.dumps({k: v for k, v in r.items() if k != "cases"}, indent=1))
        for c in r["cases"]:
            print(c)
        return 0 if r["all_rejected_as_intended"] else 1
    ck = Check(REPO / O_REL, A)
    res, d = ck.run()
    d.to_csv(A / "verification/identities.csv", index=False)
    res |= {"checker_sha256": me, "input_manifest": manifest(A), "original_files_read": len(ck.read),
            "identities_csv_sha256": sha(A / "verification/identities.csv"),
            "labels_read": "training-role labels from intake cohort column y, indexed only by each context's train/"
                           "calibration-fold memberships; evaluation_labels.parquet never opened",
            "models_loaded": 0, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (A / "verification/check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("input_manifest", "failures")}, indent=1))
    print("failures:", res["failures"][:20])
    return 0 if res["integrity_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
