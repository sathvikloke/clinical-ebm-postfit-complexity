#!/usr/bin/env python











from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import uuid  # noqa: E402
import zipfile  # noqa: E402
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ecg_public_selection_v8 import common as C  # noqa: E402
from ecg_public_selection_v8 import data as D  # noqa: E402

ROOT = C.ROOT

SRC_FILES = sorted([f"src/ecg_public_selection_v8/{m}.py" for m in ("__init__", "common", "data", "work", "smart")] +
                   ["scripts/public_selection_v8.py", "tests/test_public_selection_v8.py"])
REUSED = ["src/ecg_smart_nested_v7/selectors.py", "src/ecg_smart_nested_v7/nesting.py",
          "src/ecg_smart_nested_v7/common.py", "src/ecg_smart_nested_v7_a2/bags.py",
          "src/ecg_smart_recipe_v6/pipeline.py", "src/ecg_smart_attenuation_v5/fitting.py",
          "src/ecg_smart_interactions/estimators.py", "src/ecg_smart_reciprocal/metrics.py",
          "src/ecg_smart_validation_v4/final.py", "src/ecg_smart_validation_v4/core.py",
          "src/ecg_smart_validation_v4/external.py", "src/ecg_smart_capacity_v3/science.py",
          "src/ecg_smart_interactions/data.py", "src/ecg_smart_interactions/core.py",
          "scripts/smart_repair_dev_v2.py"]
ARCHIVES = {"ctg": ("ctg.zip", ["CTG.xls"]), "arrhythmia": ("arrhythmia.zip", ["arrhythmia.data", "arrhythmia.names"]),
            "diabetes": ("diabetes.zip", ["diabetic_data.csv", "IDS_mapping.csv"])}
PRIMARY = {"ctg": "CTG.xls", "arrhythmia": "arrhythmia.data", "diabetes": "diabetic_data.csv"}


def log(m):
    line = f"[{C.utc()}] {m}"
    print(line, flush=True)
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    with (ROOT / "logs/coordinator.log").open("a") as f:
        f.write(line + "\n")



def safe_extract(zpath: Path, dest: Path, expect: list) -> dict:
    with zipfile.ZipFile(zpath) as z:
        names = z.namelist()
        if sorted(names) != sorted(expect) or len(set(names)) != len(names):
            raise C.IntegrityError(f"{zpath.name}: members {names} differ from expected {expect}")
        for n in names:
            if n.startswith("/") or ".." in Path(n).parts:
                raise C.IntegrityError(f"unsafe member {n}")
        dest.mkdir(parents=True, exist_ok=True)
        out = {}
        for n in names:
            data = z.read(n)
            (dest / n).write_bytes(data)
            out[n] = {"bytes": len(data), "sha256": C.filehash(dest / n)}
    return out


def intake_public(name, cfg):
    raw = ROOT / "sources/raw"
    zname, members = ARCHIVES[name]
    zp = raw / zname
    http = (raw / f"{zname}.http").read_text().split()
    src = {"archive_url": cfg["datasets"][name]["archive_url"], "resolved_url": http[1], "http_status": int(http[0]),
           "bytes": zp.stat().st_size, "sha256": C.filehash(zp), "retrieved_utc": (raw / f"{zname}.utc").read_text().strip(),
           "metadata_url": cfg["datasets"][name]["metadata_url"],
           "metadata_sha256": C.filehash(raw / f"meta_{cfg['datasets'][name]['uci_id']}.json")}
    meta = json.loads((raw / f"meta_{cfg['datasets'][name]['uci_id']}.json").read_text())
    md = meta.get("data", meta)
    src["license"] = md.get("license") if isinstance(md, dict) else None
    src["doi"] = md.get("doi") if isinstance(md, dict) else None
    ext = ROOT / "sources/extracted" / name
    src["members"] = safe_extract(zp, ext, members)
    if name == "ctg":
        co, rec = D.parse_ctg(ext / "CTG.xls", cfg)
    elif name == "arrhythmia":
        co, rec = D.parse_arrhythmia(ext / "arrhythmia.data", cfg)
    else:
        co, rec = D.parse_diabetes(ext / "diabetic_data.csv", ext / "IDS_mapping.csv", cfg)
    co.source_sha256 = src["members"][PRIMARY[name]]["sha256"]
    grp = D.build_groups(co)
    priv = ROOT / "intake" / name / "private"
    priv.mkdir(parents=True, exist_ok=True)
    C.atomic_parquet(D.cohort_frame(co), priv / "cohort.parquet")
    t = time.time()
    tab, seeds, support = D.build_partitions(co)
    C.atomic_parquet(tab, priv / "memberships.parquet")
    C.write(priv / "seeds.json", seeds)
    bad = [s for s in support if not s["ok"]]
    labels = pd.DataFrame({"row_key": co.keys.astype(str), "y": co.y.astype(np.int8)})
    C.atomic_parquet(labels, priv / "evaluation_labels.parquet")
    receipt = {"kind": "v8_public_intake", "dataset": name, "source": src, "parse": rec, "grouping": grp,
               "source_sha256": co.source_sha256, "primary_member": PRIMARY[name], "n": co.n, "events": int(co.y.sum()),
               "features": co.features, "types": co.types,
               "endpoint": cfg["datasets"][name].get("role"), "cohort_parquet_sha256": C.filehash(priv / "cohort.parquet"),
               "cohort_content_digest": D.cohort_content_digest(co),
               "memberships_sha256": C.filehash(priv / "memberships.parquet"),
               "seeds_sha256": C.filehash(priv / "seeds.json"), "labels_sha256": C.filehash(priv / "evaluation_labels.parquet"),
               "contexts": D.context_ids(name), "support_checks": len(support), "support_failures": bad,
               "support_inventory": support, "partition_seconds": time.time() - t,
               "expected_vs_observed": {"rows": [cfg["datasets"][name].get("expected_retained_rows",
                                                                          cfg["datasets"][name].get("patient_cap")), co.n],
                                        "events": [cfg["datasets"][name].get("expected_events"), int(co.y.sum())]},
               "utc": C.utc()}
    C.write(ROOT / "intake" / name / "intake_receipt.json", receipt)
    log(f"intake {name}: n={co.n} events={int(co.y.sum())} groups={grp['components']} support_failures={len(bad)}")
    return receipt


def _bag_job(args):
    lane_name, ctx, rowsets = args
    from ecg_public_selection_v8 import work as W
    if lane_name == "smart_transport":
        from ecg_public_selection_v8 import smart as SM
        lane = SM.SmartLane(int(ctx.split("/r")[1]), "preflight")
    else:
        co, tab = W.load_public(lane_name)
        lane = W.PublicLane(co, D.memberships(tab, ctx), "preflight")
    out = []
    for label, rows in rowsets(lane):
        rows = np.sort(np.asarray(rows, np.int64))
        if lane_name == "smart_transport":
            from ecg_smart_capacity_v3 import science as S3
            seeds = [int(S3.seed(lane.repeat, rows, "bag", b)) for b in range(4)]
        else:
            seeds = [lane.seed("ebm_bag", b, rows)[0] for b in range(4)]
        p = W.bag_cache_path(lane_name, rows)
        try:
            if p.exists():
                bags, rec, _ = W.cached_bags(lane_name, rows, seeds, lane.labels(rows), lane.groups_of(rows))
            else:
                from ecg_smart_nested_v7_a2 import bags as B
                bags, rec = B.support_bags(lane.labels(rows), lane.groups_of(rows), seeds)
                W.store_bags(lane_name, rows, seeds, bags, rec)
            out.append({"ctx": ctx, "rowset": label, "rows": int(len(rows)), "seeds": seeds,
                        "chosen": [r["chosen_index"] for r in rec], "first_fold_all": all(r["first_fold_qualifies"] for r in rec),
                        "bags_digest": C.float_digest(bags), "cache": C.rel(p), "cache_sha256": C.filehash(p),
                        "blocked": False})
        except Exception as exc:
            out.append({"ctx": ctx, "rowset": label, "rows": int(len(rows)), "seeds": seeds, "blocked": True,
                        "reason": f"{type(exc).__name__}: {exc}"})
    return out


def _rowsets(lane):
    yield "parent", lane.P
    for f in lane.mem["cal"]:
        yield f"clone/c{f['j']}", f["D"]
        for i in f["inner"]:
            yield f"nest/c{f['j']}/w{i['k']}", i["A"]


def bag_preflight(lane_name, ctxs, workers=4):
    t = time.time()
    res = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for out in ex.map(_bag_job, [(lane_name, c, _rowsets) for c in ctxs]):
            res.extend(out)
    C.write(ROOT / "intake" / lane_name / "bag_preflight.json",
            {"rule": "A2 first-supported fold of the six-fold generator per bag (class support + group exclusion only)",
             "rowsets": res, "blocked": [r for r in res if r["blocked"]], "seconds": time.time() - t,
             "n_rowsets": len(res), "n_not_first_fold": sum(1 for r in res if not r.get("first_fold_all", True)),
             "utc": C.utc()})
    log(f"bag preflight {lane_name}: {len(res)} row sets, blocked={sum(r['blocked'] for r in res)}, "
        f"non-first-fold={sum(1 for r in res if not r.get('first_fold_all', True))}, {time.time() - t:.0f}s")


def intake_smart(cfg):
    from ecg_public_selection_v8 import smart as SM
    ctrl = SM.authenticate_controls(cfg)
    it = SM.intake()
    d = cfg["datasets"]["smart_transport"]
    if C.filehash(C.REPO / d["derivation_path"]) != d["derivation_sha256"] or \
            C.filehash(C.REPO / d["feature_manifest"]) != d["feature_manifest_sha256"]:
        raise C.IntegrityError("SMART derivation/feature manifest hash")
    rec = {"kind": "v8_smart_intake", "controls": ctrl, "derivation_rows": int(len(it.ds.row_index)),
           "derivation_events": int(it.ds.y.sum()), "features": list(it.fs("F").names),
           "final_assignments_sha256": C.filehash(C.REPO / d["final_assignments"]),
           "contexts": [f"smart_transport/full/r{r}" for r in C.REPEATS],
           "exposure": "release-test outcomes opened by Codex in v4 at " + d["prior_outcome_opening_utc"] +
                       "; retrospective geographic re-evaluation, not untouched confirmation", "utc": C.utc()}
    for r in C.REPEATS:
        lane = SM.SmartLane(r, "preflight")
        rec[f"r{r}"] = {"T": int(len(lane.P)), "events": int(lane.labels(lane.P).sum()),
                        "cal": [{"j": f["j"], "V": int(len(f["V"])), "V_events": int(lane.labels(f["V"]).sum()),
                                 "nested_seed": int(f["nested_seed"]),
                                 "inner": [{"A": int(len(i["A"])), "W": int(len(i["W"])),
                                            "W_events": int(lane.labels(i["W"]).sum())} for i in f["inner"]]}
                                for f in lane.mem["cal"]]}
    C.write(ROOT / "intake/smart_transport/intake_receipt.json", rec)
    log("intake smart_transport: controls authenticated, memberships validated")
    return rec


def registry_for(lane_name, ctxs) -> dict:
    ebm, hgb, sig = [], [], []
    for ctx in ctxs:
        ebm += [f"{ctx}/ebm/main/clone/c{j}" for j in range(3)]
        ebm += [f"{ctx}/ebm/main/nest/c{j}/w{k}" for j in range(3) for k in range(3)]
        ebm.append(f"{ctx}/ebm/main/parent")
        sig += [f"{ctx}/sig/{g}/c{j}/{pk}" for g in ("legacy", "nest") for j in range(3) for pk in C.PROFILE_KEYS]
        sig += [f"{ctx}/sig/final/{pk}" for pk in C.PROFILE_KEYS]
        if lane_name != "smart_transport":
            ebm += [f"{ctx}/ebm/add/clone/c{j}" for j in range(3)] + [f"{ctx}/ebm/add/parent"]
            hgb += [f"{ctx}/hgb/tune/cand{c}/t{t}" for c in range(4) for t in range(3)]
            hgb += [f"{ctx}/hgb/cand{c}/{r}" for c in range(4) for r in ("clone/c0", "clone/c1", "clone/c2", "parent")]
            sig += [f"{ctx}/sig/add/final"] + [f"{ctx}/sig/hgb/cand{c}/final" for c in range(4)]
    return {"ebm": ebm, "hgb": hgb, "sigmoid": sig,
            "note": "hgb cand finals and hgb sigmoid finals are conditional allowlist entries; required set fixed by "
                    "each context's frozen HGB4/HGB4_BCE choice (1 or 2 distinct recipes)"}


def cmd_intake(a):
    cfg = C.load_config()
    lanes = [a.lane] if a.lane else list(C.LANES)
    for name in lanes:
        if name == "smart_transport":
            intake_smart(cfg)
            ctxs = [f"smart_transport/full/r{r}" for r in C.REPEATS]
        else:
            intake_public(name, cfg)
            ctxs = D.context_ids(name)
        bag_preflight(name, ctxs, workers=min(4, len(ctxs)))
        reg = registry_for(name, ctxs)
        C.write(ROOT / "intake" / name / "registry.json", reg)
    return 0



def cmd_test(a):
    out = ROOT / "verification"
    out.mkdir(parents=True, exist_ok=True)
    t = time.time()
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_public_selection_v8.py"],
                       cwd=REPO, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(REPO / "src")})
    n = len(list(out.glob("tests_run*.json"))) + 1
    (out / f"tests_run{n}.txt").write_text(r.stdout + r.stderr)
    C.write(out / f"tests_run{n}.json", {"exit": r.returncode, "tail": (r.stdout + r.stderr).strip().splitlines()[-3:],
                                         "seconds": time.time() - t,
                                         "sources": {p: C.filehash(REPO / p) for p in SRC_FILES}, "utc": C.utc()})
    log(f"tests run{n} exit={r.returncode} {(r.stdout + r.stderr).strip().splitlines()[-1:]}")
    return r.returncode



def common_identity():
    from ecg_public_selection_v8 import work as W
    from ecg_smart_capacity_v3 import science as S3
    import interpret
    import sklearn
    s = S3.Settings()
    v7 = s.reg_params(74, {"max_bins": 128, "reg_lambda": 1.0}, 50, 16, 1)
    v7b = {k: v for k, v in v7.items() if k not in ("feature_types", "random_state", "interactions")}
    if v7b != W.EBM_BASE:
        raise C.IntegrityError("v8 EBM_BASE differs from the frozen v7 resolved constructor")
    tests = sorted((ROOT / "verification").glob("tests_run*.json"), key=lambda p: int(p.stem[9:]))
    return {"config_sha256": C.filehash(C.CONFIG), "master_sha256": C.filehash(C.MASTER),
            "sources": {p: C.filehash(REPO / p) for p in SRC_FILES},
            "reused_sources": {p: C.filehash(REPO / p) for p in REUSED},
            "runtime": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                        "sklearn": sklearn.__version__, "interpret": interpret.__version__},
            "ebm_base": W.EBM_BASE, "ebm_base_equals_v7_resolved": True, "hgb_base": W.HGB_BASE,
            "hgb_grid": list(C.HGB_GRID), "bag_rule": W.BAG_RULE, "verification_policy": C.read(C.CONFIG)["verification_policy"],
            "tolerances": C.TOL, "ack_utc": C.ACK_UTC, "deadline_epoch": C.DEADLINE_EPOCH,
            "fit_cutoff_epoch": C.FIT_CUTOFF_EPOCH, "max_workers": C.MAX_WORKERS, "caps": C.CAPS,
            "tests": C.read(tests[-1]) if tests else None}


def cmd_freeze(a):
    ident = common_identity()
    if not ident["tests"] or ident["tests"]["exit"] != 0 or ident["tests"]["sources"] != ident["sources"]:
        raise C.IntegrityError("freeze refused: no passing test receipt for the current sources")
    fz = ROOT / "freezes"
    fz.mkdir(parents=True, exist_ok=True)
    p0 = fz / "F0_common.json"
    if not p0.exists():
        C.write(p0, {"kind": "v8_F0_common", "identity": ident, "created_utc": C.utc()}, mode=0o444)
    log(f"F0_common {C.filehash(p0)}")
    for name in C.LANES:
        p = fz / f"F0_{name}.json"
        if p.exists():
            continue
        ir = ROOT / "intake" / name / "intake_receipt.json"
        bp = ROOT / "intake" / name / "bag_preflight.json"
        rg = ROOT / "intake" / name / "registry.json"
        if not (ir.exists() and bp.exists() and rg.exists()):
            log(f"F0_{name} skipped: intake incomplete")
            continue
        C.write(p, {"kind": "v8_F0_lane", "lane": name, "F0_common_sha256": C.filehash(p0),
                    "intake_receipt_sha256": C.filehash(ir), "bag_preflight_sha256": C.filehash(bp),
                    "registry_sha256": C.filehash(rg), "created_utc": C.utc()}, mode=0o444)
        log(f"F0_{name} {C.filehash(p)}")
    return 0


def lane_f0(name):
    p = ROOT / "freezes" / f"F0_{name}.json"
    f = C.read(p)
    if C.filehash(ROOT / "freezes/F0_common.json") != f["F0_common_sha256"]:
        raise C.IntegrityError("F0_common changed")
    cur = common_identity()
    old = C.read(ROOT / "freezes/F0_common.json")["identity"]
    for k in ("sources", "reused_sources", "config_sha256", "ebm_base", "hgb_base"):
        if old[k] != cur[k]:
            raise C.IntegrityError(f"code/config identity differs from F0_common: {k}")
    for k, fn in (("intake_receipt_sha256", "intake_receipt.json"), ("bag_preflight_sha256", "bag_preflight.json"),
                  ("registry_sha256", "registry.json")):
        if C.filehash(ROOT / "intake" / name / fn) != f[k]:
            raise C.IntegrityError(f"{name}: {fn} changed after F0")
    return C.filehash(p)



def _task(args):
    lane, ctx, f0, registry, session = args
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = "1"
    if lane == "smart_transport":
        from ecg_public_selection_v8 import smart as SM
        return SM.run_smart_context(int(ctx.split("/r")[1]), f0, registry, session)
    from ecg_public_selection_v8 import work as W
    return W.run_public_context(lane, ctx, f0, registry, session)


def transport_close(cfg, session):
    from ecg_public_selection_v8 import smart as SM
    from ecg_public_selection_v8 import work as W
    ctxs = {}
    for r in C.REPEATS:
        ctx = f"smart_transport/full/r{r}"
        st = W.ctx_dir("smart_transport", ctx)
        comp = C.read(st / "context_completion.json")
        ctxs[ctx] = {"freeze_sha256": C.filehash(st / "context_freeze.json"), "completion": comp}
        if comp["freeze_sha256"] != ctxs[ctx]["freeze_sha256"]:
            raise C.IntegrityError(f"{ctx} freeze changed")
    f1p = ROOT / "freezes/F1_smart_transport.json"
    if not f1p.exists():
        ctrl = SM.authenticate_controls(cfg)
        C.write(f1p, {"kind": "v8_F1_smart_transport", "F0_sha256": C.filehash(ROOT / "freezes/F0_smart_transport.json"),
                      "contexts": ctxs, "controls": ctrl, "release_scored_before_this": False,
                      "created_utc": C.utc()}, mode=0o444)
    log(f"F1 smart_transport {C.filehash(f1p)}")
    out = SM.score_transport(cfg, C.filehash(f1p))
    C.write(ROOT / "private/smart_transport/arm_refs.json", out["refs"])
    C.write(ROOT / "private/smart_transport/scoring_receipt.json",
            {"f1_sha256": C.filehash(f1p), "calls": out["calls"], "n_refs": len(out["refs"]),
             "missing_values_by_column_total": out["missing_values_by_column_total"],
             "header_columns": out["header_columns"], "utc": C.utc()})
    log(f"smart_transport scored: {len(out['refs'])} arm references")


def cmd_run(a):
    cfg = C.load_config()
    session = f"v8-{uuid.uuid4()}"
    lanes = a.lanes or list(C.LANES)
    tasks = []
    regs = {}
    for name in lanes:
        f0 = lane_f0(name)
        reg = C.read(ROOT / "intake" / name / "registry.json")
        regs[name] = reg
        ctxs = ([f"smart_transport/full/r{r}" for r in C.REPEATS] if name == "smart_transport" else D.context_ids(name))
        tasks += [(name, c, f0, reg, session) for c in ctxs]
    log(f"run session={session} tasks={len(tasks)} lanes={lanes} workers={C.MAX_WORKERS}")
    pending = {}
    done = {n: [] for n in lanes}
    it = iter(tasks)
    smart_closed = (ROOT / "private/smart_transport/arm_refs.json").exists()
    with ProcessPoolExecutor(max_workers=C.MAX_WORKERS) as ex:
        for _ in range(C.MAX_WORKERS):
            t = next(it, None)
            if t:
                pending[ex.submit(_task, t)] = t
        while pending:
            fin, _ = wait(pending, return_when=FIRST_COMPLETED)
            for f in fin:
                t = pending.pop(f)
                try:
                    res = f.result()
                except Exception as exc:
                    res = {"ctx": t[1], "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
                done[t[0]].append(res)
                log(f"{res['ctx']} -> {res['status']} {res.get('seconds', 0):.0f}s {res.get('error', '')}")
                if time.time() < C.FIT_CUTOFF_EPOCH:
                    nt = next(it, None)
                    if nt:
                        pending[ex.submit(_task, nt)] = nt
                if t[0] == "smart_transport" and not smart_closed and len(done["smart_transport"]) == 3:
                    if all(r["status"] in ("complete", "already_complete") for r in done["smart_transport"]):
                        try:
                            transport_close(cfg, session)
                            smart_closed = True
                        except Exception as exc:
                            log(f"transport close FAILED {type(exc).__name__}: {exc}")
    left = [t[1] for t in it]
    C.write(ROOT / f"logs/run_{session}.json", {"session": session, "done": done, "not_dispatched": left,
                                                "utc": C.utc()})
    log(f"run finished; not dispatched: {len(left)}")
    return 0


def cmd_status(a):
    from ecg_public_selection_v8 import work as W
    cnt = C.read(ROOT / "ledger/ledger_counters.json") if (ROOT / "ledger/ledger_counters.json").exists() else {}
    out = {"utc": C.utc(), "deadline_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(C.DEADLINE_EPOCH)),
           "minutes_to_fit_cutoff": round(C.time_left() / 60, 1),
           "started": {k: v["started"] for k, v in cnt.items()}}
    for name in C.LANES:
        ctxs = ([f"smart_transport/full/r{r}" for r in C.REPEATS] if name == "smart_transport" else D.context_ids(name))
        comp = sum((W.ctx_dir(name, c) / "context_completion.json").exists() for c in ctxs)
        fails = sum(len(list(W.ctx_dir(name, c).glob("failure_*.json"))) for c in ctxs if W.ctx_dir(name, c).exists())
        out[name] = {"contexts": len(ctxs), "complete": comp, "failure_records": fails}
    print(json.dumps(out, indent=1))
    C.write(ROOT / "status.json", out)
    return 0


def cmd_export(a):
    from ecg_public_selection_v8 import exports as X
    X.export_lane(a.lane)
    return 0


def cmd_verify(a):
    r = subprocess.run([sys.executable, "scripts/check_public_selection_v8.py", "--lane", a.lane] +
                       (["--corruption"] if a.corruption else []), cwd=REPO)
    return r.returncode


def cmd_package(a):
    from ecg_public_selection_v8 import exports as X
    return X.package_lane(a.lane)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["intake", "test", "freeze", "run", "status", "export", "verify", "package"])
    ap.add_argument("--lane")
    ap.add_argument("--lanes", nargs="*")
    ap.add_argument("--corruption", action="store_true")
    a = ap.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    log(f"invoke {a.cmd} lane={a.lane} pid={os.getpid()}")
    rc = {"intake": cmd_intake, "test": cmd_test, "freeze": cmd_freeze, "run": cmd_run, "status": cmd_status,
          "export": cmd_export, "verify": cmd_verify, "package": cmd_package}[a.cmd](a)
    log(f"exit {a.cmd} rc={rc}")
    sys.exit(rc or 0)
