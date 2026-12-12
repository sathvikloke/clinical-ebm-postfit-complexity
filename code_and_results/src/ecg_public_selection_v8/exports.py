




from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

from . import common as C
from . import data as D
from . import work as W

ARM_COLS = ["dataset_id", "context_id", "arm", "status", "profile_key", "prediction_path", "prediction_sha256",
            "row_order_digest", "raw_digest", "calibrated_digest", "cutoff", "selector_freeze_sha256", "provenance"]


def lane_ctxs(lane):
    return [f"smart_transport/full/r{r}" for r in C.REPEATS] if lane == "smart_transport" else D.context_ids(lane)


def _failures(store: Path) -> list:
    return [C.read(p) for p in sorted(store.glob("failure_*.json"))] if store.exists() else []


def ledger_events(lane):
    p = C.ROOT / "ledger/fit_events.jsonl"
    if not p.exists():
        return []
    out = []
    for x in p.read_text().splitlines():
        if x.strip():
            e = json.loads(x)
            if e["identity"].startswith(lane + "/"):
                out.append(e)
    return out


def export_lane(lane: str) -> dict:
    out = C.ROOT / "private" / lane / "exports"
    out.mkdir(parents=True, exist_ok=True)
    arms = C.SMART_ARMS if lane == "smart_transport" else C.PUBLIC_ARMS
    smart_refs = {}
    if lane == "smart_transport" and (C.ROOT / "private/smart_transport/arm_refs.json").exists():
        for r in C.read(C.ROOT / "private/smart_transport/arm_refs.json"):
            smart_refs[(r["context_id"], r["arm"])] = r
    arm_rows, loss_rows, sel_rows, hgb_rows, prof_rows, ctx_rows = [], [], [], [], [], []
    for ctx in lane_ctxs(lane):
        st = W.ctx_dir(lane, ctx)
        comp = C.read(st / "context_completion.json") if (st / "context_completion.json").exists() else None
        fz = C.read(st / "context_freeze.json") if (st / "context_freeze.json").exists() else None
        fz_sha = C.filehash(st / "context_freeze.json") if fz else None
        fails = _failures(st)
        reason = "; ".join(f"{f['error']}: {f['message'][:200]}" for f in fails) or "not executed before the bound"
        if lane == "smart_transport":
            refs = [smart_refs.get((ctx, a)) for a in arms]
        else:
            refs = C.read(st / "arm_refs.json") if (st / "arm_refs.json").exists() else [None] * len(arms)
            refs = [next((r for r in refs if r and r["arm"] == a), None) for a in arms]
        for a, r in zip(arms, refs):
            arm_rows.append(r if r else {"dataset_id": lane, "context_id": ctx, "arm": a, "status": "blocked",
                                         "profile_key": None, "prediction_path": None, "prediction_sha256": None,
                                         "row_order_digest": None, "raw_digest": None, "calibrated_digest": None,
                                         "cutoff": None, "selector_freeze_sha256": fz_sha,
                                         "provenance": f"BLOCKED: {reason}"})
        ctx_rows.append({"context_id": ctx, "frozen": fz is not None, "complete": comp is not None and all(refs),
                         "failure_records": len(fails), "seconds": (comp or {}).get("seconds"),
                         "maxrss_mb": (comp or {}).get("maxrss_mb")})
        if fz:
            for g in C.GRIDS:
                for pk in C.PROFILE_KEYS:
                    for j in range(3):
                        loss_rows.append({"dataset_id": lane, "context_id": ctx, "grid": g, "alpha": C.ALPHA_OF[pk],
                                          "held_fold": j, "loss": repr(float(fz["grids"][g][pk][j])),
                                          "held_rows": fz["held_support"][str(j)]["rows"],
                                          "held_events": fz["held_support"][str(j)]["events"],
                                          "source_digest": fz["grid_source_digests"][g], "status": "complete",
                                          "freeze_sha256": fz_sha})
            for s in C.SELECTORS:
                v = fz["selectors"][s]
                sel_rows.append({"dataset_id": lane, "context_id": ctx, "rule": s, "rule_type": v["rule"],
                                 "grid": v["grid"], "selected_alpha": v["selected_alpha"],
                                 "selected_profile": v["selected_profile"],
                                 "eligible_or_tie_set": json.dumps(v.get("eligible", v.get("tie_set"))),
                                 "means": json.dumps({C.KEY_OF_ALPHA[float(k)]: m for k, m in v["means"].items()}),
                                 "rule_source_digest": C.digest(v["grid_source_digest"]), "freeze_sha256": fz_sha})
            if "hgb" in fz:
                for rule in ("HGB4", "HGB4_BCE"):
                    h = fz["hgb"][rule]
                    hgb_rows.append({"dataset_id": lane, "context_id": ctx, "rule": rule,
                                     "selected_candidate": h["selected_candidate"],
                                     "recipe": json.dumps(h["recipe"]), "stages": json.dumps(h["stages"]),
                                     "means": json.dumps(fz["hgb"]["means"]),
                                     "same_recipe_both_rules": fz["hgb"]["same"],
                                     "physical_owner": f"{ctx}/hgb/cand{h['selected_candidate']}",
                                     "freeze_sha256": fz_sha})
        pdir = st / "predictions"
        if pdir.exists():
            for p in sorted(pdir.glob("*.json")):
                m = C.read(p)
                prof_rows.append({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in m.items()})
    if lane == "smart_transport":
        for (ctx, a), r in smart_refs.items():
            if a in ("ADD_F", "HGB4_F"):
                prof_rows.append({"profile_id": r["profile_key"], "path": r["prediction_path"],
                                  "sha256": r["prediction_sha256"], "ctx": ctx, "family": "reused_v4_control",
                                  "row_order_digest": r["row_order_digest"], "raw_digest": r["raw_digest"],
                                  "calibrated_digest": r["calibrated_digest"], "cutoff_repr": r["cutoff"]})
    tabs = {"arm_references.csv": pd.DataFrame(arm_rows)[ARM_COLS],
            "training_control_losses.csv": pd.DataFrame(loss_rows), "selectors.csv": pd.DataFrame(sel_rows),
            "profile_references.csv": pd.DataFrame(prof_rows), "context_status.csv": pd.DataFrame(ctx_rows)}
    if lane != "smart_transport":
        tabs["hgb_selectors.csv"] = pd.DataFrame(hgb_rows)
    for n, df in tabs.items():
        df.to_csv(out / n, index=False)
    cov, cost = coverage(lane)
    cov.to_csv(out / "coverage.csv", index=False)
    C.write(out / "cost.json", cost)
    summary = {"lane": lane, "contexts": len(ctx_rows), "contexts_complete": sum(r["complete"] for r in ctx_rows),
               "arm_cells": len(arm_rows), "arm_cells_complete": sum(r["status"] == "complete" for r in arm_rows),
               "loss_values": len(loss_rows), "selector_records": len(sel_rows), "hgb_selector_records": len(hgb_rows),
               "profiles": len(prof_rows), "coverage_states": cov.state.value_counts().to_dict(), "cost": cost,
               "utc": C.utc()}
    C.write(out / "export_summary.json", summary)
    return summary


def coverage(lane):
    reg = C.read(C.ROOT / "intake" / lane / "registry.json")
    ev = ledger_events(lane)
    st = {}
    for e in ev:
        s = st.setdefault(e["identity"], {"starts": 0, "complete": 0, "failed": 0, "wall": 0.0})
        if e["event"] == "start":
            s["starts"] += 1
        elif e["event"] == "complete":
            s["complete"] += 1
            s["wall"] += float(e.get("wall") or 0)
        elif e["event"] == "failed":
            s["failed"] += 1
    rows = []
    for kind in ("ebm", "hgb", "sigmoid"):
        for ident in reg[kind]:
            n_parts = 3 if lane == "smart_transport" else (5 if "/half/" in ident else 4)
            ctx = "/".join(ident.split("/")[:n_parts])
            fz_p = W.ctx_dir(lane, ctx) / "context_freeze.json"
            required = True
            if kind in ("hgb", "sigmoid") and ("/hgb/cand" in ident and "/tune/" not in ident):
                if fz_p.exists():
                    c = int(ident.split("/cand")[1].split("/")[0])
                    required = c in C.read(fz_p)["hgb"]["distinct"]
                else:
                    required = None
            s = st.get(ident, {"starts": 0, "complete": 0, "failed": 0, "wall": 0.0})
            if s["complete"]:
                state = "accepted"
            elif s["failed"] and s["starts"] >= C.MAX_ATTEMPTS:
                state = "failed_technical_exhausted"
            elif s["failed"]:
                state = "failed_technical"
            elif required is False:
                state = "not_required_alias_branch"
            elif s["starts"]:
                state = "interrupted"
            else:
                state = "not_started"
            rows.append({"identity": ident, "kind": kind, "context_id": ctx, "required": required, "state": state,
                         **{k: v for k, v in s.items()}})
    df = pd.DataFrame(rows)
    cost = {k: {"accepted": int(((df.kind == k) & (df.state == "accepted")).sum()),
                "starts": int(df[df.kind == k].starts.sum()), "failed_events": int(df[df.kind == k].failed.sum()),
                "fit_wall_seconds": float(df[df.kind == k].wall.sum()),
                "required_known": int(((df.kind == k) & (df.required == True)).sum())}  # noqa: E712
            for k in ("ebm", "hgb", "sigmoid")}
    return df, cost



def package_lane(lane: str) -> int:
    chk = C.ROOT / "verification" / f"check_{lane}.json"
    cor = C.ROOT / "verification" / f"corruption_{lane}.json"
    if not chk.exists():
        raise C.IntegrityError(f"no checker receipt for {lane}")
    ck = C.read(chk)
    co = C.read(cor) if cor.exists() else {"all_rejected_as_intended": False}
    summ = C.read(C.ROOT / "private" / lane / "exports/export_summary.json")
    complete = summ["arm_cells_complete"] == summ["arm_cells"] and summ["contexts_complete"] == summ["contexts"]
    integrity = bool(ck.get("integrity_pass"))
    ready = complete and integrity and bool(co.get("all_rejected_as_intended")) and bool(co.get("clean_control_pass"))
    status = ("EXECUTION_READY_FOR_CODEX" if ready else
              ("PARTIAL_VERIFIED_FOR_CODEX" if integrity else "PARTIAL_UNVERIFIED"))
    roots = [C.ROOT / "private" / lane, C.ROOT / "intake" / lane]
    files = [C.ROOT / "freezes" / f"F0_{lane}.json", C.ROOT / "freezes/F0_common.json", chk]
    if cor.exists():
        files.append(cor)
    if lane == "smart_transport":
        files.append(C.ROOT / "freezes/F1_smart_transport.json")
    arts = []
    for r in roots:
        for p in sorted(r.rglob("*")):
            if p.is_file() and not p.name.startswith("."):
                arts.append(p)
    arts += [p for p in files if p.exists()]
    excl = {"ARTIFACT_INDEX.json", "completion.json"}
    idx = [{"path": str(p.relative_to(C.ROOT)), "sha256": C.filehash(p), "bytes": p.stat().st_size}
           for p in arts if not (p.parent == C.ROOT / "private" / lane and p.name in excl)]
    seal = C.ROOT / "private" / lane / "seal"
    seal.mkdir(parents=True, exist_ok=True)
    C.write(seal / "ARTIFACT_INDEX.json", {"kind": "v8_artifact_index", "lane": lane, "n": len(idx), "artifacts": idx,
                                           "excluded": ["seal/*"], "utc": C.utc()})
    f2 = C.ROOT / "freezes" / f"F2_{lane}.json"
    if f2.exists():
        import os
        os.chmod(f2, 0o644)
    C.write(f2, {"kind": "v8_F2", "lane": lane, "status": status, "artifact_index_sha256": C.filehash(seal / "ARTIFACT_INDEX.json"),
                 "F0_sha256": C.filehash(C.ROOT / "freezes" / f"F0_{lane}.json"),
                 "checker_receipt_sha256": C.filehash(chk), "corruption_receipt_sha256": C.filehash(cor) if cor.exists() else None,
                 "integrity_pass": integrity, "scientific_matrix_complete": complete, "ready_for_codex_analysis": ready,
                 "export_summary": summ, "outcome_metrics_computed_by_claude": False, "utc": C.utc()}, mode=0o444)
    port = C.TRACKED / lane
    port.mkdir(parents=True, exist_ok=True)
    ex = C.ROOT / "private" / lane / "exports"
    for n in ("arm_references.csv", "training_control_losses.csv", "selectors.csv", "hgb_selectors.csv",
              "context_status.csv", "cost.json", "export_summary.json"):
        if (ex / n).exists():
            shutil.copyfile(ex / n, port / n)
    cov = pd.read_csv(ex / "coverage.csv")
    cov.groupby(["kind", "state"]).size().reset_index(name="n").to_csv(port / "coverage_summary.csv", index=False)
    shutil.copyfile(chk, port / "checker_receipt.json")
    if cor.exists():
        shutil.copyfile(cor, port / "corruption_receipt.json")
    ir = C.read(C.ROOT / "intake" / lane / "intake_receipt.json")
    safe = {k: v for k, v in ir.items() if k not in ("support_inventory",)}
    C.write(port / "intake_summary.json", safe)
    pf = [{"path": str(q.relative_to(port)), "sha256": C.filehash(q), "bytes": q.stat().st_size}
          for q in sorted(port.rglob("*")) if q.is_file() and q.name != "package_receipt.json"]
    C.write(port / "package_receipt.json", {"kind": "v8_portable_receipt", "lane": lane, "status": status,
                                            "F2_sha256": C.filehash(f2), "F2_path": C.rel(f2), "files": pf,
                                            "utc": C.utc()})
    C.write(C.ROOT / "private" / lane / "seal" / "completion.json",
            {"lane": lane, "status": status, "F2_sha256": C.filehash(f2),
             "package_receipt_sha256": C.filehash(port / "package_receipt.json"), "utc": C.utc()})
    print(status, C.filehash(f2))
    return 0
