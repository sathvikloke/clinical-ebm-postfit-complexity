from __future__ import annotations

import os

from . import base as B
from . import inputs as I

SKIP = {"receipts/coordinator.lock"}


def _walk(root):
    out = []
    for dp, dn, fn in os.walk(root):
        dn.sort()
        for f in sorted(fn):
            p = os.path.join(dp, f)
            r = os.path.relpath(p, root)
            if r.startswith("seal/") or r in SKIP or ".tmp" in f:
                continue
            out.append({"path": r, "sha256": B.filehash(p), "bytes": os.path.getsize(p)})
    return out


def seal():
    cfg = B.config()
    act_p = B.SEAL / "ACTIVE.json"
    n = 1
    while (B.SEAL / f"gen_{n:04d}").exists():
        n += 1
    gen = B.SEAL / f"gen_{n:04d}"
    oseal = I.original_seal()
    of1 = I.original_f1()
    oidx = B.read(B.REPO / oseal["generation"] / "ARTIFACT_INDEX.json")
    oby = {a["path"]: a["sha256"] for a in oidx["artifacts"]}
    f1p = B.FREEZE / "F1_R1.json"
    f1 = B.read(f1p)
    preds = []
    for ctx in sorted(of1["admitted"]):
        side_rel = f"private/contexts/{B.slug(ctx)}/export/sidecar.json"
        s = B.read(B.V11 / side_rel)
        pr = s["prediction_path"][len(oidx["root"]) + 1:]
        if oby.get(pr) != s["prediction_sha256"] or B.filehash(B.REPO / s["prediction_path"]) != s["prediction_sha256"]:
            raise B.IntegrityError(f"original export hash {ctx}")
        preds.append({"context_id": ctx, "source": "v11/gen_0001", "prediction_path": s["prediction_path"],
                      "prediction_sha256": s["prediction_sha256"], "sidecar_sha256": oby[side_rel]})
    new, missing = [], []
    for ctx in cfg["timing_contexts"]:
        sp = B.ctx_dir(ctx) / "export" / "sidecar.json"
        if ctx in f1["admitted"] and sp.exists():
            s = B.read(sp)
            if B.filehash(B.REPO / s["prediction_path"]) != s["prediction_sha256"]:
                raise B.IntegrityError(f"amendment export hash {ctx}")
            new.append({"context_id": ctx, "source": "v11_r1", "prediction_path": s["prediction_path"],
                        "prediction_sha256": s["prediction_sha256"], "sidecar_sha256": B.filehash(sp)})
        else:
            missing.append({"context_id": ctx, "reason": "NOT_ADMITTED" if ctx not in f1["admitted"]
                            else "EXPORT_NOT_COMPLETED"})
    reloads = {}
    for ctx in cfg["reload_contexts"]:
        rp = B.ctx_dir(ctx) / "export" / "reload_check.json"
        reloads[ctx] = B.read(rp)["status"] if rp.exists() else ("NOT_ADMITTED" if ctx not in f1["admitted"]
                                                                 else "NOT_COMPLETED")
    arts = _walk(B.ROOT)
    idx = {"kind": "termwise_v11_r1_artifact_index", "generation": n, "root": B.rel(B.ROOT), "utc": B.utc(),
           "n": len(arts), "artifacts": arts,
           "original_generation": {"generation": oseal["generation"], "index_sha256": oseal["index"],
                                   "F2_sha256": oseal["F2"], "completion_sha256": oseal["completion"]},
           "prediction_references": preds + new}
    gen.mkdir(parents=True)
    ih = B.write_json(gen / "ARTIFACT_INDEX.json", idx, exclusive=True)
    complete = len(preds) + len(new) == 183 and all(v == "IDENTICAL" for v in reloads.values())
    f2 = {"kind": "F2_R1", "utc": B.utc(), "F0_R1_sha256": B.filehash(B.FREEZE / "F0_R1.json"),
          "F1_R1_sha256": B.filehash(f1p), "artifact_index_sha256": ih, "original_seal": idx["original_generation"],
          "expected": 183, "original_exports": len(preds), "amendment_exports": len(new),
          "combined_exports": len(preds) + len(new), "missing": missing, "reloads": reloads,
          "combined_complete": complete, "counters": B.counters(), "synthetic_starts": B.synthetic_starts(),
          "verification": sorted({p.name: B.filehash(p) for p in B.VERIFY.glob("*.json")}.items())}
    fh = B.write_json(gen / "F2_R1.json", f2, exclusive=True)
    comp = {"kind": "termwise_v11_r1_completion", "utc": B.utc(), "generation": B.rel(gen),
            "artifact_index_sha256": ih, "F2_R1_sha256": fh,
            "status": "COMPLETE_READY_FOR_CODEX" if complete else "PARTIAL_READY_FOR_CODEX"}
    ch = B.write_json(gen / "COMPLETION.json", comp, exclusive=True)
    B.write_json(act_p, {"generation": B.rel(gen), "artifact_index_sha256": ih, "F2_R1_sha256": fh,
                         "completion_sha256": ch, "utc": B.utc()})
    if I.original_seal()["index"] != oseal["index"]:
        raise B.IntegrityError("original seal changed during amendment seal")
    return {"generation": B.rel(gen), "index": ih, "F2_R1": fh, "completion": ch, "status": comp["status"],
            "n": len(arts), "combined_exports": len(preds) + len(new), "reloads": reloads}
