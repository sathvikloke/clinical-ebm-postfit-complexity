from __future__ import annotations

import numpy as np

from ecg_termwise_v11 import sources as SRC

from . import base as B

TAU = np.array([10.0 ** (-k / 8.0) for k in range(33)], dtype=np.float64)


def original_seal() -> dict:
    cfg = B.config()["original"]
    act = B.read(B.V11 / "seal/ACTIVE.json")
    gen = B.REPO / act["generation"]
    got = {"index": B.filehash(gen / "ARTIFACT_INDEX.json"), "F2": B.filehash(gen / "F2.json"),
           "completion": B.filehash(gen / "COMPLETION.json")}
    want = {"index": cfg["seal_index_sha256"], "F2": cfg["seal_f2_sha256"], "completion": cfg["seal_completion_sha256"]}
    if got != want:
        raise B.IntegrityError(f"original seal mismatch {got}")
    return {"active": act, "generation": act["generation"], **got}


def original_f1() -> dict:
    p = B.V11 / "freeze/F1.json"
    if B.filehash(p) != B.config()["original"]["f1_sha256"]:
        raise B.IntegrityError("original F1 hash")
    return B.read(p)


def context_record(ctx) -> dict:
    return B.read(B.V11 / "intake/context_sources" / f"{B.slug(ctx)}.json")


def extraction(ctx, role):
    d = B.v11_ctx_dir(ctx) / "extract" / role
    comp = B.read(d / "completion.json")
    a = d / comp["attempt"]
    if B.filehash(a / "receipt.json") != comp["receipt_sha256"]:
        raise B.IntegrityError(f"{ctx} {role} extraction receipt hash")
    rec = B.read(a / "receipt.json")
    files = rec["outputs"]["files"]
    Z = B.load_npy(a / "Z.npy", files["Z.npy"])
    keys = B.load_npy(a / "row_keys.npy", files["row_keys.npy"])
    return Z, keys, {"path": B.rel(a / "Z.npy"), "sha256": files["Z.npy"], "receipt": B.rel(a / "receipt.json"),
                     "receipt_sha256": comp["receipt_sha256"], "schema_digest": rec["outputs"]["schema_digest"]}


def accepted_head(d):
    comp = B.read(d / "completion.json")
    a = d / comp["attempt"]
    if B.filehash(a / "receipt.json") != comp["receipt_sha256"]:
        raise B.IntegrityError(f"head receipt hash {d}")
    rec = B.read(a / "receipt.json")
    h = B.load_npy(a / "head.npy", rec["outputs"]["head_sha256"])
    return float(h[0]), h[1:].copy(), {"path": B.rel(a / "head.npy"), "sha256": rec["outputs"]["head_sha256"],
                                       "objective_recorded": rec["outputs"]["objective"]}


def slot_inputs(ctx, slot, panel=None) -> dict:
    e = context_record(ctx)
    panel = panel or SRC.train_panel(e)
    y_all = panel["y"].astype(np.float64)
    cal = panel["cal"]
    cd = B.v11_ctx_dir(ctx)
    if slot == "final":
        Z, keys, zb = extraction(ctx, "parent")
        fin = B.read(cd / "final.json")
        f1 = original_f1()["accepted_reference_blocked"][ctx]
        if B.filehash(cd / "final.json") != f1["final_json_sha256"]:
            raise B.IntegrityError(f"{ctx} final.json hash")
        b, beta, hb = accepted_head(cd / "fits/final")
        if hb["sha256"] != f1["head_sha256"] or hb["path"] != f1["head_path"]:
            raise B.IntegrityError(f"{ctx} final head binding")
        rows = np.ones(len(y_all), bool)
        lam, k, Zv = float(fin["lambda"]), int(fin["k"]), None
        const_rec = fin["constant_indices"]
    else:
        k = int(slot.split("_k")[1])
        Z, keys, zb = extraction(ctx, "c0")
        path = B.read(cd / "fits/c0/path.json")
        b, beta, hb = accepted_head(cd / "fits/c0" / f"k{k:02d}")
        rows = cal != 0
        lam = float(path["lambdas"][k])
        Zv = Z[cal == 0]
        const_rec = path["constant_indices"]
    if list(map(str, keys)) != list(map(str, panel["row_key"])):
        raise B.IntegrityError(f"{ctx} extraction keys differ from training panel")
    Zf, y = np.ascontiguousarray(Z[rows]), y_all[rows]
    return {"context_id": ctx, "slot": slot, "k": k, "lambda": lam, "Z": Zf, "y": y, "Zv": Zv,
            "primary": (b, beta), "primary_binding": hb, "matrix": zb,
            "fit_rows": "all" if slot == "final" else "cal!=0", "constant_indices_recorded": const_rec,
            "train_inputs_sha256": e["train_inputs_sha256"], "n_fit": int(rows.sum()),
            "fit_rows_digest": B.keys_digest(np.asarray(keys)[rows])}


def failed_slsqp(ctx, slot):
    d = B.v11_ctx_dir(ctx) / "refs" / slot
    out = []
    for n in (1, 2):
        a = d / f"attempt_{n}"
        rec = B.read(a / "receipt.json")
        h = B.load_npy(a / "head.npy", rec["outputs"]["head_sha256"])
        out.append({"attempt": n, "b": float(h[0]), "beta": h[1:].copy(), "receipt": rec,
                    "head_sha256": rec["outputs"]["head_sha256"], "receipt_sha256": B.filehash(a / "receipt.json")})
    return out, B.read(d / "reference.json"), B.filehash(d / "reference.json")
