from __future__ import annotations

import numpy as np

from . import common as C
from . import objective as O

F0_PATH = C.FREEZE / "F0.json"
F1_PATH = C.FREEZE / "F1.json"


def _ordered_queue():
    import importlib.util
    spec = importlib.util.spec_from_file_location("tw_cli", C.REPO / "scripts/termwise_v11.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.frozen_order()


def _effective_solver_options():
    import inspect

    from scipy.optimize._lbfgsb_py import _minimize_lbfgsb
    from scipy.optimize._slsqp_py import _minimize_slsqp
    from . import fit as F
    dl = {k: v.default for k, v in inspect.signature(_minimize_lbfgsb).parameters.items()
          if v.default is not inspect.Parameter.empty and k in ("maxfun", "eps", "iprint", "disp", "finite_diff_rel_step")}
    ds = {k: v.default for k, v in inspect.signature(_minimize_slsqp).parameters.items()
          if v.default is not inspect.Parameter.empty and k in ("eps", "iprint", "disp", "finite_diff_rel_step")}
    return {"L-BFGS-B": {"explicit": F.LBFGSB, "scipy_defaults_not_overridden": dl,
                         "note": "maxfun is not a contract option and is left at the SciPy default; an evaluation-limit "
                                 "stop (status 1) is classified ITERATION_LIMIT"},
            "SLSQP": {"explicit": F.SLSQP, "scipy_defaults_not_overridden": ds}}


def make_f0() -> dict:
    if F0_PATH.exists():
        raise C.IntegrityError("F0 already exists")
    cfg = C.config()
    syn = C.read(C.RECEIPTS / "synthetic_results.json")
    if syn["failed"] != 0 or syn["passed"] < 1:
        raise C.IntegrityError("synthetic suite has not passed")
    pyt = C.read(C.RECEIPTS / "pytest_receipt.json")
    if pyt["exit_code"] != 0:
        raise C.IntegrityError("pytest receipt not passing")
    rev = C.RECEIPTS / "pre_f0_review.json"
    anc = C.INTAKE / "ancestry" / "ANCESTRY_AUDIT.json"
    if not rev.exists() or not anc.exists():
        raise C.IntegrityError("pre-F0 review and ancestry audit are required")
    timing, rest = _ordered_queue()
    plan = C.read(C.INTAKE / "plan.json")
    srcs = {c["context_id"]: C.filehash(C.INTAKE / "context_sources" / f"{C.slug(c['context_id'])}.json")
            for c in plan["contexts"]}
    refs = [f"{c}::ref::{s}" for c in cfg["timing_contexts"] for s in ("c0_k16", "c0_k32", "final")]
    f0 = {"kind": "termwise_v11_F0", "utc": C.utc(), "contract": cfg["contract"],
          "contract_actual_sha256": {cfg["contract"]["master"]: C.filehash(C.REPO / cfg["contract"]["master"]),
                                     cfg["contract"]["appendix"]: C.filehash(C.REPO / cfg["contract"]["appendix"])},
          "ack_sha256": C.filehash(C.INTAKE / "ACK.json"), "config_sha256": C.filehash(C.CONFIG_PATH),
          "clock": cfg["clock"], "code_sha256": C.code_hashes(), "runtime": C.runtime(),
          "plan_sha256": C.filehash(C.INTAKE / "plan.json"), "context_sources_sha256": srcs,
          "n_contexts": len(srcs), "ordered_queue": {"timing_batch": timing, "remaining_round_robin": rest},
          "ratio_grid": {"k": list(O.K), "tau": O.TAU.tolist(), "tau_digest": C.float_digest(O.TAU)},
          "reference_slots": refs, "reload_slots": cfg["reload_contexts"], "counts": cfg["counts"],
          "counters_at_f0": C.counters(), "synthetic_results_sha256": C.filehash(C.RECEIPTS / "synthetic_results.json"),
          "synthetic_starts_used": syn["synthetic_starts"], "pytest_receipt_sha256":
              C.filehash(C.RECEIPTS / "pytest_receipt.json"), "pre_f0_review_sha256": C.filehash(rev),
          "ancestry_audit_sha256": C.filehash(anc), "native_schema_rules": {
              "terms": "native term_features_ order; mains and pairs only; classes [0,1]; single intercept",
              "reconstruction": "max_abs(intercept + Z.sum(1) - decision_function) <= 1e-9",
              "chunk_rows_max": 2048, "schema_digest": "canonical JSON of model_schema incl. model sha"},
          "encodings": cfg["encodings"], "analysis_specification": {"source": "master section 16",
                                                                   "master_sha256": cfg["contract"]["master_sha256"]},
          "verifier_note": "independent checker code is frozen separately before its real run and bound at F1",
          "closure_code_sha256_at_f0": {p: C.filehash(C.REPO / p) for p in C.CLOSURE_CODE if (C.REPO / p).exists()},
          "closure_code_note": "seal/table writer and test file are recorded here but not enforced by require_f0; "
                               "any later change is disclosed in the return",
          "effective_solver_options": _effective_solver_options(),
          "pre_f0_review_dispositions": "see receipts/pre_f0_dispositions.json"}
    C.write_json(F0_PATH, f0, exclusive=True)
    C.event("F0", sha256=C.filehash(F0_PATH))
    return {"F0_sha256": C.filehash(F0_PATH), "n_contexts": f0["n_contexts"], "refs": len(refs)}


def require_f0():
    if not F0_PATH.exists():
        raise C.IntegrityError("F0 missing")
    f0 = C.read(F0_PATH)
    now = C.code_hashes()
    diff = sorted(k for k in set(now) | set(f0["code_sha256"]) if now.get(k) != f0["code_sha256"].get(k))
    if diff:
        raise C.IntegrityError(f"code differs from F0: {diff}")
    if C.filehash(C.CONFIG_PATH) != f0["config_sha256"]:
        raise C.IntegrityError("config differs from F0")
    return f0


def make_f1(verification_path=None) -> dict:
    if F1_PATH.exists():
        raise C.IntegrityError("F1 already exists")
    f0 = require_f0()
    plan = C.read(C.INTAKE / "plan.json")
    ver = C.read(C.REPO / verification_path) if verification_path else None
    verified = set(ver["contexts_passed"]) if ver else set()
    admitted, ledger, blocked_heads = {}, [], {}
    for c in sorted(r["context_id"] for r in plan["contexts"]):
        cd = C.ctx_dir(c)
        rp = cd / "context_result.json"
        res = C.read(rp) if rp.exists() else {"status": "NOT_RUN"}
        row = {"context_id": c, "status": res["status"], "failure": res.get("failure"),
               "reference_disagreement": res.get("reference_disagreement", False),
               "training_verification_passed": c in verified}
        cfg_t = C.config()["timing_contexts"]
        refs_done = c not in cfg_t or all((cd / "refs" / s_ / "reference.json").exists()
                                          for s_ in ("c0_k16", "c0_k32", "final"))
        row["required_references_complete"] = refs_done
        ok = res["status"] == "COMPLETE" and refs_done and not row["reference_disagreement"] and c in verified
        if res["status"] == "COMPLETE" and row["reference_disagreement"] and (cd / "final.json").exists():
            fin = C.read(cd / "final.json")
            blocked_heads[c] = {"head_path": fin["head_path"], "head_sha256": fin["head_sha256"],
                                "final_kind": fin["kind"], "selected_k": fin["k"],
                                "final_json_sha256": C.filehash(cd / "final.json"),
                                "selection_sha256": C.filehash(cd / "selection.json"),
                                "training_verification_passed": c in verified,
                                "status": "ACCEPTED_PRIMARY_REFERENCE_BLOCKED_NOT_EXPORTED"}
        if ok:
            fin = C.read(cd / "final.json")
            sel = C.read(cd / "selection.json")
            pe = cd / "extract" / "parent"
            comp = C.read(pe / "completion.json")
            prec = C.read(pe / comp["attempt"] / "receipt.json")
            entry = {"head_path": fin["head_path"], "head_sha256": fin["head_sha256"], "final_kind": fin["kind"],
                     "selected_k": fin["k"], "tau": fin["tau"], "lambda": fin["lambda"],
                     "lambda_max": fin["lambda_max"], "final_json_sha256": C.filehash(cd / "final.json"),
                     "selection_sha256": C.filehash(cd / "selection.json"),
                     "pooled_losses_digest": C.float_digest(np.array(sel["pooled"])),
                     "parent_schema_digest": prec["outputs"]["schema_digest"],
                     "parent_model_sha256": prec["source_bindings"]["model_sha256"],
                     "parent_training_extraction_receipt_sha256": comp["receipt_sha256"],
                     "context_result_sha256": C.filehash(rp)}
            rf = cd / "refs" / "final"
            if (rf / "completion.json").exists():
                rc = C.read(rf / "completion.json")
                rr = C.read(rf / rc["attempt"] / "receipt.json")
                entry.update({"reference_final_head_path": C.rel(rf / rc["attempt"] / "head.npy"),
                              "reference_final_head_sha256": rr["outputs"]["head_sha256"]})
            admitted[c] = entry
        ledger.append(row)
    f1 = {"kind": "termwise_v11_F1", "utc": C.utc(), "F0_sha256": C.filehash(F0_PATH),
          "code_sha256": f0["code_sha256"], "config_sha256": f0["config_sha256"],
          "verification": {"path": verification_path, "sha256": C.filehash(C.REPO / verification_path)
                           if verification_path else None},
          "analysis_specification": f0["analysis_specification"], "counters_at_f1": C.counters(),
          "n_expected": len(ledger), "n_admitted": len(admitted), "admitted": admitted, "ledger": ledger,
          "accepted_reference_blocked": blocked_heads,
          "complete_matrix": len(admitted) == len(ledger)}
    C.write_json(F1_PATH, f1, exclusive=True)
    C.event("F1", sha256=C.filehash(F1_PATH), admitted=len(admitted))
    return {"F1_sha256": C.filehash(F1_PATH), "admitted": len(admitted), "expected": len(ledger)}
