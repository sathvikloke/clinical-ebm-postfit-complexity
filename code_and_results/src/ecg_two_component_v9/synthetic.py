from __future__ import annotations

import copy
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from . import common as C
from . import package as K
from . import pipeline as P
from .sources import Recorder
from .verify import check_seal, verify

SYN_BLOCK = "synthetic"


class SyntheticSource:
    def __init__(self, n_full=2, n_half=1, n=400, n_eval=150, extreme=True):
        self.ctxs = [f"{SYN_BLOCK}/full/r1/f{f}" for f in range(n_full)] + \
                    [f"{SYN_BLOCK}/half/r1/f0/h{h}" for h in range(n_half)]
        self.n, self.n_eval, self.extreme = n, n_eval, extreme

    def contexts(self):
        return list(self.ctxs)

    def _data(self, ctx, part):
        seed = int(C.digest([ctx, part])[:8], 16)
        rng = np.random.default_rng(seed)
        n = self.n if part == "train" else self.n_eval
        M = rng.normal(0.0, 1.3, n)
        I = 0.4 * M + rng.normal(0.0, 0.6, n)
        if self.extreme and ctx.endswith("f0") and "full" in ctx:
            M[:3] = [41.0, -39.5, 36.8]
        z = M + I
        y = (rng.random(n) < expit(0.9 * M + 0.35 * I - 0.8)).astype(np.int8)
        return z, I, y

    def resolve(self, ctx):
        z, I, y = self._data(ctx, "train")
        n = len(z)
        rows = np.arange(n, dtype=np.int64)
        train = pd.DataFrame({"row_key": [f"syn_train:{r}" for r in rows], "row": rows, "cal_fold": rows % 3,
                              "z_base": z, "I_raw": I, "label": y})
        p = ctx.split("/")
        info = {"context_id": ctx, "block": SYN_BLOCK, "dataset": SYN_BLOCK, "lane": p[1], "repeat": 1,
                "fold": int(p[3][1:]), "half": int(p[4][1:]) if p[1] == "half" else None,
                "cohort_role": "synthetic_fixture", "training_fraction": p[1], "source_seal": {"synthetic": True},
                "eval_kind": "synthetic_parent", "parent_model_sha256": C.digest(["model", ctx]),
                "train_rows_digest": C.digest(rows.tolist()), "eval_rows_digest": None, "cal_fold_digests": [],
                "n_train": n, "n_eval": self.n_eval, "n_opposite_half": 0,
                "eval_keys_digest": C.keys_digest([f"syn_eval:{i}" for i in range(self.n_eval)]),
                "row_key_convention": "syn_eval:{ordinal}", "refs": []}
        return info, train

    def evaluation(self, env, info):
        ctx = info["context_id"]
        z, I, _ = self._data(ctx, "eval")
        keys = np.array([f"syn_eval:{i}" for i in range(len(z))])
        sd = env.p("private/contexts", C.slug(ctx), "scoring")
        ad = sd / "attempt_1"
        df = pd.DataFrame({"row_key": pd.array(keys, dtype="string"), "z_base": z, "I_raw": I, "p_native": expit(z)})
        h = C.write_parquet(df, ad / "eval_components.parquet")
        rec = {"context_id": ctx, "kind": "synthetic_scoring", "components_sha256": h,
               "components_path": env.relp(ad / "eval_components.parquet"), "n": int(len(z)),
               "score_reconstruction_max_abs": 0.0, "alpha_one_probability_max_abs": 0.0}
        C.write(ad / "receipt.json", rec)
        C.write(sd / "completion.json", {"attempt": "attempt_1", "receipt_sha256": C.filehash(ad / "receipt.json")})
        return {"keys": keys, "z_base": z, "I_raw": I, "components_sha256": h, "source_sha256": h, "receipt": rec}


def synthetic_cfg(cfg, src):
    c = copy.deepcopy(cfg)
    nf = sum("/full/" in x for x in src.ctxs)
    nh = len(src.ctxs) - nf
    c["blocks"] = [{"dataset": SYN_BLOCK, "full": nf, "half": nh, "role": "synthetic"}]
    c["limits"] = {**c["limits"], "contexts": len(src.ctxs), "calibration_identities": 11 * len(src.ctxs)}
    return c


def synthetic_arms(src):
    rows = []
    for ctx in src.ctxs:
        for arm, pk in (("GLOBAL", "alpha_1p0"), ("NEST_CAL_PAIRED", "alpha_0p5"), ("ADD_FIXED", "ADD_FIXED")):
            rows.append({"source_experiment": "synthetic", "source_status": "SYNTHETIC", "source_table": "synthetic",
                         "source_table_sha256": "0" * 64, "context_id": ctx, "arm": arm, "historical_status": "complete",
                         "profile_key": pk, "alpha_column": None, "prediction_path": f"synthetic/{arm}.parquet",
                         "prediction_sha256": "0" * 64, "cutoff": "0.5", "selector_freeze_sha256": "0" * 64,
                         "provenance": "synthetic fixture", "selector_override": None})
    return rows


def synthetic_env(root, cfg=None, **kw):
    cfg = cfg or C.load_config()
    src = SyntheticSource(**kw)

    def factory():
        return {"providers": [src], "by_block": {SYN_BLOCK: src}, "recorder": Recorder(),
                "historical_arms": synthetic_arms(src), "protected": {}, "label_access": "synthetic"}
    return P.Env(root, synthetic_cfg(cfg, src), factory, synthetic=True, code_files=P.real_code_files(),
                 docs={"synthetic": True})


def analysis_inputs(env, gd, ih, ch, cat):
    return {"kind": "v9_analysis_inputs", "category": cat, "index_sha256": ih, "completion_sha256": ch,
            "prediction_references": {"path": "root:exports/prediction_references.csv",
                                      "sha256": C.filehash(env.p("exports/prediction_references.csv"))}}


def build_package(root, **kw):
    env = synthetic_env(root, **kw)
    P.intake(env)
    P.freeze(env, None)
    P.fit(env)
    P.freeze_heads(env)
    P.export(env)
    ver = verify(env, reread=True)
    C.write(env.p("verification/verification.json"), ver)
    K.build_tables(env)
    s = K.seal(env, env.p("verification/verification.json"), analysis_inputs)
    return env, ver, s


def _reseal_refs(env, prof_ident, df):
    refs = P.read_csv(env.p("exports/prediction_references.csv"))
    for r in refs:
        if r["identity"] == prof_ident:
            pp = env.resolve(r["prediction_path"])
            h = C.write_parquet(df, pp)
            side = C.read(pp.with_suffix(".json"))
            side["prediction_sha256"] = h
            side["row_order_digest"] = C.keys_digest(df.row_key.astype(str).tolist())
            r["prediction_sha256"] = h
            r["sidecar_sha256"] = C.write(pp.with_suffix(".json"), side)
    P.write_csv(env.p("exports/prediction_references.csv"), refs)
    al = P.read_csv(env.p("exports/alias_references.csv"))
    byid = {r["identity"]: r for r in refs}
    for a in al:
        if a["v9_profile"]:
            a["v9_prediction_sha256"] = byid[f"{a['context_id']}::{a['v9_profile']}"]["prediction_sha256"]
    P.write_csv(env.p("exports/alias_references.csv"), al, list(al[0]))


def corruption_suite(tmp):
    tmp = Path(tmp)
    base_env, ver, s = build_package(tmp / "base")
    out = {"clean_verify_pass": ver["pass"], "clean_seal_pass": s["post"]["pass"], "clean_category": s["category"],
           "clean_counts": ver["counts"], "cases": []}
    ctx = base_env.sources()["providers"][0].ctxs[0]
    ident = f"{ctx}::FREE_MI"
    pref = {r["identity"]: r for r in P.read_csv(base_env.p("exports/prediction_references.csv"))}

    def case(name, expect, mutate, seal_check=False):
        root = tmp / f"case_{name}"
        if root.exists():
            shutil.rmtree(root)
        shutil.copytree(tmp / "base", root)
        env = synthetic_env(root)
        mutate(env)
        if seal_check:
            res = check_seal(root / "seal/gen_1", root)
        else:
            res = verify(env, reread=True)
        ok = (res["pass"] if expect == "PASS" else expect in res["codes"])
        out["cases"].append({"case": name, "expected": expect, "codes": res["codes"], "detected_as_intended": ok})

    def edit_pred(env, fn, reseal):
        pp = env.resolve(pref[ident]["prediction_path"])
        df = pd.read_parquet(pp)
        df = fn(df)
        if reseal:
            _reseal_refs(env, ident, df)
        else:
            df.to_parquet(pp, index=False)

    case("changed_bytes", "PAYLOAD_HASH", lambda e: edit_pred(e, lambda d: d.assign(
        probability=np.where(np.arange(len(d)) == 0, d.probability + 1e-6, d.probability)), False))
    case("duplicate_row", "DUPLICATE_ROW", lambda e: edit_pred(e, lambda d: pd.concat([d, d.iloc[:1]],
                                                                                       ignore_index=True), True))
    case("missing_row", "MISSING_ROW", lambda e: edit_pred(e, lambda d: d.iloc[1:].reset_index(drop=True), True))
    case("foreign_row", "FOREIGN_ROW", lambda e: edit_pred(e, lambda d: pd.concat(
        [d, d.iloc[:1].assign(row_key=pd.array(["syn_eval:999999"], dtype="string"))], ignore_index=True), True))

    def wrong_attempt(env):
        cp = P.identity_dir(env, ctx, "EXACT_A050") / "completion.json"
        c = C.read(cp)
        c["attempt"] = "attempt_2"
        C.write(cp, c)
    case("wrong_attempt_pointer", "COMPLETION_HASH", wrong_attempt)

    def wrong_attempt_rehashed(env):
        cp = P.identity_dir(env, ctx, "EXACT_A050") / "completion.json"
        c = C.read(cp)
        c["attempt"] = "attempt_2"
        h = C.write(cp, c)
        hi = env.p("freezes/HEAD_INDEX.json")
        H = C.read(hi)
        H["identities"][f"{ctx}::EXACT_A050"]["completion_sha256"] = h
        C.write(hi, H)
    case("wrong_attempt_pointer_rehashed", "ATTEMPT_POINTER", wrong_attempt_rehashed)

    def swap_context(env):
        pp = env.resolve(pref[ident]["prediction_path"])
        side = C.read(pp.with_suffix(".json"))
        side["context_id"] = base_env.sources()["providers"][0].ctxs[1]
        h = C.write(pp.with_suffix(".json"), side)
        refs = P.read_csv(env.p("exports/prediction_references.csv"))
        for r in refs:
            if r["identity"] == ident:
                r["sidecar_sha256"] = h
        P.write_csv(env.p("exports/prediction_references.csv"), refs)
    case("swapped_context", "CONTEXT_SWAP", swap_context)

    def alter_alpha(env):
        hi = env.p("freezes/HEAD_INDEX.json")
        H = C.read(hi)
        H["identities"][f"{ctx}::EXACT_A050"]["alpha"] = 0.75
        C.write(hi, H)
        f1 = C.read(env.p("freezes/F1.json"))
        f1["head_index_sha256"] = C.filehash(hi)
        C.write(env.p("freezes/F1.json"), f1)
    case("altered_alpha", "ALTERED_ALPHA", alter_alpha)

    def alter_alias_alpha(env, both):
        for f in (("freezes/alias_choices.csv", "exports/alias_references.csv") if both else
                  ("exports/alias_references.csv",)):
            rows = P.read_csv(env.p(f))
            for r in rows:
                if r["alias_kind"] == "INHERITED_SELECTOR_CHOICE" and r["v9_profile"] == "EXACT_A050":
                    r["v9_profile"] = "EXACT_A075"
                    break
            h = P.write_csv(env.p(f), rows, list(rows[0]))
            if f.startswith("freezes"):
                f1 = C.read(env.p("freezes/F1.json"))
                f1["alias_choices_sha256"] = h
                C.write(env.p("freezes/F1.json"), f1)
    case("altered_alias_after_F1", "ALIAS_CHANGED_AFTER_F1", lambda e: alter_alias_alpha(e, False))
    case("altered_alias_alpha", "ALIAS_ALPHA", lambda e: alter_alias_alpha(e, True))

    def change_coef(env):
        hi = env.p("freezes/HEAD_INDEX.json")
        H = C.read(hi)
        H["identities"][ident]["theta"][1] += 1e-3
        C.write(hi, H)
        f1 = C.read(env.p("freezes/F1.json"))
        f1["head_index_sha256"] = C.filehash(hi)
        C.write(env.p("freezes/F1.json"), f1)
    case("changed_coefficient", "COEFFICIENT_CHANGED", change_coef)
    case("wrong_policy_flag", "POLICY_FLAG", lambda e: edit_pred(e, lambda d: d.assign(
        policy_positive=np.where(np.arange(len(d)) == 0, ~d.policy_positive, d.policy_positive)), True))

    def broken_ref(env):
        refs = P.read_csv(env.p("exports/prediction_references.csv"))
        for r in refs:
            if r["identity"] == ident:
                r["prediction_path"] = r["prediction_path"].replace("FREE_MI.parquet", "FREE_MI_missing.parquet")
        P.write_csv(env.p("exports/prediction_references.csv"), refs)
    case("broken_manifest_reference", "BROKEN_REFERENCE", broken_ref)

    def reorder_resealed(env):
        edit_pred(env, lambda d: d.iloc[::-1].reset_index(drop=True), True)
        for g in env.p("seal").glob("gen_*"):
            shutil.rmtree(g)
        K.build_tables(env)
        res = verify(env, reread=True)
        C.write(env.p("verification/verification.json"), res)
        K.seal(env, env.p("verification/verification.json"), analysis_inputs)
    case("reordered_rows_resealed", "PASS", reorder_resealed)
    case("reordered_rows_resealed_seal", "PASS", reorder_resealed, seal_check=True)
    case("reordered_rows_not_resealed", "SEAL_HASH",
         lambda e: edit_pred(e, lambda d: d.iloc[::-1].reset_index(drop=True), False), seal_check=True)

    def shuffle_values(env):
        def f(d):
            perm = np.random.default_rng(7).permutation(len(d))
            return d.assign(logit=d.logit.to_numpy()[perm], probability=d.probability.to_numpy()[perm],
                            policy_positive=d.policy_positive.to_numpy()[perm])
        edit_pred(env, f, True)
    case("shuffled_value_to_row", "VALUE_MAPPING", shuffle_values)

    def changed_train_input(env):
        reg = P.read_registry(env)
        tp = env.resolve(reg[0]["train_inputs_path"])
        df = pd.read_parquet(tp)
        df.loc[0, "z_base"] += 0.5
        df.to_parquet(tp, index=False)
    case("changed_training_input", "TRAIN_INPUT_HASH", changed_train_input)
    out["all_detected_as_intended"] = all(c["detected_as_intended"] for c in out["cases"]) and \
        out["clean_verify_pass"] and out["clean_seal_pass"]
    return out
