from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from ecg_termwise_v11 import verify as V

CTX = "syn/full/r1/f0"
TAU = np.array([10.0 ** (-k / 8.0) for k in range(33)])


def wnpy(p, a):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as f:
        np.save(f, a, allow_pickle=False)
    return V.sha256_file(p)


def wjson(p, o):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(o, indent=1, sort_keys=True))
    return V.sha256_file(p)


def loss(b, beta, Z, y):
    eta = b + Z @ beta
    return np.where(y == 1.0, np.logaddexp(0.0, -eta), np.logaddexp(0.0, eta))


def obj(b, beta, Z, y, lam):
    return float(np.mean(loss(b, beta, Z, y)) + lam * float(np.sum(beta)))


def lmax_of(Z, y):
    const = np.all(Z == Z[0:1, :], axis=0)
    free = ~const
    c = Z[:, free].T @ (y - float(np.mean(y))) / len(y)
    return float(max(0.0, float(np.max(c)))), const


def b0_of(y):
    p = float(np.mean(y))
    return float(np.log(p) - np.log1p(-p))


def solve_binary(x, y, lam):
    n = len(y)
    m1 = x == 1
    n1, n0 = m1.sum(), (~m1).sum()
    s1, s0 = y[m1].sum(), y[~m1].sum()
    p0, p1 = (s0 + n * lam) / n0, (s1 - n * lam) / n1
    b = float(np.log(p0) - np.log1p(-p0))
    return b, float(np.log(p1) - np.log1p(-p1)) - b


def kkt(b, beta, Z, y, lam, const):
    r = expit(b + Z @ beta) - y
    g = Z.T @ r / len(y) + lam
    free = ~const
    act = beta[free] > 0
    gf = g[free]
    s = np.abs(gf[act]).max() if act.any() else 0.0
    d = np.maximum(0, -gf[~act]).max() if (~act).any() else 0.0
    return float(max(abs(r.mean()), s, d))


def bundle(base, role, Z, keys, intercept, msha, ctx):
    ad = base / role / "attempt_1"
    q = Z.shape[1]
    schema = {"model_sha256": msha, "encoder_digest": None, "classes": [0, 1],
              "feature_names_in": [f"f{i}" for i in range(q)], "feature_types_in": ["continuous"] * q,
              "term_names": [f"t{role}{i}" for i in range(q)], "term_features": [[i] for i in range(q)],
              "n_main_terms": q, "n_pair_terms": 0, "n_higher_terms": 0, "bins_digest": V.cdigest(role),
              "term_scores_shapes": [[3]] * q, "intercept": [intercept]}
    logit = intercept + Z.sum(axis=1)
    files = {"Z.npy": wnpy(ad / "Z.npy", Z), "row_keys.npy": wnpy(ad / "row_keys.npy", np.asarray(keys).astype("U")),
             "native_logit.npy": wnpy(ad / "native_logit.npy", logit), "schema.json": wjson(ad / "schema.json", schema)}
    rec = {"status": "ACCEPTED", "context_id": ctx, "role": role, "source_bindings": {"model_sha256": msha},
           "outputs": {"files": files, "schema_digest": V.cdigest(schema), "rows": len(keys), "terms": q,
                       "Z_float_digest": V.float_digest(Z), "native_logit_float_digest": V.float_digest(logit),
                       "row_keys_digest": V.keys_digest(keys), "reconstruction_max_abs": 0.0}}
    h = wjson(ad / "receipt.json", rec)
    wjson(base / role / "completion.json", {"attempt": "attempt_1", "receipt_sha256": h})


def rehash_bundle(base, role):
    comp = json.loads((base / role / "completion.json").read_text())
    ad = base / role / comp["attempt"]
    rec = json.loads((ad / "receipt.json").read_text())
    for fn in rec["outputs"]["files"]:
        rec["outputs"]["files"][fn] = V.sha256_file(ad / fn)
    rec["outputs"]["schema_digest"] = V.cdigest(json.loads((ad / "schema.json").read_text()))
    h = wjson(ad / "receipt.json", rec)
    wjson(base / role / "completion.json", {"attempt": comp["attempt"], "receipt_sha256": h})


def write_fit(cell, b, beta, Z, y, lam, start, method_dir="attempt_1"):
    ad = cell / method_dir
    hh = wnpy(ad / "head.npy", np.concatenate([[b], beta]))
    out = {"b": b, "head_sha256": hh, "objective": obj(b, beta, Z, y, lam), "lambda": lam,
           "objective_start": obj(start[0], start[1], Z, y, lam), "start_sha256": V.start_digest(*start)}
    h = wjson(ad / "receipt.json", {"status": "ACCEPTED", "failure_category": None, "outputs": out})
    wjson(cell / "completion.json", {"attempt": method_dir, "receipt_sha256": h})
    return hh


def find_data():
    for seed in range(200):
        rng = np.random.default_rng(seed)
        n = 30
        rows = 100 + 3 * np.arange(n)
        cal = np.array([0] * 9 + [1] * 10 + [2] * 11)
        rng.shuffle(cal)
        y = (rng.random(n) < 0.45).astype(float)
        xs = [np.where(rng.random(n) < 0.8, y, 1 - y) for _ in range(2)]
        xp = np.where(rng.random(n) < 0.8, y, 1 - y)
        x2 = np.where(cal != 2, 1 - y, (rng.random(n) < 0.5).astype(float))
        ok = 0 < y.sum() < n
        for j in range(3):
            D = cal != j
            ok &= 0 < y[D].sum() < D.sum()
        for j, x in enumerate(xs):
            D = cal != j
            xd, yd = x[D], y[D]
            ok &= 0 < yd[xd == 0].sum() and yd[xd == 1].sum() < (xd == 1).sum() and (xd == 1).any() and (xd == 0).any()
            ok &= float(np.mean(xd * (yd - yd.mean()))) > 0
        ok &= 0 < y[xp == 0].sum() and y[xp == 1].sum() < (xp == 1).sum()
        ok &= float(np.mean(xp * (y - y.mean()))) > 0
        if ok:
            return rng, rows, cal, y, xs, x2, xp
    raise AssertionError("no synthetic data")


def build(tmp, timing=True, export=True):
    repo = Path(tmp)
    root = repo / "artifacts/termwise_comparison/v11"
    rng, rows, cal, y, xs, x2, xp = find_data()
    n = len(y)
    keys = np.array([f"k{r}" for r in rows])
    cdir = root / "private/contexts" / V.slug(CTX)
    perm = rng.permutation(n)
    tip = repo / "data" / V.slug(CTX) / "train_inputs.parquet"
    tip.parent.mkdir(parents=True)
    pd.DataFrame({"row_key": keys[perm], "row": rows[perm], "cal_fold": cal[perm], "z_base": rng.random(n)[perm],
                  "label": y[perm].astype(np.int8)}).to_parquet(tip, index=False)
    msha = {r: V.cdigest(f"model-{r}") for r in V.ROLES}
    Zc = [np.column_stack([np.full(n, 0.3), xs[0], -xs[0]]), np.column_stack([np.full(n, 0.3), xs[1], -xs[1]]),
          np.column_stack([np.full(n, 0.3), x2])]
    Zp = np.column_stack([xp, -xp, np.full(n, 0.7), xp])
    m = 12
    ekeys = np.array([f"e{i}" for i in range(m)])
    xe = (rng.random(m) < 0.5).astype(float)
    ZE = np.column_stack([xe, -xe, np.full(m, 0.7), xe])
    e = {"context_id": CTX, "block": "syn", "lane": "full", "n_train": n, "n_eval": m, "blocked": [],
         "train_inputs_path": str(tip.relative_to(repo)), "train_inputs_sha256": V.sha256_file(tip),
         "train_label_counts": {"n0": int(n - y.sum()), "n1": int(y.sum())},
         "eval_keys_digest": V.keys_digest(ekeys), "models": {r: {"model_sha256": msha[r]} for r in V.ROLES},
         "eval": {"rows": list(range(m))}}
    wjson(root / "intake/context_sources" / f"{V.slug(CTX)}.json", e)
    for role, Z, ic in (("parent", Zp, -0.25), ("c0", Zc[0], 0.1), ("c1", Zc[1], -0.4), ("c2", Zc[2], 0.05)):
        bundle(cdir / "extract", role, Z, keys, ic, msha[role], CTX)
    S, status, heads, lms = [], [], [], []
    for j in range(3):
        D, Vm = cal != j, cal == j
        Z, yd = Zc[j][D], y[D]
        lm, const = lmax_of(Z, yd)
        b0 = b0_of(yd)
        base = cdir / "fits" / f"c{j}"
        wjson(base / "path.json", {"j": j, "n_fit": int(D.sum()), "n_held": int(Vm.sum()), "lambda_max": lm,
                                   "lambdas": (TAU * lm).tolist(), "constant_indices": np.flatnonzero(const).tolist(),
                                   "b0": b0, "terms": Z.shape[1]})
        prev = (b0, np.zeros(Z.shape[1]))
        sums, st, hs = [], [], []
        for k in range(33):
            lam = float(TAU[k] * lm)
            cell = base / f"k{k:02d}"
            if k == 0 or lm == 0.0:
                wjson(cell / "alias.json", {"k": k, "tau": float(TAU[k]), "lambda": lam, "lambda_max": lm, "b0": b0,
                                            "constants": np.flatnonzero(const).tolist(), "optimizer_starts": 0})
                b, beta = b0, np.zeros(Z.shape[1])
                st.append("ALIAS")
            else:
                bb, s = solve_binary(Z[:, 1], yd, lam)
                b, beta = bb, np.array([0.0, s, 0.0])
                write_fit(cell, b, beta, Z, yd, lam, prev)
                st.append("FIT")
            sums.append(float(np.sum(loss(b, beta, Zc[j][Vm], y[Vm]))))
            hs.append((b, beta))
            prev = (b, beta)
        S.append(sums)
        status.append(st)
        heads.append(hs)
        lms.append(lm)
    N = [int((cal == j).sum()) for j in range(3)]
    Sa = np.asarray(S, np.float64)
    pooled = Sa.sum(axis=0) / np.asarray(N, np.float64).sum()
    mn = float(pooled.min())
    ties = [k for k in range(33) if pooled[k] <= mn + 1e-12]
    ksel = min(ties)
    assert ksel > 0
    wjson(cdir / "selection.json", {"fold_sums": S, "fold_counts": N, "pooled": pooled.tolist(), "minimum": mn,
                                    "tie_set": ties, "selected_k": ksel, "lambda_max_by_clone": lms,
                                    "status_grid": status, "evaluation_access": False, "context_id": CTX})
    lmp, constp = lmax_of(Zp, y)
    lamf = float(TAU[ksel] * lmp)
    bf, sf = solve_binary(xp, y, lamf)
    betaf = np.array([sf, 0.0, 0.0, 0.0])
    fd = cdir / "fits" / "final"
    start = (b0_of(y), np.zeros(4))
    hh = write_fit(fd, bf, betaf, Zp, y, lamf, start)
    wjson(cdir / "final.json", {"k": ksel, "tau": float(TAU[ksel]), "lambda_max": lmp, "lambda": lamf,
                                "constant_indices": np.flatnonzero(constp).tolist(), "kind": "NEW_FIT",
                                "head_path": str((fd / "attempt_1/head.npy").relative_to(repo)), "head_sha256": hh,
                                "b": bf, "n_active": 1, "objective": obj(bf, betaf, Zp, y, lamf)})
    refs = {}
    if timing:
        D0, V0 = cal != 0, cal == 0
        lm0, c0const = lmax_of(Zc[0][D0], y[D0])
        for slot, Z, yy, lam, head, Zout, const in (
                ("c0_k16", Zc[0][D0], y[D0], float(TAU[16] * lm0), heads[0][16], Zc[0][V0], c0const),
                ("c0_k32", Zc[0][D0], y[D0], float(TAU[32] * lm0), heads[0][32], Zc[0][V0], c0const),
                ("final", Zp, y, lamf, (bf, betaf), None, constp)):
            d = cdir / "refs" / slot
            rh = write_fit(d, head[0], head[1], Z, yy, lam, (b0_of(yy), np.zeros(Z.shape[1])))
            r = {"slot": slot, "kind": "SLSQP", "accepted": True, "objective_abs_diff": 0.0, "objective_agree": True,
                 "kkt_reference": kkt(head[0], head[1], Z, yy, lam, const), "reference_head_sha256": rh,
                 "disagreement": False}
            if Zout is not None:
                r.update({"heldout_prob_max_abs_diff": 0.0, "implementation_dependence": False})
            wjson(d / "reference.json", r)
            refs[slot] = r
    wjson(cdir / "context_result.json", {"context_id": CTX, "status": "COMPLETE", "selected_k": ksel,
                                         "final_kind": "NEW_FIT", "references": refs, "reference_disagreement": False})
    if export:
        bundle(cdir / "evaluation", "parent", ZE, ekeys, -0.25, msha["parent"], CTX)
        bundle(cdir / "reload", "parent", ZE, ekeys, -0.25, msha["parent"], CTX)
        logit = bf + ZE @ betaf
        prob = expit(logit)
        pp = cdir / "export" / f"{V.slug(CTX)}__TERMWISE_NNL1_LOCAL.parquet"
        pp.parent.mkdir(parents=True)
        pd.DataFrame({"context_id": [CTX] * m, "row_key": ekeys, "logit": logit, "probability": prob}).to_parquet(pp, index=False)
        f1 = wjson(root / "freeze/F1.json", {"admitted": {CTX: {"head_sha256": hh}}})
        ecomp = json.loads((cdir / "evaluation/parent/completion.json").read_text())
        erec = json.loads((cdir / "evaluation/parent" / ecomp["attempt"] / "receipt.json").read_text())
        side = {"context_id": CTX, "prediction_path": str(pp.relative_to(repo)), "prediction_sha256": V.sha256_file(pp),
                "rows": m, "ordered_row_keys_digest": V.keys_digest(ekeys), "logit_float_digest": V.float_digest(logit),
                "probability_float_digest": V.float_digest(prob), "f1_sha256": f1,
                "head_path": str((fd / "attempt_1/head.npy").relative_to(repo)), "head_sha256": hh,
                "parent_schema_digest": erec["outputs"]["schema_digest"],
                "evaluation_matrix_path": str((cdir / "evaluation/parent/attempt_1/Z.npy").relative_to(repo)),
                "evaluation_matrix_sha256": erec["outputs"]["files"]["Z.npy"], "saturated_probability_0": 0,
                "saturated_probability_1": 0, "evaluation_labels_read": False}
        if timing:
            side.update({"reference_final_E_prob_max_abs_diff": 0.0, "implementation_dependence": False})
        wjson(cdir / "export/sidecar.json", side)
        wjson(cdir / "export/reload_check.json", {"status": "IDENTICAL", "keys_identical": True, "Z_identical": True,
                                                  "native_logit_identical": True, "evaluation_labels_read": False})
    return {"repo": repo, "root": root, "cdir": cdir, "ksel": ksel, "Zc": Zc, "y": y, "cal": cal}


def train(f, timing=True):
    return V.verify_training_context(f["repo"], f["root"], CTX, [CTX] if timing else [])


def export(f):
    return V.verify_export_context(f["repo"], f["root"], CTX, [CTX], [CTX])


def checks(r):
    return {x["check"] for x in r["findings"]}


@pytest.fixture
def fx(tmp_path):
    return build(tmp_path)


def test_clean_training_and_export_pass_under_guards(fx, tmp_path):
    V.install_guards()
    try:
        rec, path = V.run("training", fx["repo"], fx["root"], None, 1, [CTX], [CTX], out_dir=tmp_path / "out")
        assert rec["findings"] == []
        assert rec["verification_complete"] and rec["all_passed"]
        assert rec["forbidden_calls_total"] == 0 and rec["optimizer_calls"] == 0
        assert rec["contexts_passed"] == [CTX]
        assert all(v > 0 for v in rec["required_executed"].values())
        assert rec["counts"]["clone_ratio_cells"] == 99 and rec["counts"]["fit_cells"] == 64
        assert rec["counts"]["alias_cells"] == 35 and rec["counts"]["reference_heads"] == 3
        rec2, _ = V.run("training", fx["repo"], fx["root"], None, 1, [CTX], [CTX], out_dir=tmp_path / "out")
        assert path.name == "training_verification_1.json" and _.name == "training_verification_2.json"
        rec, _ = V.run("export", fx["repo"], fx["root"], None, 1, [CTX], [CTX], out_dir=tmp_path / "out")
        assert rec["findings"] == [] and rec["verification_complete"] and rec["all_passed"]
        assert rec["required_executed"]["reload_check"] > 0
        import scipy.optimize
        with pytest.raises(V.ForbiddenCall):
            scipy.optimize.minimize(lambda x: 0.0, [0.0])
        import joblib
        with pytest.raises(V.ForbiddenCall):
            joblib.load("model.joblib")
        with pytest.raises(V.ForbiddenCall):
            pd.read_parquet(tmp_path / "cohort.parquet", columns=["row_key", "label"])
        with pytest.raises(V.ForbiddenCall):
            pd.read_parquet(fx["repo"] / "data" / V.slug(CTX) / "train_inputs.parquet")
        with pytest.raises(V.ForbiddenCall):
            pd.read_csv(tmp_path / "SMART.csv")
        assert V.FORBIDDEN["scipy.optimize.minimize"] >= 1
    finally:
        V.restore_guards()
    import scipy.optimize
    assert not scipy.optimize.minimize.__name__.startswith("forbidden")


def test_wrong_selected_k(fx):
    p = fx["cdir"] / "selection.json"
    s = json.loads(p.read_text())
    s["selected_k"] = (s["selected_k"] + 1) % 33
    p.write_text(json.dumps(s))
    assert "selected_k" in checks(train(fx))


def test_broken_tie_set(fx):
    p = fx["cdir"] / "selection.json"
    s = json.loads(p.read_text())
    s["tie_set"] = sorted(set(s["tie_set"]) | {32 if s["selected_k"] != 32 else 31})
    p.write_text(json.dumps(s))
    assert "tie_set" in checks(train(fx))


def test_selection_rule_pooled_and_ties():
    S = np.array([[1.0, 0.5], [9.0, 10.0], [0.0, 0.0]])
    N = [1, 10, 1]
    r = V.select_from_sums(S, N)
    assert r["selected_k"] == 0
    means = (S / np.array(N)[:, None]).mean(axis=0)
    assert int(np.argmin(means)) == 1
    base = np.zeros((3, 33)) + 5.0
    base[0, 3] -= 1.0
    base[0, 4] = base[0, 3] + 0.6e-12 * 3
    base[0, 5] = base[0, 3] + 1.2e-12 * 3
    r = V.select_from_sums(base, [1, 1, 1])
    assert r["tie_set"] == [3, 4] and r["selected_k"] == 3
    flat = np.ones((3, 33))
    assert V.select_from_sums(flat, [2, 3, 4])["selected_k"] == 0
    perm = np.random.default_rng(0).permutation(3)
    assert V.select_from_sums(base[perm], [1, 1, 1])["selected_k"] == 3


def _rewrite(fx, j, k, mutate):
    cell = fx["cdir"] / "fits" / f"c{j}" / f"k{k:02d}"
    comp = json.loads((cell / "completion.json").read_text())
    ad = cell / comp["attempt"]
    rec = json.loads((ad / "receipt.json").read_text())
    h = np.load(ad / "head.npy")
    h = mutate(h.copy())
    D = fx["cal"] != j
    Z, y = fx["Zc"][j][D], fx["y"][D]
    rec["outputs"]["head_sha256"] = wnpy(ad / "head.npy", h)
    rec["outputs"]["objective"] = obj(h[0], h[1:], Z, y, rec["outputs"]["lambda"])
    rec["outputs"]["b"] = float(h[0])
    wjson(cell / "completion.json", {"attempt": comp["attempt"], "receipt_sha256": wjson(ad / "receipt.json", rec)})


def test_kkt_violating_head(fx):
    def m(h):
        h[2] *= 1.01
        return h
    _rewrite(fx, 0, 10, m)
    r = train(fx)
    assert any(f["check"] == "kkt" and "c0/k10" in f["detail"] for f in r["findings"])


def test_positive_coefficient_on_constant_column(fx):
    def m(h):
        h[1] = 0.05
        return h
    _rewrite(fx, 1, 20, m)
    r = train(fx)
    assert any(f["check"] == "constants_zero" and "c1/k20" in f["detail"] for f in r["findings"])


def test_negative_coefficient_infeasible(fx):
    def m(h):
        h[3] = -1e-300
        return h
    _rewrite(fx, 0, 12, m)
    assert "feasibility" in checks(train(fx))


def test_tampered_hash(fx):
    p = fx["cdir"] / "extract/c1/attempt_1/Z.npy"
    b = bytearray(p.read_bytes())
    b[-1] ^= 1
    p.write_bytes(bytes(b))
    assert "file_hashes" in checks(train(fx))


def test_swapped_equal_width_schema(fx):
    a = fx["cdir"] / "extract/c0/attempt_1/schema.json"
    b = fx["cdir"] / "extract/c1/attempt_1/schema.json"
    ta, tb = a.read_text(), b.read_text()
    a.write_text(tb)
    b.write_text(ta)
    rehash_bundle(fx["cdir"] / "extract", "c0")
    rehash_bundle(fx["cdir"] / "extract", "c1")
    r = train(fx)
    assert "model_binding" in checks(r)
    assert "file_hashes" not in checks(r)


def test_swapped_whole_bundle(fx):
    a = fx["cdir"] / "extract/c0"
    b = fx["cdir"] / "extract/c1"
    a.rename(fx["cdir"] / "extract/tmp")
    b.rename(a)
    (fx["cdir"] / "extract/tmp").rename(b)
    assert "model_binding" in checks(train(fx))


def test_wrong_lambda_max(fx):
    p = fx["cdir"] / "fits/c0/path.json"
    s = json.loads(p.read_text())
    s["lambda_max"] *= 1 + 1e-12
    p.write_text(json.dumps(s))
    assert "lambda_max" in checks(train(fx))


def test_wrong_final_lambda(fx):
    p = fx["cdir"] / "final.json"
    s = json.loads(p.read_text())
    s["lambda"] *= 1 + 1e-9
    p.write_text(json.dumps(s))
    assert "lambdas" in checks(train(fx))


def test_missing_ratio_cell(fx):
    shutil.rmtree(fx["cdir"] / "fits/c0/k07")
    r = train(fx)
    assert "ratio_cells_present" in checks(r)
    assert "held_sums" in checks(r)


def test_stale_held_sum(fx):
    p = fx["cdir"] / "selection.json"
    s = json.loads(p.read_text())
    s["fold_sums"][1][5] += 1e-9
    p.write_text(json.dumps(s))
    assert "held_sums" in checks(train(fx))


def test_reference_objective_mismatch_and_missing(fx):
    p = fx["cdir"] / "refs/c0_k16/reference.json"
    s = json.loads(p.read_text())
    s["objective_abs_diff"] = 1e-6
    p.write_text(json.dumps(s))
    assert "reference_math" in checks(train(fx))
    (fx["cdir"] / "refs/final/reference.json").unlink()
    assert "reference_present" in checks(train(fx))


def test_export_tampered_logit(fx):
    cdir = fx["cdir"]
    pp = cdir / "export" / f"{V.slug(CTX)}__TERMWISE_NNL1_LOCAL.parquet"
    df = pd.read_parquet(pp)
    df["logit"] = df["logit"] + 1e-8
    df["probability"] = expit(df["logit"].to_numpy())
    pp.unlink()
    df.to_parquet(pp, index=False)
    sp = cdir / "export/sidecar.json"
    s = json.loads(sp.read_text())
    s.update({"prediction_sha256": V.sha256_file(pp), "logit_float_digest": V.float_digest(df["logit"].to_numpy()),
              "probability_float_digest": V.float_digest(df["probability"].to_numpy())})
    sp.write_text(json.dumps(s))
    r = export(fx)
    assert "export_logits" in checks(r)
    assert "prediction_hash" not in checks(r)


def test_export_swapped_schema(fx):
    cdir = fx["cdir"]
    shutil.copy(cdir / "extract/c0/attempt_1/schema.json", cdir / "evaluation/parent/attempt_1/schema.json")
    rehash_bundle(cdir / "evaluation", "parent")
    c = checks(export(fx))
    assert "model_binding" in c and "eval_schema" in c


def test_export_eval_keys_digest_and_reload(fx):
    cdir = fx["cdir"]
    ad = cdir / "reload/parent/attempt_1"
    lg = np.load(ad / "native_logit.npy")
    Z = np.load(ad / "Z.npy")
    Z[0, 0] += 1.0
    lg[0] += 1.0
    wnpy(ad / "Z.npy", Z)
    wnpy(ad / "native_logit.npy", lg)
    rehash_bundle(cdir / "reload", "parent")
    rec = json.loads((ad / "receipt.json").read_text())
    rec["outputs"]["Z_float_digest"] = V.float_digest(Z)
    rec["outputs"]["native_logit_float_digest"] = V.float_digest(lg)
    wjson(cdir / "reload/parent/completion.json", {"attempt": "attempt_1", "receipt_sha256": wjson(ad / "receipt.json", rec)})
    sp = fx["root"] / "intake/context_sources" / f"{V.slug(CTX)}.json"
    e = json.loads(sp.read_text())
    e["eval_keys_digest"] = V.keys_digest(["other"])
    sp.write_text(json.dumps(e))
    r = export(fx)
    c = checks(r)
    assert "reload_check" in c and "eval_keys_digest" in c
    assert not any(f["check"] == "file_hashes" for f in r["findings"])


def test_freeze_numbering_and_binding(tmp_path):
    repo = tmp_path
    for p in V.OWN_FILES:
        (repo / p).parent.mkdir(parents=True, exist_ok=True)
        (repo / p).write_text(p)
    root = repo / "root"
    p1 = V.write_freeze(repo, root)
    p2 = V.write_freeze(repo, root)
    assert p1.name == "VERIFY_FREEZE_1.json" and p2.name == "VERIFY_FREEZE_2.json"
    assert V.require_freeze(repo, root)["freeze_digest"] == json.loads(p2.read_text())["freeze_digest"]
    (repo / V.OWN_FILES[0]).write_text("changed")
    with pytest.raises(RuntimeError):
        V.require_freeze(repo, root)
