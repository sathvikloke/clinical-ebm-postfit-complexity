import importlib.machinery
import importlib.util
import json
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

warnings.simplefilter("ignore")
REPO = Path.cwd()
D = REPO / "docs/results/smart_prototype_repair_2026-12-01"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path, loader=importlib.machinery.SourceFileLoader(name, str(path)))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


OLD = load("opt_old", REPO / "artifacts/smart_prototype_repair/2026-12-01/old_src/ecg_smart_term_reweighting_prototype/optimizer.py")
C0 = load("opt_c0", D / "review/pre_review_repair1/optimizer_repair1.py.txt")
NEW = load("opt_new", REPO / "src/ecg_smart_term_reweighting_prototype/optimizer.py")


def lp_sweep():
    res = Counter()
    for kind in ("separable", "overlapping"):
        for n in (30, 300, 1500):
            for scale in (1e-10, 1e-6, 1.0, 1e6):
                for seed in range(20):
                    rng = np.random.default_rng(seed * 7 + n)
                    X = rng.normal(size=(n, 2))
                    y = (X[:, 0] + 0.3 * X[:, 1] > 0).astype(float) if kind == "separable" else \
                        (rng.random(n) < 0.4).astype(float)
                    Xs = X * scale
                    old = "separable" if OLD.separable(Xs, y) else "not_separable"
                    r1 = C0.separability_check(Xs, y).verdict
                    r2 = NEW.separability_check(Xs, y).verdict
                    expected = "separable" if kind == "separable" else "not_separable"
                    res[(kind, scale, "old_correct")] += old == expected
                    res[(kind, scale, "repair1_correct")] += r1 == expected
                    res[(kind, scale, "repair1_indeterminate")] += r1 == "indeterminate"
                    res[(kind, scale, "repair2_correct")] += r2 == expected
                    res[(kind, scale, "repair2_indeterminate")] += r2 == "indeterminate"
                    res[(kind, scale, "datasets")] += 1
    return [{"data": k[0], "scale": k[1], "count": k[2], "value": v} for k, v in sorted(res.items(), key=str)]


def fit_sweep():
    diffs, total, lam0_changes = [], 0, []
    for seed in range(30):
        rng = np.random.default_rng(1000 + seed)
        n, p = int(rng.integers(30, 400)), int(rng.integers(1, 7))
        X = rng.normal(size=(n, p)) * 10 ** rng.uniform(-2, 3)
        o = rng.normal(size=n) * (20 if seed % 5 == 0 else 0.5)
        y = (rng.random(n) < 1 / (1 + np.exp(-(X[:, 0] / (np.std(X[:, 0]) + 1e-12) + o - 1)))).astype(float)
        if y.min() == y.max():
            continue
        for lam in (0.0, 1e-4, 0.01, 0.3):
            for kw in (dict(), dict(step0=1e-3), dict(step0=1e6), dict(w0=np.full(p, 0.5)), dict(w0=-np.ones(p)),
                       dict(max_iter=7), dict(tol=1e-12)):
                a, b = OLD.fit(X, y, o, lam, **kw), NEW.fit(X, y, o, lam, **kw)
                total += 1
                same = (a.termination == b.termination and a.iterations == b.iterations and
                        np.array_equal(np.asarray(a.b), np.asarray(b.b), equal_nan=True) and
                        np.array_equal(a.w, b.w, equal_nan=True) and
                        np.array_equal(np.asarray(a.objective), np.asarray(b.objective), equal_nan=True))
                if not same:
                    rec = {"seed": seed, "lam": lam, "kw": {k: (v.tolist() if hasattr(v, "tolist") else v)
                                                            for k, v in kw.items()},
                           "old": [a.termination, a.iterations], "new": [b.termination, b.iterations, b.precheck]}
                    (lam0_changes if lam == 0.0 else diffs).append(rec)
    return {"configurations": total, "lambda_positive_differences": diffs, "lambda_zero_differences": lam0_changes}


if __name__ == "__main__":
    out = {"label": "SYNTHETIC toy sweep; old = 1e08642, repair1 = pre-review repair, repair2 = final",
           "lp_verdicts": lp_sweep(), "fits_old_vs_repair2": fit_sweep()}
    (D / "reproduction/sweep_repair2.json").write_text(json.dumps(out, indent=1) + "\n")
    fs = out["fits_old_vs_repair2"]
    print(json.dumps({"fit_configurations": fs["configurations"],
                      "lambda_positive_differences": len(fs["lambda_positive_differences"]),
                      "lambda_zero_differences": fs["lambda_zero_differences"]}))
    for r in out["lp_verdicts"]:
        print(r["data"], r["scale"], r["count"], r["value"])
