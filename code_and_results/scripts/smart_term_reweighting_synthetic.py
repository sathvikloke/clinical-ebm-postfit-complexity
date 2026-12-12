#!/usr/bin/env python








from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from ecg_smart_term_reweighting_prototype import adapter as A  # noqa: E402
from ecg_smart_term_reweighting_prototype import optimizer as O  # noqa: E402

OUT = REPO / "docs/results/smart_overnight_2026-12-01/term_reweighting"
SCRATCH = REPO / "artifacts/smart_overnight/2026-12-01/term_reweighting"


def fixture(seed, n=1000, p=8, rho=0.0, offset_scale=0.5, intercept=-2.5):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, p))
    if rho:
        Z[:, 1] = rho * Z[:, 0] + np.sqrt(1 - rho ** 2) * Z[:, 1]
    o = offset_scale * rng.normal(size=n)
    w = np.r_[0.8, 0.0, 0.5, np.zeros(p - 3)]
    y = (rng.random(n) < 1 / (1 + np.exp(-(intercept + o + Z @ w)))).astype(int)
    return Z, y, o


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--scratch-dir", type=Path, default=SCRATCH)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    out_dir = args.out_dir if args.out_dir.is_absolute() else REPO / args.out_dir
    scratch = args.scratch_dir if args.scratch_dir.is_absolute() else REPO / args.scratch_dir
    existing = [q for q in (out_dir / "synthetic_results.json", scratch / "last_fixture.npz") if q.exists()]
    if existing and not args.overwrite:
        print(f"refusing to replace existing {', '.join(map(str, existing))} (use --overwrite)")
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    runs = []
    cases = [("baseline", dict(seed=101)), ("correlated_rho0.999", dict(seed=102, rho=0.999)),
             ("extreme_offsets", dict(seed=103, offset_scale=20.0)), ("rarer_events_intercept_-4.0", dict(seed=104, intercept=-4.0))]
    for name, kw in cases:
        X, y, o = fixture(**kw)
        tr = O.fit_transform(X)
        Xs = tr.apply(X)
        for lam in (0.0, 0.001, 0.01, 0.1):
            t = time.perf_counter()
            f = O.fit(Xs, y, o, lam)
            secs = time.perf_counter() - t
            r = O.reference_fit(Xs, y, o, lam)
            runs.append({"case": name, "seed": kw["seed"], "n": len(y), "events": int(y.sum()), "lambda": lam,
                         "converged": f.converged, "termination": f.termination, "iterations": f.iterations,
                         "precheck": f.precheck, "warm_start_projected": f.warm_start_projected,
                         "kkt_residual": f.kkt_residual, "objective": f.objective,
                         "reference_objective": r["objective"], "objective_gap": f.objective - r["objective"],
                         "reference_success_flag": r["success"],
                         "reference_kkt_residual": O.kkt(r["b"], r["w"], Xs, y, o, lam),
                         "event_rate": float(y.mean()),
                         "max_logit_gap_vs_reference": float(np.max(np.abs((f.b + Xs @ f.w) - (r["b"] + Xs @ r["w"])))),
                         "nonzero_weights": int((f.w > 0).sum()), "final_step": f.step_sizes[-1] if f.step_sizes else None,
                         "seconds_synthetic_hardware": secs})
    np.savez(scratch / "last_fixture.npz", X=Xs, y=y, o=o)
    test_files = ["tests/test_smart_term_reweighting_synthetic.py", "tests/test_smart_term_reweighting_repair.py"]
    tests = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *test_files], cwd=REPO,
                           capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(REPO / "src")})
    out = {"label": "SYNTHETIC ONLY - implementation properties, not clinical evidence",
           "objective": "mean(logaddexp(0,b+o+Xw) - y(b+o+Xw)) + lambda*sum(w), w>=0, b free (L1 pulls toward 0)",
           "solver": "FISTA + backtracking + gradient restart; stop at KKT<=1e-7; max_iter 5000 = nonconverged",
           "runs": runs, "all_converged": all(r["converged"] for r in runs),
           "max_objective_gap_vs_reference": max(abs(r["objective_gap"]) for r in runs),
           "gap_note": "negative gap = prototype objective lower than reference; check reference_kkt_residual "
                       "before attributing a gap to the prototype",
           "pytest": {"exit_code": tests.returncode, "files": test_files,
                      "summary": tests.stdout.strip().splitlines()[-1]},
           "clinical_fits": 0, "clinical_inference_calls": 0, "clinical_outcome_reads": 0,
           "synthetic_optimizer_fits": len(runs), "synthetic_reference_fits": len(runs)}
    (out_dir / "synthetic_results.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("all_converged", "max_objective_gap_vs_reference", "pytest",
                                         "synthetic_optimizer_fits")}))
    return 0 if out["all_converged"] and tests.returncode == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
