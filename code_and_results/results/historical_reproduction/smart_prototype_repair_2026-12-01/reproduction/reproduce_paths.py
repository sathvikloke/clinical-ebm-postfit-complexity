import json
import subprocess
import sys
import time

PRELUDE = r"""
import sys, json, warnings
warnings.simplefilter("ignore")
sys.path.insert(0, SRC)
import numpy as np
from ecg_smart_term_reweighting_prototype import optimizer as O
rng = np.random.default_rng(7)
n, p = 60, 3
X = rng.normal(size=(n, p))
y = (rng.random(n) < 1 / (1 + np.exp(-(X @ np.array([1.0, 0.0, 0.5]) - 0.3)))).astype(float)
o = 0.1 * rng.normal(size=n)
def report(res):
    if hasattr(res, "termination"):
        out = {"kind": "returned", "termination": res.termination, "converged": bool(res.converged),
               "iterations": int(res.iterations), "w_len": int(np.size(res.w)),
               "w_finite": bool(np.isfinite(res.w).all()), "b_finite": bool(np.isfinite(res.b)),
               "objective": None if not np.isfinite(res.objective) else float(res.objective)}
    else:
        out = {"kind": "returned_value", "value": repr(res)}
    print("RESULT " + json.dumps(out))
"""

STUB = r"""
import scipy.optimize
class _R:  # controlled stand-in for scipy.optimize.OptimizeResult
    def __init__(self, status, fun, message):
        self.status, self.fun, self.message, self.success = status, fun, message, status == 0
        self.x = None
def _stub(*a, **k):
    return _R(STATUS, FUN, "stubbed status %d" % STATUS)
scipy.optimize.linprog = _stub
"""

CASES = {
    "valid_reference": "report(O.fit(X, y, o, 0.01))",
    "step0_nan": "report(O.fit(X, y, o, 0.01, step0=float('nan')))",
    "step0_inf": "report(O.fit(X, y, o, 0.01, step0=float('inf')))",
    "step0_zero": "report(O.fit(X, y, o, 0.01, step0=0.0))",
    "step0_negative": "report(O.fit(X, y, o, 0.01, step0=-1.0))",
    "step0_bool": "report(O.fit(X, y, o, 0.01, step0=True))",
    "b0_nan": "report(O.fit(X, y, o, 0.01, b0=float('nan')))",
    "b0_inf": "report(O.fit(X, y, o, 0.01, b0=float('inf')))",
    "w0_short_broadcast": "report(O.fit(X, y, o, 0.01, w0=[0.5]))",
    "w0_long": "report(O.fit(X, y, o, 0.01, w0=[0.5, 0.5, 0.5, 0.5]))",
    "w0_2d": "report(O.fit(X, y, o, 0.01, w0=[[0.5, 0.5, 0.5]]))",
    "w0_nan": "report(O.fit(X, y, o, 0.01, w0=[0.5, float('nan'), 0.5]))",
    "w0_bool": "report(O.fit(X, y, o, 0.01, w0=[True, False, True]))",
    "w0_string": "report(O.fit(X, y, o, 0.01, w0=['1', '0', '1']))",
    "w0_negative_finite": "report(O.fit(X, y, o, 0.01, w0=[-1.0, 0.5, 0.5]))",
    "tol_nan": "report(O.fit(X, y, o, 0.01, tol=float('nan'), max_iter=50))",
    "tol_zero": "report(O.fit(X, y, o, 0.01, tol=0.0, max_iter=50))",
    "tol_negative": "report(O.fit(X, y, o, 0.01, tol=-1.0, max_iter=50))",
    "max_iter_bool": "report(O.fit(X, y, o, 0.01, max_iter=True))",
    "max_iter_float": "report(O.fit(X, y, o, 0.01, max_iter=2.5))",
    "max_iter_zero": "report(O.fit(X, y, o, 0.01, max_iter=0))",
    "max_iter_negative": "report(O.fit(X, y, o, 0.01, max_iter=-3))",
    "lp_stub_status1_iteration_limit": "STATUS, FUN = 1, 0.0\n" + STUB + "report(O.fit(X, y, o, 0.0))",
    "lp_stub_status2_infeasible": "STATUS, FUN = 2, float('nan')\n" + STUB + "report(O.fit(X, y, o, 0.0))",
    "lp_stub_status3_unbounded": "STATUS, FUN = 3, float('nan')\n" + STUB + "report(O.fit(X, y, o, 0.0))",
    "lp_stub_status4_numerical": "STATUS, FUN = 4, float('nan')\n" + STUB + "report(O.fit(X, y, o, 0.0))",
    "lp_stub_status0_zero_optimum": "STATUS, FUN = 0, -0.0\n" + STUB + "report(O.fit(X, y, o, 0.0))",
    "lp_real_overlapping_lambda0": "report(O.fit(X, y, o, 0.0))",
    "lp_real_separable_lambda0": "y2 = (X[:, 0] > 0).astype(float)\nreport(O.fit(X, y2, o, 0.0))",
}


def run(src, timeout):
    out = {}
    for name, body in CASES.items():
        code = "SRC = %r\n" % src + PRELUDE + body
        t0 = time.monotonic()
        try:
            cp = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout)
            el = time.monotonic() - t0
            line = [ln for ln in cp.stdout.splitlines() if ln.startswith("RESULT ")]
            rec = {"exit_code": cp.returncode, "elapsed_s": round(el, 3)}
            if line:
                rec.update(json.loads(line[-1][7:]))
            else:
                err = [ln for ln in cp.stderr.strip().splitlines() if ln.strip()]
                rec.update({"kind": "raised", "exception": err[-1][:300] if err else ""})
        except subprocess.TimeoutExpired:
            rec = {"kind": "timeout_killed", "timeout_s": timeout, "elapsed_s": round(time.monotonic() - t0, 3)}
        out[name] = rec
        print(name, json.dumps(rec), flush=True)
    return out


if __name__ == "__main__":
    src, dest = sys.argv[1], sys.argv[2]
    timeout = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0
    res = run(src, timeout)
    with open(dest, "w") as fh:
        json.dump({"src": src, "timeout_s": timeout, "python": sys.version.split()[0], "cases": res}, fh, indent=1)
