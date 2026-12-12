import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path.cwd()
D = REPO / "docs/results/smart_prototype_repair_2026-12-01"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True, cwd=REPO).stdout


checks = []


def check(name, ok, detail=""):
    checks.append({"check": name, "pass": bool(ok), "detail": detail})


check("assignment sha256", sha("docs/CLAUDE_SYNTHETIC_REPAIR_AND_CONFERENCE_DIAGNOSTICS_2026-12-01.md") ==
      "365a3476f53bdf5e4841d8f9985af2397e9d44536b2961267c8434836e7a3cc2")
src = REPO / "docs/results/smart_conference_failure_diagnosis_2026-12-01"
rec = json.loads((src / "package_receipt.json").read_text())
bad = [f["path"] for f in rec["files"] if sha(src / f["path"]) != f["sha256"]]
check("diagnosis package files match its receipt", not bad, ",".join(bad))
check("diagnosis package unmodified in working tree", git("status", "--porcelain", "--", str(src)) == "")
for pkg in ("docs/results/smart_overnight_2026-12-01", "docs/results/smart_methods_evidence_2026-12-01",
            "docs/results/smart_recipe_shrinkage_v6"):
    check(f"{pkg} unmodified in working tree", git("status", "--porcelain", "--", pkg) == "")
intake = json.loads((D / "intake.json").read_text())
for f, h in intake["historical_code_sha256_at_1e08642"].items():
    blob = subprocess.run(["git", "show", f"1e08642:{f}"], capture_output=True, cwd=REPO).stdout
    check(f"historical hash at 1e08642: {f}", hashlib.sha256(blob).hexdigest() == h)
ov = json.loads((REPO / "docs/results/smart_overnight_2026-12-01/package_receipt.json").read_text())
ov_txt = json.dumps(ov)
check("overnight receipt still records the 1e08642 optimizer hash (not rewritten)",
      intake["historical_code_sha256_at_1e08642"]["src/ecg_smart_term_reweighting_prototype/optimizer.py"] in ov_txt)
smap = json.loads((D / "figures/source_map.json").read_text())
mism = [k for k, h in smap["outputs"].items() if sha(D / "figures" / k) != h]
check("figure files match source_map output hashes", not mism, ",".join(mism))
check("renderer hash matches source_map", sha("scripts/smart_conference_diagnostics/render.py") == smap["renderer_sha256"])
for rel, v in smap["authenticated_sources"].items():
    if rel != "package_receipt.json":
        check(f"figure source {rel} hash", sha(src / rel) == v["sha256"])
fa = smap["figures"]["figA_fixed_alpha_bce"]["rows"]
check("figure A has 20 points (2 lanes x 2 views x 5 alphas)", len(fa) == 20)
fb = smap["figures"]["figB_conservative_allowance"]["rows"]
check("figure B has 45 contexts; zero-gap contexts carry no finite ratio",
      len(fb) == 45 and all((r["allowance_to_positive_gap"] is None) == r["zero_gap"] for r in fb))


def exit_code(p):
    lines = [ln for ln in Path(p).read_text().splitlines() if ln.startswith("EXIT ")]
    return int(lines[-1].split()[1]) if lines else None


post = sorted((D / "receipts").glob("pytest_POST_FIX_*.txt"))
check("latest post-fix pytest receipt exit 0", post and exit_code(post[-1]) == 0, post[-1].name if post else "")
check("latest post-fix receipt is repair 2", bool(post) and post[-1].name == "pytest_POST_FIX_repair2.txt")
sw = json.loads((D / "reproduction/sweep_repair2.json").read_text())
lp = {(r["data"], r["scale"], r["count"]): r["value"] for r in sw["lp_verdicts"]}
check("sweep: every repair-2 LP verdict correct, none indeterminate",
      all(lp[(d, s, "repair2_correct")] == lp[(d, s, "datasets")] and lp[(d, s, "repair2_indeterminate")] == 0
          for d, s, c in lp if c == "datasets"))
fo = sw["fits_old_vs_repair2"]
check("sweep: 0 old-vs-repair-2 fit differences", fo["configurations"] >= 800 and not fo["lambda_positive_differences"]
      and not fo["lambda_zero_differences"], str(fo["configurations"]))
fx = REPO / "artifacts/smart_overnight/2026-12-01/term_reweighting/last_fixture.npz"
check("overnight scratch fixture not modified after acknowledgment (if present)",
      (not fx.exists()) or datetime.fromtimestamp(fx.stat().st_mtime, timezone.utc) <
      datetime(2026, 12, 2, 5, 45, 51, tzinfo=timezone.utc))
check("pre-fix attempt-2 receipt exit 1 (regressions failed on 1e08642)",
      exit_code(D / "receipts/pytest_repair_tests_PRE_FIX_attempt2.txt") == 1)
check("runner default-path refusal exit 2", exit_code(D / "receipts/runner_default_paths_refusal.txt") == 2)
cmp = json.loads((D / "synthetic_rerun/old_vs_new_16_cases.json").read_text())
check("16 toy cases: identical termination/iterations and objective diff 0",
      len(cmp["runs"]) == 16 and cmp["identical_termination_iterations"] and cmp["max_objective_abs_diff"] == 0.0)
sr = json.loads((D / "synthetic_rerun/synthetic_results.json").read_text())
check("16 toy cases all converged with KKT <= 1e-7", sr["all_converged"] and max(r["kkt_residual"] for r in sr["runs"]) <= 1e-7)
old = json.loads((D / "reproduction/old_1e08642_paths.json").read_text())["cases"]
new = json.loads((D / "reproduction/repaired_paths.json").read_text())["cases"]
check("old step0 NaN/inf cases timed out", all(old[k]["kind"] == "timeout_killed" for k in ("step0_nan", "step0_inf")))
check("repaired harness: no case timed out", all(v["kind"] != "timeout_killed" for v in new.values()))
check("repaired harness: unsuccessful LP stubs are indeterminate",
      all(new[f"lp_stub_status{s}"]["termination"] == "separability_precheck_indeterminate"
          for s in ("1_iteration_limit", "2_infeasible", "3_unbounded", "4_numerical")))
owned = [p for p in D.rglob("*") if p.is_file() and p.suffix in {".md", ".json", ".csv", ".py", ".txt", ".svg"}]
owned += [REPO / p for p in ("src/ecg_smart_term_reweighting_prototype/optimizer.py",
                             "scripts/smart_term_reweighting_synthetic.py",
                             "scripts/smart_conference_diagnostics/render.py",
                             "tests/test_smart_term_reweighting_repair.py")]
crlf = [str(p.relative_to(REPO)) for p in owned if b"\r\n" in p.read_bytes()]
check("no CRLF in owned text files", not crlf, ",".join(crlf))
trail = [str(p.relative_to(REPO)) for p in owned if p.suffix in {".md", ".py", ".json", ".csv"} and
         any(ln != ln.rstrip() for ln in p.read_text().splitlines())]
check("no trailing whitespace in owned md/py/json/csv", not trail, ",".join(trail))
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+" + "@" + r"[A-Za-z0-9-]+\.(com|org|net|edu|io)\b")
email_like = [str(p.relative_to(REPO)) for p in owned if EMAIL.search(p.read_text(errors="ignore"))]
check("no email addresses in owned files", not email_like, ",".join(email_like))
out = {"created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
       "all_pass": all(c["pass"] for c in checks), "checks": checks,
       "scope": intake["scope"]}
(D / "verification.json").write_text(json.dumps(out, indent=1) + "\n")
files = sorted(p for p in D.rglob("*") if p.is_file() and p.name != "package_receipt.json")
code = ["src/ecg_smart_term_reweighting_prototype/optimizer.py", "scripts/smart_term_reweighting_synthetic.py",
        "scripts/smart_conference_diagnostics/render.py", "tests/test_smart_term_reweighting_repair.py",
        "tests/test_smart_term_reweighting_synthetic.py"]
receipt = {"status": "PROTOTYPE_REPAIR_AND_DIAGNOSTIC_FIGURES_COMPLETE" if out["all_pass"] else "VERIFICATION_FAILED",
           "created_utc": out["created_utc"], "prior_code_commit": "1e08642",
           "prior_code_hashes_at_1e08642": intake["historical_code_sha256_at_1e08642"],
           "files": [{"path": str(p.relative_to(D)), "sha256": sha(p), "bytes": p.stat().st_size} for p in files],
           "code": {c: sha(c) for c in code}}
(D / "package_receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
print(json.dumps({"all_pass": out["all_pass"], "failed": [c for c in checks if not c["pass"]], "files": len(files)}))
sys.exit(0 if out["all_pass"] else 1)
