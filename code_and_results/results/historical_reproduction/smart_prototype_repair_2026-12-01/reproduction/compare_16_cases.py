import json

D = "docs/results/smart_prototype_repair_2026-12-01"
old = json.load(open("docs/results/smart_overnight_2026-12-01/term_reweighting/synthetic_results.json"))
new = json.load(open(f"{D}/synthetic_rerun/synthetic_results.json"))
rows = []
for a, b in zip(old["runs"], new["runs"], strict=True):
    assert (a["case"], a["lambda"]) == (b["case"], b["lambda"])
    rows.append({"case": a["case"], "lambda": a["lambda"], "termination_old": a["termination"],
                 "termination_new": b["termination"], "converged_old": a["converged"], "converged_new": b["converged"],
                 "precheck_new": b["precheck"], "iterations_old": a["iterations"], "iterations_new": b["iterations"],
                 "objective_abs_diff": abs(a["objective"] - b["objective"]), "kkt_old": a["kkt_residual"],
                 "kkt_new": b["kkt_residual"], "objective_gap_vs_reference_new": b["objective_gap"],
                 "reference_kkt_new": b["reference_kkt_residual"]})
out = {"comparison": "1e08642 overnight synthetic_results.json vs repaired rerun (same 16 fixtures/seeds)", "runs": rows,
       "max_objective_abs_diff": max(r["objective_abs_diff"] for r in rows),
       "identical_termination_iterations": all(r["termination_old"] == r["termination_new"] and
                                               r["iterations_old"] == r["iterations_new"] for r in rows),
       "max_kkt_new": max(r["kkt_new"] for r in rows)}
json.dump(out, open(f"{D}/synthetic_rerun/old_vs_new_16_cases.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("max_objective_abs_diff", "identical_termination_iterations", "max_kkt_new")}))
