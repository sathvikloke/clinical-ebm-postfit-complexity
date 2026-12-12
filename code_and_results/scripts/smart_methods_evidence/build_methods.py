#!/usr/bin/env python






from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs/results/smart_methods_evidence_2026-12-01"
A6 = "docs/results/smart_recipe_analysis_v6"
E6 = "docs/results/smart_recipe_shrinkage_v6"
REPORT = "docs/results/SMART_RECIPE_SHRINKAGE_V6_CODEX_ANALYSIS_2026-11-30.md"
REVIEW = "docs/results/SMART_V6_ANALYSIS_NUMERICAL_REVIEW_2026-11-30.md"
ELIG = "docs/research/SMART_V6_VALIDATION_ELIGIBILITY_2026-11-29.md"
RET = "docs/results/SMART_RECIPE_SHRINKAGE_V6_RETURN_2026-11-29.md"
SRC_PAPER = "https://pmc.ncbi.nlm.nih.gov/articles/PMC10353937/"

CONSUMED = [REPORT, REVIEW, ELIG, RET, f"{A6}/package_receipt.json", f"{A6}/interpretation.json",
            f"{A6}/ANALYSIS_FREEZE.json", f"{A6}/tables/arm_bands.csv", f"{A6}/tables/contrast_bands.csv",
            f"{A6}/tables/relative_bce_bands.csv", f"{A6}/tables/training_amount_interaction_bands.csv",
            f"{A6}/tables/selected_alpha.csv", f"{E6}/methods_evidence.md", f"{E6}/fit_counts.json",
            f"{E6}/runtime.json", f"{E6}/coverage.json", f"{E6}/data_eligibility.csv",
            "src/ecg_smart_recipe_v6/selectors.py", "src/ecg_smart_recipe_v6/pipeline.py"]


def sha(rel):
    return hashlib.sha256((REPO / rel).read_bytes()).hexdigest()


H = {r: sha(r) for r in CONSUMED}

ME = f"{E6}/methods_evidence.md"
FACTS = [
    ("F01", "dataset", "4,026 released SMART derivation records with 210 OMI events (label Outcome_Occlusion_MI) and 74 "
     "ordered predictors: age plus 73 released ECG measurements; not raw waveforms or home-device recordings.", ME,
     "## Executable method / **Data:**", "sealed execution packet", "SMART derivation release only",
     "Feature units and some semantics unresolved (SMART_V6_VALIDATION_ELIGIBILITY memo, Existing evidence)."),
    ("F02", "grouping", "4,023 exact original full-predictor-vector groups are a leakage precaution; they are not "
     "verified patient or site identifiers.", REPORT, "## Completed work and numerical scope, paragraph 3",
     "Codex report", "all lanes", "Patient/site clustering unidentifiable in the release."),
    ("F03", "target_definition", "The released OMI outcome follows the SMART source study definition (TIMI 0-1 "
     "culprit, plus a specified TIMI-2/severe-stenosis/troponin branch per the eligibility memo); the source "
     "publication is the authority for exact branches.", ELIG, "## Existing evidence and eligibility rule (cites "
     + SRC_PAPER + ")", "secondary summary of source paper", "SMART derivation",
     "Exact branch wording to be confirmed against the source paper methods (literature lane L2 / P0001)."),
    ("F04", "partitions", "Original outer repeats 2027-2029 x folds 0-4; full parents use the outer training set, "
     "half parents use the v4 complementary halves of it; all evaluated on the unchanged outer fold; original three "
     "calibration folds per parent.", ME, "## Executable method / **Partitions:**", "sealed execution packet",
     "full and half lanes", "Outer folds overlap across repeats; halves share outer rows."),
    ("F05", "parent_recipe", "Fixed native EBM recipe interactions=50, max_interaction_bins=16, max_bins=128, "
     "reg_lambda=1 with inherited REG settings (max_rounds 5000, early stopping 100, learning rate 0.015, "
     "max_leaves 2, min_samples_leaf 20, smoothing 75/75, greedy_ratio 10, missing separate, 4 group-safe bags, "
     "seed salt smart_repair_dev_v2).", ME, "## Executable method / **Fixed recipe:**", "sealed execution packet",
     "all 45 parents (12 new, 33 reused signature-matched)", "Full and half fits differ in subsets, seeds, bags."),
    ("F06", "calibration_cloning", "Calibration OOF scores come only from three calibration clones per parent, each "
     "fit on its calibration-fold training rows and scored on its held rows; never from the parent on its own "
     "training rows.", ME, "## Executable method / **Calibration:**; ## What each fitted operation could see",
     "sealed execution packet", "all parents", None),
    ("F07", "sigmoid_calibration", "Sigmoid on clipped logit (clip 1e-15), pinned sklearn 1.6.1 prior smoothing "
     "and optimizer; three meta-fold sigmoids plus one final sigmoid per profile; no positive-slope constraint.", ME,
     "## Executable method / **Calibration:**", "sealed execution packet", "225 profiles (260 new + 640 reused fits)",
     None),
    ("F08", "alpha_profile", "RAW profile z_alpha = z_base + (alpha-1) * sum of the fitted model's original pair "
     "contributions under its native bin mapping, alpha in {0,0.25,0.5,0.75,1}; alpha 0 removes pair terms from "
     "the fitted model (it is not a refit additive EBM); alpha 1 is GLOBAL.", ME, "## Executable method / **RAW "
     "profile:**", "sealed execution packet", "all contexts",
     "Positive alpha retains selected interaction identities; no physiological independence implied."),
    ("F09", "selector_RAW_ADAPT", "RAW_ADAPT: minimum mean of three held-meta-fold BCEs; smallest alpha within "
     "1e-12 of the minimum.", "src/ecg_smart_recipe_v6/selectors.py", "module docstring + select()",
     "verified code text", "45 selector records", None),
    ("F10", "selector_RAW_1SE_BASELINE", "RAW_1SE_BASELINE: largest alpha whose mean meta-fold BCE <= m_best + "
     "std(three a_best fold losses, ddof=1)/sqrt(3) + 1e-12. Larger alpha means less departure from the fitted "
     "model, not fewer terms; the allowance is a training heuristic, not an inferential statement.",
     "src/ecg_smart_recipe_v6/selectors.py", "select(): s_best, threshold, eligible, a_cons", "verified code text",
     "45 selector records", None),
    ("F11", "selector_outcome", "RAW_1SE_BASELINE selected alpha 1 in 15/15 full and 29/30 half contexts; the one "
     "half exception selected alpha 0.5.", REPORT, "## Primary result, paragraph 1-2", "Codex report",
     "selected_alpha.csv", None),
    ("F12", "policy", "Lowest candidate cutoff among unique calibrated training-OOF scores plus nextafter(max) with "
     "training specificity >= 0.90; positive iff p >= cutoff; no outer-label threshold selection.", ME,
     "## Executable method / **Policy:**", "sealed execution packet", "all profiles",
     "Achieved evaluation sensitivities/specificities differ by arm."),
    ("F13", "comparators", "ADD_F and HGB4_F are reused historical controls with their own tuning (full ADD_F v3 "
     "inner selection; full HGB4_F v1 four-candidate HGB; half controls v4 fixed recipes); competitive references, "
     "not matched-recipe or equal-budget controls.", ME, "## Comparator matching", "sealed execution packet",
     "90 control cells", None),
    ("F14", "aggregation", "Metric per original outer fold; half family averages the two half-model metric values "
     "within fold; then equal fold and equal repeat means; predictions never pooled or ensembled.", REPORT,
     "## Completed work and numerical scope, paragraph 3", "Codex report", "all contrasts", None),
    ("F15", "uncertainty", "Pointwise 2.5th-97.5th percentile fixed-prediction global group-reweighting bands "
     "(10,000 shared draws); descriptive, specified after point outcomes were known; do not propagate training, "
     "selection, overlap, adaptive-development or patient/site clustering variation; not population confidence "
     "intervals.", REPORT, "## Completed work and numerical scope, paragraph 4", "Codex report", "all bands", None),
    ("F16", "exposure_history", "All derivation outcomes were inspected in earlier campaigns; the selector was "
     "motivated after v5 results; SMART external v4 outcomes were opened by Codex; v6 is exploratory development.",
     ME, "## What each fitted operation could see / **Prior exposure:**", "sealed execution packet", "study-wide",
     None),
    ("F17", "computation", "51 new EBM fits (12 parents + 39 clones; 204 internal bags) and 260 sigmoid fits, all "
     "first-attempt; EBM fit wall sum 141 s; active execution 0.015 h; peak worker RSS 358 MB.", f"{E6}/fit_counts.json",
     "keys ebm.*, sigmoid.* (+ runtime.json fit_counts, active_wall_seconds, peak_worker_maxrss_bytes)",
     "sealed aggregate JSON", "v6 execution", "Sigmoid CPU time not measured per call."),
    ("F18", "latency", "On a synthetic 128x74 fixture: native GLOBAL ~0.44 ms vs RAW wrapper ~1.32 ms (shared "
     "machine); no efficiency advantage.", f"{E6}/runtime.json", "key latency", "sealed aggregate JSON",
     "descriptive", "Shared-machine timing."),
    ("F19", "provenance_discrepancy", "The execution return names launch HEAD b7e6506 while sealed intake records "
     "2ef3d13; effective executed source hashes authenticate; preserved, not rewritten.", REPORT,
     "## Verification and provenance, final paragraph", "Codex report", "v6 return", None),
    ("F20", "verification_scope", "Independent numerical review reproduced all 4,950 metrics and bands to <=6.43e-16; "
     "this is arithmetic verification on the same data, not independent cohort validation.", REPORT,
     "## Verification and provenance, last bullet", "Codex report", "analysis package", None),
]


def write_facts():
    (OUT / "methods").mkdir(parents=True, exist_ok=True)
    cols = ["fact_id", "topic", "fact_text", "source_path", "source_locator", "source_sha256", "evidence_type",
            "scope", "remaining_gap", "interpretation_owner"]
    with (OUT / "methods/facts.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for fid, topic, text, src, loc, ev, scope, gap in FACTS:
            w.writerow([fid, topic, text, src, loc, H[src], ev, scope, gap or "none recorded", "Codex"])
    md = ["# Method fact cards (source extraction records, not Methods prose)\n",
          "Each card is a factual extraction with its source and locator; scientific interpretation is owned by Codex. "
          "Structured companion: `facts.csv` (includes source SHA256).\n"]
    for fid, topic, text, src, loc, ev, scope, gap in FACTS:
        md.append(f"## {fid} · {topic}\n\n{text}\n\n- Source: `{src}` — {loc}\n- Evidence type: {ev}; scope: {scope}\n"
                  f"- Remaining gap: {gap or 'none recorded'}\n")
    (OUT / "methods/method_fact_cards.md").write_text("\n".join(md))


def write_comparators():
    am = pd.read_csv(REPO / f"{A6}/tables/arm_bands.csv")
    arms = sorted(set(am.arm))
    fams = sorted(set(am.family))
    assert arms == sorted(["GLOBAL", "RAW_ZERO", "RAW_ADAPT", "RAW_1SE_BASELINE", "ADD_F", "HGB4_F"]), arms
    base = {"input_representation": "74 ordered predictors (age + 73 released ECG measurements)",
            "evaluation_rows": "original outer evaluation fold of each repeat (unchanged across arms and families)",
            "prior_exposure": "derivation outcomes inspected in earlier campaigns; exploratory development"}
    spec = {
        "GLOBAL": ("same fixed-recipe parent", "fixed recipe (no selection)", "none (alpha=1, unchanged fitted model)",
                   "v6/v5 final sigmoid of alpha-1 profile on calibration-clone OOF", "not applicable",
                   "training-OOF 0.90-specificity rule", "reference"),
        "RAW_ZERO": ("same fixed-recipe parent", "fixed recipe", "alpha=0: remove original pair-contribution sum",
                     "final sigmoid of alpha-0 profile", "fixed endpoint (no selection)",
                     "training-OOF 0.90-specificity rule", "YES: same parent and OOF clones"),
        "RAW_ADAPT": ("same fixed-recipe parent", "fixed recipe", "alpha in grid scales original pair sum",
                      "final sigmoid of selected profile", "min mean meta-fold BCE, smallest alpha within 1e-12",
                      "training-OOF 0.90-specificity rule of selected profile", "YES: same parent and OOF clones"),
        "RAW_1SE_BASELINE": ("same fixed-recipe parent", "fixed recipe", "alpha in grid scales original pair sum",
                             "final sigmoid of selected profile (alias of GLOBAL when alpha=1)",
                             "largest alpha within one training-fold SE of the RAW_ADAPT minimum",
                             "training-OOF 0.90-specificity rule of selected profile",
                             "YES: same parent; identical to GLOBAL in 15/15 full and 29/30 half contexts"),
        "ADD_F": ("historical additive EBM (full: v3 ADD_F; half: v4 STAB_ADD_F)", "full: v3 inner selection; "
                  "half: v4 fixed recipe", "no interactions fitted (k=0)", "its own historical sigmoid",
                  "historical candidate selection", "its own historical training-OOF cutoff",
                  "NO: separately fitted, different tuning budget"),
        "HGB4_F": ("historical HGB (full: v1 F_HGB_NATIVE four-candidate; half: v4 STAB_HGB4_F)",
                   "full: v1 inner selection over 4 candidates; half: v4 fixed", "not applicable (tree ensemble)",
                   "its own historical sigmoid", "historical candidate selection",
                   "its own historical training-OOF cutoff", "NO: different model class and tuning budget"),
    }
    cols = ["arm", "family", "input_representation", "parent_source", "recipe_selection", "interaction_operation",
            "calibration_source", "selector_source", "threshold_source", "evaluation_rows", "matched_with_GLOBAL",
            "prior_exposure", "source_locator", "known_limits"]
    with (OUT / "methods/comparator_matrix.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for fam in fams:
            for arm in ["GLOBAL", "RAW_ZERO", "RAW_ADAPT", "RAW_1SE_BASELINE", "ADD_F", "HGB4_F"]:
                ps, rs, io, cs, ss, ts, mg = spec[arm]
                lim = ("full and half differ in training subsets, effective seeds and realized bags; not a causal "
                       "sample-size control" + ("; historical tuning differs from fixed recipe" if arm in
                                                ("ADD_F", "HGB4_F") else ""))
                w.writerow([arm, fam, base["input_representation"], ps, rs, io, cs, ss, ts, base["evaluation_rows"],
                            mg, base["prior_exposure"], f"{ME} ## Comparator matching; {A6}/tables/arm_bands.csv "
                            f"(family={fam}, arm={arm})", lim])


def write_lineage():
    cols = ["resource", "population_source", "representation", "outcome_definition_source", "access_status",
            "local_usage", "prior_outcome_exposure", "independence_status", "measurement_compatibility",
            "verified_source", "remaining_requirement", "current_use"]
    rows = [
        ["SMART derivation release", "SMART prehospital chest-pain program (Pittsburgh/Orange County/Mecklenburg EMS "
         "per source program)", "74 released Philips DXL-derived measurements + age", SRC_PAPER, "public release used "
         "locally", "all development campaigns v1-v6", "repeatedly inspected", "not independent of development",
         "native", f"{ELIG} ## Existing evidence", "patient/site identifiers and feature units unresolved",
         "v6 development matrix"],
        ["SMART external release", "same SMART program, external partition", "same 74 measurements", SRC_PAPER,
         "public release used locally", "v4 external evaluation", "outcomes opened by Codex (v4)",
         "cannot serve as fresh confirmation after later tuning", "native", f"{ELIG} ## Existing evidence",
         "none for current scope", "not used in v6"],
        ["ACS-ECG (Chongqing, Figshare 29925314)", "single-site angiography-selected cohort", "raw/median waveforms; "
         "no DXL-equivalent measurement table", "ACS-ECG paper (TIMI 0-1 culprit)", "open (license discrepancy "
         "unresolved)", "completed ACS waveform program", "used in earlier project", "different site; prior project "
         "exposure", "incompatible without a validated measurement bridge",
         f"{E6}/data_eligibility.csv; {ELIG} ### 1.", "validated feature bridge before any outcome use", "none"],
        ["ECG-SMART-NET", "same SMART recruitment networks", "median-beat waveforms", "same OMI definition",
         "no public cohort release verified", "none", "unknown", "overlap hazard with SMART", "different "
         "representation", f"{E6}/data_eligibility.csv; {ELIG} ### 2.", "access and patient lineage", "none"],
        ["InCor-OMI / SwED", "Brazilian ED / Swedish cohorts", "raw ECGs; no compatible measurement table",
         ">=95% culprit obstruction; controls not angiography-confirmed (InCor)", "restricted (DUA/ethics)", "none",
         "none", "geographically separate; unverified", "incompatible", f"{E6}/data_eligibility.csv; {ELIG} ### 3.",
         "access, endpoint harmonization, measurement bridge", "none"],
        ["PeerJ cs-3576 NSTEMI resource", "unverified", "unverified", "artery localization; no binary OMI class "
         "verified", "article page HTTP 403 (unresolved)", "none", "none", "unverified", "unverified",
         f"{E6}/data_eligibility.csv; {ELIG} ### 4.", "readable article and supplement list", "none"],
        ["PTB-XL+", "PTB-XL cohort (derived)", "Glasgow / GE 12SL / ECGDeli measurements", "diagnostic statements, not "
         "adjudicated OMI", "open CC BY 4.0", "none", "none", "separate cohort", "different extractors; wrong "
         "outcome", f"{E6}/data_eligibility.csv; {ELIG} ### 5.", "OMI outcome unavailable", "none"],
    ]
    with (OUT / "methods/data_lineage.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)


def copy_val(table, key):
    d = pd.read_csv(REPO / f"{A6}/tables/{table}")
    q = d
    for k, v in key.items():
        q = q[q[k] == v]
    assert len(q) == 1, (table, key, len(q))
    r = q.iloc[0]
    return float(r.point), float(r.band_lower), float(r.band_upper)


def write_claims():
    C = lambda **k: copy_val("contrast_bands.csv", {"view": "calibrated", **k})
    claims = [
        ("C01", "RAW_1SE_BASELINE full calibrated BCE minus GLOBAL is exactly 0 (alias identity).", "contrast_bands.csv",
         dict(family="full", candidate="RAW_1SE_BASELINE", comparator="GLOBAL", metric="bce"),
         f"{REPORT} ## Primary result", "conservative/one-SE selection prior art (literature L2)"),
        ("C02", "RAW_1SE_BASELINE half calibrated BCE minus GLOBAL is a small negative point with band crossing 0.",
         "contrast_bands.csv", dict(family="half", candidate="RAW_1SE_BASELINE", comparator="GLOBAL", metric="bce"),
         f"{REPORT} ## Primary result, paragraph 2", "same"),
        ("C03", "RAW_ADAPT full calibrated BCE minus GLOBAL is favorable in point mean; band crosses 0.",
         "contrast_bands.csv", dict(family="full", candidate="RAW_ADAPT", comparator="GLOBAL", metric="bce"),
         f"{REPORT} ## Positive secondary result", "interaction attenuation / shrinkage prior art (literature L2)"),
        ("C04", "RAW_ADAPT full AP minus GLOBAL favorable point; band crosses 0.", "contrast_bands.csv",
         dict(family="full", candidate="RAW_ADAPT", comparator="GLOBAL", metric="ap"),
         f"{REPORT} ## Positive secondary result", "ranking vs probability-loss prior art (literature L2)"),
        ("C05", "RAW_ADAPT full BCE minus HGB4_F small favorable point; band crosses 0.", "contrast_bands.csv",
         dict(family="full", candidate="RAW_ADAPT", comparator="HGB4_F", metric="bce"),
         f"{REPORT} ## Positive secondary result, paragraph 3", "EBM vs boosted-tree prior art (literature L2)"),
        ("C06", "RAW_ADAPT half calibrated BCE minus GLOBAL is adverse; band excludes 0 (descriptive).",
         "contrast_bands.csv", dict(family="half", candidate="RAW_ADAPT", comparator="GLOBAL", metric="bce"),
         f"{REPORT} ## Reduced training", "low-event / sample-size shrinkage prior art (literature L2)"),
        ("C07", "Paired half-minus-full RAW_ADAPT BCE effect vs GLOBAL is positive (reversal persists under matched "
         "recipe); not a causal sample-size effect.", "training_amount_interaction_bands.csv",
         dict(candidate="RAW_ADAPT", comparator="GLOBAL", metric="bce"), f"{REPORT} ## Reduced training, paragraph 2",
         "sample-size / instability prior art (literature L2)"),
        ("C08", "RAW_ADAPT half pAUC minus HGB4_F favorable; half BCE minus HGB4_F slightly adverse point.",
         "contrast_bands.csv", dict(family="half", candidate="RAW_ADAPT", comparator="HGB4_F", metric="pauc"),
         f"{REPORT} ## Reduced training, paragraph 4", "same"),
    ]
    cols = ["claim_id", "approved_statement", "source_table", "selection_key", "point", "band_lower", "band_upper",
            "source_sha256", "report_locator", "relevant_prior_work", "interpretation_owner"]
    with (OUT / "methods/claims_to_sources.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for cid, text, tab, key, loc, prior in claims:
            if tab == "contrast_bands.csv":
                p = C(**key)
            else:
                p = copy_val(tab, {"view": "calibrated", **key})
            w.writerow([cid, text, f"{A6}/tables/{tab}", json.dumps({"view": "calibrated", **key}), repr(p[0]),
                        repr(p[1]), repr(p[2]), H[f"{A6}/tables/{tab}"], loc, prior, "Codex"])


def write_lineage_receipt(head):
    rec = json.loads((REPO / f"{A6}/package_receipt.json").read_text())
    by = {f"{A6}/{f['path']}": f for f in rec["files"]}
    auth = {r: {"sha256": H[r], "bytes": (REPO / r).stat().st_size,
                "package_receipt_match": (by[r]["sha256"] == H[r]) if r in by else "not_in_package_receipt"}
            for r in CONSUMED}
    (OUT / "verification").mkdir(parents=True, exist_ok=True)
    (OUT / "verification/input_lineage.json").write_text(json.dumps({
        "observed_head": head, "analysis_commits": {"analysis_code": "4bf4fb4", "results_and_decision": "95ec240"},
        "execution_commit": "36bb27d", "analysis_freeze_sha256": H[f"{A6}/ANALYSIS_FREEZE.json"],
        "consumed": auth, "output_root": "docs/results/smart_methods_evidence_2026-12-01",
        "captured_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}, indent=1) + "\n")
    return auth


if __name__ == "__main__":
    import subprocess
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    auth = write_lineage_receipt(head)
    bad = [r for r, v in auth.items() if v["package_receipt_match"] is False]
    if bad:
        raise SystemExit(f"package receipt mismatch: {bad}")
    write_facts()
    write_comparators()
    write_lineage()
    write_claims()
    print(json.dumps({"facts": len(FACTS), "consumed": len(CONSUMED), "head": head}))
