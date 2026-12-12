






from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
MANIFEST = REPO / "artifacts/smart_reciprocal/v1/intake/feature_manifest.json"
MANIFEST_SHA = "0238d751bbe8eabe865031d54ab0107451f7625c74ed9ceec6dfddacecbbb398"
V3 = REPO / "artifacts/smart_capacity_alignment/v3"
V4 = REPO / "artifacts/smart_validation/v4"
V5 = REPO / "artifacts/smart_interaction_attenuation/v5"
V6 = REPO / "artifacts/smart_recipe_shrinkage/v6"


class TermIdentityError(ValueError):
    pass


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dictionary() -> list:
    if sha(MANIFEST) != MANIFEST_SHA:
        raise TermIdentityError("feature manifest hash differs from the authenticated value")
    names = list(json.loads(MANIFEST.read_text())["full_predictors"])
    if len(names) != 74 or len(set(names)) != 74:
        raise TermIdentityError("ordered predictor dictionary must have 74 unique names")
    return names


def feature_digest(names) -> str:

    return hashlib.sha256(json.dumps({"input": "F", "names": list(names)}, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def validate_dictionary(dictionary, n_features: int) -> list:

    d = [tuple(x) for x in dictionary]
    canon = canonical_pairs(d, n_features)
    if canon != d:
        raise TermIdentityError("dictionary entries must be sorted canonical pairs")
    return canon


def canonical_pairs(raw_pairs, n_features: int) -> list:

    out = []
    for t in raw_pairs:
        t = list(t)
        if len(t) != 2:
            raise TermIdentityError(f"unsupported term order {len(t)}: {t}")
        if not all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in t):
            raise TermIdentityError(f"non-integral predictor position in {t}")
        a, b = int(t[0]), int(t[1])
        if not (0 <= a < n_features and 0 <= b < n_features):
            raise TermIdentityError(f"unknown predictor index in {t}")
        if a == b:
            raise TermIdentityError(f"self-pair {t}")
        out.append((min(a, b), max(a, b)))
    if len(set(out)) != len(out):
        raise TermIdentityError("duplicate unordered pair tuples")
    return out


def _trace(path: Path, role_field: str | None, role: str | None):
    d = json.loads(path.read_text())
    if isinstance(d, list):
        hits = [x for x in d if x.get(role_field) == role]
        if len(hits) != 1:
            raise TermIdentityError(f"{path}: {len(hits)} traces with {role_field}={role}")
        d = hits[0]
    return d


def _completion_attempt(cdir: Path) -> Path:
    c = json.loads((cdir / "completion.json").read_text())
    return cdir / c["attempt"]


def source_for(pid: str, role: str, manifest_rows: dict) -> tuple[Path, str | None, str | None]:

    row = manifest_rows[pid]
    cat = row["category"]
    if role == "final":
        if cat == "new_parent_new_clones_new_profiles":
            return _completion_attempt(V6 / "private/parents" / pid / "parent") / "fit_trace.json", None, None
        if pid.startswith("half"):
            comp = REPO / row["source_completion"]
            return comp.parent / json.loads(comp.read_text())["attempt"] / "fits.json", "role", "final"
        comp = REPO / row["source_completion"]
        return comp.parent / json.loads(comp.read_text())["attempt"] / "fits.json", "kind", "final"
    j = role.split("_")[1]
    if cat == "reuse_parent_reuse_v5_clones_and_profiles":
        return _completion_attempt(V5 / "private/clones" / pid / f"c{j}") / "fit_trace.json", None, None
    return _completion_attempt(V6 / "private/clones" / pid / f"c{j}") / "fit_trace.json", None, None


STRUCTURAL = ("seed", "bag_seeds", "n", "n_features_fitted", "n_pairs", "nonzero_pairs", "rows_digest",
              "feature_digest")


def inventory() -> dict:
    names = dictionary()
    fdig = feature_digest(names)
    rows = {json.loads(x)["parent_id"]: json.loads(x) for x in
            (V6 / "intake/source_manifest.jsonl").read_text().splitlines()}
    fits, contexts = [], []
    for pid in sorted(rows, key=lambda p: (p.split("/")[0] != "full", p)):
        per = {}
        for role in ("final", "cal_0", "cal_1", "cal_2"):
            path, rf, rv = source_for(pid, role, rows)
            t = _trace(path, rf, rv)
            if t.get("feature_digest") != fdig:
                raise TermIdentityError(f"{path}: trace feature_digest differs from the manifest dictionary")
            pairs = canonical_pairs(t["pairs"], len(names))
            per[role] = set(pairs)
            rec = t.get("recipe") or {"k": t.get("n_pairs")}
            fits.append({"parent_id": pid, "lane": pid.split("/")[0], "role": role,
                         "trace_path": str(path.relative_to(REPO)), "trace_sha256": sha(path),
                         "selector": "list" if rf is None else f"{rf}={rv}",
                         "n_pairs": len(pairs), "integer_interactions_k": rec.get("k"),
                         **{k: t.get(k) for k in STRUCTURAL if k in t and k not in ("rows_digest",)},
                         "pairs": [list(p) for p in sorted(pairs)],
                         "native_pairs_in_trace_order": [list(map(int, q)) for q in t["pairs"]],
                         "pair_names": [[names[a], names[b]] for a, b in sorted(pairs)]})
        allc = per["cal_0"] & per["cal_1"] & per["cal_2"]
        anyc = per["cal_0"] | per["cal_1"] | per["cal_2"]
        union = anyc | per["final"]
        inter4 = allc & per["final"]
        contexts.append({
            "parent_id": pid, "lane": pid.split("/")[0], "category": rows[pid]["category"],
            "parent_pairs": len(per["final"]), "clone_pairs": [len(per[f"cal_{j}"]) for j in range(3)],
            "union_all_four": len(union), "intersection_all_four": len(inter4),
            "in_all_three_clones": len(allc), "in_any_clone": len(anyc),
            "parent_only": len(per["final"] - anyc), "clone_only_not_parent": len(anyc - per["final"]),
            "parent_pairs_absent_from_some_clone": len(per["final"] - allc),
            "jaccard_parent_vs_clone": [round(len(per["final"] & per[f"cal_{j}"]) /
                                              len(per["final"] | per[f"cal_{j}"]), 6) for j in range(3)],
            "pair_universe_size": len(names) * (len(names) - 1) // 2})
    return {"dictionary_size": len(names), "fits": fits, "contexts": contexts,
            "manifest_sha256": MANIFEST_SHA,
            "source_manifest": str((V6 / "intake/source_manifest.jsonl").relative_to(REPO)),
            "source_manifest_sha256": sha(V6 / "intake/source_manifest.jsonl")}
