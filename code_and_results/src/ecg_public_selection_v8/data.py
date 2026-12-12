





from __future__ import annotations

import csv
import hashlib
import io
import math
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from . import common as C

SCHEMA_VERSION = "v8-typed-row-1"
OTHER = ("__v8_OTHER__",)
MISSING_TOKENS = ("?", "")
NUM_RE = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")
UINT_RE = re.compile(r"^\d+$")


class SourceError(RuntimeError):
    pass



@dataclass
class Cohort:
    name: str
    source_sha256: str
    keys: np.ndarray
    y: np.ndarray
    features: list
    types: list
    xnum: np.ndarray
    xcat: np.ndarray
    patient: np.ndarray | None = None
    groups: np.ndarray | None = None
    receipt: dict = field(default_factory=dict)

    @property
    def n(self):
        return len(self.keys)

    @property
    def nominal_mask(self):
        return np.array([t == "nominal" for t in self.types])

    def labels(self, rows) -> np.ndarray:
        rows = np.asarray(rows, dtype=np.int64)
        return self.y[rows].astype(np.int64)

    def groups_of(self, rows) -> np.ndarray:
        return self.groups[np.asarray(rows, dtype=np.int64)]

    def keys_of(self, rows) -> list:
        return [str(k) for k in self.keys[np.asarray(rows, dtype=np.int64)]]

    def predictor_view(self, rows) -> "PredictorView":
        rows = np.asarray(rows, dtype=np.int64)
        return PredictorView(self.name, self.keys[rows].copy(), self.features, self.types, self.xnum[rows].copy(),
                             self.xcat[rows].copy())


@dataclass(frozen=True)
class PredictorView:

    dataset: str
    keys: np.ndarray
    features: list
    types: list
    xnum: np.ndarray
    xcat: np.ndarray

    def __post_init__(self):
        for bad in ("y", "labels", "readmitted", "NSP", "CLASS"):
            if bad in self.features:
                raise C.IntegrityError(f"target-like column {bad!r} in predictor view")


def require_view(obj) -> PredictorView:
    if not isinstance(obj, PredictorView):
        raise C.IntegrityError(f"export/scoring boundary requires a PredictorView, got {type(obj).__name__}")
    return obj



def _num(tok: str, where: str) -> float:
    t = tok.strip()
    if t in MISSING_TOKENS:
        return float("nan")
    if not NUM_RE.match(t):
        raise SourceError(f"unparseable numeric token at {where}")
    v = float(t)
    if math.isinf(v):
        raise SourceError(f"infinite numeric value at {where}")
    return v


def parse_ctg(xls_path, cfg) -> tuple[Cohort, dict]:


    d = cfg["datasets"]["ctg"]
    raw = pd.read_excel(xls_path, sheet_name="Data", header=None, dtype=object)
    numrow, names = raw.iloc[0].tolist(), raw.iloc[1].tolist()
    pos = {}
    for c, v in enumerate(numrow):
        if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v)) and float(v).is_integer():
            if int(v) in pos:
                raise SourceError(f"duplicate numbering {int(v)} in CTG header")
            pos[int(v)] = c
    if sorted(pos) != list(range(1, 24)):
        raise SourceError(f"CTG numbering row does not contain exactly 1..23: {sorted(pos)}")
    feats = list(d["ordered_features"])
    got = [str(names[pos[i]]).strip() for i in range(1, 22)]
    if got != feats:
        raise SourceError(f"CTG numbered block names {got} differ from the configured order")
    if str(names[pos[22]]).strip() != "CLASS" or str(names[pos[23]]).strip() != "NSP":
        raise SourceError("CTG columns 22/23 are not CLASS/NSP")
    dup_names = sorted({str(n) for n in names if isinstance(n, str) and names.count(n) > 1})
    body = raw.iloc[2:]
    nsp_col = body.iloc[:, pos[23]]
    has = nsp_col.notna().to_numpy()
    idx = np.flatnonzero(has)
    if len(idx) == 0 or idx[0] != 0 or not np.array_equal(idx, np.arange(len(idx))):
        raise SourceError("CTG record rows are not one contiguous block starting below the header")
    tail = body.iloc[len(idx):]
    tail_nsp = tail.iloc[:, pos[23]]
    if tail_nsp.notna().any():
        raise SourceError("CTG rows after the record block carry NSP values")
    rec = body.iloc[: len(idx)]
    n = len(rec)
    xnum = np.full((n, len(feats)), np.nan)
    for j in range(len(feats)):
        col = rec.iloc[:, pos[j + 1]].tolist()
        for i, v in enumerate(col):
            if v is None or (isinstance(v, float) and math.isnan(v)):
                continue
            if isinstance(v, (int, float)):
                if math.isinf(float(v)):
                    raise SourceError("infinite CTG value")
                xnum[i, j] = float(v)
            else:
                xnum[i, j] = _num(str(v), f"ctg record {i} feature {feats[j]}")
    nsp = []
    for i, v in enumerate(rec.iloc[:, pos[23]].tolist()):
        f = float(v)
        if not f.is_integer() or int(f) not in (1, 2, 3):
            raise SourceError(f"invalid NSP at ctg record {i}")
        nsp.append(int(f))
    nsp = np.array(nsp)
    y = np.isin(nsp, d["positive_values"]).astype(np.int8)
    keys = np.array([f"ctg:{i}" for i in range(n)], dtype=object)
    xcat = np.full((n, len(feats)), None, dtype=object)
    receipt = {"member": "CTG.xls", "sheet": "Data", "header_rows": [0, 1],
               "header_rule": "numbering row 1..21 = ordered features, 22 = CLASS, 23 = NSP",
               "duplicate_names_in_sheet": dup_names,
               "duplicate_resolution": "the unnumbered left block (b,e,AC,FM,UC,DL,DS,DP,DR) holds raw counts and is "
                                       "not part of the official 21-feature block; only numbered columns are used",
               "record_rule": "contiguous rows directly below header with non-missing NSP; trailing rows are blank "
                              "or column summaries without NSP",
               "trailing_rows_excluded": int(len(tail)), "parsed_records": n,
               "nsp_counts": {str(k): int((nsp == k).sum()) for k in (1, 2, 3)},
               "positives": int(y.sum()), "missing_feature_values": int(np.isnan(xnum).sum()),
               "excluded_predictors": ["NSP", "CLASS"], "parser": f"pandas {pd.__version__} read_excel xlrd"}
    if n != d["expected_source_rows"]:
        raise SourceError(f"CTG parsed {n} records, expected {d['expected_source_rows']}")
    return Cohort("ctg", "", keys, y, feats, ["continuous"] * len(feats), xnum, xcat, receipt=receipt), receipt


def parse_arrhythmia(data_path, cfg) -> tuple[Cohort, dict]:
    d = cfg["datasets"]["arrhythmia"]
    feats = list(d["ordered_features"])
    lines = [ln for ln in open(data_path, newline="").read().splitlines()]
    if lines and lines[-1] == "":
        lines = lines[:-1]
    xs, cls = [], []
    for i, ln in enumerate(lines):
        f = ln.split(",")
        if len(f) != d["source_field_count"]:
            raise SourceError(f"arrhythmia record {i} has {len(f)} fields, expected {d['source_field_count']}")
        xs.append([_num(t, f"arrhythmia record {i} position {p + 1}") for p, t in enumerate(f[:-1])])
        c = f[-1].strip()
        if not UINT_RE.match(c) or not (1 <= int(c) <= 16):
            raise SourceError(f"invalid arrhythmia class at record {i}")
        cls.append(int(c))
    xs, cls = np.array(xs, dtype=np.float64), np.array(cls)
    n0 = len(cls)
    keep = ~np.isin(cls, d["exclude_class"])
    ords = np.flatnonzero(keep)
    y = np.isin(cls[keep], d["positive_values"]).astype(np.int8)
    if not np.isin(cls[keep], d["positive_values"] + d["negative_values"]).all():
        raise SourceError("unmapped arrhythmia class among retained records")
    keys = np.array([f"arrhythmia:{i}" for i in ords], dtype=object)
    xnum = xs[keep]
    xcat = np.full(xnum.shape, None, dtype=object)
    receipt = {"member": "arrhythmia.data", "parsed_records": n0, "fields_per_record": d["source_field_count"],
               "class_counts": {str(k): int((cls == k).sum()) for k in range(1, 17)},
               "excluded_class16": int((~keep).sum()), "exclusion_reason": "class 16 'other/unclassified' "
                                                                            "(prospective v8 decision)",
               "retained": int(keep.sum()), "positives": int(y.sum()),
               "feature_positions": "Variable i = one-based source position i = zero-based index i-1",
               "missing_token": "?", "missing_feature_values": int(np.isnan(xnum).sum())}
    if n0 != d["expected_source_rows"]:
        raise SourceError(f"arrhythmia parsed {n0} records")
    return Cohort("arrhythmia", "", keys, y, feats, ["continuous"] * len(feats), xnum, xcat, receipt=receipt), receipt


def parse_mapping(text: str) -> dict:


    out, cur = {}, None
    for row in csv.reader(io.StringIO(text)):
        if not row or all(c.strip() == "" for c in row):
            cur = None
            continue
        if len(row) >= 2 and row[1].strip() == "description" and not UINT_RE.match(row[0].strip()):
            cur = row[0].strip()
            if cur in out:
                raise SourceError(f"duplicate mapping namespace {cur}")
            out[cur] = {}
            continue
        if cur is None:
            raise SourceError("mapping row outside a namespace")
        code = row[0].strip()
        if not UINT_RE.match(code):
            raise SourceError(f"non-integer mapping code in {cur}")
        if int(code) in out[cur]:
            raise SourceError(f"duplicate code {code} in {cur}")
        out[cur][int(code)] = ",".join(row[1:]).strip()
    return out


def cap_rank_key(pid: int, salt: str) -> tuple:
    return (hashlib.sha256((salt + "\n" + str(int(pid))).encode("utf-8")).digest(), int(pid))


def parse_diabetes(csv_path, mapping_path, cfg) -> tuple[Cohort, dict]:
    d = cfg["datasets"]["diabetes"]
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False, na_filter=False)
    if list(df.columns) != list(d["source_header"]):
        raise SourceError("diabetes header differs from the configured 50-column header")
    n0 = len(df)
    mapping = parse_mapping(open(mapping_path, newline="").read())
    dd = mapping.get("discharge_disposition_id")
    if dd is None:
        raise SourceError("no discharge_disposition_id namespace in mapping")
    excl = list(d["excluded_discharge_codes"])
    desc = {c: dd.get(c) for c in excl}
    if any(v is None or not re.search(r"expired|hospice", v, re.I) for v in desc.values()):
        raise SourceError(f"exclusion codes not supported by the discharge mapping: {desc}")
    other_terminal = {c: v for c, v in dd.items() if re.search(r"expired|hospice", v, re.I) and c not in excl}
    for col in ("encounter_id", "patient_nbr"):
        bad = ~df[col].str.match(r"^\d+$")
        if bad.any():
            raise SourceError(f"invalid {col} values: {int(bad.sum())}")
    enc = df["encounter_id"].map(int).to_numpy()
    pat = df["patient_nbr"].map(int).to_numpy()
    lab = df["readmitted"].to_numpy()
    if not np.isin(lab, d["positive_values"] + d["negative_values"]).all():
        raise SourceError("unexpected readmitted token")
    flow = {"source_rows": n0}

    dupmask = pd.Series(enc).duplicated(keep=False).to_numpy()
    n_dup_rows, collapsed, conflicts = int(dupmask.sum()), 0, 0
    keep = np.ones(n0, bool)
    if n_dup_rows:
        for e in np.unique(enc[dupmask]):
            ix = np.flatnonzero(enc == e)
            first = df.iloc[ix[0]].tolist()
            if all(df.iloc[i].tolist() == first for i in ix[1:]):
                keep[ix[1:]] = False
                collapsed += len(ix) - 1
            else:
                conflicts += 1
        if conflicts:
            raise SourceError(f"{conflicts} conflicting duplicate encounter ids")
    flow.update(duplicate_encounter_rows=n_dup_rows, exact_duplicates_collapsed=collapsed, conflicts=conflicts,
                after_duplicate_handling=int(keep.sum()))
    disc = df["discharge_disposition_id"].to_numpy()
    if not all(UINT_RE.match(v) for v in disc):
        raise SourceError("non-integer discharge disposition")
    dcode = np.array([int(v) for v in disc])
    excl_mask = np.isin(dcode, excl) & keep
    keep &= ~np.isin(dcode, excl)
    flow.update(excluded_death_hospice=int(excl_mask.sum()), after_discharge_eligibility=int(keep.sum()),
                excluded_by_code={str(c): int((np.isin(dcode, [c]) & ~pd.Series(enc).duplicated().to_numpy()).sum())
                                  for c in excl})

    elig = np.flatnonzero(keep)
    sub = pd.DataFrame({"i": elig, "enc": enc[elig], "pat": pat[elig]}).sort_values(["pat", "enc", "i"])
    rep = sub.groupby("pat", sort=True).head(1)
    flow.update(eligible_patients=int(len(rep)))

    salt, cap = d["cap_salt"], int(d["patient_cap"])
    ranked = sorted(rep.pat.tolist(), key=lambda p: cap_rank_key(p, salt))
    chosen = set(ranked[:cap])
    rep = rep[rep.pat.isin(chosen)]
    sel = np.sort(rep.i.to_numpy())
    flow.update(cap=cap, selected_patients=int(len(sel)), selected_encounters=int(len(sel)))
    feats = list(d["ordered_features"])
    types = ["continuous" if f in d["continuous_features"] else "nominal" for f in feats]
    if sorted(f for f, t in zip(feats, types) if t == "nominal") != sorted(d["nominal_features"]):
        raise SourceError("nominal feature list mismatch")
    sdf = df.iloc[sel]
    n = len(sel)
    xnum = np.full((n, len(feats)), np.nan)
    xcat = np.full((n, len(feats)), None, dtype=object)
    for j, (f, t) in enumerate(zip(feats, types)):
        col = sdf[f].tolist()
        if t == "continuous":
            xnum[:, j] = [_num(v, f"diabetes ordinal {sel[i]} feature {f}") for i, v in enumerate(col)]
        else:
            xcat[:, j] = [None if v in MISSING_TOKENS else v for v in col]
    y = np.isin(sdf["readmitted"].to_numpy(), d["positive_values"]).astype(np.int8)
    keys = np.array([f"diabetes:{i}" for i in sel], dtype=object)
    receipt = {"members": ["diabetic_data.csv", "IDS_mapping.csv"], "flow": flow,
               "discharge_mapping_exclusions": {str(k): v for k, v in desc.items()},
               "other_terminal_like_codes_not_excluded": {str(k): v for k, v in other_terminal.items()},
               "mapping_namespaces": sorted(mapping), "positives": int(y.sum()), "n": n,
               "parser": {"keep_default_na": False, "na_filter": False, "dtype": "str",
                          "missing_tokens": list(MISSING_TOKENS), "preserved_examples": ["None", "No", "NO",
                                                                                         "Unknown/Invalid"]},
               "representative_rule": "after exact-duplicate collapse and discharge eligibility, smallest numeric "
                                      "encounter_id per patient_nbr; deterministic and label-blind; NOT chronological",
               "cap_rule": d["cap_digest"], "cap_salt": salt,
               "timing_limitation": "discharge-time retrospective benchmark; feature availability timestamps not "
                                    "provided; diagnoses may be finalized after discharge; not an admission-time model",
               "no_hospital_identifier": True,
               "nominal_missing_counts": {f: int(sum(v is None for v in xcat[:, j]))
                                          for j, (f, t) in enumerate(zip(feats, types)) if t == "nominal"},
               "continuous_missing_counts": {f: int(np.isnan(xnum[:, j]).sum())
                                             for j, (f, t) in enumerate(zip(feats, types)) if t == "continuous"}}
    co = Cohort("diabetes", "", keys, y, feats, types, xnum, xcat, patient=pat[sel], receipt=receipt)
    return co, receipt



def build_groups(co: Cohort) -> dict:


    n = co.n
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    schema = f"{SCHEMA_VERSION}:{co.name}:{C.digest([co.features, co.types])}"
    first = {}
    rd = []
    for i in range(n):
        vals = [co.xnum[i, j] if t == "continuous" else co.xcat[i, j] for j, t in enumerate(co.types)]
        h = C.row_digest(vals, co.types, schema)
        rd.append(h)
        if h in first:
            union(first[h], i)
        else:
            first[h] = i
    vec_dup_rows = n - len(first)
    if co.patient is not None:
        firstp = {}
        for i, p in enumerate(co.patient.tolist()):
            if p in firstp:
                union(firstp[p], i)
            else:
                firstp[p] = i
    roots = np.array([find(i) for i in range(n)])
    _, comp = np.unique(roots, return_inverse=True)
    co.groups = comp.astype(np.int64)
    sizes = np.bincount(comp)
    return {"schema_id": schema, "rows": n, "components": int(len(sizes)), "max_component_size": int(sizes.max()),
            "rows_in_multi_row_components": int((sizes[comp] > 1).sum()), "exact_vector_duplicate_rows": vec_dup_rows,
            "patient_ids_used": co.patient is not None,
            "row_digests_digest": C.digest(rd), "group_definition": "exact typed original-vector equality "
                                                                    "(+ patient id where available); not verified "
                                                                    "persons for CTG/arrhythmia"}


def cohort_frame(co: Cohort) -> pd.DataFrame:
    cols = {"row_key": co.keys.astype(str), "y": co.y.astype(np.int8), "group": co.groups}
    if co.patient is not None:
        cols["patient"] = co.patient.astype(np.int64)
    for j, (f, t) in enumerate(zip(co.features, co.types)):
        cols[f"x{j}"] = co.xnum[:, j] if t == "continuous" else pd.array(co.xcat[:, j], dtype=object)
    return pd.DataFrame(cols)


def cohort_from_frame(name, source_sha, df: pd.DataFrame, features, types) -> Cohort:
    n, p = len(df), len(features)
    xnum = np.full((n, p), np.nan)
    xcat = np.full((n, p), None, dtype=object)
    for j, t in enumerate(types):
        col = df[f"x{j}"]
        if t == "continuous":
            xnum[:, j] = col.to_numpy(dtype=np.float64)
        else:
            xcat[:, j] = [None if v is None or (isinstance(v, float) and math.isnan(v)) else str(v) for v in col]
    patient = df["patient"].to_numpy(np.int64) if "patient" in df.columns else None
    return Cohort(name, source_sha, df.row_key.to_numpy(dtype=object), df.y.to_numpy(np.int8), list(features),
                  list(types), xnum, xcat, patient=patient, groups=df.group.to_numpy(np.int64))


def cohort_content_digest(co: Cohort) -> str:
    return C.digest({"keys": C.ids_digest(co.keys.astype(str)), "y": [int(v) for v in co.y],
                     "groups": [int(v) for v in co.groups], "features": co.features, "types": co.types,
                     "xnum": C.float_digest(co.xnum),
                     "xcat": hashlib.sha256(C.canonical([[C.typed_token(v, "nominal") for v in r] for r in
                                                         co.xcat.tolist()])).hexdigest()})



def fit_encoder(co_or_view, rows, min_count=5, max_levels=252) -> dict:

    xcat = co_or_view.xcat[np.asarray(rows, dtype=np.int64)]
    state = {"features": list(co_or_view.features), "types": list(co_or_view.types), "nominal": {}}
    for j, t in enumerate(co_or_view.types):
        if t != "nominal":
            continue
        counts = {}
        for v in xcat[:, j]:
            if v is not None:
                counts[v] = counts.get(v, 0) + 1
        elig = [tok for tok, c in counts.items() if c >= min_count]
        elig.sort(key=lambda tok: (-counts[tok], tok.encode("utf-8")))
        retained = elig[:max_levels]
        rare = sorted((tok for tok in counts if tok not in set(retained)), key=lambda s: s.encode("utf-8"))
        state["nominal"][str(j)] = {"retained": retained, "rare": rare,
                                    "other_code": len(retained) if rare else None,
                                    "retained_counts": [counts[t] for t in retained]}
    state["digest"] = C.digest({k: v for k, v in state.items() if k != "digest"})
    return state


def transform(state: dict, xnum: np.ndarray, xcat: np.ndarray) -> np.ndarray:
    X = np.array(xnum, dtype=np.float64, copy=True)
    for js, s in state["nominal"].items():
        j = int(js)
        codes = {tok: float(i) for i, tok in enumerate(s["retained"])}
        oc = s["other_code"]
        rare = set(s["rare"])
        col = np.full(len(X), np.nan)
        for i, v in enumerate(xcat[:, j]):
            if v is None:
                continue
            c = codes.get(v)
            if c is not None:
                col[i] = c
            elif v in rare:
                col[i] = float(oc)
        X[:, j] = col
    return X



def sgkf(y, g, n_splits, seed):
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    return [(np.sort(tr), np.sort(va)) for tr, va in cv.split(np.zeros(len(y)), y, g)]


def _fold_support(co, rows, folds, what) -> list:
    out = []
    seen = []
    for k, (tr, va) in enumerate(folds):
        a, b = rows[tr], rows[va]
        ya, yb = co.y[a], co.y[b]
        cross = bool(set(co.groups[a].tolist()) & set(co.groups[b].tolist()))
        rec = {"part": what, "fold": k, "fit_rows": int(len(a)), "held_rows": int(len(b)),
               "fit_events": int(ya.sum()), "held_events": int(yb.sum()), "group_crossing": cross,
               "ok": bool(0 < ya.sum() < len(a) and 0 < yb.sum() < len(b) and not cross)}
        out.append(rec)
        seen.extend(b.tolist())
    if sorted(seen) != sorted(rows.tolist()):
        raise C.IntegrityError(f"{what}: held folds do not cover the rows exactly once")
    return out


def build_partitions(co: Cohort) -> tuple[pd.DataFrame, list, list]:


    allrows = np.arange(co.n)
    seeds, support, tables = [], [], []

    def seed(repeat, purpose, slot, rows):
        s, pd_ = C.public_seed(co.name, co.source_sha256, repeat, purpose, slot, co.keys_of(rows))
        return s, pd_

    for r in C.REPEATS:
        s, pdg = seed(r, "outer", 0, allrows)
        seeds.append({"repeat": r, "purpose": "outer", "slot": 0, "rows": int(len(allrows)), "seed": s,
                      "payload_digest": pdg})
        outer = sgkf(co.y[allrows], co.groups[allrows], 5, s)
        support += [{"repeat": r, **x} for x in _fold_support(co, allrows, outer, "outer")]
        for f, (tr, va) in enumerate(outer):
            T, E = allrows[tr], allrows[va]
            s2, pdg2 = seed(r, "half", 0, T)
            seeds.append({"repeat": r, "fold": f, "purpose": "half", "slot": 0, "rows": int(len(T)), "seed": s2,
                          "payload_digest": pdg2})
            halves = sgkf(co.y[T], co.groups[T], 2, s2)
            support += [{"repeat": r, "outer_fold": f, **x} for x in _fold_support(co, T, halves, "half")]
            H = [T[halves[0][1]], T[halves[1][1]]]
            for cond, P, other in (("full", T, np.array([], np.int64)), ("half0", H[0], H[1]), ("half1", H[1], H[0])):
                ctx = (f"{co.name}/full/r{r}/f{f}" if cond == "full" else
                       f"{co.name}/half/r{r}/f{f}/h{cond[-1]}")
                rec = {"ctx": ctx}
                tab = pd.DataFrame({"row": allrows.astype(np.int32)})
                tab["ctx"] = ctx
                tab["role"] = "unused"
                tab.loc[P, "role"] = "train"
                tab.loc[E, "role"] = "eval"
                if len(other):
                    tab.loc[other, "role"] = "opposite_half"
                for purpose, col in (("hgb_tuning", "hgb_fold"), ("calibration", "cal_fold")):
                    sp, pdp = seed(r, purpose, 0, P)
                    seeds.append({"ctx": ctx, "purpose": purpose, "slot": 0, "rows": int(len(P)), "seed": sp,
                                  "payload_digest": pdp})
                    folds = sgkf(co.y[P], co.groups[P], 3, sp)
                    support += [{"ctx": ctx, **x} for x in _fold_support(co, P, folds, purpose)]
                    a = np.full(co.n, -1, np.int8)
                    for k, (_, va2) in enumerate(folds):
                        a[P[va2]] = k
                    tab[col] = a
                    rec[purpose] = folds
                for j in range(3):
                    V = P[rec["calibration"][j][1]]
                    D = np.setdiff1d(P, V)
                    sn, pdn = seed(r, "nested", 0, D)
                    seeds.append({"ctx": ctx, "purpose": "nested", "slot": 0, "cal_fold": j, "rows": int(len(D)),
                                  "seed": sn, "payload_digest": pdn})
                    nf = sgkf(co.y[D], co.groups[D], 3, sn)
                    support += [{"ctx": ctx, "cal_fold": j, **x} for x in _fold_support(co, D, nf, "nested")]
                    a = np.full(co.n, -1, np.int8)
                    for k, (_, va3) in enumerate(nf):
                        a[D[va3]] = k
                    tab[f"inner_j{j}"] = a
                ye = co.y[E]
                support.append({"ctx": ctx, "part": "eval", "held_rows": int(len(E)), "held_events": int(ye.sum()),
                                "ok": bool(0 < ye.sum() < len(E))})
                tables.append(tab)
    return pd.concat(tables, ignore_index=True), seeds, support


def context_ids(name) -> list:
    out = []
    for r in C.REPEATS:
        for f in range(5):
            out.append(f"{name}/full/r{r}/f{f}")
            out += [f"{name}/half/r{r}/f{f}/h{h}" for h in (0, 1)]
    return out


def memberships(tab: pd.DataFrame, ctx: str) -> dict:

    t = tab[tab.ctx == ctx]
    rows = t.row.to_numpy(np.int64)
    role = t.role.to_numpy()
    P = np.sort(rows[role == "train"])
    E = np.sort(rows[role == "eval"])
    other = np.sort(rows[role == "opposite_half"])
    m = {"ctx": ctx, "P": P, "E": E, "other": other, "hgb": [], "cal": []}
    hf, cf = t.hgb_fold.to_numpy(), t.cal_fold.to_numpy()
    for k in range(3):
        m["hgb"].append((np.sort(rows[(role == "train") & (hf != k)]), np.sort(rows[hf == k])))
        V = np.sort(rows[cf == k])
        D = np.sort(rows[(role == "train") & (cf != k)])
        inner = []
        ij = t[f"inner_j{k}"].to_numpy()
        for q in range(3):
            W = np.sort(rows[ij == q])
            inner.append({"k": q, "A": np.setdiff1d(D, W), "W": W})
        m["cal"].append({"j": k, "V": V, "D": D, "inner": inner})
    return m
