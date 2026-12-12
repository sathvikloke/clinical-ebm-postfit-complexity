






from __future__ import annotations

import math

import numpy as np

S_DRAW, S_SUPERVISED, S_CAND, S_NEG_SAME, S_NEG_RAND, S_NEG_JOINT = 19, 23, 31, 41, 43, 47
S_POS_RAND, S_POS_ACROSS, S_POS_JOINT, S_SHUFFLE = 53, 59, 61, 67
CAND_MAX, N_NEG = 128, 4


def rng(*key):
    return np.random.default_rng(np.random.SeedSequence([int(k) for k in key]))


class TrainingPool:


    def __init__(self, patient_ids, record_ids, cache_index, omi, stemi):
        order = np.lexsort((np.asarray(record_ids, dtype=str), np.asarray(patient_ids, dtype=str)))
        self.patient = np.asarray(patient_ids, dtype=str)[order]
        self.record = np.asarray(record_ids, dtype=str)[order]
        self.cache_index = np.asarray(cache_index, dtype=np.int64)[order]
        self.omi = np.asarray(omi, dtype=np.int64)[order]
        self.stemi = np.asarray(stemi, dtype=np.int64)[order]
        if not (np.isin(self.omi, [0, 1]).all() and np.isin(self.stemi, [0, 1]).all()):
            raise ValueError("training labels must be binary")
        _, starts, counts = np.unique(self.patient, return_index=True, return_counts=True)
        self.starts, self.counts = starts, counts
        self.n_patients = len(starts)

        weights = np.repeat(1.0 / counts, counts)
        self.balanced_pos = float(weights[self.omi == 1].sum())
        self.balanced_neg = float(weights[self.omi == 0].sum())

    def epoch(self, seed, epoch):

        g = rng(seed, epoch, S_DRAW)
        offsets = np.floor(g.random(self.n_patients) * self.counts).astype(np.int64)
        rows = self.starts + offsets
        return rows[g.permutation(self.n_patients)]


def n_steps(n_patients, batch):
    return math.ceil(n_patients / batch)


def uniform_batch(n, step, batch):
    return np.arange(step * batch, min((step + 1) * batch, n), dtype=np.int64)


def _cells(omi, stemi):
    joint = 2 * omi + stemi
    return [np.flatnonzero(joint == c) for c in range(4)]


def supervised_batch(kind, n, step, batch, omi, stemi, fraction, seed, epoch, cells=None):




    base = uniform_batch(n, step, batch)
    if kind == "uniform":
        return base, {}
    size = len(base)
    keep = math.ceil((1 - fraction) * size)
    retained = base[:keep]
    used = set(retained.tolist())
    g = rng(seed, epoch, step, S_SUPERVISED)
    cells = cells if cells is not None else _cells(omi, stemi)
    joint = 2 * omi + stemi
    chosen, achieved, backfills, matched = list(retained), [], 0, 0

    def unused_uniform():
        for _ in range(64):
            candidate = int(g.integers(n))
            if candidate not in used:
                return candidate
        free = np.setdiff1d(np.arange(n), np.fromiter(used, dtype=np.int64))
        return int(g.choice(free))

    if kind == "group":
        cycle = g.permutation(4)
        for slot in range(size - keep):
            cell = int(cycle[slot % 4])
            members = cells[cell]
            pick = None
            for _ in range(64):
                if not len(members):
                    break
                candidate = int(members[g.integers(len(members))])
                if candidate not in used:
                    pick = candidate
                    break
            if pick is None and len(members):
                free = np.setdiff1d(members, np.fromiter(used, dtype=np.int64))
                pick = int(g.choice(free)) if len(free) else None
            if pick is None:
                pick, backfills = unused_uniform(), backfills + 1
            else:
                achieved.append(cell)
            chosen.append(pick)
            used.add(pick)
        diag = {"requested_replacements": size - keep, "achieved_cell_counts":
                np.bincount(np.asarray(achieved, dtype=np.int64), minlength=4).tolist(),
                "backfills": backfills}
    elif kind == "matched":
        positive = retained[omi[retained] == 1]
        references = positive if len(positive) else retained
        for _ in range(size - keep):
            ref = int(references[g.integers(len(references))])
            members = cells[2 * (1 - omi[ref]) + stemi[ref]]
            free = np.setdiff1d(members, np.fromiter(used, dtype=np.int64))
            if len(free):
                pick, matched = int(free[g.integers(len(free))]), matched + 1
            else:
                pick, backfills = unused_uniform(), backfills + 1
            chosen.append(pick)
            used.add(pick)
        diag = {"requested_replacements": size - keep, "matched": matched, "backfills": backfills}
    else:
        raise ValueError(kind)
    out = np.asarray(chosen, dtype=np.int64)
    if len(np.unique(out)) != len(out) or len(out) != size:
        raise AssertionError("supervised batch must contain distinct patients and keep slot count")
    diag["joint_cells"] = np.bincount(joint[out], minlength=4).tolist()
    return out, diag


def shuffle_assignment(omi, stemi, record_keys, stream, epoch):

    out = stemi.copy()
    unchanged_sparse = 0
    for o in (0, 1):
        members = np.flatnonzero(omi == o)
        if len(members) < 2:
            unchanged_sparse += len(members)
            continue
        members = members[np.argsort(record_keys[members], kind="stable")]
        out[members] = stemi[members][rng(stream, epoch, S_SHUFFLE, o).permutation(len(members))]
    return out, {"unchanged_fraction": float(np.mean(out == stemi)), "sparse_unchanged": unchanged_sparse}


class PairContext:


    def __init__(self, omi, stemi, patient_codes, seed, epoch, assign_id=0):
        self.omi, self.stemi, self.patient = omi, stemi, patient_codes
        self.seed, self.epoch, self.assign = seed, epoch, assign_id
        self.cells = _cells(omi, stemi)
        self.same_omi = [np.flatnonzero(omi == o) for o in (0, 1)]

    def bucket(self, code):
        if code < 4:
            return self.cells[code]
        if code < 6:
            return self.same_omi[code - 4]
        return np.setdiff1d(np.arange(len(self.omi)), self.cells[code - 6])

    def candidates(self, step, code):

        members = self.bucket(code)
        if len(members) <= CAND_MAX:
            return members
        return np.sort(rng(self.seed, self.epoch, step, S_CAND, self.assign, code)
                       .choice(members, CAND_MAX, replace=False))


    def code_same_stemi_neg(self, a):
        return 2 * (1 - self.omi[a]) + self.stemi[a]

    def code_random_neg(self, a):
        return 4 + (1 - self.omi[a])

    def code_joint_neg(self, a):
        return 6 + 2 * self.omi[a] + self.stemi[a]


def _pick_excluding(members, anchor, u, patient):

    members = members[patient[members] != patient[anchor]]
    if not len(members):
        return None
    return int(members[min(int(u * len(members)), len(members) - 1)])


def _choose_k(cands, k, keys):
    return cands[np.argsort(keys, kind="stable")[:k]] if k > 0 else cands[:0]


def select_pairs(ctx: PairContext, anchors, step, positive_rule, negative_rule, mode="core",
                 k_override=None, valid_override=None):






    omi, stemi, patient = ctx.omi, ctx.stemi, ctx.patient
    g = {name: rng(ctx.seed, ctx.epoch, step, tag, ctx.assign) for name, tag in
         (("neg_same", S_NEG_SAME), ("neg_rand", S_NEG_RAND), ("neg_joint", S_NEG_JOINT),
          ("pos_rand", S_POS_RAND), ("pos_across", S_POS_ACROSS), ("pos_joint", S_POS_JOINT))}
    out_a, out_p, out_n, hard = [], [], [], []
    stats = dict(anchors=len(anchors), valid=0, positive_fallback=0, missing_positive=0,
                 missing_negative=0, negative_counts=[0] * (N_NEG + 1))
    cache = {}

    def cands(code):
        if code not in cache:
            cache[code] = ctx.candidates(step, int(code))
        return cache[code]

    for i, a in enumerate(anchors):
        a = int(a)

        u_rand, u_across, u_joint = g["pos_rand"].random(), g["pos_across"].random(), g["pos_joint"].random()
        c_same, c_rand, c_joint = (cands(ctx.code_same_stemi_neg(a)), cands(ctx.code_random_neg(a)),
                                   cands(ctx.code_joint_neg(a)))
        keys_same = g["neg_same"].random(len(c_same))
        keys_rand = g["neg_rand"].random(len(c_rand))
        keys_joint = g["neg_joint"].random(len(c_joint))
        if valid_override is not None and not valid_override[i]:
            continue

        if positive_rule == "random_same_omi":
            pos = _pick_excluding(ctx.same_omi[omi[a]], a, u_rand, patient)
        elif positive_rule == "same_joint_class":
            pos = _pick_excluding(ctx.cells[2 * omi[a] + stemi[a]], a, u_joint, patient)
        elif positive_rule == "across_stemi_same_omi":
            pos = _pick_excluding(ctx.cells[2 * omi[a] + (1 - stemi[a])], a, u_across, patient)
            if pos is None and mode == "core":
                pos = _pick_excluding(ctx.same_omi[omi[a]], a, u_rand, patient)
                stats["positive_fallback"] += int(pos is not None)
        else:
            raise ValueError(positive_rule)

        if negative_rule == "same_stemi_opposite_omi":
            pool, keys = c_same, keys_same
        elif negative_rule in ("random_opposite_omi", "hard_opposite_omi"):
            pool, keys = c_rand, keys_rand
        elif negative_rule == "other_joint_classes":
            pool, keys = c_joint, keys_joint
        else:
            raise ValueError(negative_rule)
        pool_ok = pool[patient[pool] != patient[a]]
        keys = keys[patient[pool] != patient[a]]
        k = min(N_NEG, len(pool_ok)) if k_override is None else int(min(k_override[i], len(pool_ok)))
        if pos is None:
            stats["missing_positive"] += 1
            continue
        if k == 0:
            stats["missing_negative"] += 1
            continue
        if negative_rule == "hard_opposite_omi":
            negatives = np.full(N_NEG, -1, dtype=np.int64)
            hard.append((len(out_a), pool_ok, k))
        else:
            chosen = _choose_k(pool_ok, k, keys)
            negatives = np.full(N_NEG, -1, dtype=np.int64)
            negatives[:k] = chosen
        out_a.append(a)
        out_p.append(pos)
        out_n.append(negatives)
        stats["negative_counts"][k] += 1
    stats["valid"] = len(out_a)
    negative = np.asarray(out_n, dtype=np.int64).reshape(-1, N_NEG)
    return {"anchor": np.asarray(out_a, dtype=np.int64), "positive": np.asarray(out_p, dtype=np.int64),
            "negative": negative, "hard_candidates": hard, "stats": stats}


def common_support(contexts, anchors, step):


    valid = np.ones(len(anchors), dtype=bool)
    k = np.full(len(anchors), N_NEG, dtype=np.int64)
    for ctx in contexts:
        for i, a in enumerate(anchors):
            a = int(a)
            across = ctx.cells[2 * ctx.omi[a] + (1 - ctx.stemi[a])]
            across = across[ctx.patient[across] != ctx.patient[a]]
            neg = ctx.candidates(step, int(ctx.code_same_stemi_neg(a)))
            neg = neg[ctx.patient[neg] != ctx.patient[a]]
            valid[i] &= bool(len(across)) and bool(len(neg))
            k[i] = min(k[i], len(neg))
    k[~valid] = 0
    return valid, k
