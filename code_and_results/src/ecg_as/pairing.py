








import hashlib

import numpy as np
from scipy.spatial import cKDTree


class _PatientPool:


    def __init__(self, indices, patient_codes):
        self.rows = indices[np.argsort(patient_codes[indices], kind="stable")]
        codes, starts, counts = np.unique(
            patient_codes[self.rows], return_index=True, return_counts=True
        )
        self.blocks = dict(zip(codes.tolist(), zip(starts.tolist(), counts.tolist())))

    def draw(self, patient, rng, count=1):
        start, excluded = self.blocks.get(int(patient), (0, 0))
        available = len(self.rows) - excluded
        if available == 0:
            return np.empty(0, dtype=np.int64)
        ranks = np.atleast_1d(rng.choice(available, min(count, available), replace=False))
        ranks = ranks + (ranks >= start) * excluded
        return self.rows[ranks]


class PairSampler:














    def __init__(self, y, ef, wall, patient_ids, complete, record_ids=None,
                 ef_caliper=10, wall_caliper=3, pool_size=32, n_negatives=4):
        self.y = np.asarray(y, dtype=float)
        self.ef = np.asarray(ef, dtype=float)
        self.wall = np.asarray(wall, dtype=float)
        self.patient_ids = np.asarray(patient_ids)
        complete = np.asarray(complete, dtype=bool)
        arrays = (self.y, self.ef, self.wall, self.patient_ids, complete)
        if any(a.ndim != 1 for a in arrays) or len({len(a) for a in arrays}) != 1:
            raise ValueError("all sampler inputs must be equal-length one-dimensional arrays")
        if not np.isfinite(ef_caliper) or not np.isfinite(wall_caliper) or min(ef_caliper, wall_caliper) <= 0:
            raise ValueError("calipers must be finite and positive")
        if not isinstance(pool_size, (int, np.integer)) or pool_size < 1:
            raise ValueError("pool_size must be a positive integer")
        if not isinstance(n_negatives, (int, np.integer)) or n_negatives < 1:
            raise ValueError("n_negatives must be a positive integer")
        self.ef_caliper = float(ef_caliper)
        self.wall_caliper = float(wall_caliper)
        self.pool_size = int(pool_size)
        self.n_negatives = int(n_negatives)
        self.known = np.isin(self.y, [0.0, 1.0])
        self.complete = complete & self.known & np.isfinite(self.ef) & np.isfinite(self.wall)
        _, self._patients = np.unique(self.patient_ids, return_inverse=True)
        if record_ids is None:
            record_ids = np.arange(len(self.y))
        record_ids = np.asarray(record_ids)
        if record_ids.ndim != 1 or len(record_ids) != len(self.y):
            raise ValueError("record_ids must match sampler rows")
        self._hashes = np.asarray([
            hashlib.sha256(str(record).encode("utf-8")).hexdigest() for record in record_ids
        ])
        self._scaled = np.column_stack((self.ef / ef_caliper, self.wall / wall_caliper))
        self._trees = {}
        self._tree_rows = {}
        self._pools = {}
        for label in (0, 1):
            rows = np.flatnonzero(self.complete & (self.y == label))
            self._tree_rows[label] = rows
            self._trees[label] = cKDTree(self._scaled[rows]) if len(rows) else None
            self._pools[(label, None)] = _PatientPool(rows, self._patients)
            for low_ef in (False, True):
                stratum = rows[(self.ef[rows] < 50) == low_ef]
                self._pools[(label, low_ef)] = _PatientPool(stratum, self._patients)
        self.last_matched_stats = {}

    def _anchors(self, indices):
        indices = np.asarray(indices)
        if indices.ndim != 1 or (indices.size and not np.issubdtype(indices.dtype, np.integer)):
            raise ValueError("anchor indices must be a one-dimensional integer array")
        indices = indices.astype(np.int64, copy=False)
        if np.any(indices < 0) or np.any(indices >= len(self.y)):
            raise IndexError("anchor index outside training pool")
        return indices

    def _filter_rank(self, anchor, rows):
        de = (self.ef[rows] - self.ef[anchor]) / self.ef_caliper
        dw = (self.wall[rows] - self.wall[anchor]) / self.wall_caliper
        valid = ((np.abs(self.ef[rows] - self.ef[anchor]) <= self.ef_caliper)
                 & (np.abs(self.wall[rows] - self.wall[anchor]) <= self.wall_caliper)
                 & (self._patients[rows] != self._patients[anchor]))
        rows = rows[valid]
        distances = de[valid] ** 2 + dw[valid] ** 2
        order = np.lexsort((rows, self._hashes[rows], distances))
        return rows[order], distances[order]

    def negative_candidates(self, anchor_index):

        anchor = int(self._anchors([anchor_index])[0])
        if not self.complete[anchor]:
            return np.empty(0, dtype=np.int64)
        label = 1 - int(self.y[anchor])
        tree = self._trees[label]
        rows = self._tree_rows[label]
        if tree is None:
            return np.empty(0, dtype=np.int64)
        k = min(max(self.pool_size, 8), len(rows))

        radius = np.sqrt(2.0) + 1e-12
        while True:
            distances, positions = tree.query(self._scaled[anchor], k=k, distance_upper_bound=radius)
            distances = np.atleast_1d(distances)
            positions = np.atleast_1d(positions)
            finite = np.isfinite(distances)
            ranked, d2 = self._filter_rank(anchor, rows[positions[finite]])
            if len(ranked) >= self.pool_size:

                boundary = min(np.sqrt(d2[self.pool_size - 1]) + 1e-12, radius)
                nearby = np.asarray(tree.query_ball_point(self._scaled[anchor], boundary), dtype=np.int64)
                ranked, _ = self._filter_rank(anchor, rows[nearby])
                return ranked[:self.pool_size]
            if k == len(rows) or not finite.all():
                return ranked
            k = min(k * 2, len(rows))

    def sample(self, anchor_indices, rng, mode="conditional"):
        if mode not in {"conditional", "random", "random_positive"}:
            raise ValueError("mode must be conditional, random, or random_positive")
        anchors = self._anchors(anchor_indices)
        output_a, output_p, output_n = [], [], []
        stats = dict(anchors_requested=len(anchors), eligible_anchors=0,
                     valid_anchors=0, positive_fallback=0, missing_positive=0,
                     missing_negative=0, incomplete_anchors=0)
        for anchor in anchors:
            if not self.complete[anchor]:
                stats["incomplete_anchors"] += 1
                continue
            stats["eligible_anchors"] += 1
            label, patient = int(self.y[anchor]), self._patients[anchor]
            positive = np.empty(0, dtype=np.int64)
            if mode == "conditional":
                positive = self._pools[(label, not (self.ef[anchor] < 50))].draw(patient, rng)
            if len(positive) == 0:
                positive = self._pools[(label, None)].draw(patient, rng)
                if mode == "conditional" and len(positive):
                    stats["positive_fallback"] += 1
            if mode == "random":
                negatives = self._pools[(1 - label, None)].draw(patient, rng, self.n_negatives)
            else:
                candidates = self.negative_candidates(anchor)
                negatives = rng.choice(candidates, min(self.n_negatives, len(candidates)), replace=False)
            stats["missing_positive"] += int(not len(positive))
            stats["missing_negative"] += int(not len(negatives))
            if len(positive) and len(negatives):
                output_a.append(anchor)
                output_p.append(positive[0])
                padded = np.full(self.n_negatives, -1, dtype=np.int64)
                padded[:len(negatives)] = negatives
                output_n.append(padded)
        negative = np.asarray(output_n, dtype=np.int64).reshape(-1, self.n_negatives)
        stats["valid_anchors"] = len(output_a)
        stats["coverage"] = len(output_a) / len(anchors) if len(anchors) else 0.0
        stats["omission_rate"] = 1.0 - stats["coverage"] if len(anchors) else 0.0
        stats["positive_fallback_rate"] = stats["positive_fallback"] / max(1, stats["eligible_anchors"])
        return dict(anchor=np.asarray(output_a, dtype=np.int64),
                    positive=np.asarray(output_p, dtype=np.int64), negative=negative,
                    negative_mask=negative >= 0, stats=stats)

    def matched_batch(self, anchor_indices, rng, matched_fraction=0.25):











        anchors = self._anchors(anchor_indices)
        if not np.isfinite(matched_fraction) or not 0 <= matched_fraction <= 1:
            raise ValueError("matched_fraction must be in [0, 1]")
        if not self.known[anchors].all():
            raise ValueError("B3 supervised anchors must have known binary AS labels")
        count = int(np.floor(len(anchors) * matched_fraction))
        uniform_pool = np.flatnonzero(self.known)
        if len(np.unique(self._patients[uniform_pool])) < len(anchors):
            raise ValueError("B3 requires at least batch_size distinct known-label patients")
        if len(anchors) and count == len(anchors):
            raise ValueError("B3 needs at least one retained uniform anchor")
        used = set()
        result = []

        def uniform_unused():

            for _ in range(64):
                row = int(rng.choice(uniform_pool))
                if int(self._patients[row]) not in used:
                    return row
            available = uniform_pool[~np.isin(self._patients[uniform_pool], list(used))]
            return int(rng.choice(available))

        for anchor in anchors[:len(anchors) - count]:
            row = int(anchor) if int(self._patients[anchor]) not in used else uniform_unused()
            result.append(row)
            used.add(int(self._patients[row]))
        references = np.asarray(result, dtype=np.int64)
        positives = references[self.y[references] == 1]
        if len(positives):
            references = positives
        successes = 0
        for _ in range(count):
            reference = int(rng.choice(references))
            candidates = self.negative_candidates(reference)
            candidates = candidates[~np.isin(self._patients[candidates], list(used))]
            if len(candidates):
                row = int(rng.choice(candidates))
                successes += 1
            else:
                row = uniform_unused()
            result.append(row)
            used.add(int(self._patients[row]))
        self.last_matched_stats = dict(batch_size=len(anchors), requested_matches=count,
                                       successful_matches=successes, uniform_backfills=count - successes)
        return np.asarray(result, dtype=np.int64)
