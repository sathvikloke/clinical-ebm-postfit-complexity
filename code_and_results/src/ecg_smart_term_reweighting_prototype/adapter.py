










from __future__ import annotations

import numpy as np

from .metadata import TermIdentityError, canonical_pairs, validate_dictionary


class ExtractionFailure(ValueError):
    pass


def to_canonical(native_pairs, native_columns: dict, dictionary: list, n_rows: int, n_features: int):



    canon = canonical_pairs(native_pairs, n_features)
    dset = validate_dictionary(dictionary, n_features)
    idx = {p: i for i, p in enumerate(dset)}
    X = np.zeros((n_rows, len(dset)))
    mask = np.zeros(len(dset), dtype=bool)
    for raw, c in zip(native_pairs, canon):
        if c not in idx:
            raise TermIdentityError(f"native term {c} is outside the canonical dictionary")
        col = native_columns.get(tuple(raw), None)
        if col is None:
            raise ExtractionFailure(f"selected term {c} has no extracted column")
        col = np.asarray(col, dtype=np.float64)
        if col.shape != (n_rows,) or not np.isfinite(col).all():
            raise ExtractionFailure(f"selected term {c} column is malformed or nonfinite")
        X[:, idx[c]] = col
        mask[idx[c]] = True
    return X, mask


def full_universe(n_features: int) -> list:

    return [(i, j) for i in range(n_features) for j in range(i + 1, n_features)]
