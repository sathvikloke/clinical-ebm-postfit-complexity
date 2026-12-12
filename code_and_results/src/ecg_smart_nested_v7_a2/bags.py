







from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

N_SPLITS = 6
N_BAGS = 4


class BagSupportBlocked(RuntimeError):
    pass


def candidates(y, groups, bag_seed: int) -> list:

    y, groups = np.asarray(y), np.asarray(groups)
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=int(bag_seed))
    out = []
    for i, (tr, va) in enumerate(cv.split(np.zeros(len(y)), y, groups)):
        overlap = bool(set(groups[tr].tolist()) & set(groups[va].tolist()))
        out.append({"index": i, "train": np.sort(tr), "stop": np.sort(va),
                    "train_rows": int(len(tr)), "stop_rows": int(len(va)),
                    "train_events": int(y[tr].sum()), "stop_events": int(y[va].sum()),
                    "train_nonevents": int(len(tr) - y[tr].sum()), "stop_nonevents": int(len(va) - y[va].sum()),
                    "group_overlap": overlap,
                    "qualifies": bool(len(np.unique(y[tr])) == 2 and len(np.unique(y[va])) == 2 and not overlap)})
    return out


def support_bags(y, groups, bag_seeds) -> tuple[np.ndarray, list]:

    y = np.asarray(y)
    if len(bag_seeds) != N_BAGS:
        raise ValueError("exactly four bag seeds are required")
    bags = np.ones((len(y), N_BAGS), dtype=np.int8)
    record = []
    for b, s in enumerate(bag_seeds):
        cands = candidates(y, groups, s)
        chosen = next((c for c in cands if c["qualifies"]), None)
        record.append({"bag": b, "bag_seed": int(s), "chosen_index": None if chosen is None else chosen["index"],
                       "first_fold_qualifies": cands[0]["qualifies"],
                       "candidates": [{k: v for k, v in c.items() if k not in ("train", "stop")} for c in cands]})
        if chosen is None:
            raise BagSupportBlocked(f"bag {b}: none of the {N_SPLITS} folds has both classes on both sides")
        bags[chosen["stop"], b] = -1
    return bags, record


def original_first_fold_bags(y, groups, bag_seeds) -> np.ndarray:

    y = np.asarray(y)
    bags = np.ones((len(y), N_BAGS), dtype=np.int8)
    for b, s in enumerate(bag_seeds):
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=int(s))
        _, va = next(cv.split(np.zeros(len(y)), y, np.asarray(groups)))
        bags[va, b] = -1
    return bags
