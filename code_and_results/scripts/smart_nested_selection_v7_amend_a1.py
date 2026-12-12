#!/usr/bin/env python







from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import json  # noqa: E402
import sys  # noqa: E402
import uuid  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ecg_smart_attenuation_v5 import core as C5  # noqa: E402
from ecg_smart_attenuation_v5.fitting import Ledger  # noqa: E402
from ecg_smart_nested_v7 import common as C  # noqa: E402

ROOT = C.ROOT
BLOCKED_CONTEXT = "half/r2029/f0/h0"
BLOCKED = {2: [1]}
NEW_FILES = ["src/ecg_smart_nested_v7/partial.py", "scripts/smart_nested_selection_v7_amend_a1.py"]


def main():
    f0p = ROOT / "freezes/F0.json"
    f0 = C.read(f0p)["identity"]
    bad = [p for p, h in {**f0["new_sources"], **f0["reused_sources"], **f0["configs"], **f0["data_inputs"]}.items()
           if C.filehash(REPO / p) != h]
    if bad:
        raise C.IntegrityError(f"F0-frozen files changed: {bad}")
    f0sha = C.filehash(f0p)

    key = C.ebm_key(BLOCKED_CONTEXT, 2, 1)
    fpath = ROOT / "private/inner" / BLOCKED_CONTEXT / "c2/w1/attempt_001/failure.json"
    fail = C.read(fpath)
    if "single-class internal bag" not in fail["error"] or fail["fit_started"]:
        raise C.IntegrityError("unexpected blocked-identity failure record")
    diag = C.read(ROOT / "verification/blocked_identity_diagnosis.json")
    amend = ROOT / "freezes/F0_AMENDMENT_A1.json"
    rec = {"amendment": "A1", "utc": C.utc(), "f0_sha256": f0sha,
           "reason": "one inner identity is deterministically infeasible under the frozen recipe: the frozen v2 "
                     "group-safe 6-fold bag split on its fit rows leaves an early-stopping bag with zero events "
                     "(helper raises 'single-class internal bag' before any fit). Changing the recipe, bag scheme, "
                     "split or seed is not authorized; a second attempt would fail identically.",
           "blocked_identity": key, "blocked_dependent_sigmoids": [C.sigmoid_key(BLOCKED_CONTEXT, 2, pk)
                                                                   for pk in C.PROFILE_KEYS],
           "blocked_selectors": ["NEST_CAL_MIN", "NEST_CAL_PAIRED"], "context": BLOCKED_CONTEXT,
           "added_sources": {p: C.filehash(REPO / p) for p in NEW_FILES},
           "changed_frozen_sources": [], "scientific_rules_changed": False,
           "effect": "adds a partial-context export path for this context only; all other 44 contexts were "
                     "completed by the unamended F0 code and are unaffected",
           "failed_receipts_preserved": [str(fpath.relative_to(ROOT))], "diagnosis": diag,
           "checker_repair_note": "separately, the independent checker's CSV parsing was corrected (pandas default "
                                  "float parser is not round-trip exact); checker-only, receipt "
                                  "independent_check/corruption_attempt1_clean_copy_false_reject_csv_parse.json kept"}
    if amend.exists():
        old = C.read(amend)
        if old["added_sources"] != rec["added_sources"]:
            raise C.IntegrityError("A1 sources changed after the amendment was recorded")
    else:
        C.write(amend, rec)
        os.chmod(amend, 0o444)
    from ecg_smart_nested_v7 import partial as P
    intake = C.make_intake()
    u = C.read(ROOT / "intake/identity_universe.json")
    led = Ledger(ROOT, {"ebm": set(u["ebm"]), "sigmoid": set(u["sigmoid"])}, {"ebm": 810, "sigmoid": 1350}, 2,
                 f"A1-{uuid.uuid4()}", C5.time.time() + 3600)
    reg = {json.loads(x)["context"]: json.loads(x) for x in (ROOT / "intake/registry.jsonl").read_text().splitlines()}
    out = P.run_partial_context(ROOT, led, intake, reg[BLOCKED_CONTEXT], f0sha, BLOCKED)
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
