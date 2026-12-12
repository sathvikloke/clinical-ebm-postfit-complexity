import json

import pytest

from ecg_termwise_v11 import common as C
from ecg_termwise_v11 import synthetic as SY

ZERO_START_CASES = [c for c in SY.CASES if c[0] in (
    "all_constant_and_nonpositive_entry_alias", "mean_normalization", "hard_labels_single_class",
    "native_intercept_schema_swap_corruption", "selection_pooling_ties", "missing_ratio_blocks_context",
    "budget_restart", "forbidden_access")]


@pytest.mark.parametrize("name,fn", ZERO_START_CASES, ids=[c[0] for c in ZERO_START_CASES])
def test_zero_start_case(name, fn):
    before = SY.syn_starts()
    with SY.sandbox(name) as tmp:
        fn(tmp)
    assert SY.syn_starts() == before


def test_synthetic_suite_receipt_passed_within_budget():
    r = json.loads((C.RECEIPTS / "synthetic_results.json").read_text())
    assert r["failed"] == 0 and r["passed"] == len(SY.CASES)
    assert r["synthetic_starts"] <= 100 and SY.syn_starts() <= 100
