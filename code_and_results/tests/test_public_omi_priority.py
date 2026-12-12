
import json
import os
from pathlib import Path

import pytest

from ecg_public import queue
from ecg_public.common import read_json, write_json
from ecg_public.inventory import build_cells

PROJECT = Path(__file__).resolve().parents[1]
OVERLAY = PROJECT / "configs" / "public_omi_priority.json"


@pytest.fixture()
def root(tmp_path):
    cells = build_cells()
    write_json(tmp_path / "queue" / "inventory.json", {"cells": cells})
    (tmp_path / "runs").mkdir()
    return tmp_path


def _complete(root, cell_id, ap=0.3):
    d = root / "runs" / cell_id
    d.mkdir(parents=True, exist_ok=True)
    write_json(d / "result.json", {"status": "completed", "cell_id": cell_id,
                                   "inference_checkpoint": {"val_ap": ap, "val_bce": 0.2, "updates": 100}})


def _lock(root, cell_id, pid):
    d = root / "runs" / cell_id
    d.mkdir(parents=True, exist_ok=True)
    (d / ".lock").write_text(json.dumps({"pid": pid, "host": __import__("socket").gethostname(), "worker": "x"}))


def test_overlay_file_is_scheduling_only_and_valid():
    tiers, sha = queue.load_priority(OVERLAY)
    cfg = read_json(OVERLAY)
    assert cfg["purpose"] == "scheduling_only" and sha and tiers[0]["name"] == "M_FULL_tuning_grid"

    from ecg_public.common import TRAINING_FILES
    assert not any("priority" in str(f) for f in TRAINING_FILES)


def test_order_is_stable_permutation_with_inventory_fallback():
    cells = build_cells()
    tiers, _ = queue.load_priority(OVERLAY)
    ordered, tier_of = queue.priority_order(cells, tiers)
    assert sorted(c["cell_id"] for c in ordered) == sorted(c["cell_id"] for c in cells)
    assert [c["cell_id"] for c in ordered[:4]] == [f"E1__M_FULL__t{k}__s2027" for k in range(4)]

    partial, tier_of = queue.priority_order(cells, [{"name": "x", "patterns": ["E3__*"]}])
    assert all(c["family"] == "E3" for c in partial[:9])
    rest = [c["cell_id"] for c in partial[9:]]
    assert rest == [c["cell_id"] for c in cells if c["family"] != "E3"]
    assert tier_of[rest[0]] == "inventory_fallback"


def test_eligibility_unchanged_by_overlay(root):
    tiers, _ = queue.load_priority(OVERLAY)
    inv = read_json(root / "queue" / "inventory.json")["cells"]
    by_id = {c["cell_id"]: c for c in inv}
    _complete(root, "E1__M_FULL__t0__s2027")
    _lock(root, "E1__M_FULL__t1__s2027", os.getpid())
    _lock(root, "E1__M_FULL__t2__s2027", 999999)
    with_overlay = queue.eligible_cells(root, inv, by_id, "all", tiers)
    plain = queue.eligible_cells(root, inv, by_id, "all", [])
    ids = [e["cell"]["cell_id"] for e in with_overlay]
    assert set(ids) == {e["cell"]["cell_id"] for e in plain}
    assert ids[0] == "E1__M_FULL__t2__s2027" and with_overlay[0]["state"] == "INTERRUPTED"
    assert "E1__M_FULL__t0__s2027" not in ids and "E1__M_FULL__t1__s2027" not in ids
    assert all(e["cell"]["kind"] == "fit" for e in with_overlay)
    assert not any(e["cell"]["family"] in ("E2", "E3", "E5", "E6") or "__sel__" in e["cell"]["cell_id"]
                   for e in with_overlay)


def test_pair_first_and_nonpair_kinds(root):
    tiers, _ = queue.load_priority(OVERLAY)
    inv = read_json(root / "queue" / "inventory.json")["cells"]
    by_id = {c["cell_id"]: c for c in inv}
    pf = queue.eligible_cells(root, inv, by_id, "pair_first", tiers)
    flags = [e["pair"] for e in pf]
    assert flags == sorted(flags, reverse=True) and flags[0] and not flags[-1]
    assert not any(e["pair"] for e in queue.eligible_cells(root, inv, by_id, "nonpair", tiers))
    with pytest.raises(ValueError):
        queue.eligible_cells(root, inv, by_id, "bogus", tiers)


def test_live_lock_blocks_duplicate_claim_and_eperm_counts_as_alive(root, monkeypatch):
    cell = {"cell_id": "E1__M_FULL__t0__s2027"}
    assert queue._claim(root, cell, "w0")
    assert not queue._claim(root, cell, "w1")

    def eperm(pid, sig):
        raise PermissionError
    monkeypatch.setattr(queue.os, "kill", eperm)
    assert queue._alive(12345)


def test_malformed_or_missing_overlay(tmp_path):
    assert queue.load_priority(tmp_path / "absent.json") == ([], None)
    bad = tmp_path / "bad.json"
    write_json(bad, {"schema_version": 1, "purpose": "training", "tiers": []})
    with pytest.raises(ValueError):
        queue.load_priority(bad)
    write_json(bad, {"schema_version": 1, "purpose": "scheduling_only",
                     "tiers": [{"name": "a", "patterns": ["x"]}, {"name": "a", "patterns": ["y"]}]})
    with pytest.raises(ValueError):
        queue.load_priority(bad)


def _stub_fit(spec, root, directory, device="mps", log=print):
    write_json(Path(directory) / "result.json", {"status": "completed", "cell_id": spec["cell_id"],
                                                 "inference_checkpoint": {"val_ap": 0.3, "val_bce": 0.2}})


def test_worker_claims_in_overlay_order_and_records_provenance(root, monkeypatch):
    import ecg_public.train as train
    monkeypatch.setattr(train, "fit_cell", _stub_fit)
    queue.run_worker(root, max_cells=2, worker_id="w0", kinds="pair_first", priority=OVERLAY)
    events = [json.loads(x) for x in (root / "queue" / "events.jsonl").read_text().splitlines()]
    running = [e for e in events if e["event"] == "RUNNING"]
    assert [e["cell"] for e in running] == ["E1__M_FULL__t0__s2027", "E1__M_FULL__t1__s2027"]
    assert all(e["priority_tier"] == "M_FULL_tuning_grid" and e["priority_overlay_sha256"] for e in running)
    assert all("PYTORCH_MPS_LOW_WATERMARK_RATIO" in e["runtime_env"] for e in running)
    assert not list((root / "runs").glob("*/.lock"))


def test_worker_falls_back_to_inventory_order_on_bad_overlay(root, monkeypatch, tmp_path):
    import ecg_public.train as train
    monkeypatch.setattr(train, "fit_cell", _stub_fit)
    bad = tmp_path / "bad_overlay.json"
    bad.write_text("{\"schema_version\": 2}")
    queue.run_worker(root, max_cells=1, worker_id="w0", kinds="all", priority=bad)
    events = [json.loads(x) for x in (root / "queue" / "events.jsonl").read_text().splitlines()]
    assert events[0]["event"] == "priority_overlay_invalid"
    assert [e["cell"] for e in events if e["event"] == "RUNNING"] == ["E1__C_BCE__t0__s2027"]
