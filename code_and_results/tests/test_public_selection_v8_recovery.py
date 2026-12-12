

from __future__ import annotations

import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

from ecg_public_selection_v8_recovery import runtime as RT


def _auth(tmp: Path, cutoff_offset=3600):
    b = tmp / "bound.txt"
    b.write_text("x")
    now = int(time.time())
    a = {"kind": "v8_recovery_a1_authorization", "renewable": False, "ack_epoch": now - 60,
         "deadline_epoch": now - 60 + 9 * 3600, "fit_cutoff_epoch": now - 60 + cutoff_offset,
         "bindings": {str(b): RT.sha(b)}}
    p = tmp / "auth.json"
    p.write_text(json.dumps(a))
    return p, RT.sha(p)


def test_spawned_workers_apply_authenticated_override(tmp_path):
    p, s = _auth(tmp_path)
    from ecg_public_selection_v8 import common as C
    original = C.FIT_CUTOFF_EPOCH
    with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn"), initializer=RT.worker_init,
                             initargs=(str(p), s, str(tmp_path / "w"), "test", False)) as ex:
        res = [ex.submit(RT.effective_cutoff).result() for _ in range(4)]
    a = json.loads(p.read_text())
    assert all(r["FIT_CUTOFF_EPOCH"] == a["fit_cutoff_epoch"] and r["auth_sha"] == s for r in res)
    assert C.FIT_CUTOFF_EPOCH == original
    rec = [json.loads(x.read_text()) for x in (tmp_path / "w").glob("worker_*.json")]
    assert rec and all(r["auth_sha256"] == s and r["override"]["before"]["FIT_CUTOFF_EPOCH"] == original for r in rec)


def test_tampered_authorization_rejected(tmp_path):
    p, s = _auth(tmp_path)
    with pytest.raises(RT.RecoveryError):
        RT.load_auth(p, "0" * 64)
    (tmp_path / "bound.txt").write_text("changed")
    with pytest.raises(RT.RecoveryError):
        RT.load_auth(p, s)
    a = json.loads(p.read_text())
    a["renewable"] = True
    p.write_text(json.dumps(a))
    with pytest.raises(RT.RecoveryError):
        RT.load_auth(p)


def test_expired_cutoff_blocks_reservation(tmp_path):
    from ecg_smart_attenuation_v5.fitting import Ledger
    from ecg_smart_validation_v4.core import IntegrityError  # noqa: F401
    led = Ledger(tmp_path / "l", {"ebm": {"x"}}, {"ebm": 10}, 2, "t", time.time() - 1)
    with pytest.raises(Exception) as e:
        led.reserve("ebm", "x", {})
    assert "cap" in str(e.value) or "wall" in str(e.value)


def _hold_lock(path, q):
    try:
        RT.OwnerLock(Path(path)).acquire({"pid": "child"})
        q.put("acquired")
    except RT.RecoveryError:
        q.put("refused")


def test_single_owner_lock(tmp_path):
    lk = RT.OwnerLock(tmp_path / "c.lock").acquire({"pid": "parent"})
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    pr = ctx.Process(target=_hold_lock, args=(str(tmp_path / "c.lock"), q))
    pr.start()
    pr.join(30)
    assert q.get(timeout=5) == "refused"
    lk.release()
    pr2 = ctx.Process(target=_hold_lock, args=(str(tmp_path / "c.lock"), q))
    pr2.start()
    pr2.join(30)
    assert q.get(timeout=5) == "acquired"


def test_orphan_reconciliation_preserves_history_and_caps(tmp_path):
    from ecg_smart_attenuation_v5.fitting import Ledger
    root = tmp_path / "led"
    led = Ledger(root, {"ebm": {"a/b"}}, {"ebm": 10}, 2, "orig", None)
    att = led.reserve("ebm", "a/b", {})
    before = (root / "fit_events.jsonl").read_text()
    cnt = json.loads((root / "ledger_counters.json").read_text())
    with pytest.raises(RT.RecoveryError):
        RT.reconcile_orphans(root, [{"identity": "a/b"}], "rec", alive=lambda pid: True)
    rec = RT.reconcile_orphans(root, [{"identity": "a/b"}], "rec", alive=lambda pid: False)
    assert rec["orphans"][0]["disposition"] == "reconciled_failed_interrupted"
    after = (root / "fit_events.jsonl").read_text()
    assert after.startswith(before) and "administrative_reconciliation_process_absent" in after
    assert json.loads((root / "ledger_counters.json").read_text()) == cnt
    again = RT.reconcile_orphans(root, [{"identity": "a/b"}], "rec", alive=lambda pid: False)
    assert again["orphans"][0]["disposition"] == "already_terminal"
    a2 = led.reserve("ebm", "a/b", {})
    assert a2["ordinal"] == 2 and a2["attempt_id"] != att["attempt_id"]
    with pytest.raises(Exception):
        led.reserve("ebm", "a/b", {})



def _syn_lane(tmp: Path):
    repo = tmp
    root = repo / "artifacts/public_selection/v8"
    rec = root / "recovery_a1"
    lane = "ctg"
    (root / "private/ctg/contexts/full/r2027/f0").mkdir(parents=True)
    (root / "private/ctg/contexts/full/r2027/f0/x.json").write_text("{}")
    (root / "private/ctg/seal").mkdir(parents=True)
    (root / "private/ctg/seal/ARTIFACT_INDEX.json").write_text("{}")
    (root / "intake/ctg").mkdir(parents=True)
    (root / "intake/ctg/intake_receipt.json").write_text(json.dumps({"n": 1}))
    (root / "freezes").mkdir(parents=True)
    for n in ("F0_common.json", "F0_ctg.json"):
        (root / "freezes" / n).write_text("{}")
    (rec / "history/gen0").mkdir(parents=True)
    (rec / "history/gen0/old.json").write_text("{}")
    ex = rec / "lanes/ctg/exports"
    ex.mkdir(parents=True)
    (ex / "export_summary.json").write_text(json.dumps({"arm_cells": 1, "arm_cells_complete": 1, "contexts": 1,
                                                        "contexts_complete": 1}))
    (ex / "coverage.csv").write_text("kind,state\nebm,accepted\n")
    (ex / "arm_references.csv").write_text("a\n1\n")
    return repo, root, rec, lane


def _receipts(repo, root, rec, lane):
    from ecg_public_selection_v8_recovery import closure as CL
    v = rec / "verification" / lane
    v.mkdir(parents=True, exist_ok=True)
    files = [p for p in CL.payload_files(lane, root, rec) if "verification" not in p.parts]
    ents = [{"path": str(p.relative_to(repo)), "sha256": RT.sha(p)} for p in files]
    (v / "check.json").write_text(json.dumps({"integrity_pass": True, "matrix_complete": True, "checker_sha256": "c",
                                              "input_manifest": {"files": ents, "digest": "d"}}))
    (v / "corruption.json").write_text(json.dumps({"clean_control_pass": True, "all_rejected_as_intended": True,
                                                   "checker_sha256": "c"}))


def test_repeated_sealing_is_noncircular_and_verified(tmp_path):
    from ecg_public_selection_v8_recovery import closure as CL
    repo, root, rec, lane = _syn_lane(tmp_path)
    tracked = repo / "docs/results/x"
    _receipts(repo, root, rec, lane)
    saved = (CL.V8, CL.REC, CL.TRACKED, CL.REPO)
    try:
        assert CL.package(lane, root, rec, tracked, repo) == 0
        g1 = rec / "closures/ctg/gen_1"
        assert CL.package(lane, root, rec, tracked, repo) == 0
        assert not (rec / "closures/ctg/gen_2").exists()
        (root / "private/ctg/contexts/full/r2027/f0/x.json").write_text('{"changed": 1}')
        with pytest.raises(RuntimeError):
            CL.package(lane, root, rec, tracked, repo)
        _receipts(repo, root, rec, lane)
        before = {p.name: RT.sha(p) for p in g1.iterdir()}
        assert CL.package(lane, root, rec, tracked, repo) == 0
        g2 = rec / "closures/ctg/gen_2"
        idx = json.loads((g2 / "ARTIFACT_INDEX.json").read_text())
        paths = [e["path"] for e in idx["artifacts"]]
        assert not any(set(Path(p).parts) & {"seal", "closures", "history"} for p in paths)
        assert all(RT.sha(repo / e["path"]) == e["sha256"] for e in idx["artifacts"])
        assert {p.name: RT.sha(p) for p in g1.iterdir()} == before
        v = json.loads((g2 / "post_publication_verification.json").read_text())
        assert v["pass"] and all(v["chain"].values())
        assert json.loads((rec / "closures/ctg/ACTIVE.json").read_text())["generation"].endswith("gen_2")
    finally:
        CL.V8, CL.REC, CL.TRACKED, CL.REPO = saved


def test_payload_enumeration_rejects_forbidden_paths(tmp_path):
    from ecg_public_selection_v8_recovery import closure as CL
    repo, root, rec, lane = _syn_lane(tmp_path)
    bad = root / "private/ctg/contexts/seal"
    bad.mkdir()
    (bad / "ARTIFACT_INDEX.json").write_text("{}")
    with pytest.raises(RuntimeError):
        CL.payload_files(lane, root, rec)
