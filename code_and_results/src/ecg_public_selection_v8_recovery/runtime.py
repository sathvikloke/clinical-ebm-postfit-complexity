






from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
V8 = REPO / "artifacts/public_selection/v8"
RECOVERY = V8 / "recovery_a1"
AUTH = RECOVERY / "recovery_authorization.json"
ACK = RECOVERY / "recovery_ack.json"
RECOVERY_MASTER = REPO / "docs/superpowers/plans/2026-12-03-claude-v8-recovery-and-completion.md"
RECOVERY_MASTER_SHA256 = "a4d71cfeb9c7ec8c4dcbfae29c3a04e5e0c7416f76f044ddafe0db66df816406"
RECOVERY_CONFIG = REPO / "configs/public_selection_v8_recovery_a1.json"
RECOVERY_CONFIG_SHA256 = "ec2d21cb5dbc3d808eee195ba9016ec6e9dc005d53d5202c1177e0b27bd19e16"
ORIGINAL_ACK_UTC = "2026-12-03T02:41:50Z"
ORIGINAL_FIT_CUTOFF_EPOCH = 1764759110
WRAPPER_SOURCES = ("src/ecg_public_selection_v8_recovery/__init__.py", "src/ecg_public_selection_v8_recovery/runtime.py",
                   "scripts/public_selection_v8_recovery.py")


class RecoveryError(RuntimeError):
    pass


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def utc(t=None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


def authenticate_original(root: Path = V8, repo: Path = REPO) -> dict:

    f0 = read(root / "freezes/F0_common.json")["identity"]
    bad = [p for p, v in {**f0["sources"], **f0["reused_sources"]}.items() if sha(repo / p) != v]
    if bad:
        raise RecoveryError(f"original sources differ from F0_common: {bad}")
    import interpret
    import numpy
    import pandas
    import sklearn
    now = {"python": sys.version.split()[0], "numpy": numpy.__version__, "pandas": pandas.__version__,
           "sklearn": sklearn.__version__, "interpret": interpret.__version__}
    if now != f0["runtime"]:
        raise RecoveryError(f"runtime differs from F0: {now} vs {f0['runtime']}")
    return {"F0_common_sha256": sha(root / "freezes/F0_common.json"), "n_sources": len(f0["sources"]),
            "n_reused": len(f0["reused_sources"]), "runtime": now}


def load_auth(auth_path: Path = AUTH, expect_sha: str | None = None) -> tuple[dict, str]:
    if not Path(auth_path).exists():
        raise RecoveryError("no recovery authorization")
    s = sha(auth_path)
    if expect_sha is not None and s != expect_sha:
        raise RecoveryError("recovery authorization bytes differ from the coordinator's authenticated copy")
    a = read(auth_path)
    if a.get("kind") != "v8_recovery_a1_authorization" or a.get("renewable") is not False:
        raise RecoveryError("unexpected authorization record")
    for p, v in a["bindings"].items():
        if sha(REPO / p) != v:
            raise RecoveryError(f"authorization binding changed: {p}")
    if a["fit_cutoff_epoch"] >= a["deadline_epoch"] or a["deadline_epoch"] - a["ack_epoch"] != 9 * 3600:
        raise RecoveryError("authorization window malformed")
    return a, s


def apply_override(auth: dict):

    from ecg_public_selection_v8 import common as C
    if C.ACK_UTC != ORIGINAL_ACK_UTC:
        raise RecoveryError("original ACK constant differs")
    before = {"DEADLINE_EPOCH": C.DEADLINE_EPOCH, "FIT_CUTOFF_EPOCH": C.FIT_CUTOFF_EPOCH}
    C.DEADLINE_EPOCH = int(auth["deadline_epoch"])
    C.FIT_CUTOFF_EPOCH = int(auth["fit_cutoff_epoch"])
    return {"before": before, "after": {"DEADLINE_EPOCH": C.DEADLINE_EPOCH, "FIT_CUTOFF_EPOCH": C.FIT_CUTOFF_EPOCH}}


_STATE = {}


def worker_init(auth_path: str, auth_sha: str, receipt_dir: str, session: str, check_sources: bool = True):

    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = "1"
    for p in (str(REPO / "src"), str(REPO / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)
    orig = authenticate_original() if check_sources else {"skipped": "synthetic test"}
    auth, s = load_auth(Path(auth_path), auth_sha)
    ov = apply_override(auth)
    rec = {"pid": os.getpid(), "ppid": os.getppid(), "start_utc": utc(), "session": session,
           "auth_sha256": s, "wrapper_sources": {p: sha(REPO / p) for p in WRAPPER_SOURCES if (REPO / p).exists()},
           "original": orig, "override": ov, "effective_fit_cutoff_utc": utc(ov["after"]["FIT_CUTOFF_EPOCH"])}
    Path(receipt_dir).mkdir(parents=True, exist_ok=True)
    (Path(receipt_dir) / f"worker_{os.getpid()}.json").write_text(json.dumps(rec, indent=1))
    _STATE.update(auth=auth, auth_sha=s, session=session, receipt=rec)


def effective_cutoff() -> dict:

    from ecg_public_selection_v8 import common as C
    return {"pid": os.getpid(), "FIT_CUTOFF_EPOCH": C.FIT_CUTOFF_EPOCH, "DEADLINE_EPOCH": C.DEADLINE_EPOCH,
            "auth_sha": _STATE.get("auth_sha")}


def run_context(args):

    lane, ctx, f0, registry_sha, session = args
    from ecg_public_selection_v8 import common as C
    if _STATE.get("auth_sha") is None:
        raise RecoveryError("worker not initialised with an authenticated recovery authorization")
    if time.time() >= C.FIT_CUTOFF_EPOCH:
        return {"ctx": ctx, "status": "not_dispatched_after_cutoff"}
    reg_p = V8 / "intake" / lane / "registry.json"
    if sha(reg_p) != registry_sha or read(V8 / "freezes" / f"F0_{lane}.json")["registry_sha256"] != registry_sha:
        raise RecoveryError(f"{lane}: registry changed")
    registry = read(reg_p)
    t = time.time()
    if lane == "smart_transport":
        raise RecoveryError("SMART is complete; no transport work is scheduled by the recovery")
    from ecg_public_selection_v8 import work as W
    out = W.run_public_context(lane, ctx, f0, registry, session)
    out["worker_pid"] = os.getpid()
    out["wall"] = time.time() - t
    return out



class OwnerLock:


    def __init__(self, path: Path):
        self.path = Path(path)
        self.fh = None

    def acquire(self, record: dict):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self.path, "a+")
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            fh.close()
            raise RecoveryError(f"another coordinator holds {self.path}")
        fh.seek(0)
        fh.truncate()
        fh.write(json.dumps(record))
        fh.flush()
        self.fh = fh
        return self

    def release(self):
        if self.fh:
            fcntl.flock(self.fh, fcntl.LOCK_UN)
            self.fh.close()
            self.fh = None


def process_alive(pid: int) -> bool | None:

    try:
        r = subprocess.run(["ps", "-p", str(int(pid)), "-o", "pid="], capture_output=True, text=True)
    except Exception:
        return None
    if r.returncode not in (0, 1):
        return None
    return bool(r.stdout.strip())


def rss_mb(pids) -> dict:
    out = {}
    for p in pids:
        try:
            r = subprocess.run(["ps", "-p", str(int(p)), "-o", "rss="], capture_output=True, text=True)
            out[int(p)] = int(r.stdout.strip()) / 1024 if r.stdout.strip() else None
        except Exception:
            out[int(p)] = None
    return out



def reconcile_orphans(ledger_root: Path, orphans: list, session: str, alive=process_alive) -> dict:


    from ecg_smart_attenuation_v5.fitting import Ledger
    ev = [json.loads(x) for x in (Path(ledger_root) / "fit_events.jsonl").read_text().splitlines() if x.strip()]
    led = Ledger(Path(ledger_root), {"ebm": set(), "hgb": set(), "sigmoid": set()}, {}, 2, session, None)
    out = []
    for o in orphans:
        mine = [e for e in ev if e["identity"] == o["identity"]]
        starts = [e for e in mine if e["event"] == "start"]
        ends = {e["attempt_id"] for e in mine if e["event"] in ("complete", "failed")}
        open_ = [s for s in starts if s["attempt_id"] not in ends]
        rec = {"identity": o["identity"], "observed_utc": utc()}
        if not open_:
            rec["disposition"] = "already_terminal"
            out.append(rec)
            continue
        if len(open_) != 1:
            raise RecoveryError(f"{o['identity']}: {len(open_)} open attempts")
        s = open_[0]
        if any(e["event"] == "complete" for e in mine):
            raise RecoveryError(f"{o['identity']}: has a completion alongside an open start")
        comp = o.get("completion_path")
        if comp and Path(comp).exists():
            raise RecoveryError(f"{o['identity']}: published completion exists; authenticate and reuse instead")
        a = alive(s["pid"])
        if a is not False:
            raise RecoveryError(f"{o['identity']}: original pid {s['pid']} liveness={a}; cannot reconcile")
        att = {"attempt_id": s["attempt_id"], "ordinal": s["attempt_ordinal"], "kind": s["kind"],
               "identity": s["identity"]}
        led.finish(att, False, {"error": "administrative_reconciliation_process_absent",
                                "message": "start event without terminal event; original worker process absent at "
                                           "observation time; actual stop time unknown (not a numerical exception)",
                                "original_start_utc": s["utc"], "original_pid": s["pid"],
                                "original_session": s.get("session"), "observed_absent_utc": utc(),
                                "fit_started": True, "budget_consumed": 1, "reconciliation": "recovery_a1"})
        rec.update(disposition="reconciled_failed_interrupted", attempt_id=s["attempt_id"],
                   attempt_ordinal=s["attempt_ordinal"], original_pid=s["pid"], original_start_utc=s["utc"],
                   original_session=s.get("session"), second_attempt_allowed=s["attempt_ordinal"] < 2)
        out.append(rec)
    return {"kind": "v8_recovery_a1_orphan_reconciliation", "session": session, "utc": utc(), "orphans": out}
