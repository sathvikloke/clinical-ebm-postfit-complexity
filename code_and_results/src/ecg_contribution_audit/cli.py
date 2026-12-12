



from __future__ import annotations

import argparse
import json
import sys
import traceback

from .common import OUT, event, read_json, sha256_file, write_json


def _ctx():
    from . import diagnostics as D
    spec_path = OUT / "diagnostics" / "diagnostic_spec.json"
    if not spec_path.exists():
        raise SystemExit("diagnostic_spec.json missing: run `intake` first")
    frozen = read_json(OUT / "diagnostics" / "diagnostic_spec.sha256.json")
    if sha256_file(spec_path) != frozen["sha256"]:
        raise SystemExit("diagnostic_spec.json changed after freeze; write an amendment instead")
    spec = read_json(spec_path)
    binding = read_json(OUT / "intake" / "model_oof_binding.json")
    return D, D.Inputs(spec, binding)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="contribution_audit", description=__doc__)
    ap.add_argument("command", choices=["intake", "d1", "d2", "d3", "d3-profile", "d4", "d5", "verify", "status"])
    ap.add_argument("--block-label", default="primary", help="D4 block label (replacement block: 'replacement')")
    args = ap.parse_args(argv)
    try:
        if args.command == "intake":
            from .intake import run_intake
            res = run_intake()
            print(json.dumps({"head": res["receipt"]["head"], "spec_sha256": res["spec_sha256"]}))
            return 0
        if args.command == "status":
            print((OUT / "STATE.json").read_text() if (OUT / "STATE.json").exists() else "{}")
            return 0
        if args.command == "verify":
            from .verify import verify
            res = verify()
            print(json.dumps({"n_checks": res["n_checks"], "n_failed": res["n_failed"], "failed": res["failed"]}))
            return 0 if not res["failed"] else 2
        D, inp = _ctx()
        event(f"{args.command}_start")
        if args.command == "d1":
            sem_path = OUT / "intake" / "feature_semantics.json"
            sem = read_json(sem_path)["features"] if sem_path.exists() else None
            res = D.d1(inp, sem)
        elif args.command == "d2":
            res = D.d2(inp)
        elif args.command == "d3-profile":
            res = D.d3(inp, profile_only=True)
        elif args.command == "d3":
            res = D.d3(inp)
        elif args.command == "d4":
            res = D.d4(inp, args.block_label)
        else:
            res = D.d5_inspect(inp)
            res = {"models": len(res["models"])}
        print(json.dumps(res, default=str))
        return 0
    except Exception as e:  # noqa: BLE001
        event(f"{args.command}_failed", error=repr(e), traceback=traceback.format_exc()[-4000:])
        raise


if __name__ == "__main__":
    sys.exit(main())
