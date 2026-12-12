
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .common import DEFAULT_ROOT, PROJECT_ROOT

SOURCE_DIR = PROJECT_ROOT / "artifacts" / "public_readiness" / "acs"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m ecg_public.cli")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="private artifact root")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="verify archives, extract, decode, write tables/caches")
    p.add_argument("--source-dir", type=Path, default=SOURCE_DIR)
    sub.add_parser("split", help="freeze components, partitions, representatives, subsets, masks")
    sub.add_parser("inventory", help="write the immutable experiment inventory")
    w = sub.add_parser("worker", help="execute READY inventory cells until none remain")
    w.add_argument("--device", default="mps")
    w.add_argument("--families", default="E1,E2,E3,E5,E6")
    w.add_argument("--max-cells", type=int, default=None)
    w.add_argument("--worker-id", default="w0")
    w.add_argument("--kinds", choices=("all", "nonpair", "pair_first"), default="all",
                   help="nonpair: never claim pair-loss cells (avoid two pair fits sharing MPS); "
                        "pair_first: claim eligible pair-loss cells before any other eligible cell")
    w.add_argument("--priority", type=Path, default=None,
                   help="scheduling-only priority overlay (default configs/public_omi_priority.json)")
    w.add_argument("--no-priority", action="store_true", help="ignore the overlay; plain inventory order")
    sub.add_parser("status", help="print execution states from the inventory/event log")
    sc = sub.add_parser("schedule", help="show the next eligible cells per worker kind under the overlay")
    sc.add_argument("--limit", type=int, default=8)
    d = sub.add_parser("devsnapshot", help="validation-only development snapshot (no locked data, no export)")
    d.add_argument("--label", default=None, help="milestone label recorded in the manifest")
    d.add_argument("--notes", default=None, help="free-text note recorded in the manifest (e.g. a correction)")
    f = sub.add_parser("freeze", help="freeze selected checkpoints and export cells (no labels read)")
    e = sub.add_parser("export", help="label-free locked prediction export from the frozen manifest")
    e.add_argument("--device", default="mps")
    sub.add_parser("verify", help="artifact completeness matrix (no outcome joins)")
    args = parser.parse_args(argv)
    root = args.root
    if args.command == "prepare":
        from .data import build_dataset
        manifest = build_dataset(args.source_dir, root, log=lambda m: print(m, flush=True))
        print({k: manifest[k] for k in ("n_labeled_records", "n_labeled_patients", "n_eligible_records",
                                         "n_decode_failures", "integrity_flag_record_counts")})
    elif args.command == "split":
        from .splits import build_splits
        summary = build_splits(root)
        print(summary["public_safe_counts"])
    elif args.command == "inventory":
        from .inventory import write_inventory
        print(write_inventory(root)["summary"])
    elif args.command == "worker":
        from .queue import PRIORITY_PATH, run_worker
        priority = None if args.no_priority else (args.priority or PRIORITY_PATH)
        run_worker(root, device=args.device, families=args.families.split(","),
                   max_cells=args.max_cells, worker_id=args.worker_id, kinds=args.kinds, priority=priority)
    elif args.command == "status":
        from .queue import print_status
        print_status(root)
    elif args.command == "schedule":
        from .queue import print_schedule
        print_schedule(root, limit=args.limit)
    elif args.command == "devsnapshot":
        from .devsnapshot import build_snapshot
        manifest = build_snapshot(root, label=args.label, notes=args.notes)
        print(manifest["snapshot_dir"])
        print({k: manifest[k] for k in ("readiness", "counts")})
    elif args.command == "freeze":
        from .export import freeze
        print(freeze(root)["summary"])
    elif args.command == "export":
        from .export import export_all
        export_all(root, device=args.device)
    elif args.command == "verify":
        from .verify import verify
        result = verify(root)
        print(result["summary"])
        return 0 if result["summary"]["state"] == "EXECUTION_READY_FOR_CODEX" else 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
