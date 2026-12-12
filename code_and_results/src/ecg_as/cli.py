
import argparse
import copy
import json
from pathlib import Path

import torch

from .config import load_study, validate_study
from .data import load_bundle, make_synthetic_bundle, save_bundle
from .provenance import write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["validate-config", "audit-data", "synthetic", "compare", "public-pilot", "public-vhd"])
    parser.add_argument("--study", default="configs/study.json")
    parser.add_argument("--bundle")
    parser.add_argument("--output", default="artifacts/run")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--trial-limit", type=int)
    parser.add_argument("--seed-count", type=int)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.command == "public-pilot" and args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    if args.command in ("compare", "public-pilot"):
        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA is not available; select --device cpu or an available accelerator")
        if args.device == "mps" and not torch.backends.mps.is_available():
            parser.error("MPS is not available; select --device cpu or an available accelerator")
    torch.set_num_threads(args.threads)
    if args.command == "synthetic":
        path = save_bundle(make_synthetic_bundle(), args.output)
        print(json.dumps({"saved": str(path), "synthetic": True, "clinical_evidence": False}))
        return
    if args.command == "public-vhd":
        from .public_vhd import prepare_public_vhd
        result = prepare_public_vhd(args.output)
        print(json.dumps(result, indent=2))
        return
    study = load_study(args.study)
    if args.command == "validate-config":
        print(json.dumps(validate_study(study), indent=2))
        return
    if not args.bundle:
        parser.error("--bundle is required")
    bundle = load_bundle(args.bundle, require_splits=args.command == "compare")
    if args.command == "audit-data":
        import numpy as np
        report = {"N_records": len(bundle.y), "N_patients": len(np.unique(bundle.patients)),
                  "N_AS_known": int(np.isfinite(bundle.y).sum()), "N_AS_positive": int((bundle.y == 1).sum()),
                  "N_AS_known_patients": len(np.unique(bundle.patients[np.isfinite(bundle.y)])),
                  "N_AS_positive_patients": len(np.unique(bundle.patients[bundle.y == 1])),
                  "N_conditioning_complete": int(bundle.complete.sum()), "feature_dimension": bundle.features.shape[1],
                  "count_policy": "N_AS_known/N_AS_positive/N_conditioning_complete count records; named patient counts deduplicate",
                  "metadata": bundle.metadata}
        write_json(args.output, report)
        print(json.dumps(report, indent=2))
        return
    study = copy.deepcopy(study)
    if args.max_epochs is not None:
        if args.max_epochs < 1:
            parser.error("--max-epochs must be positive")
        study["optimization"]["max_epochs"] = args.max_epochs
    if args.trial_limit is not None and not 1 <= args.trial_limit <= 4:
        parser.error("--trial-limit must be between 1 and 4")
    if args.seed_count is not None:
        if not 1 <= args.seed_count <= 3:
            parser.error("--seed-count must be between 1 and 3")
        study["optimization"]["core_seeds"] = study["optimization"]["core_seeds"][:args.seed_count]

    validate_study(study)
    if args.command == "compare":
        from .train import run_suite
        _, result, _ = run_suite(bundle, study, args.output, device=args.device, resume=args.resume,
                                 trial_limit=args.trial_limit)
        print(json.dumps({"status": result["status"], "evaluation_partition": "validation",
                          "selected_comparator": result["selected_comparator"]}))
    elif args.command == "public-pilot":
        from .pilot import public_pilot
        result = public_pilot(bundle, study, args.output, device=args.device, resume=args.resume,
                              bootstrap_replicates=args.bootstrap, trial_limit=args.trial_limit)
        print(json.dumps({k: result[k] for k in ["status", "N", "n_positive", "proposed_minus_selected_baseline"]}, indent=2))


if __name__ == "__main__":
    main()
