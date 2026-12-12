
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecg_public.common import DEFAULT_ROOT, write_json  # noqa: E402
from ecg_public.inventory import recipe  # noqa: E402
from ecg_public.train import fit_cell  # noqa: E402

cfg = recipe()
root = DEFAULT_ROOT
out = root / "preflight"
device = sys.argv[1] if len(sys.argv) > 1 else "mps"


def spec(name, method, hp, epochs, **extra):
    base = {"cell_id": f"PF__{name}", "family": "PREFLIGHT", "seed": 2027, "mode": "core",
            "input_contract": "primary", "preflight": True, "preflight_epochs": epochs,
            "method": method, "method_cfg": cfg["methods"].get(method, {}), "hyperparameters": hp}
    base.update(extra)
    return base


lr = 0.001
runs = [
    spec("C_BCE", "C_BCE", {"learning_rate": lr, "weight_decay": 0.0001}, 2),
    spec("M_FULL", "M_FULL", {"learning_rate": lr, "pair_weight": 0.1}, 2),
    spec("C_HARD_NEG", "C_HARD_NEG", {"learning_rate": lr, "pair_weight": 0.1}, 1),
    spec("C_GROUP_SAMPLER", "C_GROUP_SAMPLER", {"learning_rate": lr, "replacement_fraction": 0.5}, 1),
    spec("C_MATCHED_BCE", "C_MATCHED_BCE", {"learning_rate": lr, "replacement_fraction": 0.5}, 1),
    spec("F11_fixed", "F11", {"learning_rate": lr, "pair_weight": 0.1}, 99, mode="factorial", fixed_updates=60,
         method_cfg={"loss": "bce", "sampler": "uniform", "pair": cfg["factorial"]["F11"]}),
    spec("E3_SHUF2031_fixed", "SHUF2031", {"learning_rate": lr, "pair_weight": 0.1}, 99, mode="assignment",
         assignment_stream=2031, fixed_updates=40,
         method_cfg={"loss": "bce", "sampler": "uniform", "pair": cfg["methods"]["M_FULL"]["pair"]}),
]
only = set(sys.argv[2:])
summary = {}
for s in runs:
    if only and s["cell_id"][4:] not in only:
        continue
    t = time.time()
    with open(out.mkdir(parents=True, exist_ok=True) or out / f"{s['cell_id']}.log", "a") as log:
        result = fit_cell(s, root, out / s["cell_id"], device=device, log=lambda m: (log.write(m + "\n"), log.flush()))
    summary[s["cell_id"]] = {"seconds": time.time() - t, "stop": result.get("stop_reason"),
                             "history": [{k: h[k] for k in ("epoch", "updates", "train_supervised_loss",
                                                            "train_pair_loss", "pair_anchors", "positive_fallback",
                                                            "missing_negative", "negative_count_distribution",
                                                            "gathered_unique_records", "hard_candidates_encoded",
                                                            "supervised_inclusion", "grad_norm_mean_preclip",
                                                            "sampler", "assignment", "seconds")}
                                         for h in result["history"]]}
    print(s["cell_id"], json.dumps(summary[s["cell_id"]])[:600], flush=True)

rs = spec("C_AUX_STEMI_resume", "C_AUX_STEMI", {"learning_rate": lr, "aux_weight": 0.5}, 2)
first = fit_cell(rs, root, out / rs["cell_id"], device=device, stop_after_epochs=1)
resumed = fit_cell(rs, root, out / rs["cell_id"], device=device)
summary["resume_check"] = {"interrupted": first, "resumed_epochs": resumed["epochs"],
                           "resumed_updates": resumed["updates"], "stop": resumed["stop_reason"],
                           "note": "MPS replay is not claimed bitwise; resume continues from the saved epoch boundary"}
write_json(out / "preflight_summary.json", {"purpose": "engineering preflight; training-partition holdout; not a result",
                                            "device": device, "runs": summary})
print("PREFLIGHT_DONE", flush=True)
