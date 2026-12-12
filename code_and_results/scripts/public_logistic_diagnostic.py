
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import warnings

import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecg_as.data import FeatureBundle, load_bundle
from ecg_as.metrics import evaluate_predictions, evaluate_site_predictions as site_metrics
from ecg_as.provenance import environment

C_CANDIDATES = (0.01, 0.1, 1.0, 10.0)
MAX_ITER = 10000
TOLERANCE = 1e-8


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train_only_scale(bundle: FeatureBundle) -> tuple[np.ndarray, dict]:
    mask = bundle.split == "train"
    if not mask.any():
        raise ValueError("No training records")
    x = bundle.features.astype(np.float64)
    center, scale = x[mask].mean(axis=0), x[mask].std(axis=0)
    scale[scale < 1e-8] = 1.0
    return (x-center)/scale, {"fit_partition": "train_only", "center": center.tolist(),
                              "scale": scale.tolist()}


def compact_metrics(y, scores, ids) -> dict:
    value = evaluate_predictions(y, scores, ids, fraction=.2)
    return {k: value[k] for k in ("N", "n_positive", "selected_count", "selected_positive",
                                  "primary_sensitivity", "auroc", "auprc", "log_loss", "brier")}


def fit_select(x_train: np.ndarray, y_train: np.ndarray, train_ids: np.ndarray,
               x_val: np.ndarray, y_val: np.ndarray, val_ids: np.ndarray,
               c_candidates=C_CANDIDATES) -> tuple[LogisticRegression, list[dict], int]:

    if not all(np.all(np.isin(y, [0, 1])) and len(np.unique(y)) == 2
               for y in (y_train, y_val)):
        raise ValueError("Training and validation require observed labels and both classes")
    if not np.isfinite(x_train).all() or not np.isfinite(x_val).all():
        raise ValueError("Features must be finite")
    models, trials = [], []
    for c in c_candidates:
        model = LogisticRegression(solver="lbfgs", C=c, max_iter=MAX_ITER,
                                   tol=TOLERANCE, random_state=2027)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(x_train, y_train)
        iterations = int(model.n_iter_.max())
        if iterations >= MAX_ITER:
            raise RuntimeError("Logistic candidate reached iteration cap")
        train_scores = model.predict_proba(x_train)[:, 1]
        val_scores = model.predict_proba(x_val)[:, 1]
        trials.append({"C": float(c), "n_iter": iterations, "max_iter": MAX_ITER,
                       "convergence_warning": False, "converged_below_cap": True,
                       "train": compact_metrics(y_train, train_scores, train_ids),
                       "validation": compact_metrics(y_val, val_scores, val_ids)})
        models.append(model)
    winner = min(range(len(trials)), key=lambda i: (
        -trials[i]["validation"]["primary_sensitivity"],
        trials[i]["validation"]["log_loss"],
        i,
    ))
    return models[winner], trials, winner


def prior_history_summary(pilot: Path) -> dict:
    groups = {}
    split_counts = {}
    for method in ("B0_linear_AS", "M_conditional_pair_residual"):
        paths = sorted(pilot.glob(f"fold_*/fits/{method}/*/result.json"))
        records = [json.loads(p.read_text()) for p in paths]
        if not records:
            raise ValueError("Prior optimization history is missing")
        caps, update_budgets = [], []
        for path in paths:
            recipe = json.loads((path.parent / "recipe.json").read_text())
            opt = recipe["study"]["optimization"]
            fold = path.parents[3]
            if fold not in split_counts:
                bundle = load_bundle(fold / "split_bundle.npz")
                train = (bundle.split == "train") & np.isin(bundle.y, [0, 1])
                split_counts[fold] = len(np.unique(bundle.patients[train]))
            caps.append(opt["max_epochs"])
            update_budgets.append(opt["max_epochs"] * math.ceil(split_counts[fold] / opt["anchor_batch_size"]))
        start = np.asarray([r["history"][0]["train_bce"] for r in records])
        end = np.asarray([r["history"][-1]["train_bce"] for r in records])
        groups[method] = {
            "fits": len(records), "max_optimizer_updates_per_fit": max(update_budgets),
            "configured_epoch_caps": sorted(set(caps)),
            "configured_optimizer_update_budgets": sorted(set(update_budgets)),
            "budget_source": "saved_fit_recipes_and_unique_labeled_training_patients",
            "fits_reaching_epoch_cap": sum(r["epochs_run"] == cap for r, cap in zip(records, caps)),
            "best_epoch_at_cap": sum(r["best_epoch"] == cap for r, cap in zip(records, caps)),
            "mean_first_recorded_training_bce": float(start.mean()),
            "mean_final_recorded_training_bce": float(end.mean()),
            "mean_training_bce_reduction": float((start-end).mean()),
            "training_bce_decreased_last_five_epochs": sum(
                r["history"][-5]["train_bce"] > r["history"][-1]["train_bce"]
                for r in records if len(r["history"]) >= 5),
            "fits_with_at_least_five_history_entries": sum(len(r["history"]) >= 5 for r in records),
            "history_note": "Logged BCE is the loss before each optimizer update; final logged BCE is not the checkpoint loss.",
        }
    return groups


def run_diagnostic(pilot: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError("Use a new diagnostic output directory; prior results are immutable")
    splits = [pilot / f"fold_{fold}" / "split_bundle.npz" for fold in range(5)]
    baseline_path = pilot / "aggregate_results.json"
    baseline = json.loads(baseline_path.read_text())
    history = prior_history_summary(pilot)
    protocol = {
        "purpose": "post_pilot_optimization_convergence_diagnostic",
        "exploratory": True, "prior_outer_outcomes_already_inspected": True,
        "rationale": "Bounded convex optimization diagnostic; preceding budgets and loss histories are derived from saved fit records.",
        "n_outer_folds": 5, "c_candidates": list(C_CANDIDATES), "n_candidate_fits": 20,
        "model": {"family": "L2_logistic_regression", "solver": "lbfgs", "max_iter": MAX_ITER,
                  "tol": TOLERANCE, "random_state": 2027, "class_weight": None,
                  "fit_intercept": True},
        "scaling": "training_partition_only", "refit_after_selection": False,
        "selection": "validation_sensitivity_at_20_percent_then_validation_log_loss_then_grid_order",
        "evaluation": "outer_test_only_after_selection_record_is_written",
        "prediction_replicates": 1, "source_split_sha256": [sha256(p) for p in splits],
        "prior_aggregate_sha256": sha256(baseline_path), "script_sha256": sha256(Path(__file__)),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scikit_learn": sklearn.__version__},
        "execution_environment": environment(),
        "prior_history_summary": history,
    }
    output.mkdir(parents=True)
    write_json(output / "protocol.json", protocol)
    predictions, targets, identities, folds, sites = [], [], [], [], []
    fold_results = []
    for fold, path in enumerate(splits):
        bundle = load_bundle(path)
        if len(np.unique(bundle.patients)) != len(bundle.patients):
            raise ValueError("Exactly one record per person is required")
        x, scaler = train_only_scale(bundle)
        train, val, test = (bundle.split == p for p in ("train", "val", "test"))
        if [int(m.sum()) for m in (train, val, test)] != [60, 20, 20]:
            raise ValueError("Unexpected stored split sizes")
        model, candidates, winner = fit_select(x[train], bundle.y[train], bundle.ids[train],
                                               x[val], bundle.y[val], bundle.ids[val])
        folder = output / f"fold_{fold}"
        write_json(folder / "candidates.json", {"trials": candidates, "scaler": scaler})
        selection = {"fold": fold, "selected_index": winner, "selected_C": candidates[winner]["C"],
                     "n_iter": candidates[winner]["n_iter"], "validation": candidates[winner]["validation"],
                     "source_split_sha256": protocol["source_split_sha256"][fold]}
        write_json(folder / "selection_freeze.json", selection)

        np.savez_compressed(folder / "model.npz", coef=model.coef_, intercept=model.intercept_,
                            classes=model.classes_, center=np.asarray(scaler["center"]),
                            scale=np.asarray(scaler["scale"]))
        scores = model.predict_proba(x[test])[:, 1]
        result = {**selection, "train": candidates[winner]["train"],
                  "test": compact_metrics(bundle.y[test], scores, bundle.ids[test])}
        write_json(folder / "test_results.json", result)
        fold_results.append(result)
        predictions.extend(scores.tolist()); targets.extend(bundle.y[test].tolist())
        identities.extend(bundle.ids[test].tolist()); folds.extend([fold] * int(test.sum()))
        sites.extend(bundle.site[test].tolist() if bundle.site is not None else ["unknown"]*int(test.sum()))
    scores, y, ids, site = np.asarray(predictions), np.asarray(targets), np.asarray(identities), np.asarray(sites)
    if len(ids) != 100 or len(np.unique(ids)) != 100:
        raise ValueError("Outer predictions must cover 100 unique people exactly once")
    result = compact_metrics(y, scores, ids)
    original = baseline["methods"]["B0_linear_AS"]
    comparison = {"existing_B0_seed_sensitivities": [s["primary_sensitivity"] for s in original["per_seed"]],
                  "existing_B0_seed_aurocs": [s["auroc"] for s in original["per_seed"]],
                  "existing_B0_mean_sensitivity": original["mean_sensitivity"],
                  "existing_B0_mean_auroc": original["mean_auroc"],
                  "diagnostic_minus_B0_mean_sensitivity": result["primary_sensitivity"]-original["mean_sensitivity"],
                  "diagnostic_minus_B0_mean_auroc": result["auroc"]-original["mean_auroc"],
                  "claim": "descriptive_post_pilot_optimizer_diagnostic_not_novel_method_gain"}
    summary = {
        "status": "completed", "exploratory": True, "n_candidate_fits": 20,
        "n_selected_classifiers": 5, "prediction_replicates": 1,
        "all_candidates_converged_below_cap": True, "protocol_sha256": sha256(output/"protocol.json"),
        "pooled_oof": result, "folds": fold_results, "comparison_to_existing_B0": comparison,
        "within_site": site_metrics(y, scores, ids, site),
        "prior_history_summary": history,
        "limitations": ["post_pilot_diagnostic_after_original_outer_outcomes_seen", "one_dataset_100_patients",
                        "site_label_confounding", "48_single_lead_engineered_features",
                        "pooled_crossfit_score_scales", "no_phenotype_pairing_gain_claim"],
    }
    np.savez_compressed(output/"oof_predictions.npz", scores=scores, y=y, ids=ids,
                        fold=np.asarray(folds), site=site)
    write_json(output/"aggregate_results.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = run_diagnostic(args.pilot, args.output)
    print(json.dumps({"status": summary["status"], "pooled_oof": summary["pooled_oof"],
                      "comparison": summary["comparison_to_existing_B0"]}, indent=2))


if __name__ == "__main__":
    main()
