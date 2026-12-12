
from __future__ import annotations

import copy
import hashlib
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import METHODS, trials, validate_study
from .data import validate_bundle
from .losses import pair_infonce, phenotype_soft_loss
from .metrics import evaluate_predictions
from .models import LinearAS, ResidualAS
from .pairing import PairSampler
from .provenance import digest_json, environment, sha256_file, write_json


def patient_draw(patients, seed, epoch):

    patients = np.asarray(patients)
    groups = {}
    for i, patient in enumerate(patients):
        groups.setdefault(str(patient), []).append(i)
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, 19]))
    draw = np.asarray([rng.choice(groups[p]) for p in sorted(groups)], dtype=np.int64)
    return rng.permutation(draw)


def _cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _atomic_torch_save(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def predict(model, x, device="cpu", batch_size=4096):
    model.eval()
    with torch.no_grad():
        return np.concatenate([torch.sigmoid(model(torch.as_tensor(x[i:i+batch_size],
                               dtype=torch.float32, device=device))).cpu().numpy()
                               for i in range(0, len(x), batch_size)])


def predict_logits(model, x, device="cpu", batch_size=4096):

    model.eval()
    with torch.no_grad():
        return np.concatenate([model(torch.as_tensor(x[i:i+batch_size], dtype=torch.float32,
                               device=device)).cpu().numpy()
                               for i in range(0, len(x), batch_size)])


def patient_weighted_moments(values, patients):






    values, patients = np.asarray(values), np.asarray(patients)
    if values.ndim != 2 or patients.shape != (len(values),) or not len(values):
        raise ValueError("patient moments require a nonempty matrix and one ID per row")
    _, inverse, counts = np.unique(patients, return_inverse=True, return_counts=True)
    if np.all(counts == 1):
        ordered = values[np.argsort(inverse)]
        with np.errstate(over="ignore", invalid="ignore"):
            mean, std = ordered.mean(axis=0), ordered.std(axis=0)
        if not np.isfinite(mean).all() or not np.isfinite(std).all():


            mean = ordered.mean(axis=0, dtype=np.float64)
            std = ordered.std(axis=0, dtype=np.float64)
    else:
        weights = 1.0 / counts[inverse]

        mean, variance = np.empty(values.shape[1]), np.empty(values.shape[1])
        for column in range(values.shape[1]):
            x = values[:, column].astype(np.float64)
            mean[column] = np.dot(weights, x) / len(counts)
            variance[column] = np.dot(weights, (x - mean[column])**2) / len(counts)
        std = np.sqrt(variance)
    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError("Patient-weighted moments must be finite")
    std[std < 1e-8] = 1
    return mean, std


def _new_model(method, dim, study, base=None):
    if method == METHODS[0]:
        return LinearAS(dim)
    if base is None:
        raise ValueError("Residual comparisons require the same selected B0 for this seed")
    config = study["model"]
    return ResidualAS(base, hidden_dim=config["projection_hidden_dim"],
                      projection_dim=config["projection_dim"], dropout=config["projection_dropout"])


def _better(candidate, incumbent):
    if incumbent is None:
        return True
    a, b = candidate["primary_sensitivity"], incumbent["primary_sensitivity"]
    a_bce = candidate.get("validation_bce", candidate["log_loss"])
    b_bce = incumbent.get("validation_bce", incumbent["log_loss"])
    return a > b + 1e-12 or (abs(a-b) <= 1e-12 and a_bce < b_bce)


def fit(train, val, study, method, hyperparameters, seed, directory, *, base=None,
        device="cpu", resume=False, context=None, stop_after_epochs=None):





    validate_study(study)
    if method not in METHODS:
        raise ValueError(f"Unknown method {method}")
    if (not isinstance(hyperparameters, dict)
            or any(isinstance(v, (bool, np.bool_))
                   or not isinstance(v, (int, float, np.integer, np.floating))
                   or not np.isfinite(v) for v in hyperparameters.values())
            or hyperparameters not in trials(study, method)):
        raise ValueError("Hyperparameters must be one complete configuration in the declared method grid")
    validate_bundle(train)
    validate_bundle(val)
    if not np.all(train.split == "train") or not np.all(val.split == "val"):
        raise ValueError("fit requires explicit train and val partitions; held-out rows are not accepted")
    train_patients, val_patients = train.patients, val.patients
    if set(train_patients) & set(val_patients):
        raise ValueError("Patient overlap between training and validation")
    if len(np.unique(val_patients)) != len(val_patients):
        raise ValueError("Validation requires one record per patient")
    if not np.all(np.isin(train.y, [0, 1])) or len(np.unique(train.y)) != 2:
        raise ValueError("fit requires observed AS labels and both training classes")
    if len(np.unique(val.y[np.isfinite(val.y)])) != 2:
        raise ValueError("Both validation classes are required")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / "checkpoint.pt"
    runtime = environment()
    recipe = {"study": study, "method": method, "hyperparameters": hyperparameters,
              "seed": int(seed), "context": context or {}, "device": device,
              "source_sha256": runtime["source_sha256"],
              "runtime_versions": runtime["runtime_identity"]}

    content = hashlib.sha256()
    for bundle in (train, val):
        for array in (bundle.features, bundle.y, bundle.severe, bundle.ef, bundle.ivs, bundle.lvpw, bundle.ids):
            content.update(np.ascontiguousarray(array).tobytes())
    if base is not None:
        for key, value in sorted(base.state_dict().items()):
            content.update(key.encode())
            content.update(value.detach().cpu().numpy().tobytes())
    recipe["input_sha256"] = content.hexdigest()
    recipe_hash = digest_json(recipe)
    if checkpoint.exists() and not resume:
        raise FileExistsError(f"Existing run requires --resume: {directory}")
    saved = None
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["recipe_hash"] != recipe_hash:
            raise ValueError("Resume recipe/input fingerprint mismatch")
    torch.manual_seed(seed)
    model = _new_model(method, train.features.shape[1], study, base).to(device)
    opt = study["optimization"]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
        lr=hyperparameters["learning_rate"],
        weight_decay=hyperparameters.get("weight_decay", opt["default_weight_decay"]))
    start, history, best, best_state, stale, completed, elapsed_before = 0, [], None, None, 0, False, 0.0
    if saved is not None:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torch_rng"])
        if device.startswith("cuda"):
            torch.cuda.set_rng_state_all(saved["device_rng"])
        elif device == "mps":
            torch.mps.set_rng_state(saved["device_rng"])
        start, history, best, best_state = saved["epoch"], saved["history"], saved["best"], saved["best_state"]
        stale, completed, elapsed_before = saved["stale"], saved["completed"], saved["elapsed_seconds"]
    write_json(directory / "recipe.json", {**recipe, "recipe_hash": recipe_hash})
    x = torch.as_tensor(train.features, dtype=torch.float32, device=device)
    target = torch.as_tensor(train.y, dtype=torch.float32, device=device)
    start_time = time.perf_counter()
    complete = train.complete

    phenotype = np.column_stack([train.ef, train.wall])
    if complete.any():
        mean, std = patient_weighted_moments(phenotype[complete], train_patients[complete])
    else:
        mean, std = np.zeros(2), np.ones(2)
    max_epochs = opt["max_epochs"]
    epoch_limit = min(max_epochs, stop_after_epochs) if stop_after_epochs is not None else max_epochs
    if completed:
        epoch_limit = start
    if method == METHODS[3] and opt["anchor_batch_size"] >= len(np.unique(train_patients)):
        warnings.warn("B3 batches contain the entire patient pool: matching cannot change "
                      "the supervised sampling distribution. See matched_sampling_effective.",
                      RuntimeWarning, stacklevel=2)
    for epoch in range(start, epoch_limit):
        model.train()
        draw = patient_draw(train_patients, seed, epoch)
        pool = train.take(draw)
        pool_patients, pool_wall, pool_complete = train_patients[draw], pool.wall, pool.complete
        sampler_cfg = study["sampler"]
        sampler = PairSampler(pool.y, pool.ef, pool_wall, pool_patients, pool_complete,
            record_ids=pool.ids, ef_caliper=sampler_cfg["ef_caliper_percentage_points"],
            wall_caliper=sampler_cfg["wall_caliper_mm"], pool_size=sampler_cfg["nearest_candidate_pool"],
            n_negatives=sampler_cfg["negatives_per_anchor"])
        rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, METHODS.index(method), 71]))
        ratio = float(np.sum(pool.y == 0) / np.sum(pool.y == 1)) if np.any(pool.y == 1) else 1.0
        pos_weight = ratio * hyperparameters.get("positive_weight_multiplier", 1.0) if method == METHODS[2] else 1.0
        sum_bce, sum_pair, count, valid_pairs, requested_pairs = 0., 0., 0, 0, 0
        pair_diagnostics = {"eligible_anchors": 0, "positive_fallback": 0,
                            "missing_positive": 0, "missing_negative": 0}
        matched_diagnostics = {"batches": 0, "changed_batches": 0, "requested_matches": 0,
                               "successful_matches": 0, "uniform_backfills": 0}
        supervised_counts = np.zeros(len(draw), dtype=np.int64)
        for offset in range(0, len(draw), opt["anchor_batch_size"]):
            local = np.arange(offset, min(offset+opt["anchor_batch_size"], len(draw)))
            if method == METHODS[3]:
                uniform_local = local.copy()
                local = sampler.matched_batch(local, rng, hyperparameters["matched_fraction"])
                matched_diagnostics["batches"] += 1
                matched_diagnostics["changed_batches"] += int(not np.array_equal(np.sort(local), uniform_local))
                for key in ("requested_matches", "successful_matches", "uniform_backfills"):
                    matched_diagnostics[key] += sampler.last_matched_stats[key]
                np.add.at(supervised_counts, local, 1)
            anchors = draw[local]
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[anchors])
            bce = nn.functional.binary_cross_entropy_with_logits(logits, target[anchors],
                    pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device))
            pair = logits.sum() * 0
            pair_count = 0
            if method in (METHODS[4], METHODS[6], METHODS[7]):
                mode = {METHODS[4]: "random", METHODS[6]: "conditional", METHODS[7]: "random_positive"}[method]
                pairs = sampler.sample(local, rng, mode=mode)
                for key in pair_diagnostics:
                    pair_diagnostics[key] += int(pairs["stats"].get(key, 0))
                ai, pi, ni, mask = pairs["anchor"], pairs["positive"], pairs["negative"], pairs["negative_mask"]
                pair_count = len(ai)
                valid_pairs += pair_count
                requested_pairs += len(local)
                if len(ai):

                    flat = np.concatenate([draw[ai], draw[pi], draw[np.maximum(ni, 0)].ravel()])
                    unique, inverse = np.unique(flat, return_inverse=True)
                    z = model.project(x[unique])
                    size = len(ai)
                    pair = pair_infonce(z[inverse[:size]], z[inverse[size:2*size]],
                        z[inverse[2*size:]].reshape(size, ni.shape[1], -1),
                        torch.as_tensor(mask, dtype=torch.bool, device=device), opt["temperature"])
            elif method == METHODS[5]:


                complete_count = int(pool_complete[local].sum())
                pair_count = complete_count if complete_count >= 2 else 0
                valid_pairs += pair_count
                requested_pairs += len(local)
                pair_diagnostics["eligible_anchors"] += complete_count
                pair = phenotype_soft_loss(model.project(x[anchors]), pool.y[local], pool.ef[local],
                    pool_wall[local], pool_patients[local], pool_complete[local], mean, std,
                    temperature=opt["temperature"], top_k=study["phenotype_similarity_baseline"]["top_k_neighbors"])
            loss = bce + hyperparameters.get("pair_loss_weight", 0.) * pair
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss: {method}, epoch {epoch}")
            loss.backward()
            optimizer.step()
            sum_bce += float(bce.detach()) * len(local)
            sum_pair += float(pair.detach()) * pair_count
            count += len(local)
        validation_logits = predict_logits(model, val.features, device)
        probabilities = torch.sigmoid(torch.as_tensor(validation_logits)).numpy()
        metrics = evaluate_predictions(val.y, probabilities, val.ids,
            ef=val.ef, severe=val.severe, fraction=study["endpoint"]["referral_fraction"])
        known = np.isfinite(val.y)
        metrics["validation_bce"] = float(nn.functional.binary_cross_entropy_with_logits(
            torch.as_tensor(validation_logits[known], dtype=torch.float64),
            torch.as_tensor(val.y[known], dtype=torch.float64)))
        if _better(metrics, best):
            best, best_state, stale = metrics, _cpu_state(model), 0
            best_epoch = epoch + 1
        else:
            stale += 1
            best_epoch = history[-1]["best_epoch"]
        history.append({"epoch": epoch+1, "best_epoch": best_epoch, "train_bce": sum_bce/count,
            "train_pair_loss": sum_pair/valid_pairs if valid_pairs else 0., "valid_pair_anchors": valid_pairs,
            "requested_pair_anchors": requested_pairs, "patient_draw_sha256": hashlib.sha256(draw.tobytes()).hexdigest(),
            "pair_diagnostics": pair_diagnostics,
            "positive_weight": pos_weight, "validation_sensitivity": metrics["primary_sensitivity"],
            "validation_bce": metrics["validation_bce"],
            "validation_log_loss": metrics["log_loss"]})
        if method == METHODS[3]:
            matched_diagnostics.update(
                matched_sampling_effective=bool(matched_diagnostics["changed_batches"]),
                unique_supervised_patients=int(np.count_nonzero(supervised_counts)),
                patient_exposure_counts_changed=bool(np.any(supervised_counts != 1)))
            history[-1]["matched_sampling"] = matched_diagnostics
        completed = stale >= opt["early_stopping_patience"] or epoch+1 >= max_epochs
        state = {"recipe_hash": recipe_hash, "model": _cpu_state(model), "optimizer": optimizer.state_dict(),
            "epoch": epoch+1, "torch_rng": torch.get_rng_state(), "history": history,
            "best": best, "best_state": best_state, "stale": stale, "completed": completed,
            "elapsed_seconds": elapsed_before+time.perf_counter()-start_time}
        if device.startswith("cuda"):
            state["device_rng"] = torch.cuda.get_rng_state_all()
        elif device == "mps":
            state["device_rng"] = torch.mps.get_rng_state()
        _atomic_torch_save(state, checkpoint)
        if completed:
            break
    if best_state is None:
        raise ValueError("No completed training epoch")
    model.load_state_dict(best_state)
    result = {"method": method, "seed": seed, "hyperparameters": hyperparameters,
              "completed": completed, "epochs_run": len(history), "best_epoch": history[-1]["best_epoch"],
              "validation": best, "history": history, "recipe_sha256": recipe_hash,
              "checkpoint_sha256": sha256_file(checkpoint),
              "elapsed_seconds": elapsed_before+time.perf_counter()-start_time}
    if method == METHODS[3]:
        result["matched_sampling_effective"] = any(
            row["matched_sampling"]["matched_sampling_effective"] for row in history)
    write_json(directory / "result.json", result)
    return model, result


def standardized_split(bundle):

    train_mask = bundle.split == "train"
    if not train_mask.any():
        raise ValueError("No training records")
    center, scale = patient_weighted_moments(bundle.features[train_mask], bundle.patients[train_mask])
    result = copy.deepcopy(bundle)
    result.features = ((bundle.features-center)/scale).astype(np.float32)
    return result, {"center": center.tolist(), "scale": scale.tolist(), "fit_partition": "train_only"}


def preflight_suite(bundle, study, output, *, device="cpu", resume=False,
                    methods=None, trial_limit=None):






    methods = list(METHODS if methods is None else methods)
    validate_study(study)
    validate_bundle(bundle)
    if not methods or methods[0] != METHODS[0] or any(m not in METHODS for m in methods):
        raise ValueError("B0 must be fitted first and all methods must be supported")
    if len(set(methods)) != len(methods):
        raise ValueError("Methods must be unique")
    if trial_limit is not None and (isinstance(trial_limit, bool)
            or not isinstance(trial_limit, (int, np.integer)) or trial_limit < 1):
        raise ValueError("trial_limit must be a positive integer")
    seeds, tuning_seed = study["optimization"]["core_seeds"], study["optimization"]["tuning_seed"]
    if tuning_seed not in seeds:
        raise ValueError("Tuning seed must be in core seeds")
    scaled, scaler = standardized_split(bundle)
    runtime = environment()
    content = hashlib.sha256()
    for name in ("features", "dataset_id", "subject_id", "record_id", "split", "y",
                 "severe", "ef", "ivs", "lvpw", "site"):
        value = getattr(bundle, name)
        if value is None:
            content.update(digest_json({"field": name, "value": None}).encode())
        else:
            array = np.ascontiguousarray(value)
            content.update(digest_json({"field": name, "shape": array.shape,
                                       "dtype": array.dtype.str}).encode())
            content.update(array.tobytes())
    recipe = {"schema_version": 1, "study": study, "methods": methods,
              "trial_limit": trial_limit, "device": device,
              "source_sha256": runtime["source_sha256"],
              "runtime_identity": runtime["runtime_identity"],
              "bundle_sha256": content.hexdigest(), "bundle_metadata": bundle.metadata,
              "scaler": scaler}
    recipe_hash = digest_json(recipe)
    output = Path(output)
    manifest = output / "suite_recipe.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        saved_hash = saved.pop("recipe_hash", None)
        if saved_hash != digest_json(saved) or saved_hash != recipe_hash:
            raise ValueError("Suite recipe/input/runtime fingerprint mismatch")
        if not resume:
            raise FileExistsError(f"Existing suite requires --resume: {output}")
    elif output.exists() and any(output.iterdir()):
        raise ValueError("Suite manifest missing in nonempty output; use the original revision "
                         "for legacy resume or a new output directory")
    return scaled, scaler, {**recipe, "recipe_hash": recipe_hash}, runtime


def run_suite(bundle, study, output, *, device="cpu", resume=False, methods=None, trial_limit=None):





    methods = list(METHODS if methods is None else methods)
    scaled, scaler, suite_recipe, runtime = preflight_suite(
        bundle, study, output, device=device, resume=resume, methods=methods, trial_limit=trial_limit)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    train = scaled.take(np.flatnonzero((scaled.split == "train") & np.isfinite(scaled.y)))
    val = scaled.take(np.flatnonzero(scaled.split == "val"))
    write_json(output / "suite_recipe.json", suite_recipe)
    write_json(output / "scaler.json", scaler)
    write_json(output / "environment.json", runtime)
    selected, all_results, models, bases = {}, {}, {}, {}
    seeds = study["optimization"]["core_seeds"]
    tuning_seed = study["optimization"]["tuning_seed"]
    if tuning_seed not in seeds:
        raise ValueError("Tuning seed must be in core seeds")
    for method in methods:
        grid = trials(study, method)
        if trial_limit is not None:
            grid = grid[:trial_limit]
        results, trial_models = [], []
        for i, hparams in enumerate(grid):
            model, result = fit(train, val, study, method, hparams, tuning_seed,
                output / method / f"tune_{i:02d}", base=bases.get(tuning_seed), device=device,
                resume=resume, context={"bundle_metadata": bundle.metadata, "scaler": scaler})
            results.append(result)
            trial_models.append(model)
        winner = 0
        for i in range(1, len(results)):
            if _better(results[i]["validation"], results[winner]["validation"]):
                winner = i
        selected[method] = results[winner]["hyperparameters"]
        models[method] = {tuning_seed: trial_models[winner]}
        seed_results = {tuning_seed: results[winner]}
        if method == METHODS[0]:
            bases[tuning_seed] = trial_models[winner]
        for seed in seeds:
            if seed == tuning_seed:
                continue
            model, result = fit(train, val, study, method, selected[method], seed,
                output / method / f"seed_{seed}", base=bases.get(seed), device=device,
                resume=resume, context={"bundle_metadata": bundle.metadata, "scaler": scaler})
            models[method][seed], seed_results[seed] = model, result
            if method == METHODS[0]:
                bases[seed] = model
        all_results[method] = {"tuning_trials": results, "selected_trial": winner,
            "seed_results": seed_results,
            "mean_validation_sensitivity": float(np.mean([r["validation"]["primary_sensitivity"] for r in seed_results.values()])),
            "mean_validation_bce": float(np.mean([r["validation"]["validation_bce"] for r in seed_results.values()])),
            "mean_validation_log_loss": float(np.mean([r["validation"]["log_loss"] for r in seed_results.values()]))}
        print(f"{method}: validation sensitivity={all_results[method]['mean_validation_sensitivity']:.4f}", flush=True)
        write_json(output / "progress.json", {"completed_methods": list(all_results), "results": all_results})
    eligible = [m for m in study["baselines"]["eligible_primary_comparators"] if m in all_results]
    highest = max(all_results[m]["mean_validation_sensitivity"] for m in eligible)
    tied = [m for m in eligible if highest-all_results[m]["mean_validation_sensitivity"] <= study["baselines"]["comparator_tie_tolerance"]]

    comparator = min(tied, key=lambda m: (METHODS.index(m), all_results[m]["mean_validation_bce"]))
    summary = {"status": "completed", "evaluation_partition": "validation",
        "evidence_level": "development_selection_only", "synthetic": bool(bundle.metadata.get("synthetic", False)),
        "selected_hyperparameters": selected, "selected_comparator": comparator,
        "core_seeds": seeds, "trial_limit_override": trial_limit,
        "suite_recipe_sha256": suite_recipe["recipe_hash"],
        "results": all_results, "scaler": scaler, "study_sha256": digest_json(study)}
    write_json(output / "suite.json", summary)
    return models, summary, scaled
