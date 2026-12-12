
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from .config import METHODS
from .data import save_bundle, validate_bundle
from .metrics import evaluate_predictions, paired_bootstrap, select_referrals
from .provenance import digest_json, environment, write_json
from .train import predict, preflight_suite, run_suite


def _scores_summary(bundle, scores, fraction):
    values = [evaluate_predictions(bundle.y, s, bundle.ids, ef=bundle.ef,
              severe=bundle.severe, fraction=fraction) for s in scores]
    return {"per_seed": values, "mean_sensitivity": float(np.mean([v["primary_sensitivity"] for v in values])),
            "mean_auroc": float(np.mean([v["auroc"] for v in values])),
            "mean_auprc": float(np.mean([v["auprc"] for v in values]))}


def public_pilot(bundle, study, output, *, n_splits=5, device="cpu", resume=False,
                 bootstrap_replicates=2000, trial_limit=None):






    if (isinstance(bootstrap_replicates, (bool, np.bool_))
            or not isinstance(bootstrap_replicates, (int, np.integer)) or bootstrap_replicates < 1):
        raise ValueError("bootstrap_replicates must be a positive integer")
    if isinstance(n_splits, (bool, np.bool_)) or not isinstance(n_splits, (int, np.integer)):
        raise ValueError("n_splits must be an integer")
    bundle = validate_bundle(copy.deepcopy(bundle), require_splits=False)
    if len(np.unique(bundle.patients)) != len(bundle.patients):
        raise ValueError("Public pilot requires exactly one record per patient")
    if not np.all(np.isin(bundle.y, [0, 1])) or len(np.unique(bundle.y)) != 2:
        raise ValueError("Public pilot requires observed labels and both classes")
    if not 2 <= n_splits <= int(np.bincount(bundle.y.astype(int)).min()):
        raise ValueError("Each outer fold must have both classes")
    output = Path(output)
    seeds = study["optimization"]["core_seeds"]
    split_seed = 7041
    fractions = study["endpoint"]["referral_fraction"]
    if bundle.site is not None:
        strata = np.asarray([f"{s}:{int(y)}" for s, y in zip(bundle.site, bundle.y)])
        _, counts = np.unique(strata, return_counts=True)
        if counts.min() < n_splits:
            raise ValueError("Insufficient site/label stratum for planned folds")
    else:
        strata = bundle.y
    source = hashlib.sha256()
    for value in (bundle.features, bundle.y, bundle.severe, bundle.ef, bundle.ivs, bundle.lvpw, bundle.ids, bundle.site):
        if value is not None:
            source.update(np.ascontiguousarray(value).tobytes())
    runtime = environment()
    recipe = {"purpose": "exploratory_public_reduced_lead_feature_pilot", "n_splits": n_splits,
        "source_array_sha256": source.hexdigest(), "source_code_sha256": runtime["source_sha256"],
        "runtime_versions": runtime["runtime_identity"], "device": device,
        "split_seed": split_seed, "inner_validation_fraction": .25,
        "stratification": "site_and_AS" if bundle.site is not None else "AS",
        "features": bundle.metadata, "methods": list(METHODS), "study": study,
        "trial_limit_override": trial_limit, "core_seeds": seeds,
        "primary_summary": f"pooled_out_of_fold_sensitivity_at_{100*fractions:g}_percent",
        "secondary": ["per_outer_fold_capture", "within_site_discrimination", "site_only_control"],
        "not_main_12_lead_validation": True, "bootstrap_replicates": bootstrap_replicates}
    frozen = output / "pilot_recipe.json"
    if frozen.exists():
        if not resume or digest_json(json.loads(frozen.read_text())) != digest_json(recipe):
            raise ValueError("Pilot directory exists or frozen recipe mismatch; use a new run directory")
    elif output.exists() and any(output.iterdir()):
        raise ValueError("Nonempty pilot directory has no frozen recipe; use a new run directory")

    prepared = []
    outer = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=split_seed)
    for fold, (development, test) in enumerate(outer.split(bundle.features, strata)):
        inner = StratifiedShuffleSplit(n_splits=1, test_size=.25, random_state=split_seed+fold+1)
        train_i, val_i = next(inner.split(development, strata[development]))
        train, val = development[train_i], development[val_i]
        split_bundle = copy.deepcopy(bundle)
        split_bundle.split = np.full(len(bundle.y), "train", dtype="U5")
        split_bundle.split[val] = "val"
        split_bundle.split[test] = "test"
        validate_bundle(split_bundle)
        folder = output / f"fold_{fold}"
        preflight_suite(split_bundle, study, folder / "fits", device=device,
                        resume=resume, trial_limit=trial_limit)
        prepared.append((fold, development, train, val, test, split_bundle, folder))
    if not frozen.exists():
        write_json(frozen, recipe)
    save_bundle(bundle, output / "source_bundle.npz")
    all_scores = {m: np.full((len(seeds), len(bundle.y)), np.nan) for m in METHODS}
    comparator_scores = np.full((len(seeds), len(bundle.y)), np.nan)
    site_scores = np.full(len(bundle.y), np.nan)
    folds = []
    fold_labels = np.empty(len(bundle.y), dtype=int)
    for fold, development, train, val, test, split_bundle, folder in prepared:
        folder.mkdir(parents=True, exist_ok=True)
        save_bundle(split_bundle, folder / "split_bundle.npz")
        print(f"Outer fold {fold+1}/{n_splits}: train={len(train)}, val={len(val)}, test={len(test)}", flush=True)
        models, selected, scaled = run_suite(split_bundle, study, folder / "fits", device=device,
                                             resume=resume, trial_limit=trial_limit)

        write_json(folder / "selection_freeze.json", {"pilot_recipe_sha256": digest_json(recipe),
            "hyperparameters": selected["selected_hyperparameters"],
            "comparator": selected["selected_comparator"], "core_seeds": seeds})
        for method in METHODS:
            for si, seed in enumerate(seeds):
                all_scores[method][si, test] = predict(models[method][seed], scaled.features[test], device)
        comparator_scores[:, test] = all_scores[selected["selected_comparator"]][:, test]
        fold_labels[test] = fold
        if bundle.site is not None:

            for i in test:
                local = development[bundle.site[development] == bundle.site[i]]
                site_scores[i] = (bundle.y[local].sum()+1)/(len(local)+2)
        else:
            site_scores[test] = (bundle.y[development].sum()+1)/(len(development)+2)
        folds.append({"fold": fold, "n_train": len(train), "n_val": len(val), "n_test": len(test),
            "n_test_AS": int(bundle.y[test].sum()), "selected_comparator": selected["selected_comparator"],
            "matched_sampling_effective_per_seed": {
                str(seed): fit.get("matched_sampling_effective")
                for seed, fit in selected["results"]["B3_matched_control_BCE"]["seed_results"].items()},
            "methods": {m: _scores_summary(bundle.take(test), all_scores[m][:, test], fractions) for m in METHODS}})
        write_json(folder / "outer_results.json", folds[-1])
    if not all(np.isfinite(s).all() for s in all_scores.values()):
        raise ValueError("Missing outer predictions")
    np.savez_compressed(output / "oof_predictions.npz", **all_scores, selected_baseline=comparator_scores,
        site_only=site_scores, y=bundle.y, ids=bundle.ids, fold=fold_labels)
    proposed = study["baselines"]["proposed"]
    comparison = paired_bootstrap(bundle.y, all_scores[proposed], comparator_scores, bundle.ids,
        fraction=fractions, n_bootstrap=bootstrap_replicates, seed=study["evaluation"]["bootstrap_seed"])
    within_sites = {}
    for site in np.unique(bundle.site) if bundle.site is not None else []:
        ix = np.flatnonzero(bundle.site == site)
        methods = {}
        for m, scores in all_scores.items():

            evaluations = [evaluate_predictions(bundle.y[ix], s[ix], bundle.ids[ix], fraction=fractions) for s in scores]
            global_capture = []
            for s in scores:
                selected_mask = select_referrals(s, bundle.ids, fractions)
                positives = (bundle.y == 1) & (bundle.site == site)
                global_capture.append(float(selected_mask[positives].mean()) if positives.any() else None)
            methods[m] = {"within_site_auroc_per_seed": [v["auroc"] for v in evaluations],
                          "global_policy_AS_capture_per_seed": global_capture}
        within_sites[str(site)] = {"N": len(ix), "n_positive": int(bundle.y[ix].sum()), "methods": methods}
    result = {"status": "completed", "evidence_level": "exploratory_cross_validation_only",
        "clinical_contribution_established": False, "main_12_lead_study_validated": False,
        "N": len(bundle.y), "n_positive": int(bundle.y.sum()), "n_outer_folds": n_splits,
        "n_independent_datasets": 1, "recipe_sha256": digest_json(recipe),
        "methods": {m: _scores_summary(bundle, s, fractions) for m, s in all_scores.items()},
        "validation_selected_comparator": _scores_summary(bundle, comparator_scores, fractions),
        "proposed_minus_selected_baseline": comparison,
        "site_only_control": evaluate_predictions(bundle.y, site_scores, bundle.ids, fraction=fractions),
        "within_sites": within_sites, "outer_folds": folds,
        "limitations": ["Small public valve-disease sample; no independent external validation",
            "Reduced-lead fixed ECG features, not the EchoNext Mini backbone",
            "Site and disease labels are strongly associated; site-only discrimination is a confounding check",
            "Pooled cross-fit ranking combines independently fitted score scales",
            "Patient bootstrap conditions on fitted out-of-fold predictions; training uncertainty omitted",
            "No outcome improvement or clinical deployment claim"]}
    write_json(output / "aggregate_results.json", result)
    return result
