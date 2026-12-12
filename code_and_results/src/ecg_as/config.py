
import itertools
import json
import math
from numbers import Real
from pathlib import Path


METHODS = ("B0_linear_AS", "B1_residual_BCE", "B2_class_weighted", "B3_matched_control_BCE",
           "B4_random_supervised_contrastive", "B5_phenotype_soft_similarity",
           "M_conditional_pair_residual", "A1_matched_negatives_random_positives")



FIXED = {
    "data.training_record_policy": "one_uniform_record_per_patient_per_epoch",
    "data.evaluation_record_policy": "one_per_patient_as_defined_in_docs_DATA",
    "data.conditioning_columns": ["lvef_pct", "ivs_mm", "lvpw_mm", "lv_wall_max_mm"],
    "data.unknown_as_policy": "exclude_from_AS_supervision_and_primary_evaluation",
    "data.missing_conditioning_policy": "retain_for_BCE_and_evaluation_skip_conditional_pair_loss",
    "data.wall_requires_both_measurements": True,
    "data.conditioning_units": {"lvef_pct": "percent", "ivs_mm": "mm", "lvpw_mm": "mm", "lv_wall_max_mm": "mm"},
    "endpoint.label": "as_moderate_or_greater",
    "endpoint.primary_metric": "sensitivity_at_referral_fraction",
    "endpoint.ranking_score": "AS_probability",
    "endpoint.ranking_population": "all_eligible_AS_label_known_patients",
    "endpoint.selection_count": "floor(fraction*N)",
    "endpoint.minimum_selection_count": 1,
    "endpoint.tie_breaker": "stable_hash(dataset_id,subject_id,record_id)",
    "endpoint.primary_comparator": "validation_selected_strongest_prespecified_AS_baseline",
    "endpoint.preserved_ef_threshold_pct": 50,
    "endpoint.preserved_ef_comparison": "gte",
    "endpoint.severe_as_label": "as_severe",
    "endpoint.low_ef_threshold_pct": 35,
    "endpoint.low_ef_comparison": "lte",
    "endpoint.subgroup_selection": "reuse_all_patient_top_K_no_subgroup_reranking",
    "model.freeze_backbone": True,
    "model.freeze_normalization_statistics": True,
    "model.base_AS_head": "linear_BCE",
    "model.freeze_base_AS_logit_for_residual_comparisons": True,
    "model.projection_normalization": "L2",
    "model.residual_final_layer_init": "zeros",
    "model.inference_input_policy": "checkpoint_documented_ECG_and_tabular_only_no_echo",
    "sampler.require_distinct_patients": True,
    "sampler.candidate_partition": "train_only",
    "sampler.require_known_AS_EF_both_walls": True,
    "sampler.negative_label_rule": "opposite_AS",
    "sampler.negative_distance": "(delta_ef/10)^2+(delta_wall_mm/3)^2",
    "sampler.positive_label_rule": "same_AS",
    "sampler.positive_preference": "opposite_EF_50_stratum",
    "sampler.positive_fallback": "uniform_same_AS_complete_conditioning",
    "sampler.invalid_anchor": "BCE_only",
    "sampler.age_matching": False,
    "optimization.optimizer": "AdamW",
    "optimization.selection_tie_breaker": "validation_BCE",
    "optimization.BCE_on": "uniform_patient_anchor_rows_only_except_B3_matched_sampling",
    "optimization.pair_rows_BCE": False,
    "optimization.tuning_grid_policy": "cartesian_product_per_method",
    "baselines.eligible_primary_comparators": list(METHODS[:6]),
    "baselines.proposed": METHODS[6],
    "baselines.ablations": [METHODS[7]],
    "baselines.comparator_tie_policy": "simpler_then_lower_validation_BCE",
    "phenotype_similarity_baseline.continuous_features": ["lvef_pct", "lv_wall_max_mm"],
    "phenotype_similarity_baseline.standardization": "train_only",
    "phenotype_similarity_baseline.continuous_kernel": "exp(-mean_squared_standardized_distance/(2*sigma_squared))",
    "phenotype_similarity_baseline.sigma_squared": "median_positive_offdiagonal_squared_distance_in_batch",
    "phenotype_similarity_baseline.sigma_squared_degenerate_fallback": 1,
    "phenotype_similarity_baseline.categorical_feature": "as_moderate_or_greater",
    "phenotype_similarity_baseline.categorical_mismatch_beta": 2,
    "phenotype_similarity_baseline.continuous_weight": .5,
    "phenotype_similarity_baseline.exclude_same_patient_and_diagonal": True,
    "phenotype_similarity_baseline.missing_phenotype_rows": "BCE_only",
    "evaluation.bootstrap_unit": "patient",
    "evaluation.paired_bootstrap": True,
    "evaluation.recompute_top_K_per_bootstrap": True,
    "evaluation.duplicate_tie_append": "bootstrap_draw_index",
    "evaluation.confidence_interval": "percentile_95",
    "evaluation.primary_seed_aggregation": "mean_of_metrics_across_three_seeds",
    "evaluation.report_seed_range": True,
    "evaluation.test_comparisons_before_freeze": False,
    "compute.optional_finetuning_enabled": False,
}

GRID_KEYS = {
    METHODS[0]: {"learning_rate", "weight_decay"},
    METHODS[1]: {"learning_rate", "weight_decay"},
    METHODS[2]: {"learning_rate", "positive_weight_multiplier"},
    METHODS[3]: {"learning_rate", "matched_fraction"},
    **{method: {"learning_rate", "pair_loss_weight"} for method in METHODS[4:]},
}


def _get(study, path):
    value = study
    try:
        for key in path.split("."):
            value = value[key]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Missing configuration field: {path}") from exc
    return value


def _number(value, path, *, minimum=0., strict=False, integer=False, maximum=None):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{path} must be a finite number")
    if integer and not isinstance(value, int):
        raise ValueError(f"{path} must be an integer")
    if value < minimum or (strict and value == minimum) or (maximum is not None and value > maximum):
        raise ValueError(f"{path} is outside the supported range")
    return value


def load_study(path):
    study = json.loads(Path(path).read_text())
    validate_study(study)
    return study


def validate_study(study):
    for path, expected in FIXED.items():
        value = _get(study, path)
        if value != expected or (isinstance(expected, bool) and not isinstance(value, bool)):
            raise ValueError(f"Unsupported {path}: this implementation requires {expected!r}")
    for path, minimum in {
        "optimization.max_epochs": 1, "optimization.anchor_batch_size": 2,
        "optimization.early_stopping_patience": 1, "optimization.tuning_trials_per_trainable_method": 1,
        "model.projection_hidden_dim": 1, "model.projection_dim": 1,
        "sampler.nearest_candidate_pool": 1, "sampler.negatives_per_anchor": 1,
        "phenotype_similarity_baseline.top_k_neighbors": 1, "evaluation.bootstrap_replicates": 1,
    }.items():
        _number(_get(study, path), path, minimum=minimum, integer=True)
    for path in ("optimization.temperature", "sampler.ef_caliper_percentage_points", "sampler.wall_caliper_mm"):
        _number(_get(study, path), path, strict=True)
    for path in ("optimization.default_weight_decay", "baselines.comparator_tie_tolerance"):
        _number(_get(study, path), path)
    dropout = _number(_get(study, "model.projection_dropout"), "model.projection_dropout", maximum=1)
    if dropout == 1:
        raise ValueError("model.projection_dropout must be less than one")
    fraction = _number(_get(study, "endpoint.referral_fraction"), "endpoint.referral_fraction", strict=True, maximum=1)
    if _get(study, "optimization.selection_metric") != f"validation_sensitivity_at_{fraction:.2f}":
        raise ValueError("optimization.selection_metric must match endpoint.referral_fraction")

    if (_get(study, "sampler.ef_caliper_percentage_points"), _get(study, "sampler.wall_caliper_mm")) != (10, 3):
        raise ValueError("sampler calipers require an explicit scientific recipe amendment and matching distance expression")
    opt = _get(study, "optimization")
    seeds = _get(study, "optimization.core_seeds")
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("optimization.core_seeds must be a nonempty list")
    for seed in seeds + [opt["tuning_seed"], _get(study, "evaluation.bootstrap_seed")]:
        _number(seed, "seed", integer=True, maximum=2**32-1)
    if len(set(seeds)) != len(seeds) or opt["tuning_seed"] not in seeds:
        raise ValueError("optimization.core_seeds must be unique and contain tuning_seed")
    grids = _get(study, "optimization.method_tuning_grids")
    if not isinstance(grids, dict) or set(grids) != set(METHODS):
        raise ValueError("optimization.method_tuning_grids must define exactly the eight implemented methods")
    for method in METHODS:
        grid = grids[method]
        if not isinstance(grid, dict) or set(grid) != GRID_KEYS[method]:
            raise ValueError(f"Unsupported tuning parameters for {method}; expected {sorted(GRID_KEYS[method])}")
        for name, values in grid.items():
            if not isinstance(values, list) or not values:
                raise ValueError(f"{method}.{name} must be a nonempty candidate list")
            for value in values:
                _number(value, f"{method}.{name}", strict=name in ("learning_rate", "positive_weight_multiplier", "matched_fraction"))
                if name == "matched_fraction" and value >= 1:
                    raise ValueError("matched_fraction must be in (0,1)")
            if len(set(values)) != len(values):
                raise ValueError(f"{method}.{name} contains duplicate candidates")
        if grid["learning_rate"] != opt["learning_rate_candidates"]:
            raise ValueError(f"{method}.learning_rate disagrees with shared learning_rate_candidates")
        if "pair_loss_weight" in grid and grid["pair_loss_weight"] != opt["pair_loss_weight_candidates"]:
            raise ValueError(f"{method}.pair_loss_weight disagrees with shared pair_loss_weight_candidates")
        if len(trials(study, method)) != opt["tuning_trials_per_trainable_method"]:
            raise ValueError(f"Unequal tuning budget for {method}")
    return {"valid": True, "methods": list(METHODS)}


def trials(study, method):
    grid = study["optimization"]["method_tuning_grids"][method]
    keys = list(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]
