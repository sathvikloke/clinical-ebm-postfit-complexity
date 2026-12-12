import copy
import json
from pathlib import Path

import pytest

from ecg_as.config import validate_study


def study():
    return json.loads((Path(__file__).parents[1] / "configs/study.json").read_text())


@pytest.mark.parametrize("section,key,value", [
    ("optimization", "optimizer", "SGD"),
    ("optimization", "pair_rows_BCE", True),
    ("model", "projection_normalization", "none"),
    ("model", "freeze_normalization_statistics", False),
    ("model", "residual_final_layer_init", "random"),
    ("endpoint", "preserved_ef_threshold_pct", 60),
    ("endpoint", "low_ef_threshold_pct", 40),
    ("endpoint", "selection_count", "ceil(fraction*N)"),
    ("data", "wall_requires_both_measurements", False),
    ("sampler", "positive_preference", "same_EF_stratum"),
    ("sampler", "age_matching", True),
    ("phenotype_similarity_baseline", "continuous_weight", .9),
    ("phenotype_similarity_baseline", "categorical_mismatch_beta", 5),
    ("evaluation", "paired_bootstrap", False),
    ("evaluation", "primary_seed_aggregation", "mean_prediction_before_metrics"),
    ("evaluation", "report_seed_range", False),
    ("data", "conditioning_columns", ["sex"]),
    ("data", "evaluation_record_policy", "all_records"),
    ("compute", "optional_finetuning_enabled", True),
])
def test_unsupported_recipe_changes_rejected(section, key, value):
    config = study()
    config[section][key] = value
    with pytest.raises(ValueError, match=f"{section}.{key}"):
        validate_study(config)


@pytest.mark.parametrize("section,key,value", [
    ("optimization", "core_seeds", [2027, 2027]),
    ("optimization", "core_seeds", [2028]),
    ("optimization", "core_seeds", []),
    ("optimization", "max_epochs", 1.5),
    ("optimization", "max_epochs", True),
    ("optimization", "temperature", float("nan")),
    ("sampler", "ef_caliper_percentage_points", 0),
    ("model", "projection_dropout", 1.0),
])
def test_invalid_operative_values_fail_before_training(section, key, value):
    config = study()
    config[section][key] = value
    with pytest.raises(ValueError):
        validate_study(config)


@pytest.mark.parametrize("field,value", [("learning_rate", [float("nan"), .001]),
                                         ("learning_rate", [-.001, .001]),
                                         ("weight_decay", [0, 0]),
                                         ("typo_parameter", [0, 1])])
def test_tuning_grid_parameters_are_finite_unique_and_supported(field, value):
    config = study()
    config["optimization"]["method_tuning_grids"]["B0_linear_AS"][field] = value
    with pytest.raises(ValueError):
        validate_study(config)


def test_missing_field_is_clear_validation_error():
    config = study()
    del config["optimization"]["optimizer"]
    with pytest.raises(ValueError, match="optimization.optimizer"):
        validate_study(config)


def test_both_declared_recipes_and_bounded_smoke_budget_are_supported():
    root = Path(__file__).parents[1]
    for filename in ["study.json", "public_pilot_convergence.json"]:
        config = json.loads((root / "configs" / filename).read_text())
        assert validate_study(config)["valid"]
        small = copy.deepcopy(config)
        small["optimization"]["max_epochs"] = 2
        small["optimization"]["core_seeds"] = [2027]
        assert validate_study(small)["valid"]
