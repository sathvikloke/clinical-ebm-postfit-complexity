

import numpy as np
import pytest

from ecg_public_analysis.contrasts import arm, contrast_values, definitions


def make_cells():
    specifications = {
        "E1": ["M_FULL", "C_AUX_STEMI", "C_BCE", "A_NEG_ONLY", "A_POS_ONLY"],
        "E2": ["F00", "F10", "F01", "F11"],
        "E3": ["REAL", "SHUF2031", "SHUF2032"],
        "E6": ["M_FULL", "BSTAR"],
    }
    cells = []
    for family, methods in specifications.items():
        for method in methods:
            for seed in (2027, 2028, 2029):
                cells.append(dict(family=family, method=method, seed=seed,
                                  cell_id=f"{family}__{method}__s{seed}"))
    for fraction in (25, 50):
        for method in ("M_FULL", "BSTAR", "C_BCE"):
            for seed in (2027, 2028, 2029):
                cells.append(dict(family="E5", method=method, seed=seed,
                                  cell_id=f"E5__{method}__f{fraction}__s{seed}"))
    return cells


def test_definitions_preserve_primary_and_simultaneous_family_sizes():
    rows = definitions(make_cells())
    assert [r["contrast_id"] for r in rows if r["primary"]] == ["PRIMARY_M_MINUS_BSTAR"]
    primary = rows[0]
    assert primary["coefficients"] == {"E1/M_FULL": 1, "E1/C_AUX_STEMI": -1}
    assert len({r["contrast_id"] for r in rows}) == len(rows)
    for family, count in [("E2", 5), ("E3", 3), ("E5", 4), ("E6", 1)]:
        selected = [row for row in rows if row["multiplicity_family"] == family]
        assert len(selected) == count
        assert all(row["family_size"] == count for row in selected)


def test_every_declared_arm_exists_at_each_seed():
    cells = make_cells()
    identities = {(arm(c), c["seed"]) for c in cells}
    for definition in definitions(cells):
        for coefficient_arm in definition["coefficients"]:
            for seed in (2027, 2028, 2029):
                assert (coefficient_arm, seed) in identities


def test_factorial_interaction_sign_and_paired_seed_average():
    cells = make_cells()
    scores = {"E2/F00": 0.1, "E2/F10": 0.2, "E2/F01": 0.3, "E2/F11": 0.7}
    values = np.array([scores.get(arm(c), 0) + (c["seed"] - 2027) * .02 for c in cells])
    definition = next(r for r in definitions(cells) if r["contrast_id"] == "E2_INTERACTION")
    assert contrast_values(values, cells, definition["coefficients"]) == pytest.approx(.3)
    replicate_values = np.stack([values, values * 2])
    assert contrast_values(replicate_values, cells, definition["coefficients"]) == pytest.approx([.3, .6])


def test_budget_resolution_and_shuffle_contrast_algebra():
    cells = make_cells()
    scores = {
        "E1/M_FULL": .8, "E1/C_AUX_STEMI": .7,
        "E5/25/M_FULL": .65, "E5/25/BSTAR": .6,
        "E5/50/M_FULL": .75, "E5/50/BSTAR": .6,
        "E6/M_FULL": .9, "E6/BSTAR": .7,
        "E3/REAL": .8, "E3/SHUF2031": .7, "E3/SHUF2032": .5,
    }
    values = np.array([scores.get(arm(c), .5) for c in cells])
    expected = {"E5_D25": .05, "E5_D50": .15, "E5_D25_MINUS_D100": -.05,
                "E5_D50_MINUS_D100": .05, "E6_D500_MINUS_D250": .1,
                "E3_REAL_MINUS_SHUF2031": .1, "E3_REAL_MINUS_SHUF2032": .3,
                "E3_REAL_MINUS_MEAN_SHUFFLE": .2}
    for definition in definitions(cells):
        if definition["contrast_id"] in expected:
            assert contrast_values(values, cells, definition["coefficients"]) == pytest.approx(expected[definition["contrast_id"]])


def test_cell_permutation_preserves_contrasts():
    cells = make_cells()
    matrix = np.random.default_rng(94).uniform(size=(3, len(cells)))
    order = np.random.default_rng(11).permutation(len(cells))
    reordered = [cells[index] for index in order]
    for definition in definitions(cells):
        assert contrast_values(matrix, cells, definition["coefficients"]) == pytest.approx(
            contrast_values(matrix[:, order], reordered, definition["coefficients"])
        )
