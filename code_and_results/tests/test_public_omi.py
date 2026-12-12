
import math

import numpy as np
import pytest
import torch

from ecg_public.data import CANONICAL_LEADS, SourceError, decode_record, parse_header
from ecg_public.model import OMINet
from ecg_public.sampling import (PairContext, TrainingPool, common_support, select_pairs,
                                 shuffle_assignment, supervised_batch)
from ecg_public.splits import budget_subsets, duplicate_components, representative_digest, two_stage_split
from ecg_public.train import focal, info_nce, weighted_bce


def _header(leads, gain=1000.0, baseline=0):
    lines = ["rec 12 500 5000"]
    lines += [f"rec.dat 16 {gain}({baseline})/mV 16 0 0 0 0 {lead}" for lead in leads]
    return parse_header("\n".join(lines))


def test_decode_units_and_lead_reordering():
    digital = np.arange(12)[None, :] * 100 + np.zeros((5000, 1), dtype=np.int64)
    leads = list(reversed(CANONICAL_LEADS))
    physical, _ = decode_record(_header(leads, gain=200.0, baseline=10), digital.astype("<i2").tobytes())
    assert physical.shape == (12, 5000)

    assert np.allclose(physical[0], (1100 - 10) / 200.0)
    assert np.allclose(physical[11], (0 - 10) / 200.0)


def test_decode_rejects_bad_contracts():
    with pytest.raises(SourceError):
        decode_record(_header(CANONICAL_LEADS), b"\x00" * 84000)
    bad = list(CANONICAL_LEADS)
    bad[0] = "V7"
    with pytest.raises(SourceError):
        decode_record(_header(bad), b"\x00" * 120000)


def test_transposed_input_rejected():
    model = OMINet(1)
    with pytest.raises(ValueError):
        model(torch.zeros(2, 2500, 12))


def test_components_split_representative_and_budget():
    comp = duplicate_components(["P3", "P1", "P2", "P4"], ["h", "x", "h", "y"])
    assert comp["P3"] == comp["P2"] == "P2" and comp["P1"] == "P1"
    ids = [f"C{i:03d}" for i in range(200)]
    strata = [i % 4 for i in range(200)]
    a, b = two_stage_split(ids, strata), two_stage_split(list(reversed(ids)), list(reversed(strata)))
    assert a == b and set(a.values()) == {"train", "val", "test"}
    assert representative_digest("P1", "00001.dat") == representative_digest("P1", "00001.dat")
    kept = budget_subsets(ids, strata)
    assert kept[0.25] <= kept[0.5] and len(kept[0.5]) == 4 * math.floor(0.5 * 50)


def test_weighted_and_focal_hand_values():
    z, y = torch.tensor([0.3, -1.2]), torch.tensor([1.0, 0.0])
    w = 3.0
    expected = -(w * math.log(1 / (1 + math.exp(-0.3))) + math.log(1 - 1 / (1 + math.exp(1.2)))) / 2
    assert weighted_bce(z, y, w).item() == pytest.approx(expected, rel=1e-6)
    p1, p0 = 1 / (1 + math.exp(-0.3)), 1 - 1 / (1 + math.exp(1.2))
    exp_focal = -((1 - p1) ** 2 * math.log(p1) + (1 - p0) ** 2 * math.log(p0)) / 2
    assert focal(z, y, 2).item() == pytest.approx(exp_focal, rel=1e-6)


def test_infonce_denominator_and_mask():
    f64 = torch.float64
    za = torch.nn.functional.normalize(torch.tensor([[1.0, 0.0]], dtype=f64), dim=-1)
    zp = torch.nn.functional.normalize(torch.tensor([[1.0, 1.0]], dtype=f64), dim=-1)
    zn = torch.nn.functional.normalize(torch.tensor([[[0.0, 1.0], [5.0, 5.0]]], dtype=f64), dim=-1)
    mask = torch.tensor([[True, False]])
    sp, sn = float(za @ zp.T) / 0.1, float(za[0] @ zn[0, 0]) / 0.1
    expected = -sp + math.log(math.exp(sp) + math.exp(sn))
    assert info_nce(za, zp, zn, mask).item() == pytest.approx(expected, rel=1e-5)


def _toy_epoch(n=400, seed=0):
    g = np.random.default_rng(seed)
    omi = (g.random(n) < 0.2).astype(np.int64)
    stemi = (g.random(n) < np.where(omi == 1, 0.6, 0.05)).astype(np.int64)
    codes = np.arange(n)
    return omi, stemi, codes


def test_pairs_respect_rules_patients_and_aligned_streams():
    omi, stemi, codes = _toy_epoch()
    ctx = PairContext(omi, stemi, codes, seed=2027, epoch=3)
    anchors = np.arange(64)
    m = select_pairs(ctx, anchors, 5, "across_stemi_same_omi", "same_stemi_opposite_omi")
    a, p, n = m["anchor"], m["positive"], m["negative"]
    assert (omi[p] == omi[a]).all() and (codes[p] != codes[a]).all()
    valid = n >= 0
    assert (omi[n[valid]] != np.repeat(omi[a], 4).reshape(-1, 4)[valid]).all()
    assert (stemi[n[valid]] == np.repeat(stemi[a], 4).reshape(-1, 4)[valid]).all()

    neg_only = select_pairs(ctx, anchors, 5, "random_same_omi", "same_stemi_opposite_omi")
    pos_only = select_pairs(ctx, anchors, 5, "across_stemi_same_omi", "random_opposite_omi")
    assert np.array_equal(neg_only["negative"], m["negative"])
    assert np.array_equal(pos_only["positive"], m["positive"])


def test_factorial_lists_identical_and_k_shared():
    omi, stemi, codes = _toy_epoch(seed=1)
    ctx = PairContext(omi, stemi, codes, seed=2028, epoch=0)
    anchors = np.arange(64, 128)
    valid, k = common_support([ctx], anchors, 2)
    arms = {}
    for name, pos, neg in (("F00", "random_same_omi", "random_opposite_omi"),
                           ("F10", "random_same_omi", "same_stemi_opposite_omi"),
                           ("F01", "across_stemi_same_omi", "random_opposite_omi"),
                           ("F11", "across_stemi_same_omi", "same_stemi_opposite_omi")):
        arms[name] = select_pairs(ctx, anchors, 2, pos, neg, mode="fixed", k_override=k, valid_override=valid)
    for arm in arms.values():
        assert np.array_equal(arm["anchor"], anchors[valid])
        assert ((arm["negative"] >= 0).sum(1) == k[valid]).all()
    assert np.array_equal(arms["F10"]["negative"], arms["F11"]["negative"])
    assert np.array_equal(arms["F00"]["negative"], arms["F01"]["negative"])
    assert np.array_equal(arms["F00"]["positive"], arms["F10"]["positive"])
    assert np.array_equal(arms["F01"]["positive"], arms["F11"]["positive"])
    assert not np.array_equal(arms["F00"]["negative"], arms["F10"]["negative"])


def test_shuffle_preserves_cells_and_labels():
    omi, stemi, _ = _toy_epoch(seed=2)
    keys = np.asarray([f"r{i:04d}" for i in range(len(omi))])
    shuffled, diag = shuffle_assignment(omi, stemi, keys, 2031, 4)
    for o in (0, 1):
        assert shuffled[omi == o].sum() == stemi[omi == o].sum()
    again, _ = shuffle_assignment(omi, stemi, keys, 2031, 4)
    assert np.array_equal(shuffled, again) and 0 < diag["unchanged_fraction"] < 1


def test_sampling_controls_change_inclusion_but_keep_slots():
    omi, stemi, _ = _toy_epoch(n=640, seed=3)
    for kind in ("group", "matched"):
        counts = np.zeros(640, dtype=int)
        for step in range(10):
            batch, diag = supervised_batch(kind, 640, step, 64, omi, stemi, 0.5, 2027, 0)
            assert len(batch) == 64 and len(np.unique(batch)) == 64
            counts[batch] += 1
        assert (counts != 1).any(), kind
    uniform, _ = supervised_batch("uniform", 640, 3, 64, omi, stemi, 0.0, 2027, 0)
    assert np.array_equal(uniform, np.arange(192, 256))


def test_training_pool_epoch_draw_one_record_per_patient():
    pool = TrainingPool(["P1", "P1", "P2", "P3", "P3", "P3"], ["a", "b", "c", "d", "e", "f"],
                        np.arange(6), [0, 1, 0, 0, 0, 1], [0, 0, 1, 0, 0, 1])
    rows = pool.epoch(2027, 0)
    assert len(rows) == 3 and len(set(pool.patient[rows])) == 3
    assert np.array_equal(rows, pool.epoch(2027, 0))
    assert pool.balanced_pos == pytest.approx(0.5 + 1 / 3)


def test_auxiliary_head_cannot_see_targets():
    model = OMINet(1, aux_head=True, projector=True)
    import inspect
    assert list(inspect.signature(model.forward).parameters) == ["x"]
    a, b = OMINet(7), OMINet(7, projector=True, aux_head=True)
    for (ka, va), (kb, vb) in zip(a.backbone.state_dict().items(), b.backbone.state_dict().items()):
        assert torch.equal(va, vb)
    assert torch.equal(a.head.weight, b.head.weight)
