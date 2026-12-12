import numpy as np
import pytest
import torch

from ecg_as.losses import pair_infonce, phenotype_soft_loss


def test_pair_loss_known_value_and_masked_gradient():
    anchor = torch.tensor([[1., 0.], [0., 1.]], requires_grad=True)
    positive = torch.tensor([[1., 0.], [0., 1.]], requires_grad=True)
    negative = torch.tensor([[[0., 1.], [float("nan"), float("nan")]],
                             [[1., 0.], [1., 1.]]], requires_grad=True)
    mask = torch.tensor([[True, False], [False, False]])
    loss = pair_infonce(anchor, positive, negative, mask, temperature=1)
    assert loss.item() == pytest.approx(np.log1p(np.exp(-1)), abs=1e-6)
    loss.backward()
    assert torch.isfinite(negative.grad).all()
    assert torch.equal(negative.grad[~mask], torch.zeros_like(negative.grad[~mask]))
    assert torch.equal(anchor.grad[1], torch.zeros(2))
    assert torch.equal(positive.grad[1], torch.zeros(2))
    assert negative.grad[0, 0].abs().sum() > 0


@pytest.mark.parametrize("n", [0, 2])
def test_empty_pair_loss_is_graph_connected_zero(n):
    tensors = [torch.randn(n, 3, requires_grad=True), torch.randn(n, 3, requires_grad=True),
               torch.full((n, 4, 3), float("nan"), requires_grad=True)]
    loss = pair_infonce(*tensors, torch.zeros(n, 4, dtype=torch.bool))
    assert loss.item() == 0
    loss.backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() and not t.grad.any() for t in tensors)


def test_pair_loss_stable_at_small_temperature_and_rewards_separation():
    anchor = torch.tensor([[1., 0.]])
    positive = torch.tensor([[1., 0.]])
    good = torch.tensor([[[-1., 0.]]])
    bad = torch.tensor([[[1., 0.]]])
    mask = torch.ones(1, 1, dtype=torch.bool)
    assert pair_infonce(anchor, positive, good, mask) < pair_infonce(anchor, positive, bad, mask)
    assert torch.isfinite(pair_infonce(anchor, -positive, bad, mask, temperature=1e-6))


def numpy_soft_reference(z, y, ef, wall, patients, mean, std, temperature, top_k):
    z = z / np.linalg.norm(z, axis=1, keepdims=True)
    features = (np.column_stack([ef, wall]) - mean) / std
    d2 = ((features[:, None] - features[None, :])**2).mean(-1)
    positive = d2[~np.eye(len(z), dtype=bool) & (d2 > 0)]
    sigma = np.median(positive) if len(positive) else 1
    similarity = .5*np.exp(-d2 / (2*sigma)) + .5*np.exp(-2*(y[:, None] != y[None, :]))
    losses = []
    for i in range(len(z)):
        allowed = np.flatnonzero(patients != patients[i])
        if not len(allowed):
            continue
        top = allowed[np.argsort(-similarity[i, allowed], kind="stable")[:top_k]]
        weights = similarity[i, top] / similarity[i, top].sum()
        logits = (z[i] @ z.T) / temperature
        maxlogit = logits[allowed].max()
        logdenom = maxlogit + np.log(np.exp(logits[allowed] - maxlogit).sum())
        losses.append(-np.sum(weights * (logits[top] - logdenom)))
    return np.mean(losses) if losses else 0


def test_soft_loss_matches_independent_formula_and_excludes_same_patient():
    rng = np.random.default_rng(11)
    z = rng.normal(size=(5, 3))
    y = np.array([0, 1, 1, 0, 1])
    ef, wall = np.array([35, 45, 55, 65, 70]), np.array([9, 10, 12, 14, 15])
    patients = np.array([0, 0, 1, 2, 3])
    mean, std = np.array([50, 11]), np.array([10, 2])
    expected = numpy_soft_reference(z, y, ef, wall, patients, mean, std, .3, 2)
    result = phenotype_soft_loss(torch.tensor(z), y, ef, wall, patients, [True]*5, mean, std, temperature=.3, top_k=2)
    assert result.item() == pytest.approx(expected, rel=1e-10)


def test_soft_missing_rows_get_no_gradient_and_degenerate_distance_is_finite():
    z = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [float("nan"), float("nan")]], requires_grad=True)
    loss = phenotype_soft_loss(z, [0, 1, 0, 0], [60, 60, 60, np.nan], [10]*4,
                               [0, 1, 2, 3], [True, True, True, False], [60, 10], [1, 1])
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(z.grad).all()
    assert torch.equal(z.grad[3], torch.zeros(2))


def test_soft_all_same_patient_is_graph_connected_zero():
    z = torch.randn(3, 4, requires_grad=True)
    loss = phenotype_soft_loss(z, [0, 1, 0], [40, 50, 60], [10]*3,
                               ["same"]*3, [True]*3, [50, 10], [10, 1])
    assert loss.item() == 0
    loss.backward()
    assert torch.equal(z.grad, torch.zeros_like(z))


def test_bad_standardization_is_rejected():
    with pytest.raises(ValueError, match="standard deviations"):
        phenotype_soft_loss(torch.ones(2, 2), [0, 1], [50, 60], [10, 11], [0, 1],
                            [True, True], [55, 10.5], [0, 1])
