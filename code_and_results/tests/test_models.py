import torch
from torch.nn import functional as F

from ecg_as.models import LinearAS, ResidualAS


def test_residual_initial_identity_and_normalized_projection():
    torch.manual_seed(2)
    base = LinearAS(5)
    residual = ResidualAS(base)
    x = torch.randn(7, 5)
    residual.train()
    assert not residual.base.training
    assert residual.projector.training
    assert torch.equal(base(x), residual(x))
    assert torch.allclose(residual.project(x).norm(dim=1), torch.ones(7), atol=1e-6)
    assert all(not p.requires_grad for p in residual.base.parameters())
    old_weights = residual.base.linear.weight.clone()
    with torch.no_grad():
        base.linear.weight.add_(1)
    assert torch.equal(old_weights, residual.base.linear.weight)


def test_ordinary_supervision_updates_correction_but_not_frozen_base():
    torch.manual_seed(3)
    model = ResidualAS(LinearAS(3), hidden_dim=8, projection_dim=4, dropout=0)
    before = {k: v.clone() for k, v in model.base.state_dict().items()}
    x, y = torch.randn(6, 3), torch.tensor([1., 1., 1., 1., 0., 1.])
    optimizer = torch.optim.SGD(model.parameters(), lr=.2)
    loss = F.binary_cross_entropy_with_logits(model(x), y)
    loss.backward()
    assert all(p.grad is None for p in model.base.parameters())
    assert model.residual_head.weight.grad.abs().sum() > 0
    optimizer.step()
    assert not torch.equal(model(x), model.base(x))
    assert all(torch.equal(before[k], v) for k, v in model.base.state_dict().items())


def test_linear_head_learns_known_separable_synthetic_problem():
    torch.manual_seed(4)
    model = LinearAS(2)
    x = torch.tensor([[-2., -1.], [-1., -2.], [1., 2.], [2., 1.]])
    y = torch.tensor([0., 0., 1., 1.])
    optimizer = torch.optim.SGD(model.parameters(), lr=.2)
    initial = F.binary_cross_entropy_with_logits(model(x), y).item()
    for _ in range(30):
        optimizer.zero_grad()
        F.binary_cross_entropy_with_logits(model(x), y).backward()
        optimizer.step()
    assert F.binary_cross_entropy_with_logits(model(x), y).item() < initial / 4
    assert torch.equal(model(x) > 0, y.bool())
