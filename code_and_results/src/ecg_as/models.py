

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F


class LinearAS(nn.Module):


    def __init__(self, input_dim: int):
        super().__init__()
        if input_dim < 1:
            raise ValueError("input_dim must be positive")
        self.input_dim = input_dim
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x).squeeze(-1)


class ResidualAS(nn.Module):






    def __init__(self, base: LinearAS, hidden_dim: int = 128,
                 projection_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        if not isinstance(base, LinearAS):
            raise TypeError("base must be a fitted LinearAS")
        if hidden_dim < 1 or projection_dim < 1:
            raise ValueError("hidden_dim and projection_dim must be positive")
        self.input_dim = base.input_dim
        self.base = deepcopy(base).requires_grad_(False).eval()
        self.projector = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, projection_dim),
        )
        self.residual_head = nn.Linear(projection_dim, 1)
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base.eval()
        return self

    def project(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.projector(x), p=2, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            baseline = self.base(x)
        return baseline + self.residual_head(self.project(x)).squeeze(-1)
