
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

GROUPS, EPS_GN, EPS_PROJ = 8, 1e-5, 1e-8


def init_seed(seed: int, component: str) -> int:

    tag = {"backbone": 1, "projector": 2, "aux_head": 3}[component]
    return int(np.random.SeedSequence([int(seed), 911, tag]).generate_state(1)[0])


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv1d(cin, cout, 7, stride=stride, padding=3, bias=False)
        self.norm1 = nn.GroupNorm(GROUPS, cout, eps=EPS_GN, affine=True)
        self.conv2 = nn.Conv1d(cout, cout, 7, stride=1, padding=3, bias=False)
        self.norm2 = nn.GroupNorm(GROUPS, cout, eps=EPS_GN, affine=True)
        self.skip = None
        if stride != 1 or cin != cout:
            self.skip = nn.Sequential(nn.Conv1d(cin, cout, 1, stride=stride, bias=False),
                                      nn.GroupNorm(GROUPS, cout, eps=EPS_GN, affine=True))

    def forward(self, x):
        out = F.gelu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return F.gelu(out + (x if self.skip is None else self.skip(x)))


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(12, 64, 15, stride=2, padding=7, bias=False),
                                  nn.GroupNorm(GROUPS, 64, eps=EPS_GN, affine=True), nn.GELU())
        widths, layers, cin = (64, 128, 128, 256), [], 64
        for stage, width in enumerate(widths):
            for block in range(2):
                stride = 2 if (stage > 0 and block == 0) else 1
                layers.append(Block(cin, width, stride))
                cin = width
        self.blocks = nn.Sequential(*layers)

    def forward(self, x):
        if x.ndim != 3 or x.shape[1] != 12:
            raise ValueError(f"expected [B,12,T] waveform, got {tuple(x.shape)}")
        return self.blocks(self.stem(x)).mean(dim=-1)


class OMINet(nn.Module):


    def __init__(self, seed: int, projector: bool = False, aux_head: bool = False):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(init_seed(seed, "backbone"))
            self.backbone = Backbone()
            self.head = nn.Linear(256, 1)
        self.projector = self.aux = None
        if projector:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(init_seed(seed, "projector"))
                self.projector = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 64))
        if aux_head:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(init_seed(seed, "aux_head"))
                self.aux = nn.Linear(256, 1)

    def features(self, x):
        return self.backbone(x)

    def logit(self, h):
        return self.head(h).squeeze(-1)

    def project(self, h):
        return F.normalize(self.projector(h), p=2, dim=-1, eps=EPS_PROJ)

    def forward(self, x):

        return self.logit(self.features(x))


def parameter_count(model):
    return int(sum(p.numel() for p in model.parameters()))
