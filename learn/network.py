"""Training-only torch implementation, kept out of the deployment path."""
from __future__ import annotations

import os
import sys

from .fusion import CHANNELS, CONTEXT, FEATURES, HIDDEN, ROOT, load_model

for key in ("TORCH_HOME", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR",
            "TORCH_EXTENSIONS_DIR", "XDG_CACHE_HOME"):
    os.environ[key] = str(ROOT / ".local/phase5" / key.lower())
sys.path.insert(0, str(ROOT / ".local/torch-cpu"))
import torch
from torch import nn


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = nn.Conv2d(2, CONTEXT, 3, padding=1, bias=False)
        self.mix = nn.Conv2d(CHANNELS+CONTEXT, HIDDEN, 1)
        self.out = nn.Conv2d(HIDDEN, 1, 1, bias=False)
        self.skip = nn.Conv2d(CHANNELS, 1, 1, bias=False)
        with torch.no_grad():
            self.skip.weight.zero_()
            self.skip.weight[0, 0] = -1.6
            self.out.weight.mul_(.1)

    def forward(self, x):
        context = self.context(x[:, 2:4])
        h = torch.tanh(self.mix(torch.cat((x, context), dim=1)))
        return self.skip(x) + self.out(h)

    def fuse(self, x, precision, values, ref, tau=1.):
        """Each element in a batch is a single Bayer phase of one stack."""
        batch, n, _, h, w = x.shape
        score = self(x.flatten(0, 1)).reshape(batch, n, h, w)
        score = torch.where(precision[:, ref:ref+1] > 0., score, 0.)
        weights = torch.exp((score/tau).clamp(-24., 12.))*precision
        total = weights.sum(1, keepdim=True)
        weights = weights / torch.where(total > 0., total, 1.)
        image = (weights*values).sum(1)
        return torch.where(total[:, 0] > 0., image, values[:, ref]), weights

    def export(self):
        state = {k: t.detach().cpu().tolist() for k, t in self.state_dict().items()}
        payload = dict(format="nightburst-e8-v1", features=list(FEATURES), state=state)
        load_model(payload)
        return payload


def objective(pred, truth, variance, valid):
    """Robust loss in units of reference sensor noise, ignoring the 1-site halo."""
    err2 = (pred-truth).square()/(variance+1.e-6)
    cost = torch.sqrt(1.+err2) - 1. + .05*err2
    centre = (..., slice(1, -1), slice(1, -1))
    return cost[centre][valid[centre]].mean()
