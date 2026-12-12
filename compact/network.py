"""Training-only 3-input, 2-output layer with an identity initialisation."""
from __future__ import annotations

from math import log
from learn.network import torch
from .fusion import BOUND, pack_model


class Gate(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.raw = torch.nn.Parameter(torch.zeros((2,3)))

    def corners(self):
        return torch.exp(log(BOUND)*torch.tanh(self.raw))

    def forward(self,x,tau=1.):
        u, precision, energy = x[...,0], x[...,1], x[...,2]
        corrections = 1.+torch.nn.functional.linear(x[...,3:],self.corners()-1.)
        d2 = (energy*corrections[...,0]/tau**2).clamp(max=1.e15)
        weights = precision/corrections[...,1]/(1.+d2*(.4+(1./1.6**4)*d2))
        total = weights.sum(1,keepdim=True)
        weights = weights/torch.where(total>0.,total,1.)
        return (weights*u).sum(1),weights

    def export(self):
        return pack_model(self.corners().detach().tolist())


def objective(pred,target,variance,stability):
    """Supervise each fused RAW and limit variation between independent repeats."""
    err2 = (pred-target[:,None]).square()/(variance+1.e-6)
    term = (pred[:,0]-pred[:,1]).square()/(variance.sum(1)+2.e-6)
    return (torch.sqrt(1.+err2)-1.+.05*err2).mean() + stability*term.mean()
