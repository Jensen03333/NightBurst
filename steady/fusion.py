"""E8G: regularise relative precision only where E8F detects structure or disagreement.

Use the same registered values, residuals, reference, frozen E8F coefficients
and final convex normalisation. No scene metadata or clean image is required.
"""
from __future__ import annotations

import numpy as np

from compact import fusion as base
from nightburst.fusion import VAR_FLOOR

# The crossover and cap were chosen on old development images. Alternatives
# are exposed only for the development ablation, never selected per image.
PIVOT = 2.5
OFFSET = .5
CAP = 3.
VARIANTS = {"off": None, "low": 2., "main": PIVOT, "high": 3.}


def correction(precision, ref_var, activity, disagreement, pivot=PIVOT):
    """Recover the pre-guard precision ratio and compress its dynamic range.

    The base precision already includes projection confidence and 1/guard.
    Since q=1-1/guard, dividing by (1-q) removes the guard exactly once.
    This is only for the ratio. Guard and confidence remain in the fusion.
    """
    relative = precision * ref_var / np.maximum(1.-disagreement, 1.e-6)
    active = activity + (1.-activity)*disagreement
    gain = np.minimum((OFFSET+pivot)/(OFFSET+relative), CAP)
    # Keep a tiny positive ratio positive even when the activity reaches one.
    gain = (1.-active) + active*gain
    return relative, active, gain


class Prepared(base.Prepared):
    """Keep the E8F residual calculation and final sum independent of the new rule."""

    def __init__(self, geom, ref, indices=None, *, variant="main", diagnostics=False):
        if variant not in VARIANTS:
            raise ValueError("Unknown E8G variant")
        pivot = VARIANTS[variant]
        obs = base.Observations(geom, ref, indices)
        self.r, self.good, self.ref = obs.r, obs.good, obs.ref
        self.z = np.zeros_like(obs.values)
        self.frames, self.factors = {}, {}
        self.activity = base.texture(obs.r, obs.vr, obs.good)
        (a,b),(c,d) = base._bases(self.activity, base.load_model())
        ref_var = np.maximum(obs.vr, VAR_FLOOR)
        for i in obs.indices:
            u, precision, d2, q, z = base.features(obs,i)
            if i != self.ref:
                factors = None if pivot is None else correction(precision, ref_var, self.activity, q, pivot)
                d2 *= a + b*q
                precision /= c + d*q
                if factors is not None:
                    precision *= factors[2]
                    if diagnostics:
                        self.factors[i] = factors
            self.frames[i] = u,precision,d2
            self.z[i] = z


def fuse(geom, ref, tau=1., indices=None, *, variant="main"):
    return Prepared(geom,ref,indices,variant=variant).result(tau)
