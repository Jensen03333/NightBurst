"""Temporal robust-centre experiment on the E7 projection, with no access to truth.

All gates operate independently on each packed Bayer plane. The patch statistic
sees only spatial neighbours in that same plane, never a neighbour's intensity
as a substitute for the sample being fused.
"""
from __future__ import annotations

from operator import index

import cv2
import numpy as np

from nightburst.fusion import EPS, VAR_FLOOR, fuse as baseline

CANDIDATES = ("CTR", "GUARD", "R1")


def _ring(square, good):
    """Masked mean of the *other* same-colour samples in a 3 x 3 neighbourhood."""
    def ring_sum(x):
        return cv2.boxFilter(x, -1, (3, 3), normalize=False,
                             borderType=cv2.BORDER_CONSTANT) - x
    total = ring_sum(np.where(good, np.minimum(square, 16), np.float32(0)))
    count = ring_sum(good.astype(np.float32))
    return np.divide(np.maximum(total, 0), count, out=np.zeros_like(total), where=count > 0)


def _centre(u, eligible):
    """Median of the available samples, averaging the two middle ranks on even counts."""
    ordered = np.sort(np.where(eligible, u, np.float32(np.inf)), axis=0)
    count = eligible.sum(axis=0, dtype=np.int32)
    # Empty sites may occur for invalid references. They are handled by E7.
    ordered[0] = np.where(count == 0, 0, ordered[0])
    def take(idx):
        return np.take_along_axis(ordered, idx[None], axis=0)[0]
    return .5 * take(np.maximum(count-1, 0)//2) + .5 * take(count//2)


def _ramp(x, start, stop):
    return np.clip((stop-x)/(stop-start), 0., 1.)


class Prepared:
    """Compute tau-independent information once, only for the enabled observations."""

    def __init__(self, aligned, ref, indices=None):
        self.ref = index(ref)
        self.aligned = aligned
        source = np.asarray(aligned["values"], np.float32)
        var = np.asarray(aligned["variance"], np.float32)
        valid = np.asarray(aligned["valid"], bool)
        if (source.shape != var.shape or valid.shape != var.shape or source.ndim != 4
                or source.shape[-1] != 4 or min(source.shape) < 1):
            raise ValueError("Expected N x h x w x 4 observations, variance and validity")
        n, h, w, _ = source.shape
        chosen = tuple(range(n)) if indices is None else tuple(index(i) for i in indices)
        if self.ref not in chosen or len(set(chosen)) != len(chosen) or not all(0 <= i < n for i in chosen):
            raise ValueError("The selected indices must be distinct, in range and include ref")
        self.chosen = tuple(sorted(chosen))
        self.r = self.chosen.index(self.ref)
        self.n = n
        idx = list(self.chosen)
        u, v = source[idx], var[idx]
        ok = valid[idx] & np.isfinite(u) & np.isfinite(v) & (v >= 0)
        u[~ok] = 0.
        v[~ok] = 0.
        saturation = aligned.get("saturated")
        if saturation is not None:
            if np.shape(saturation) != source.shape:
                raise ValueError("Invalid saturation shape")
            ok[self.r] &= ~np.asarray(saturation[self.ref], bool)
        confidence = aligned.get("consistency")
        if confidence is None:
            c = np.ones((len(idx), h, w), np.float32)
        else:
            if np.shape(confidence) != (n, h, w):
                raise ValueError("Invalid consistency shape")
            c = np.asarray(confidence, np.float32)[idx]
            c[~np.isfinite(c)] = 0.
            np.clip(c, 0., 1., out=c)
        c[self.r] = 1.
        c = c[..., None]
        self.u, self.good = u, ok[self.r]
        self.precision = ok * c / np.maximum(v, VAR_FLOOR)
        eligible = ok & (c >= .25)
        centre = _centre(u, eligible)
        self.centre = centre
        scale = np.sqrt(v + v[self.r] + EPS)
        self.z = np.divide(abs(u-u[self.r]), scale, out=np.zeros_like(v),
                           where=ok & self.good)
        self.zm = np.divide(abs(u-centre), scale, out=np.zeros_like(v), where=ok)
        # A noisy single reference site can be atypical while its neighbours agree.
        # A coherent change of content usually also affects the surrounding ring.
        nearby = eligible & (self.zm <= 2.)
        nearby[self.r] = False
        supports = nearby.sum(axis=0, dtype=np.int32)
        change = abs(centre-u[self.r]) / np.sqrt(v[self.r]+EPS)
        disagreement = _ring(np.square(np.minimum(change, 4.)), self.good & (supports >= 1))
        strength = np.clip((supports.astype(np.float32)-1.)/2., 0., 1.)
        self.alpha = (strength * _ramp(disagreement, 1.8, 4.5)
                      * _ramp(change, 2.75, 4.25) * self.good)
        self.guard = np.ones_like(u)
        for i in range(len(idx)):
            if i == self.r:
                continue
            z = np.minimum(self.z[i], 100.)
            ring = _ring(z*z, ok[i] & self.good)
            local = np.maximum(0., ring-1.6)/2.5
            self.guard[i] = 1./np.sqrt((1.+local*local) * (1.+(z/4.)**4))

    def _expand(self, field):
        if len(self.chosen) == self.n:
            return field
        full = np.zeros((self.n, *field.shape[1:]), np.float32)
        full[list(self.chosen)] = field
        return full

    def result(self, method="R1", tau=1.):
        if method not in CANDIDATES:
            raise ValueError("Unknown refinement method")
        if not np.isfinite(tau) or not 1e-6 <= tau <= 1e6:
            raise ValueError("Threshold must be finite and positive")
        tau = float(tau)
        if method == "CTR":
            alpha = self.good.astype(np.float32)
        elif method == "GUARD":
            alpha = np.zeros_like(self.alpha)
        else:
            alpha = self.alpha
        direct = 1./(1.+(self.z/tau)**2)
        if method != "GUARD":
            centred = 1./(1.+(self.zm/tau)**2)
            direct = (1.-alpha)*direct + alpha*centred
        weights = direct * self.precision
        if method != "CTR":
            weights *= self.guard
        total = weights.sum(axis=0)
        np.divide(weights, total, out=weights, where=total > 0)
        image = (weights*self.u).sum(axis=0)
        has_aux = np.zeros_like(self.good)
        for i, w in enumerate(weights):
            if i != self.r:
                has_aux |= w > 0
        fallback = self.good & ~has_aux
        image[fallback] = self.u[self.r][fallback]
        invalid = ~self.good
        # Saturated and bad reference sites follow the frozen baseline policy exactly.
        if invalid.any():
            base = baseline(self.aligned, self.ref, "E7", tau, self.chosen)
            weights[:, invalid] = base["weights"][list(self.chosen)][:, invalid]
            image[invalid] = base["image"][invalid]
        sq = (weights*weights).sum(axis=0)
        neff = np.divide(1., sq, out=np.zeros_like(total), where=sq > 0)
        np.clip(neff, 0, len(self.chosen), out=neff)
        if invalid.any():
            neff[invalid] = base["neff"][invalid]
        return dict(image=image, weights=self._expand(weights), z=self._expand(self.z),
                    neff=neff, invalid=invalid, fallback=fallback, blend=alpha,
                    centre=self.centre, centre_z=self._expand(self.zm))


def fuse(aligned, ref, method="R1", tau=1.0, indices=None):
    """Evaluate a variant with an E7-compatible return schema."""
    if method == "E7":
        return baseline(aligned, ref, method, tau, indices)
    return Prepared(aligned, ref, indices).result(method, tau)
