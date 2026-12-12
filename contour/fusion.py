"""R2. Neighbours guide likelihoods, but every output is a temporal convex combination."""
from __future__ import annotations

from operator import index

import cv2
import numpy as np

from nightburst.fusion import EPS, VAR_FLOOR


def _anchor(ref, variance, good):
    """Bound the influence of different surfaces in the same Bayer phase."""
    height, width = ref.shape[:2]
    scale = 1. / (2.8 * np.sqrt(variance + EPS))
    delta = np.zeros_like(ref)
    support = np.ones_like(ref)
    # Slices exclude out-of-range positions. No duplicated border observations.
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if (dx == 0 and dy == 0) or abs(dx) >= width or abs(dy) >= height:
                continue
            dst = (slice(max(0,-dy),min(height,height-dy)),slice(max(0,-dx),min(width,width-dx)))
            src = (slice(max(0,dy),min(height,height+dy)),slice(max(0,dx),min(width,width+dx)))
            diff = ref[src] - ref[dst]
            norm = np.minimum(np.abs(diff)*scale[dst], 1.e6)
            weight = np.divide(good[src], 1. + np.square(np.square(norm)), dtype=np.float32)
            support[dst] += weight
            delta[dst] += weight * diff
    return ref + delta / support


def _guard(z, matched):
    """Local incoherence in a masked eight-neighbour ring excluding the centre."""
    def other(a):
        return cv2.boxFilter(a, -1, (3,3), normalize=False,
                             borderType=cv2.BORDER_CONSTANT) - a
    energy = other(np.square(np.minimum(z,4.)))
    count = other(matched.astype(np.float32))
    disagreement = np.maximum(energy / np.maximum(count,1.) - 1.2, 0.)
    return 1. + .05 * disagreement * disagreement


def _observation(value, variance, valid):
    numeric = np.isfinite(value) & np.isfinite(variance) & (variance >= 0.)
    if numeric.all():
        return value, variance, valid.copy()
    # A clipped or otherwise unusable reference can still have a finite display value.
    return (np.where(np.isfinite(value),value,0.),
            np.where(numeric,variance,0.), valid & numeric)


def fuse(aligned, ref, tau=1., indices=None, *, guided=True, protect=True):
    """Compute E7-compatible image, weights, z, N_eff and masks for selected frames.

    The returned z is the reference-relative diagnostic shared with E7, not the
    guided residual. At an invalid reference the gate is bypassed. At a clipped
    reference every weight is zero. Input views may be shared or read-only.
    Disable guided or protect individually only for development ablations.
    """
    values = np.asarray(aligned["values"], np.float32)
    variance = np.asarray(aligned["variance"], np.float32)
    valid = np.asarray(aligned["valid"], bool)
    if (values.ndim != 4 or values.shape[-1] != 4 or min(values.shape) < 1
            or variance.shape != values.shape or valid.shape != values.shape):
        raise ValueError("Expected matching nonempty N x H x W x 4 observations")
    if not np.isfinite(tau) or not 1.e-6 <= tau <= 1.e6:
        raise ValueError("Invalid gate width")
    n = len(values)
    ref = index(ref)
    chosen = tuple(range(n)) if indices is None else tuple(index(i) for i in indices)
    if (ref not in chosen or len(set(chosen)) != len(chosen)
            or min(chosen) < 0 or max(chosen) >= n):
        raise ValueError("Select distinct valid frame indices including the reference")
    confidence = aligned.get("consistency")
    if confidence is not None:
        confidence = np.asarray(confidence, np.float32)
        if confidence.shape != values.shape[:3]:
            raise ValueError("Invalid confidence geometry")
    r, vr, good = _observation(values[ref],variance[ref],valid[ref])
    saturation = aligned.get("saturated")
    if saturation is not None:
        if np.shape(saturation) != values.shape:
            raise ValueError("Invalid saturation geometry")
        clipped = np.asarray(saturation[ref],bool)
        good &= ~clipped
    else:
        clipped = np.zeros_like(good)
    invalid = ~good
    z = np.zeros_like(values)
    weights = np.zeros_like(values)
    numerator = np.zeros_like(r)
    total = np.zeros_like(r)
    sum_sq = np.zeros_like(r)
    auxiliary = np.zeros_like(good)
    anchor = _anchor(r,vr,good) if guided else r
    scale = 1. / float(tau)**2
    # Process one frame at a time. No per-pixel temporal sort, no second solution
    # for the entire image when just a single reference site is invalid.
    for i in sorted(chosen):
        if i == ref:
            u, vi, ok = r, vr, good
        else:
            u, vi, ok = _observation(values[i],variance[i],valid[i])
        noise = vi + vr + EPS
        if i != ref:
            matched = good & ok
            np.divide(np.abs(u-r),np.sqrt(noise),out=z[i],where=matched)
        d2 = np.minimum(np.square(u-anchor) / noise * scale, 1.e15)
        penalty = 1. + d2 * (.4 + (1./1.6**4)*d2)
        if i != ref:
            if protect:
                penalty *= _guard(z[i],matched)
            penalty[invalid] = 1.
            ok &= ~clipped
        w = weights[i]
        np.divide(ok, np.maximum(vi,VAR_FLOOR), out=w)
        w /= penalty
        if i != ref:
            if confidence is not None:
                c = confidence[i]
                if not np.isfinite(c).all():
                    c = np.where(np.isfinite(c),c,0.)
                w *= np.clip(c,0.,1.)[...,None]
            auxiliary |= w > 0
        numerator += u*w
        total += w
        sum_sq += w*w
    fallback = good & ~auxiliary
    supported = total > 0
    image = np.divide(numerator,total,out=r.copy(),where=supported & ~fallback)
    for i in chosen:
        np.divide(weights[i],total,out=weights[i],where=supported)
    neff = np.divide(total*total,sum_sq,out=np.zeros_like(total),where=sum_sq>0.)
    # With tiny tau even the reference can be far from the guided anchor.
    # Squaring unnormalised weights may underflow while their ratios remain valid.
    tiny = supported & (sum_sq < 1.e-30)
    if tiny.any():
        unit = weights[:,tiny].astype(np.float64)
        neff[tiny] = 1. / np.square(unit).sum(axis=0)
    np.clip(neff,0.,len(chosen),out=neff)
    return dict(image=image,weights=weights,z=z,neff=neff,invalid=invalid,fallback=fallback)
