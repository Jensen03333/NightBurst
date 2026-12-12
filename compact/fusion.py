"""E8F. A two-output linear layer on local texture and residual agreement.

The fixed intercept preserves R2 at the flat/consistent corner. Other corners
are positive and bounded, so a learned multiplier cannot reverse a precision.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from contour.fusion import _guard, _observation
from learn.fusion import Observations, ROOT
from nightburst.fusion import EPS, VAR_FLOOR

MODEL = ROOT/"models/e8f.json"
CONFIG = ROOT/"configs/compact.json"
FORMAT = "nightburst-e8f-v1"
FEATURES = ["texture", "disagreement", "both"]
HEADS = ["residual_scale", "rejection"]
BOUND = 4.


def pack_model(corners):
    return dict(format=FORMAT,features=FEATURES,heads=HEADS,corners=corners)


def load_model(model=None):
    if model is None or isinstance(model, (str, Path)):
        model = json.loads((MODEL if model is None else Path(model)).read_bytes())
    if (not isinstance(model,dict) or model.get("format") != FORMAT
            or model.get("features") != FEATURES or model.get("heads") != HEADS):
        raise ValueError("Incompatible E8F checkpoint")
    corners = np.asarray(model.get("corners"),dtype=np.float32)
    if (corners.shape != (2,3) or not np.isfinite(corners).all()
            or np.min(corners) < 1./BOUND or np.max(corners) > BOUND):
        raise ValueError("Expected six bounded E8F coefficients")
    return corners


def texture(r, variance, good):
    """Excess same-CFA variance. Invalid and out-of-bounds sites are excluded."""
    def box(x):
        return cv2.boxFilter(x,-1,(3,3),normalize=False,borderType=cv2.BORDER_CONSTANT)
    n = box(good.astype(np.float32))
    v = box(variance*good)
    u = r*good
    energy = np.maximum(box(u*u)-box(u)**2/np.maximum(n,1.), 0.)
    ratio = energy/np.maximum(v, EPS)
    activity = np.clip((ratio-2.5)*.125, 0., 1.)
    activity[(n < 3.) | ~good] = 0.
    return activity


def features(obs, i):
    """Shared noisy features for fitting and inference, with E7 diagnostic z."""
    u, vi, ok = _observation(obs.values[i], obs.var[i], obs.valid[i])
    ok &= ~obs.clipped
    noise = vi+obs.vr+EPS
    z = np.zeros_like(u)
    precision = np.divide(ok,np.maximum(vi,VAR_FLOOR),dtype=np.float32)
    d2 = np.minimum(np.square(u-obs.anchor)/noise, 1.e15)
    if i == obs.ref:
        return u, precision, d2, np.zeros_like(u), z
    if obs.conf is not None:
        confidence = obs.conf[i]
        if not np.isfinite(confidence).all():
            confidence = np.where(np.isfinite(confidence),confidence,0.)
        precision *= np.clip(confidence,0.,1.)[...,None]
    valid = obs.good & ok
    np.divide(np.abs(u-obs.r), np.sqrt(noise), out=z, where=valid)
    guard = _guard(z,valid)
    guard[~obs.good] = 1.
    d2[~obs.good] = 0.
    precision /= guard
    disagreement = 1.-1./guard
    return u, precision, d2, disagreement, z


def _bases(activity, corners):
    # Bilinear interpolation as two affine functions of disagreement. Compute
    # the shared texture terms once per burst, not once per frame.
    terms = []
    for textured, mismatch, both in corners:
        low = 1. + (textured-1.)*activity
        high = mismatch + (both-mismatch)*activity
        terms.append((low, high-low))
    return terms


class Prepared:
    """Cache only quantities independent of tau for a single registered burst."""
    def __init__(self, geom, ref, indices=None, model=None):
        obs = Observations(geom,ref,indices)
        self.r, self.good, self.ref = obs.r, obs.good, obs.ref
        self.z = np.zeros_like(obs.values)
        self.frames = {}
        self.activity = texture(obs.r,obs.vr,obs.good)
        (a,b),(c,d) = _bases(self.activity,load_model(model))
        for i in obs.indices:
            u, precision, d2, disagreement, z = features(obs,i)
            if i != self.ref:
                d2 *= a + b*disagreement
                precision /= c + d*disagreement
            self.frames[i] = u,precision,d2
            self.z[i] = z

    def result(self,tau=1.):
        if not np.isfinite(tau) or not 1.e-6 <= tau <= 1.e6:
            raise ValueError("Invalid gate width")
        scale = 1./float(tau)**2
        weights = np.zeros_like(self.z)
        total, numerator = np.zeros_like(self.r),np.zeros_like(self.r)
        auxiliary = np.zeros_like(self.good)
        for i,(u,precision,energy) in self.frames.items():
            d2 = np.minimum(energy*scale,1.e15)
            penalty = 1.+d2*(.4+(1./1.6**4)*d2)
            w = weights[i]
            np.divide(precision,penalty,out=w)
            total += w
            numerator += w*u
            if i != self.ref:
                auxiliary |= w > 0.
        supported = total > 0.
        fallback = self.good & ~auxiliary
        image = np.divide(numerator,total,out=self.r.copy(),where=supported & ~fallback)
        sq = np.zeros_like(total)
        for i in self.frames:
            w = weights[i]
            np.divide(w,total,out=w,where=supported)
            sq += w*w
        neff = np.divide(1.,sq,out=np.zeros_like(sq),where=sq>0.)
        np.clip(neff,0.,len(self.frames),out=neff)
        return dict(image=image,weights=weights,neff=neff,z=self.z,invalid=~self.good,fallback=fallback)


def fuse(geom,ref,tau=1.,indices=None,model=None):
    return Prepared(geom,ref,indices,model).result(tau)
