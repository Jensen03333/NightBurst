"""E8 inference. One shared, same-colour network, no torch dependency."""
from __future__ import annotations

import json
from operator import index
from pathlib import Path

import cv2
import numpy as np

from contour.fusion import _anchor, _observation
from nightburst.fusion import EPS, VAR_FLOOR

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/e8.json"
FEATURES = ("guided_log_energy", "log_energy", "guided_energy", "energy",
            "reference_detail", "signed_residual", "log_variance_ratio",
            "inconsistency", "reference")
CHANNELS, CONTEXT, HIDDEN = len(FEATURES), 3, 12
SHAPES = {"context.weight": (CONTEXT, 2, 3, 3),
          "mix.weight": (HIDDEN, CHANNELS+CONTEXT, 1, 1), "mix.bias": (HIDDEN,),
          "out.weight": (1, HIDDEN, 1, 1), "skip.weight": (1, CHANNELS, 1, 1)}


def load_model(model=None):
    """Read a small tensor-only JSON file. Never execute serialized Python."""
    if model is None or isinstance(model, (str, Path)):
        model = json.loads(Path(MODEL if model is None else model).read_text(encoding="utf8"))
    if (model.get("format") != "nightburst-e8-v1" or model.get("features") != list(FEATURES)
            or set(model.get("state", {})) != set(SHAPES)):
        raise ValueError("Incompatible E8 model")
    state = {}
    for key, shape in SHAPES.items():
        x = np.asarray(model["state"][key], dtype=np.float32)
        if x.shape != shape or not np.isfinite(x).all() or (abs(x) > 100).any():
            raise ValueError(f"Bad E8 parameter {key}")
        state[key] = x
    return state


class Observations:
    """Only the registered, noisy input reaches this class. No scene metadata."""

    def __init__(self, geom, ref, indices=None):
        values = np.asarray(geom["values"], np.float32)
        var = np.asarray(geom["variance"], np.float32)
        valid = np.asarray(geom["valid"], bool)
        if (values.ndim != 4 or min(values.shape) < 1 or values.shape[-1] != 4
                or values.shape != var.shape or values.shape != valid.shape):
            raise ValueError("Expected matching N x H x W x 4 arrays")
        self.values, self.var, self.valid = values, var, valid
        self.ref = ref = index(ref)
        n = len(values)
        self.indices = tuple(range(n)) if indices is None else tuple(sorted(map(index, indices)))
        if (ref not in self.indices or len(set(self.indices)) != len(self.indices)
                or self.indices[0] < 0 or self.indices[-1] >= n):
            raise ValueError("Expected distinct frame indices including the reference")
        self.conf = geom.get("consistency")
        if self.conf is not None:
            self.conf = np.asarray(self.conf, np.float32)
            if self.conf.shape != values.shape[:3]:
                raise ValueError("Bad confidence shape")
        self.r, self.vr, self.good = _observation(values[ref], var[ref], valid[ref])
        sat = geom.get("saturated")
        if sat is not None and np.shape(sat) != values.shape:
            raise ValueError("Bad saturation shape")
        self.clipped = np.zeros_like(self.good) if sat is None else np.asarray(sat[ref], bool)
        self.good &= ~self.clipped
        self.anchor = _anchor(self.r, self.vr, self.good)
        self.detail = np.clip((self.r-self.anchor)/np.sqrt(self.vr + EPS), -4., 4.) / 2.

    def frame(self, i):
        ref = i == self.ref
        u, vi, ok = _observation(self.values[i], self.var[i], self.valid[i])
        ok &= ~self.clipped
        if ref or self.conf is None:
            confidence = np.ones_like(u)
        else:
            c = np.nan_to_num(self.conf[i], nan=0., posinf=0., neginf=0.)
            confidence = np.broadcast_to(np.clip(c, 0., 1.)[..., None], u.shape)
        precision = confidence * ok / np.maximum(vi, VAR_FLOOR)
        mask = ok & self.good
        scale = np.sqrt(vi + self.vr + EPS)
        diff = np.divide(u-self.r, scale, out=np.zeros_like(u), where=mask)
        energy = np.minimum(np.abs(diff), 1.e4)**2
        guided = np.minimum(np.abs(u-self.anchor)/scale, 1.e4)**2
        features = np.stack((
            np.log1p(.5*guided), np.log1p(.5*energy),
            np.minimum(guided, 16.) / 8., np.minimum(energy, 16.) / 8.,
            self.detail, np.clip(diff, -4., 4.) / 2.,
            np.clip(np.log((self.vr+VAR_FLOOR)/(vi+VAR_FLOOR)), -4., 4.) / 2.,
            1.-confidence, np.full_like(u, float(ref))), axis=-1)
        features[~mask | (confidence == 0)] = 0.
        return u, precision, np.abs(diff), features


def predict(x, state):
    """x is H x W x 4 x C. Spatial filtering never mixes CFA phases."""
    h, w, phases, channels = x.shape
    context = np.empty((h, w, phases, CONTEXT), np.float32)
    for k, kernels in enumerate(state["context.weight"]):
        context[..., k] = sum(cv2.filter2D(x[..., j+2], -1, kernel,
                                          borderType=cv2.BORDER_CONSTANT)
                              for j, kernel in enumerate(kernels))
    features = np.concatenate((x, context), axis=-1).reshape(h, w*phases, -1)
    matrix = np.column_stack((state["mix.weight"][:, :, 0, 0], state["mix.bias"]))
    hidden = cv2.transform(features, matrix)
    np.tanh(hidden, out=hidden)
    direct = cv2.transform(x.reshape(h, w*phases, channels), state["skip.weight"][:, :, 0, 0])
    score = cv2.transform(hidden, state["out.weight"][:, :, 0, 0])
    return (direct + score).reshape(h, w, phases)


class Prepared:
    """Run the network once, then vary temperature without redoing inference."""

    def __init__(self, geom, ref, indices=None, model=None):
        obs = Observations(geom, ref, indices)
        state = load_model(model)
        self.ref, self.indices = obs.ref, obs.indices
        self.r, self.good = obs.r, obs.good
        self.z = np.zeros_like(obs.values)
        self.frames = {}
        for i in self.indices:
            u, precision, z, x = obs.frame(i)
            logits = predict(x, state)
            # No reference means no residual gate, just valid auxiliary precision.
            logits[~obs.good] = 0.
            self.z[i] = z
            self.frames[i] = u, precision, logits

    def result(self, tau=1.):
        if not np.isfinite(tau) or not 1.e-6 <= tau <= 1.e6:
            raise ValueError("Invalid temperature")
        weights = np.zeros_like(self.z)
        auxiliary = np.zeros_like(self.good)
        total = np.zeros_like(self.r)
        for i, (_, precision, logits) in self.frames.items():
            w = weights[i]
            np.exp(np.clip(logits/float(tau), -24., 12.), out=w)
            w *= precision
            total += w
            if i != self.ref:
                auxiliary |= w > 0.
        supported = total > 0.
        image = np.zeros_like(total)
        sq = np.zeros_like(total)
        for i, (u, _, _) in self.frames.items():
            w = weights[i]
            np.divide(w, total, out=w, where=supported)
            image += w*u
            sq += w*w
        fallback = self.good & ~auxiliary
        np.copyto(image, self.r, where=fallback | ~supported)
        neff = np.divide(1., sq, out=np.zeros_like(sq), where=sq > 0.)
        np.clip(neff, 0., len(self.indices), out=neff)
        return dict(image=image, weights=weights, z=self.z, neff=neff,
                    invalid=~self.good, fallback=fallback)


def fuse(geom, ref, tau=1., indices=None, model=None):
    return Prepared(geom, ref, indices, model).result(tau)
