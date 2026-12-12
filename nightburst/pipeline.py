"""Shared sensor calibration and inference. This module never reads clean images."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
import hashlib
from pathlib import Path
import time

import cv2
import numpy as np

from .fusion import METHODS
from .sensor import pack, develop

MODES = {"E0": "none", "E1": "none", "E2": "none", "E3": "global"}


def source_hash():
    """A code fingerprint is stable even if the user has no Git identity."""
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted((root / "nightburst").glob("*.py")) + [root / "requirements.lock"]:
        digest.update(path.name.encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def frame_ids(n, ref, count):
    """Contiguous frames about a fixed instant, including the earlier middle for even n."""
    if not 1 <= count <= n or ref not in range(n):
        raise ValueError("Frame count/reference out of range")
    start = max(0, min(ref - (count - 1) // 2, n - count))
    return list(range(start, start + count))


@dataclass
class Capture:
    dn: np.ndarray
    ref: int
    cfa: str = "RGGB"
    origin: tuple = (0, 0)
    black: object = 64
    white: object = 4095
    a: object = 0.00045
    b: object = 0.000004
    gains: np.ndarray | None = None
    bad: np.ndarray | None = None
    wb: tuple = (1.0, 1.0, 1.0)
    ccm: np.ndarray | None = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.dn.ndim != 3 or min(self.dn.shape) <= 0:
            raise ValueError("Expected N × H × W raw observations")
        if self.ref not in range(len(self.dn)):
            raise ValueError("Invalid reference index")
        if any(d % 2 for d in self.dn.shape[1:]):
            raise ValueError("Use an even-sized active crop")

    def render(self, planes):
        return develop(planes, self.cfa, self.origin, self.wb, self.ccm)


def _coefficient(value, n):
    v = np.asarray(value, np.float32)
    if v.ndim == 2 and v.shape == (n, 4):
        v = v[:, None, None, :]
    if v.shape not in ((), (4,), (n, 1, 1, 4)) or not np.isfinite(v).all():
        raise ValueError("Calibration must be finite, scalar, four-channel, or N × 4")
    return v


def calibrate(capture: Capture):
    """Variance in unshaded sensor coordinates, followed by g² propagation."""
    c = capture
    raw = pack(c.dn, c.cfa, c.origin)
    black, white, a, b = (_coefficient(v, len(raw)) for v in (c.black, c.white, c.a, c.b))
    span = white - black
    if np.any(span <= 0) or np.any(a < 0) or np.any(b < 0):
        raise ValueError("Invalid levels or noise parameters")
    valid = (raw < white) & np.isfinite(raw)
    if c.bad is not None:
        if c.bad.shape != c.dn.shape:
            raise ValueError("Bad pixel mask must have the same shape as the raw burst")
        valid &= ~pack(c.bad.astype(bool), c.cfa, c.origin)
    values = (raw.astype(np.float32) - black) / span
    values[~np.isfinite(values)] = 0
    # Median for the latent signal only. Negative observations stay in values.
    smooth = np.empty_like(values)
    for i, frame in enumerate(values):
        smooth[i] = cv2.medianBlur(frame, 3)
    np.maximum(smooth, 0, out=smooth)
    variance = a * smooth + b + 1.0 / (12.0 * span * span)
    if c.gains is not None:
        gain = np.asarray(c.gains, dtype=np.float32)
        if np.any(gain <= 0) or not np.isfinite(gain).all():
            raise ValueError("Invalid shading gains")
        values *= gain
        variance *= gain * gain
    return values, variance.astype(np.float32, copy=False), valid


class Pipeline:
    """One calibration, one geometry per mode, multiple comparable weight functions."""
    def __init__(self, capture):
        self.capture = capture
        self.ref = capture.ref
        self.n = len(capture.dn)
        self._geometry = {}
        self.times = {}

    @cached_property
    def inputs(self):
        t = time.perf_counter()
        data = calibrate(self.capture)
        self.times["calibration_s"] = time.perf_counter() - t
        return data

    @cached_property
    def saturated(self):
        c = self.capture
        levels = _coefficient(c.white, self.n)
        return pack(c.dn, c.cfa, c.origin) >= levels

    def geometry(self, method):
        from .align import prepare
        if method not in METHODS:
            raise ValueError(f"Unknown method {method}")
        mode = MODES.get(method, "local")
        if mode not in self._geometry:
            data = self.inputs
            t = time.perf_counter()
            self._geometry[mode] = prepare(*data, ref=self.ref, mode=mode,
                                           cfa=self.capture.cfa, origin=self.capture.origin)
            self._geometry[mode]["saturated"] = self.saturated
            self.times[f"{mode}_s"] = time.perf_counter() - t
        return self._geometry[mode]

    def result(self, method="E7", count=None, tau=1.0, *, oracle=None):
        from .fusion import fuse
        selected = frame_ids(self.n, self.ref, self.n if count is None else count)
        if oracle is not None and method != "E7":
            raise ValueError("Oracle geometry is only used for the offline E7 control")
        data = self.geometry(method) if oracle is None else oracle
        t = time.perf_counter()
        result = fuse(data, self.ref, method=method, tau=tau, indices=selected)
        self.times[f"fusion_{method}_s"] = time.perf_counter() - t
        return result
