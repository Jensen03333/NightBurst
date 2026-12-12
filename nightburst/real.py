"""Frozen HDR+ crop geometry. All experiment coordinates refer to the upright active area."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np

from .dng import audit_burst, load_burst

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/real_scenes.json"
DATA = ROOT / "data/hdrplus"
REAL = ROOT / "results/real"
LICENSE = "https://creativecommons.org/licenses/by-sa/4.0/"
_TURNS = {1: 0, 3: 2, 6: -1, 8: 1}


def frozen_config(path=CONFIG):
    spec = json.loads(path.read_text(encoding="utf8"))
    seen = set()
    for s in spec["scenes"]:
        name = s["id"]
        if not re.fullmatch(r"[A-Za-z0-9]{4}_\d{8}_\d{6}_\d{3}", name) or name in seen:
            raise ValueError("Invalid or repeated burst ID")
        seen.add(name)
        x, y, w, h = s["roi"]
        if (not all(type(i) is int for i in (x, y, w, h)) or min(x,y) < 0
                or min(w,h) < 2 or w % 2 or h % 2 or w*h > 1_200_000):
            raise ValueError("Invalid evaluation crop")
        for px, py in s["points"].values():
            if not 0 <= px < w or not 0 <= py < h:
                raise ValueError("Landmark outside the frozen crop")
        if s.get("flat") is not None:
            fx, fy, fw, fh = s["flat"]
            if (min(fx, fy) < 0 or min(fw, fh) < 8 or fx + fw > w or fy + fh > h
                    or any(v % 2 for v in s["flat"])):
                raise ValueError("Invalid flat-sample crop")
        if not 0 < s["display_gain"] <= 32:
            raise ValueError("Invalid common display gain")
    if not seen or not 0.5 <= spec["tau"] <= 6:
        raise ValueError("Invalid real-data configuration")
    return spec


def native_roi(roi, active, orientation):
    """Convert an upright rectangle to the original active-area coordinates."""
    x, y, w, h = roi
    t, l, b, r = active
    W, H = r-l, b-t
    if orientation == 1:
        return x, y, w, h
    if orientation == 3:
        return W-x-w, H-y-h, w, h
    if orientation == 6:
        return y, H-x-w, h, w
    if orientation == 8:
        return W-y-h, x, h, w
    raise ValueError("Unsupported orientation")


def orient(c, orientation, gain):
    """Rotate by a multiple of 90° without interpolation. Gr and Gb trade roles on quarter turns."""
    k = _TURNS[orientation]
    def turn(x):
        return np.ascontiguousarray(np.rot90(x, k, axes=(1, 2)))
    phases = np.array(list(c.cfa)).reshape(2, 2)
    dy, dx = c.origin
    cfa = "".join(np.rot90(np.roll(phases, (-dy, -dx), (0, 1)), k).ravel())
    def channels(x):
        a = np.asarray(x)
        if k % 2 and a.ndim and a.shape[-1] == 4:
            return a[..., [0, 2, 1, 3]]
        return x
    gainmaps = None if c.gains is None else np.ascontiguousarray(channels(turn(c.gains)))
    return replace(c, dn=turn(c.dn), origin=(0, 0), cfa=cfa,
                   black=channels(c.black), white=channels(c.white), a=channels(c.a), b=channels(c.b),
                   gains=gainmaps, bad=None if c.bad is None else turn(c.bad),
                   wb=tuple(float(z)*gain for z in channels(c.wb)),
                   metadata=dict(c.metadata, display_gain=gain, orientation_applied=orientation,
                                 native_cfa=c.cfa, native_origin=c.origin))


def load_scene(spec, data=DATA):
    folder = data / spec["id"]
    info = audit_burst(folder)
    if (info["files"] != spec["files"] or info["reference_file"] != spec["reference_file"]
            or info["excluded"] != spec["excluded"]):
        raise ValueError(f"Source frame selection has changed for {folder.name}")
    head = info["frames"][info["ref"]]
    rect = native_roi(spec["roi"], head["active"], head["orientation"])
    cap = load_burst(folder, roi=rect, shading="required")
    if cap.metadata["noise_source"] != "NoiseProfile" or cap.metadata["matrix_source"] != "rgb2rgb.txt":
        raise ValueError("Missing measured noise profile or colour matrix")
    cap = orient(cap, head["orientation"], spec["display_gain"])
    cap.metadata.update(burst_folder=folder.name, display_roi=spec["roi"], points=spec["points"])
    return cap


def fingerprint(path=CONFIG):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
