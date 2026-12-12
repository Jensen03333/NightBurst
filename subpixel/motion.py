"""Offline physical-site endpoint errors. No routine here is used for registration."""
from __future__ import annotations

import numpy as np

from nightburst.align import _shift
from nightburst.sensor import offsets


def samples(scene, geometry, cap):
    """Yield truth support and the actual error in RAW units, including failed warps."""
    masks = scene["masks"]
    actor = masks["person"]
    for i, field in enumerate(geometry["flow"]):
        if i == cap.ref:
            continue
        valid = scene["visible"][i] & ~masks["mixed"]
        predicted = np.empty_like(scene["flow"][i])
        for cy, cx in offsets(cap.cfa, cap.origin):
            layered = "layered" in geometry and geometry["layered"][i]
            predicted[cy::2, cx::2] = field if layered else _shift(field, (cx-.5)/2, (cy-.5)/2)
        distance = np.linalg.norm(predicted - scene["flow"][i], axis=-1)
        yield i, distance, dict(moving=valid & actor & masks["moving_edge"],
                                static=valid & ~actor, subject=valid & actor)


def measure(scene, geometries, cap):
    rows = {}
    for name in ("E8G", "FLOW"):
        sums, counts = {}, {}
        for _, distance, masks in samples(scene, geometries[name], cap):
            for key, mask in masks.items():
                sums[key] = sums.get(key, 0.) + float(distance[mask].sum(dtype=np.float64))
                counts[key] = counts.get(key, 0) + int(mask.sum())
        if not counts or not all(counts.values()) or not np.isfinite(list(sums.values())).all():
            raise ValueError("Invalid endpoint measurement")
        rows[name] = {key: value / counts[key] for key, value in sums.items()}
    return rows
