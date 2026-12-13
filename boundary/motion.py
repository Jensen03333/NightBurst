"""Offline displacement scoring on fixed, visible, pure-surface RAW positions."""
from __future__ import annotations

import cv2
import numpy as np

from nightburst.align import _shift
from nightburst.sensor import offsets


def regions(scene):
    actor = scene["masks"]["person"]
    near = cv2.distanceTransform((~actor).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) <= 6.
    return dict(subject=actor, moving=actor & scene["masks"]["moving_edge"], static=~actor,
                near=near & ~actor, far=~near & ~actor)


def samples(scene, g, cap, base):
    """The original dense field is sampled before overwriting any local labels."""
    for i, field in enumerate(g["flow"]):
        if i == cap.ref:
            continue
        discrete = (g["discrete"][i] if "discrete" in g else
                    np.full(field.shape[:2], "layered" in g and g["layered"][i], bool))
        predicted = np.empty_like(scene["flow"][i])
        for cy, cx in offsets(cap.cfa, cap.origin):
            dense = _shift(base["flow"][i], (cx-.5)/2, (cy-.5)/2)
            predicted[cy::2, cx::2] = np.where(discrete[..., None], field, dense)
        dist = np.linalg.norm(predicted-scene["flow"][i], axis=2)
        yield i, dist, scene["visible"][i] & ~scene["masks"]["mixed"]


def measure(scene, geometries, cap):
    masks = regions(scene)
    scores = {}
    for name, g in geometries.items():
        sums = dict.fromkeys(masks, 0.)
        counts = dict.fromkeys(masks, 0)
        for _, dist, visible in samples(scene, g, cap, geometries["E8G"]):
            for k, mask in masks.items():
                use = mask & visible
                sums[k] += float(dist[use].sum(dtype=np.float64))
                counts[k] += int(use.sum())
        if not all(counts.values()) or not np.isfinite(list(sums.values())).all():
            raise ValueError("Invalid endpoint support")
        scores[name] = {k: total/counts[k] for k, total in sums.items()}
    return scores
