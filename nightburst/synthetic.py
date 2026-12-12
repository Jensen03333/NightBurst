"""Controlled observations and offline-only access to privileged scene data."""
import numpy as np

from .pipeline import Capture
from .scene import observe, make_scene
from .sensor import pack


def simulate(scene, seed=42, a=0.00045, b=0.000004):
    dn = observe(scene, seed=seed, a=a, b=b)
    return Capture(dn, ref=scene["ref"], cfa=scene["cfa"], a=a, b=b,
                   metadata={"source": "synthetic", "seed": int(seed), "a": a, "b": b})


def oracle_geometry(pipeline, scene):
    from .align import prepare
    flow = np.stack([pack(scene["flow"][..., k], scene["cfa"]) for k in (0, 1)], axis=-1)
    mask = pack(scene["visible"], scene["cfa"])
    data = prepare(*pipeline.inputs, ref=pipeline.ref, mode="oracle", flow=flow,
                   visible=mask, cfa=scene["cfa"])
    data["saturated"] = pipeline.saturated
    return data


def example(width=640, height=384, variant=0, seed=42):
    scene = make_scene(width=width, height=height, variant=variant)
    return simulate(scene, seed=seed), scene
