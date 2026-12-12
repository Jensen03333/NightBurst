"""Post-hoc sensitivity check for nonmonotone wall-noise curves.

Keep the registered estimate intact. Locate every crossing in tau order, and
re-evaluate fusion on the same 12 projections, with no test-time parameter fit
to the edge metric. Never extrapolate or choose a branch by its edge quality.
"""
from __future__ import annotations

import numpy as np
import cv2

from contour.fusion import fuse as r2
from contour.speed import _projection_hash
from nightburst.experiment import write_json
from nightburst.pipeline import Pipeline
from nightburst.sensor import unpack
from nightburst.synthetic import simulate
from . import assess, benchmark as bench
from .fusion import Prepared

ROUNDS = 10
TOL = .0005


def brackets(curve, method, target):
    rows = sorted((r for r in curve if r["method"] == method and r["count"] == 8),
                  key=lambda r:r["tau"])
    exact = [(r,r) for r in rows if r["wall_sigma"] == target]
    crosses = [(a,b) for a,b in zip(rows, rows[1:])
               if (a["wall_sigma"]-target)*(b["wall_sigma"]-target) < 0]
    return exact+crosses


def bisect(a, b, target, measure):
    """Choose a freshly evaluated response solely by distance to requested sigma."""
    left, right = a, b
    history = []
    for _ in range(ROUNDS):
        mid = measure((left["tau"]+right["tau"])*.5)
        history.append(mid)
        if abs(mid["wall_sigma"]/target-1.) <= TOL:
            break
        if (mid["wall_sigma"]-target)*(left["wall_sigma"]-target) > 0:
            left = mid
        else:
            right = mid
    winner = min(history, key=lambda r:abs(r["wall_sigma"]-target))
    return dict(interval=[a["tau"], b["tau"]], history=history, result=winner,
                reached=abs(winner["wall_sigma"]/target-1.) <= TOL)


def _scene(out, s):
    if not s["matched"]:
        return dict(name=s["name"], target=None, crossings={}, ratio=None)
    target = s["matched"]["sigma"]
    scene = bench.source(s)
    data = assess._archive(out/"benchmark"/s["name"]/"evidence.npz", s["archives"]["evidence.npz"])
    wall = data["valid"] & data["wall"]
    edge = data["valid"] & data["moving_edge"]
    motion = data["valid"] & data["motion"]
    ref = scene["ref"]
    geoms = []
    for seed, stored in zip(s["seeds"],s["inputs"],strict=True):
        geom = Pipeline(simulate(scene,seed,s["a"],s["b"])).geometry("E7")
        assess.check(_projection_hash(geom) == stored["projection_sha256"], "Different input")
        geoms.append({k:geom[k] for k in ("values","variance","valid","saturated","consistency")})
    crossings = {}
    for method in ("R2","E8"):
        if method == "E8":
            nets = [Prepared(g, ref) for g in geoms]

        def measure(tau):
            frames = [unpack((r2(g,ref,tau) if method == "R2" else nets[j].result(tau))["image"])
                      for j,g in enumerate(geoms)]
            raw = np.stack(frames).astype(np.float64)
            err = np.abs(raw.mean(0)-data["truth"])
            std = raw.std(0,ddof=1)
            return dict(tau=tau, wall_sigma=float(std[wall].mean()),
                        edge_mae=float(err[edge].mean()), motion_mae=float(err[motion].mean()),
                        edge_sigma=float(std[edge].mean()))
        crossings[method] = [bisect(a,b,target,measure)
                             for a,b in brackets(s["curve"],method,target)]
    # Ambiguity is reported, never silently resolved for the best-looking result.
    unique = all(len(v)==1 and v[0]["reached"] for v in crossings.values())
    ratio = None
    if unique:
        base, estimate = [crossings[m][0]["result"] for m in ("R2","E8")]
        if base["edge_mae"] > 0:
            ratio = estimate["edge_mae"]/base["edge_mae"]
    return dict(name=s["name"], target=target, crossings=crossings, ratio=ratio)


def run(out=assess.OUT, verify=False):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    summary = assess.read(out/"benchmark/summary.json")
    assess.check(summary["sources"] == bench._sources(), "Stale projections or model")
    results = []
    for scene in summary["scenes"]:
        results.append(_scene(out, scene))
        print("Direct matched run", scene["name"], results[-1]["ratio"], flush=True)
    record = dict(posthoc=True, target_relative_tolerance=TOL, max_iterations=ROUNDS,
                  model_sha256=summary["sources"]["models/e8.json"], scenes=results)
    path = out/"rematch.json"
    if verify:
        assess.check(assess.read(path) == record, "Direct match mismatch")
    else:
        write_json(path, record)
    return record


if __name__ == "__main__":
    run()
