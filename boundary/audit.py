"""Recompute all E9 motion and image measurements from the archived evidence."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np

from compact import audit as compact
from contour.speed import _projection_hash
from learn import audit as linear
from learn.audit import _require
from nightburst.metrics import luma
from nightburst.pipeline import Capture, Pipeline, source_hash
from nightburst.scene import observe
from nightburst.sensor import develop, pack
from subpixel import audit as previous
from subpixel.scenes import make_holdout as courier_scene

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/boundary.json"
DEFAULT = ROOT / "results/boundary/benchmark"
PREVIOUS = ROOT / "results/subpixel/benchmark"
FILES = tuple(k for k in previous.FILES if k != "configs/subpixel.json") + (
    "configs/boundary.json", "boundary/scenes.py", "boundary/geometry.py",
    "boundary/motion.py", "boundary/benchmark.py")
METHODS = ("E0", "R2", "E8G", "E8H", "EDGE", "LOCAL", "E9")
PRIMARY = (0, 3, 6, 9, 12, 15, 18)
BASES = {"paired": 3, "paired_e8h": 9}


def _sources():
    return {"nightburst": source_hash(), **{key: linear._digest(ROOT/key) for key in FILES}}


def _scene(name):
    if name == "courier":
        return courier_scene(name)
    from .scenes import make_scene
    return make_scene(name)


def _variants(pipe):
    from .geometry import variants
    return variants(pipe)


def _motion_regions(scene):
    """A disk on the RAW lattice independently defines the six-pixel ring."""
    masks = scene["masks"]
    actor = masks["person"]
    y, x = np.ogrid[-6:7, -6:7]
    disk = (x*x + y*y <= 36).astype(np.uint8)
    close = cv2.dilate(actor.astype(np.uint8), disk).astype(bool)
    support = scene["visible"] & ~masks["mixed"]
    support[scene["ref"]] = False
    subject, static = support & actor, support & ~actor
    return dict(subject=subject, moving=subject & masks["moving_edge"], static=static,
                near=static & close, far=static & ~close)


def _check_motion(scene, masks, saved, gs):
    """Regenerate the per-phase endpoint errors without invoking boundary.motion."""
    n, height, width = scene["clean"].shape
    y, x = np.indices((height, width), dtype=np.float32)
    # A guide cell is centred at physical RAW coordinates (2u+.5, 2v+.5).
    x, y = (x-.5)*.5, (y-.5)*.5
    ref = scene["ref"]
    for key in ("layered", "local", "epe", "discrete_cells"):
        _require(set(saved[key]) == set(gs), f"{key} inventory")
    dense = [cv2.remap(field, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
             for field in gs["E8G"]["flow"]]
    for method, g in gs.items():
        for key in ("layered", "local"):
            flags = saved[key][method]
            expected = g.get(key, np.zeros(n, bool))
            _require(expected.shape == (n,) and expected.dtype == bool and not expected[ref]
                     and flags == expected.tolist() and all(type(f) is bool for f in flags),
                     f"{method} {key} decisions")
        if method in ("LOCAL", "E9"):
            _require(not (g["local"] & ~g["layered"]).any(), "Local search outside layered motion")
        else:
            _require(not any(saved["local"][method]), "Unexpected local search")
        gate = np.asarray(saved["layered"][method])
        if method in ("EDGE", "LOCAL", "E9"):
            discrete = g["discrete"]
            _require(discrete.dtype == bool and discrete.shape == (n, height//2, width//2)
                     and np.array_equal(discrete.any((1, 2)), gate)
                     and np.all(discrete[gate & ~g["local"]]), "Discrete support")
        else:
            discrete = np.broadcast_to(gate[:, None, None], (n, height//2, width//2))
        counts = saved["discrete_cells"][method]
        _require(counts == discrete.sum((1, 2)).tolist() and all(type(k) is int for k in counts),
                 f"{method} discrete counts")
        distance = np.zeros((n, height, width), np.float32)
        for i, field in enumerate(g["flow"]):
            if i == ref:
                continue
            use = np.repeat(np.repeat(discrete[i], 2, axis=0), 2, axis=1)
            candidate = cv2.remap(field, x, y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
            at_site = np.where(use[..., None], candidate, dense[i])
            distance[i] = np.linalg.norm(at_site-scene["flow"][i], axis=-1)
        _require(all(mask.any() for mask in masks.values()), "Empty motion support")
        scores = {area: distance[mask].mean(dtype=np.float64) for area, mask in masks.items()}
        linear._match(saved["epe"][method], scores, f"{method} EPE")


def _reference(data, cfg, record):
    """Regenerate sensor inputs and all projections, independently of the temporal estimators."""
    scene = _scene(record["name"])
    truth, valid, ref = data["truth"], data["valid"], cfg["ref"]
    _require(scene["ref"] == ref and scene["cfa"] == "RGGB"
             and scene["clean"].shape == (cfg["frames"], *truth.shape)
             and np.array_equal(scene["clean"][ref], truth), "Clean reference")
    for key in linear.REGIONS:
        _require(np.array_equal(scene["masks"][key], data[key]), f"Scene mask {key}")
    sizes = {key: int((valid & data[key]).sum()) for key in linear.REGIONS}
    _require(all(sizes.values()) and record["pixels"] == sizes
             and record["valid_pixels"] == int(valid.sum()), "Shared ROI sizes")
    points = record["points"]
    _require(all(points.get(k) == p for k, p in scene["points"].items()), "Scene landmarks")
    for key, region in (("dark", "moving_dark"), ("contour", "moving_edge")):
        x, y = points[key]
        _require(0 <= y < truth.shape[0] and 0 <= x < truth.shape[1]
                 and valid[y, x] and data[region][y, x], f"Landmark {key}")
    _require(len(record["inputs"]) == len(record["seeds"]), "Input count")
    masks = _motion_regions(scene)
    good = np.empty_like(data["fallback"][0])
    for i, seed in enumerate(record["seeds"]):
        raw = observe(scene, seed=seed, a=record["a"], b=record["b"])
        good[i] = raw[ref] < 4095
        expected = (raw[ref].astype(np.float32)-64)/4031
        _require(np.array_equal(data["outputs"][0, i], expected), f"E0 seed {seed}")
        pipe = Pipeline(Capture(raw, ref=ref, a=record["a"], b=record["b"]))
        old = _projection_hash(pipe.geometry("E7"))
        geometries = _variants(pipe)
        saved = record["inputs"][i]
        _require(saved["seed"] == seed and saved["dn_sha256"] == hashlib.sha256(raw.tobytes()).hexdigest(),
                 "Input DN digest or seed")
        _require(set(geometries) == set(METHODS[2:]), "Projection set")
        hashes = {m: _projection_hash(g) for m, g in geometries.items()}
        _require(hashes == saved["projections"] and old == hashes["E8G"] == saved["projection_sha256"],
                 f"Projection digests {seed}")
        _check_motion(scene, masks, saved, geometries)
        del geometries, pipe
    _require(np.array_equal(valid, (truth < 1.) & good.all(axis=0)), "Common validity")
    _require(all(np.array_equal(data[k][0], good) for k in compact.FIELDS[1:]), "E0 support")
    return good


def _archived(data, record):
    """Full-frame parity with each common stage-eight trajectory on the same draws."""
    if record["name"] != "courier":
        return 0
    old, = (s for s in linear._read(PREVIOUS / "summary.json")["scenes"] if s["name"] == "courier")
    _require(all(record[k] == old[k] for k in ("seed", "a", "b", "seeds")), "Previous seed schedule")
    for a, b in zip(record["inputs"], old["inputs"], strict=True):
        _require(all(a[k] == b[k] for k in ("seed", "dn_sha256", "projection_sha256"))
                 and all(a["projections"][m] == b["projections"][m] for m in ("E8G", "E8H")),
                 "Previous baseline inputs")
    path = PREVIOUS / "courier/evidence.npz"
    _require(old["archives"]["evidence.npz"] == linear._digest(path), "Previous archive digest")
    indices = [0, 1, 2, 3, 4, 5, 6, 13, 14, 15]
    with np.load(path, allow_pickle=False) as z:
        for key in ("truth", "valid", *linear.REGIONS):
            _require(np.array_equal(z[key], data[key]), f"Previous {key}")
        for key in compact.FIELDS:
            _require(np.array_equal(z[key][indices], data[key][:len(indices)]), f"Previous trajectory {key}")
    return len(indices)*len(record["seeds"])


def _comparisons(data, record):
    # The earlier auditor computes leave-one-out estimates by explicit deletion.
    for field, base in BASES.items():
        pair = dict(data, outputs=data["outputs"][[0, 6, base, 18]])
        linear._match(record[field], linear._paired(pair), field)
    view = {k: tuple(data[k][i] for i in (0, 3, 9, 18)) for k in compact.FIELDS}
    linear._match(record["collapse"], linear._collapse(dict(data, **view)), "collapse")


def _verify_scene(out, cfg, spec, record):
    folder = out / spec["name"]
    n = cfg["repeats"]
    seeds = list(range(spec["seed"], spec["seed"]+n))
    _require(all(record.get(k) == v for k, v in spec.items()) and record.get("seeds") == seeds,
             "Scene identity or seed order")
    _require(linear._read(folder / "summary.json") == record, "Local summary")
    curve = record["curve"]
    expected = [("E0", 1)] + [(m, n) for m in METHODS[1:] for n in (2, 4, 8)]
    _require([(r["method"], r["count"]) for r in curve] == expected
             and all(r["name"] == spec["name"] and r["tau"] == 1. for r in curve), "Condition order")
    _require(record["rows"] == [curve[i] for i in PRIMARY], "Deployment rows")
    _require(0. <= record["max_reconstruction_error"] <= 2.e-6, "Weight reconstruction bound")
    linear._table(folder / "metrics.csv", curve)
    draws = linear._table(folder / "draws.csv")
    _require(len(draws) == len(expected)*n, "Number of draws")
    _require(record["archives"].keys() == {"evidence.npz"}, "Archive inventory")
    data = linear._archive(folder / "evidence.npz", record["archives"]["evidence.npz"],
                           cfg["size"], n, len(expected), True)
    good = _reference(data, cfg, record)
    archived = _archived(data, record)
    target = luma(develop(pack(data["truth"])))
    for i, row in enumerate(curve):
        values = {k: data[k][i] for k in compact.FIELDS}
        linear._support(data, values, good, row["count"])
        linear._measure(data, values, row, draws[i*n:(i+1)*n], seeds, target)
    _comparisons(data, record)
    return archived


def verify(out: Path = DEFAULT) -> dict:
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    out = Path(out)
    cfg, summary = linear._read(CONFIG), linear._read(out / "summary.json")
    _require(cfg == summary["config"] and _sources() == summary["sources"], "Config or source digest")
    _require(tuple(cfg["methods"]) == METHODS and cfg["counts"] == [2, 4, 8]
             and cfg["frames"] == 8 and cfg["tau"] == 1., "Operating points")
    scenes = summary["scenes"]
    _require(len(scenes) == len(cfg["eval_scenes"]), "Scene count")
    linear._table(out / "metrics.csv", [r for scene in scenes for r in scene["curve"]])
    archived = sum(_verify_scene(out, cfg, spec, scene)
                   for spec, scene in zip(cfg["eval_scenes"], scenes, strict=True))
    rows = sum(len(scene["curve"]) for scene in scenes)
    return dict(scenes=len(scenes), rows=rows, draws=rows*cfg["repeats"],
                reference_draws=len(scenes)*cfg["repeats"], archived_draws=archived,
                **{k: len(scenes)*len(linear.MEASURES) for k in BASES})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    print(verify(parser.parse_args().out))
