"""Read-only verification of E8G conditions, old-baseline parity and paired statistics."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np

from compact import audit as compact
from compact.scenes import make_holdout as lantern_scene
from contour.speed import _projection_hash
from learn import audit as linear
from learn.audit import _require
from nightburst.metrics import luma
from nightburst.pipeline import Capture, Pipeline, source_hash
from nightburst.scene import observe
from nightburst.sensor import develop, pack

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/steady.json"
DEFAULT = ROOT / "results/steady/benchmark"
PREVIOUS = ROOT / "results/compact/benchmark"
FILES = tuple(k for k in compact.FILES if k != "configs/compact.json") + (
    "configs/steady.json", "steady/fusion.py", "steady/scenes.py", "steady/benchmark.py")
METHODS = ("E0", "E7", "R2", "E8", "E8F", "E8G")
PRIMARY = (0, 3, 6, 9, 12, 15)
BASES = {"paired": 6, "paired_e8": 9, "paired_e8f": 12}


def _sources():
    return {"nightburst": source_hash(), **{key: linear._digest(ROOT/key) for key in FILES}}


def _scene(name):
    if name == "lantern":
        return lantern_scene(name)
    from .scenes import make_holdout
    return make_holdout(name)


def _reference(data, cfg, record):
    """Regenerate the reference DN, masks and E7 projections without any learned inference."""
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
    inputs = []
    good = np.empty_like(data["fallback"][0])
    for i, seed in enumerate(record["seeds"]):
        raw = observe(scene, seed=seed, a=record["a"], b=record["b"])
        good[i] = raw[ref] < 4095
        expected = (raw[ref].astype(np.float32)-64)/4031
        _require(np.array_equal(data["outputs"][0, i], expected), f"E0 seed {seed}")
        geom = Pipeline(Capture(raw, ref=ref, a=record["a"], b=record["b"])).geometry("E7")
        inputs.append(dict(seed=seed, dn_sha256=hashlib.sha256(raw.tobytes()).hexdigest(),
                           projection_sha256=_projection_hash(geom)))
    _require(record["inputs"] == inputs, "DN or projection digest")
    _require(np.array_equal(valid, (truth < 1.) & good.all(axis=0)), "Common validity")
    _require(all(np.array_equal(data[k][0], good) for k in compact.FIELDS[1:]), "E0 support")
    return good


def _archived(data, record):
    """The development scene reuses every original noise draw and every original condition."""
    if record["name"] != "lantern":
        return 0
    old, = (s for s in linear._read(PREVIOUS / "summary.json")["scenes"] if s["name"] == "lantern")
    _require(all(record[key] == old[key] for key in ("seed", "a", "b", "seeds", "inputs")),
             "Previous development inputs")
    path = PREVIOUS / "lantern/evidence.npz"
    _require(old["archives"]["evidence.npz"] == linear._digest(path), "Previous archive digest")
    with np.load(path, allow_pickle=False) as z:
        for key in ("truth", "valid", *linear.REGIONS):
            _require(np.array_equal(z[key], data[key]), f"Previous {key}")
        for key in compact.FIELDS:
            _require(np.array_equal(z[key], data[key][:13]), f"Previous trajectory {key}")
    return 13*len(record["seeds"])


def _comparisons(data, record):
    # The independent auditor deletes each shared seed explicitly. It receives
    # the reference and E7 followed by the relevant baseline and E8G.
    for field, base in BASES.items():
        pair = dict(data, outputs=data["outputs"][[0, 3, base, 15]])
        linear._match(record[field], linear._paired(pair), field)
    view = {k: tuple(data[k][i] for i in (0, 3, 6, 15)) for k in compact.FIELDS}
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
