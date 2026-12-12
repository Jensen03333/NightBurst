"""Read-only reconstruction of subpixel benchmark geometry, evidence and paired statistics."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np

from compact import audit as compact
from steady import audit as previous
from steady.scenes import make_holdout as umbrella_scene
from contour.speed import _projection_hash
from learn import audit as linear
from learn.audit import _require
from nightburst.metrics import luma
from nightburst.pipeline import Capture, Pipeline, source_hash
from nightburst.scene import observe
from nightburst.sensor import develop, pack

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/subpixel.json"
DEFAULT = ROOT / "results/subpixel/benchmark"
PREVIOUS = ROOT / "results/steady/benchmark"
FILES = tuple(k for k in previous.FILES if k not in ("configs/steady.json", "models/e8.json")) + (
    "configs/subpixel.json", "subpixel/geometry.py", "subpixel/scenes.py",
    "subpixel/motion.py", "subpixel/benchmark.py")
METHODS = ("E0", "R2", "E8G", "FLOW", "CUBIC", "E8H")
PRIMARY = (0, 3, 6, 9, 12, 15)
BASES = {"paired": 3, "paired_e8g": 6}


def _sources():
    return {"nightburst": source_hash(), **{key: linear._digest(ROOT/key) for key in FILES}}


def _scene(name):
    if name == "umbrella":
        return umbrella_scene(name)
    from .scenes import make_holdout
    return make_holdout(name)


def _variants(pipe):
    from .geometry import variants
    return variants(pipe)


def _check_epe(epe):
    # Motion evaluation has its own verifier. Here we only check the recorded
    # measurements for the two flow fields without invoking the scoring code.
    _require(isinstance(epe, dict) and {"E8G", "FLOW"} <= epe.keys(), "Motion measurements")
    for key in ("E8G", "FLOW"):
        _require(isinstance(epe[key], dict) and {"moving", "static", "subject"} <= epe[key].keys(),
                 f"Motion measurements {key}")
        for area, v in epe[key].items():
            _require(type(v) in (float, int) and np.isfinite(v) and v >= 0, f"EPE {key}.{area}")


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
        _check_epe(saved["epe"])
        del geometries, pipe
    _require(np.array_equal(valid, (truth < 1.) & good.all(axis=0)), "Common validity")
    _require(all(np.array_equal(data[k][0], good) for k in compact.FIELDS[1:]), "E0 support")
    return good


def _archived(data, record):
    """Cross-check every old E0, R2 and E8G output, including off-mask samples."""
    if record["name"] != "umbrella":
        return 0
    old, = (s for s in linear._read(PREVIOUS / "summary.json")["scenes"] if s["name"] == "umbrella")
    _require(all(record[k] == old[k] for k in ("seed", "a", "b", "seeds")), "Previous seed schedule")
    transferred = [{k: d[k] for k in ("seed", "dn_sha256", "projection_sha256")} for d in record["inputs"]]
    _require(old["inputs"] == transferred, "Previous baseline inputs")
    path = PREVIOUS / "umbrella/evidence.npz"
    _require(old["archives"]["evidence.npz"] == linear._digest(path), "Previous archive digest")
    previous_indices = [0, 4, 5, 6, 13, 14, 15]
    with np.load(path, allow_pickle=False) as z:
        for key in ("truth", "valid", *linear.REGIONS):
            _require(np.array_equal(z[key], data[key]), f"Previous {key}")
        for key in compact.FIELDS:
            _require(np.array_equal(z[key][previous_indices], data[key][:7]), f"Previous trajectory {key}")
    return len(previous_indices)*len(record["seeds"])


def _comparisons(data, record):
    # The independent auditor deletes shared seeds explicitly. Only its last
    # two series are used for the baseline and E8H comparison.
    for field, base in BASES.items():
        other = 3 if base == 6 else 6
        pair = dict(data, outputs=data["outputs"][[0, other, base, 15]])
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
