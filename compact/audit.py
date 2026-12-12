"""Read-only E8F replay of sensor inputs, projections, condition metrics and paired contrasts."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np

from contour.scenes import make_holdout as market_scene
from learn import audit as prior
from learn.audit import _require
from nightburst.metrics import luma
from nightburst.pipeline import Capture, Pipeline, source_hash
from nightburst.scene import observe
from nightburst.sensor import develop, pack

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/compact.json"
DEFAULT = ROOT / "results/compact/benchmark"
FILES = ("configs/compact.json", "models/e8.json", "models/e8f.json", "refine/scenes.py",
         "refine/real.py", "contour/scenes.py", "contour/fusion.py", "contour/benchmark.py",
         "contour/speed.py", "learn/benchmark.py", "learn/fusion.py", "compact/scenes.py",
         "compact/fusion.py", "compact/benchmark.py")
METHODS = ("E0", "E7", "R2", "E8", "E8F")
FIELDS = ("outputs", "neff", "ref_weight", "fallback")
PRIMARY = (0, 3, 6, 9, 12)


def _sources():
    return {"nightburst": source_hash(), **{k: prior._digest(ROOT / k) for k in FILES}}


def _scene(name):
    if name == "market":
        return market_scene(name)
    from .scenes import make_holdout
    return make_holdout(name)


def _reference(data, cfg, record):
    """Regenerate only clean labels, noisy DN and alignment. No model is imported."""
    scene = _scene(record["name"])
    ref, truth, valid = cfg["ref"], data["truth"], data["valid"]
    _require(scene["ref"] == ref and scene["cfa"] == "RGGB"
             and scene["clean"].shape == (cfg["frames"], *truth.shape)
             and np.array_equal(scene["clean"][ref], truth), "Clean reference")
    pixels = {}
    for key in prior.REGIONS:
        _require(np.array_equal(data[key], scene["masks"][key]), f"Mask {key}")
        pixels[key] = int((valid & data[key]).sum())
    _require(all(pixels.values()) and record["pixels"] == pixels
             and record["valid_pixels"] == int(valid.sum()), "ROI sizes")
    points = record["points"]
    _require(all(points.get(k) == v for k, v in scene["points"].items()), "Scene landmarks")
    for key, region in (("contour", "moving_edge"), ("dark", "moving_dark")):
        x, y = points[key]
        _require(0 <= x < truth.shape[1] and 0 <= y < truth.shape[0]
                 and valid[y, x] and data[region][y, x], f"Landmark {key}")
    good = np.empty_like(data["fallback"][0])
    inputs = []
    for j, seed in enumerate(record["seeds"]):
        raw = observe(scene, seed=seed, a=record["a"], b=record["b"])
        good[j] = raw[ref] < 4095
        reference = (raw[ref].astype(np.float32)-64) / 4031
        _require(np.array_equal(reference, data["outputs"][0, j]), f"E0 seed {seed}")
        geom = Pipeline(Capture(raw, ref=ref, a=record["a"], b=record["b"])).geometry("E7")
        digest = hashlib.sha256()
        for key, a in sorted(geom.items()):
            digest.update(f"{key}:{a.dtype.str}:{a.shape}\n".encode())
            digest.update(a.tobytes(order="C"))
        inputs.append(dict(seed=seed, dn_sha256=hashlib.sha256(raw.tobytes()).hexdigest(),
                           projection_sha256=digest.hexdigest()))
    _require(record["inputs"] == inputs, "DN or projection digest")
    _require(np.array_equal(valid, (truth < 1.) & good.all(axis=0)), "Common validity")
    _require(all(np.array_equal(data[k][0], good) for k in FIELDS[1:]), "E0 support")
    return good


def _contrasts(data, report):
    # Recompute contrasts by explicit paired deletion, independent of the
    # benchmark's sufficient-statistics shortcut and its method-to-index map.
    for comparison, baseline in (("paired", 6), ("paired_e8", 9)):
        subset = dict(data, outputs=data["outputs"][[0, 3, baseline, 12]])
        prior._match(report[comparison], prior._paired(subset), comparison)
    # The previous auditor compares the first and fourth series for identity.
    view = dict(data)
    for key in FIELDS:
        view[key] = tuple(data[key][i] for i in (0, 3, 6, 12))
    prior._match(report["collapse"], prior._collapse(view), "collapse")


def _verify_scene(out, cfg, spec, record):
    name = spec["name"]
    folder = out / name
    seeds = list(range(spec["seed"], spec["seed"] + cfg["repeats"]))
    _require(all(record.get(k) == v for k, v in spec.items()) and record.get("seeds") == seeds,
             f"{name} scene identity or seeds")
    _require(prior._read(folder / "summary.json") == record, f"{name} local summary")
    curve = record["curve"]
    expected = [("E0", 1)] + [(m, n) for m in METHODS[1:] for n in (2, 4, 8)]
    _require([(r["method"], r["count"]) for r in curve] == expected
             and all(r["tau"] == 1. and r["name"] == name for r in curve), f"{name} condition order")
    _require(record["rows"] == [curve[i] for i in PRIMARY], f"{name} deployment rows")
    _require(0. <= record["max_reconstruction_error"] <= 2.e-6, "Reconstruction bound")
    prior._table(folder / "metrics.csv", curve)
    draws = prior._table(folder / "draws.csv")
    n = len(seeds)
    _require(len(draws) == n*len(expected), "Draw count")
    archives = record["archives"]
    _require(archives.keys() == {"evidence.npz"}, "Archive inventory")
    data = prior._archive(folder / "evidence.npz", archives["evidence.npz"], cfg["size"],
                          n, len(expected), True)
    good = _reference(data, cfg, record)
    target = luma(develop(pack(data["truth"])))
    for i, row in enumerate(curve):
        values = {k: data[k][i] for k in FIELDS}
        prior._support(data, values, good, row["count"])
        prior._measure(data, values, row, draws[i*n:(i+1)*n], seeds, target)
    _contrasts(data, record)


def verify(out: Path = DEFAULT) -> dict:
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    out = Path(out)
    cfg, report = prior._read(CONFIG), prior._read(out / "summary.json")
    _require(cfg == report["config"] and report["sources"] == _sources(), "Config or source digest")
    _require(tuple(cfg["methods"]) == METHODS and cfg["counts"] == [2, 4, 8]
             and cfg["frames"] == 8 and cfg["tau"] == 1., "Operating points")
    scenes = report["scenes"]
    _require(len(scenes) == len(cfg["eval_scenes"]), "Scene count")
    prior._table(out / "metrics.csv", [r for s in scenes for r in s["curve"]])
    for spec, record in zip(cfg["eval_scenes"], scenes, strict=True):
        _verify_scene(out, cfg, spec, record)
    count = len(scenes)
    rows = sum(len(s["curve"]) for s in scenes)
    return dict(scenes=count, rows=rows, draws=rows*cfg["repeats"],
                paired=count*len(prior.MEASURES), paired_e8=count*len(prior.MEASURES),
                reference_draws=count*cfg["repeats"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    print(verify(parser.parse_args().out))
