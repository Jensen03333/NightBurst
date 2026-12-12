"""Read-only, independent replay of the stage-four synthetic measurements.

No registration, fusion or benchmark aggregation code is called. Only the scene
definitions, sensor simulator and two calibrated test-chart measures are reused.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from nightburst.metrics import edge_width, sign_contrast
from nightburst.scene import observe
from refine.scenes import make_holdout as previous_scene
from .scenes import make_holdout as new_scene

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/contour.json"
DEFAULT = ROOT / "results/contour/benchmark"
PREVIOUS = ROOT / "results/refine/benchmark"
PREVIOUS_NAMES = ("tram", "rain")
METHODS = ("E0", "E7", "R1", "R2")
REGIONS = ("moving_edge", "moving_dark", "motion", "wall", "sign", "edge")
PAIRED = dict(edge_sigma="moving_edge", edge_mae="moving_edge", motion_mae="motion",
              dark_sigma="moving_dark", wall_sigma="wall")


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


def _require(condition, label):
    if not condition:
        raise ValueError(label)


def _match(record, expected, label):
    for field, target in expected.items():
        value = record.get(field)
        _require(type(value) in (int, float) and math.isfinite(value)
                 and math.isclose(value, target, rel_tol=1e-8, abs_tol=1e-12),
                 f"{label}.{field} expected {target}, got {value}")


def _load(path, cfg):
    image = tuple(reversed(cfg["size"]))
    draws = (len(METHODS), cfg["repeats"], *image)
    shapes = {k: image for k in ("truth", "valid", *REGIONS)}
    shapes.update({k: draws for k in ("outputs", "neff", "ref_weight", "fallback")})
    data = {}
    with np.load(path, allow_pickle=False) as z:
        _require(shapes.keys() <= set(z.files), f"{path} missing arrays")
        for k, shape in shapes.items():
            a = z[k]
            dtype = bool if k in ("valid", "fallback", *REGIONS) else np.float32
            _require(a.shape == shape and a.dtype == dtype and np.isfinite(a).all(),
                     f"{path} invalid {k}")
            data[k] = a
    return data


def _source(data, cfg, spec, seeds):
    """Check reference DN, shared exposure support and the per-draw clip policy."""
    name = spec["name"]
    scene = (previous_scene if name in PREVIOUS_NAMES else new_scene)(name)
    ref, frames = cfg["ref"], cfg["frames"]
    truth = data["truth"]
    _require(scene["ref"] == ref and scene["cfa"] == "RGGB"
             and scene["clean"].shape == (frames, *truth.shape)
             and np.array_equal(truth, scene["clean"][ref]), f"{name} clean reference")
    for key in REGIONS:
        _require(np.array_equal(data[key], scene["masks"][key])
                 and (data[key] & data["valid"]).any(), f"{name} mask {key}")
    valid = truth < 1.
    for j, seed in enumerate(seeds):
        dn = observe(scene, seed=seed, a=spec["a"], b=spec["b"])[ref]
        good = dn < 4095
        valid &= good
        reference = (dn.astype(np.float32) - 64) / 4031
        outputs, neff, weights, fallback = (data[k][:, j] for k in
                                            ("outputs", "neff", "ref_weight", "fallback"))
        _require(np.array_equal(outputs[0], reference) and np.array_equal(fallback[0], good)
                 and np.array_equal(neff[0], good) and np.array_equal(weights[0], good),
                 f"{name} seed {seed} E0 sensor trace")
        _require((outputs[:, ~good] == 1.).all() and (weights[:, ~good] == 0.).all()
                 and (neff[:, ~good] == 0.).all() and not fallback[:, ~good].any(),
                 f"{name} seed {seed} saturation")
        _require((outputs[fallback] == np.broadcast_to(reference, outputs.shape)[fallback]).all()
                 and (weights[fallback] == 1.).all() and np.allclose(neff[fallback], 1., atol=1e-6),
                 f"{name} seed {seed} fallback")
        _require(neff[:, good].min() >= .99999 and neff.max() <= frames + 1e-5
                 and weights.min() >= 0. and weights.max() <= 1.,
                 f"{name} seed {seed} weight range")
        # For a fixed reference weight, the other weights are either concentrated
        # on one frame or spread uniformly at the two attainable N_eff extremes.
        w = weights[:, good].astype(float)
        n = neff[:, good]
        _require((n * (w*w + (1-w)**2) >= 1 - 1e-5).all()
                 and (n * (w*w + (1-w)**2 / (frames-1)) <= 1 + 1e-5).all(),
                 f"{name} seed {seed} inconsistent N_eff and reference weight")
    _require(np.array_equal(data["valid"], valid), f"{name} common valid mask")


def _archive(data, spec, seeds):
    """Both previous methods must reproduce the original images at every site."""
    folder = PREVIOUS / spec["name"]
    old = _read(folder / "summary.json")
    _require(old.get("seeds") == seeds and all(old.get(k) == spec[k] for k in ("name", "a", "b")),
             "previous seed or noise schedule")
    with np.load(folder / "evidence.npz", allow_pickle=False) as z:
        for field in ("truth", "valid", *REGIONS):
            _require(np.array_equal(z[field], data[field]), f"previous {field}")
        for method in ("E7", "R1"):
            m = METHODS.index(method)
            _require(np.array_equal(z[method], data["outputs"][m])
                     and np.array_equal(z[method + "_neff"], data["neff"][m]),
                     f"previous {method} trajectory")


def _metrics(data, m):
    x = data["outputs"][m].astype(float)
    mean = x.mean(axis=0)
    std = x.std(axis=0, ddof=1)
    bias = abs(mean - data["truth"])
    valid = data["valid"]
    masks = {k: data[k] & valid for k in REGIONS}
    stats = {k: (std if k.endswith("_sigma") else bias)[masks[roi]].mean()
             for k, roi in PAIRED.items()}
    mse = np.square(x[:, valid] - data["truth"][valid]).mean(axis=1)
    edge = masks["moving_edge"]
    stats.update(edge_px=edge_width(mean, data["edge"]),
                 sign_contrast=sign_contrast(mean, masks["sign"]),
                 motion_neff=data["neff"][m][:, masks["motion"]].mean(dtype=float),
                 edge_neff=data["neff"][m][:, edge].mean(dtype=float),
                 edge_ref_weight=data["ref_weight"][m][:, edge].mean(dtype=float),
                 fallback_rate=data["fallback"][m][:, valid].mean(),
                 psnr_db=(-10 * np.log10(np.maximum(mse, 1e-20))).mean())
    return stats


def _paired(data):
    """Delete the same exposure draw for R1 and R2, remeasuring both from scratch."""
    result = {}
    n = data["outputs"].shape[1]
    for metric, region in PAIRED.items():
        roi = data["valid"] & data[region]
        truth = data["truth"][roi]
        x = data["outputs"][2:, :, roi].astype(float)

        def contrast(values):
            if metric.endswith("_sigma"):
                a, b = values.std(axis=1, ddof=1).mean(axis=1)
            else:
                a, b = abs(values.mean(axis=1) - truth).mean(axis=1)
            _require(a > 0., f"Undefined {metric} ratio")
            return b / a, b - a

        ratio, delta = contrast(x)
        deleted = np.array([contrast(np.delete(x, j, axis=1)) for j in range(n)])
        ratio_se, delta_se = np.sqrt(n-1) * deleted.std(axis=0)
        result[metric] = dict(ratio=ratio, delta=delta, ratio_se=ratio_se, delta_se=delta_se)
    return result


def verify(out: Path = DEFAULT) -> dict:
    """Recompute the recorded benchmark quantities from the local evidence only."""
    out = Path(out)
    cfg = _read(CONFIG)
    summary = _read(out / "summary.json")
    _require(json.dumps(summary.get("config"), sort_keys=True) == json.dumps(cfg, sort_keys=True)
             and tuple(cfg["methods"]) == METHODS, "contour configuration")
    scenes = summary.get("scenes")
    _require(isinstance(scenes, list) and len(scenes) == len(cfg["scenes"]), "scene count")
    archived = 0
    for spec, record in zip(cfg["scenes"], scenes, strict=True):
        name = spec["name"]
        seeds = list(range(spec["seed"], spec["seed"] + cfg["repeats"]))
        _require(all(record.get(k) == v for k, v in spec.items()) and record.get("seeds") == seeds,
                 f"{name} scene or seeds")
        rows = record.get("rows")
        _require(isinstance(rows, list) and [r.get("method") for r in rows] == list(METHODS)
                 and all(r.get("name") == name for r in rows), f"{name} method order")
        data = _load(out / name / "evidence.npz", cfg)
        _source(data, cfg, spec, seeds)
        if name in PREVIOUS_NAMES:
            _archive(data, spec, seeds)
            archived += 2 * len(seeds)
        for m, row in enumerate(rows):
            _match(row, _metrics(data, m), f"{name}.{METHODS[m]}")
        pairs = record.get("paired")
        _require(isinstance(pairs, dict) and pairs.keys() == PAIRED.keys(), f"{name} paired metrics")
        for key, values in _paired(data).items():
            _require(isinstance(pairs[key], dict) and pairs[key].keys() == values.keys(),
                     f"{name} paired fields {key}")
            _match(pairs[key], values, f"{name}.paired.{key}")
    count = len(scenes)
    return dict(scenes=count, rows=count*len(METHODS), draws=count*len(METHODS)*cfg["repeats"],
                paired=count*len(PAIRED), reference_draws=count*cfg["repeats"], archived_draws=archived)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    print(verify(parser.parse_args().out))
