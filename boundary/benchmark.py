"""Frozen temporal rule with paired boundary assignment and local motion searches."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from contour.benchmark import _points
from contour.speed import _projection_hash
from learn import benchmark as linear
from nightburst.experiment import write_csv, write_json
from nightburst.metrics import luma
from nightburst.pipeline import Pipeline, source_hash
from nightburst.real import ROOT
from nightburst.sensor import develop, pack
from nightburst.synthetic import simulate
from subpixel import benchmark as previous
from subpixel.scenes import make_holdout as courier_scene

CONFIG = ROOT / "configs/boundary.json"
DEFAULT = ROOT / "results/boundary/benchmark"
VARIANTS = ("E8G", "E8H", "EDGE", "LOCAL", "E9")
METHODS = ("E0", "R2", *VARIANTS)
AREAS = ("moving", "subject", "static", "near", "far")
SOURCES = tuple(k for k in previous.SOURCES if k != "configs/subpixel.json") + (
    "configs/boundary.json", "boundary/scenes.py", "boundary/geometry.py",
    "boundary/motion.py", "boundary/benchmark.py")


def config():
    return json.loads(CONFIG.read_text(encoding="utf8"))


def _sources():
    return dict(nightburst=source_hash(), **{k: linear._sha(ROOT/k) for k in SOURCES})


def source(spec):
    if spec["name"] == "courier":
        return courier_scene("courier")
    from .scenes import make_scene
    return make_scene(spec["name"])


def conditions(cfg):
    if (tuple(cfg["methods"]) != METHODS or cfg["counts"] != [2, 4, 8]
            or cfg["frames"] != 8 or cfg["tau"] != 1.):
        raise ValueError("Unexpected boundary evaluation grid")
    return [(m, n, cfg["tau"]) for m in METHODS for n in ([1] if m == "E0" else cfg["counts"])]


def _variants(pipe):
    from .geometry import variants
    return variants(pipe)


def _motion(scene, geometries, cap):
    from .motion import measure
    return measure(scene, geometries, cap)


def _flags(geometries, ref):
    """Keep a rectangular table without adding fields to prior projection hashes."""
    shape = geometries["E8G"]["values"].shape[:-1]
    n = shape[0]
    result = dict(local={}, layered={})
    cells = {}
    for key, g in geometries.items():
        for field in result:
            expected = key != "E8G" if field == "layered" else key in ("EDGE", "LOCAL", "E9")
            mask = g.get(field) if expected else np.zeros(n, bool)
            if (not isinstance(mask, np.ndarray) or mask.shape != (n,)
                    or mask.dtype != np.bool_ or mask[ref]):
                raise ValueError(f"Malformed {field} flags for {key}")
            result[field][key] = mask.tolist()
        if key == "EDGE" and g["local"].any():
            raise ValueError("Unexpected local search in EDGE")
        if key in ("LOCAL", "E9") and np.any(g["local"] & ~g["layered"]):
            raise ValueError(f"Unlayered local search in {key}")
        if key in ("EDGE", "LOCAL", "E9"):
            discrete = g.get("discrete")
            if (not isinstance(discrete, np.ndarray) or discrete.shape != shape or discrete.dtype != bool
                    or not np.array_equal(discrete.any(axis=(1, 2)), g["layered"])
                    or not discrete[g["layered"] & ~g["local"]].all()):
                raise ValueError(f"Malformed discrete support for {key}")
            cells[key] = discrete.sum(axis=(1, 2)).tolist()
        else:
            cells[key] = [shape[1]*shape[2] if flag else 0 for flag in result["layered"][key]]
    return dict(result, discrete_cells=cells)


def _projections(pipe):
    original = _projection_hash(pipe.geometry("E7"))
    geometries = _variants(pipe)
    if set(geometries) != set(VARIANTS):
        raise ValueError("Incomplete geometry ablation")
    hashes = {k: _projection_hash(g) for k, g in geometries.items()}
    if hashes["E8G"] != original:
        raise ValueError("Baseline projection changed")
    base = geometries["E8G"]
    _flags(geometries, pipe.ref)
    for name, g in geometries.items():
        for field in ("values", "variance", "valid", "saturated", "flow", "fb", "consistency"):
            if g[field].shape != base[field].shape or not np.array_equal(
                    g[field][pipe.ref], base[field][pipe.ref]):
                raise ValueError(f"{name} changed reference or shape for {field}")
        if not np.array_equal(g["saturated"], base["saturated"]):
            raise ValueError(f"{name} changed source saturation")
        if name in ("EDGE", "LOCAL", "E9"):
            prior = geometries["E8H"]
            if (g["local"] & prior["layered"]).any() or not np.array_equal(
                    g["layered"], prior["layered"] | g["local"]):
                raise ValueError(f"{name} changed prior activation")
            untouched = ~g["discrete"]
            for field in ("values", "variance", "valid", "flow", "fb", "consistency"):
                if not np.array_equal(g[field][untouched], prior[field][untouched]):
                    raise ValueError(f"{name} changed unclaimed {field}")
        for a in g.values():
            a.flags.writeable = False
    return geometries, hashes


def _paired(data, main):
    # The four-series paired estimator compares the final two entries.
    def contrast(base):
        idx = [main[k] for k in ("E0", "E8G", base, "E9")]
        return linear.paired(dict(data, outputs=data["outputs"][idx]))
    return dict(paired=contrast("R2"), paired_e8h=contrast("E8H"))


def _input_record(scene, cap, seed, geometries, hashes):
    # Truth is made available to motion scoring only after all fusion calls.
    epe = _motion(scene, geometries, cap)
    if set(epe) != set(VARIANTS):
        raise ValueError("Incomplete motion measurements")
    for key, scores in epe.items():
        if (set(scores) != set(AREAS) or not all(np.isfinite(v) and v >= 0 for v in scores.values())):
            raise ValueError(f"Invalid motion measurement for {key}")
    return dict(seed=seed, dn_sha256=hashlib.sha256(np.ascontiguousarray(cap.dn)).hexdigest(),
                projection_sha256=hashes["E8G"], projections=hashes, epe=epe,
                **_flags(geometries, cap.ref))


def _evaluate(task):
    out, cfg, spec = task
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    keys = conditions(cfg)
    main = {m: i for i, (m, n, _) in enumerate(keys) if n in (1, cfg["frames"])}
    scene, ref = source(spec), cfg["ref"]
    shape = tuple(reversed(cfg["size"]))
    if (scene["ref"] != ref or scene["cfa"] != "RGGB"
            or scene["clean"].shape != (cfg["frames"], *shape)):
        raise ValueError("Unexpected input layout")
    truth = scene["clean"][ref]
    valid = truth < 1.
    seeds = list(range(spec["seed"], spec["seed"] + cfg["repeats"]))
    data = dict(truth=truth, valid=valid, **{k: scene["masks"][k] for k in linear.REGIONS})
    data.update(linear._allocate(len(keys), len(seeds), shape))
    inputs, worst = [], 0.
    for j, seed in enumerate(seeds):
        cap = simulate(scene, seed, spec["a"], spec["b"])
        valid &= cap.dn[ref] < cap.white
        geometries, hashes = _projections(Pipeline(cap))
        # Stage eight routes E0/R2 through E8G and each other key through its
        # own projection, with the same E8G temporal rule and residual checks.
        worst = max(worst, previous._draw(geometries, ref, keys, data, j))
        inputs.append(_input_record(scene, cap, seed, geometries, hashes))
        del geometries
    pixels = {k: int((data[k] & valid).sum()) for k in linear.REGIONS}
    if not all(pixels.values()):
        raise ValueError("Empty common measurement region")
    target = luma(develop(pack(truth)))
    curve, draws = [], []
    for i, key in enumerate(keys):
        row, detail = linear._summarize(data, data, i, spec["name"], key, target, seeds)
        curve.append(row)
        draws.extend(detail)
    rows = [curve[main[m]] for m in METHODS]
    folder = out / spec["name"]
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / "evidence.npz"
    np.savez_compressed(archive, **data)
    report = dict(**spec, seeds=seeds, inputs=inputs, points=_points(scene, valid),
                  valid_pixels=int(valid.sum()), pixels=pixels, curve=curve, rows=rows,
                  **_paired(data, main), collapse=linear.collapse(data, rows[-1]),
                  max_reconstruction_error=float(worst), archives={archive.name: linear._sha(archive)})
    write_csv(folder / "metrics.csv", curve)
    write_csv(folder / "draws.csv", draws)
    write_json(folder / "summary.json", report)
    print(spec["name"], len(seeds), "draws across", len(keys), "conditions", flush=True)
    return report


def run(out: Path = DEFAULT, jobs=2) -> dict:
    if jobs not in (1, 2):
        raise ValueError("Specify one or two workers")
    out = Path(out).resolve()
    cfg, sources = config(), _sources()
    conditions(cfg)
    tasks = [(out, cfg, spec) for spec in cfg["eval_scenes"]]
    if jobs == 1:
        scenes = [_evaluate(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            scenes = list(pool.map(_evaluate, tasks))
    if _sources() != sources:
        raise ValueError("Experiment code, configuration or weights changed during evaluation")
    summary = dict(config=cfg, sources=sources, scenes=scenes)
    write_csv(out / "metrics.csv", [r for s in scenes for r in s["curve"]])
    write_json(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify:
        run(args.out, args.jobs)
    from .audit import verify
    print(verify(args.out))
