"""Paired registration and resampling ablations with a fixed temporal fusion rule."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from steady import benchmark as previous
from steady.scenes import make_holdout as umbrella_scene
from contour.benchmark import _points
from contour.speed import _projection_hash
from learn import benchmark as linear
from nightburst.experiment import write_csv, write_json
from nightburst.metrics import luma
from nightburst.pipeline import Pipeline, frame_ids, source_hash
from nightburst.real import ROOT
from nightburst.sensor import develop, pack
from nightburst.synthetic import simulate

CONFIG = ROOT / "configs/subpixel.json"
DEFAULT = ROOT / "results/subpixel/benchmark"
VARIANTS = ("E8G", "FLOW", "CUBIC", "E8H")
METHODS = ("E0", "R2", *VARIANTS)
SOURCES = tuple(k for k in previous.SOURCES if k not in ("configs/steady.json", "models/e8.json")) + (
    "configs/subpixel.json", "subpixel/geometry.py", "subpixel/scenes.py",
    "subpixel/motion.py", "subpixel/benchmark.py")


def config():
    return json.loads(CONFIG.read_text(encoding="utf8"))


def _sources():
    return dict(nightburst=source_hash(), **{k: linear._sha(ROOT/k) for k in SOURCES})


def source(spec):
    if spec["name"] == "umbrella":
        return umbrella_scene("umbrella")
    from .scenes import make_holdout
    return make_holdout(spec["name"])


def conditions(cfg):
    """Both the trajectory axis and the condition table follow this order."""
    if (tuple(cfg["methods"]) != METHODS or cfg["counts"] != [2, 4, 8]
            or cfg["frames"] != 8 or cfg["tau"] != 1.):
        raise ValueError("Unexpected subpixel evaluation grid")
    return [(m, n, cfg["tau"]) for m in METHODS for n in ([1] if m == "E0" else cfg["counts"])]


def _variants(pipe):
    from .geometry import variants
    return variants(pipe)


def _motion(scene, geometries, cap):
    from .motion import measure
    return measure(scene, geometries, cap)


def _projections(pipe):
    # Capture the untouched E7 digest before generating any alternative warp.
    original = _projection_hash(pipe.geometry("E7"))
    variants = _variants(pipe)
    if set(variants) != set(VARIANTS):
        raise ValueError("Incomplete geometry ablation")
    hashes = {key: _projection_hash(g) for key, g in variants.items()}
    if hashes["E8G"] != original:
        raise ValueError("Baseline projection changed")
    ref = pipe.ref
    for key, g in variants.items():
        base = variants["E8G"]
        for field in ("values", "variance", "valid", "saturated"):
            if not np.array_equal(g[field][ref], base[field][ref]):
                raise ValueError(f"{key} changed reference {field}")
        for a in g.values():
            a.flags.writeable = False
    for first, second in (("E8G", "CUBIC"), ("FLOW", "E8H")):
        if any(not np.array_equal(variants[first][k], variants[second][k])
               for k in ("flow", "fb", "consistency")):
            raise ValueError(f"Inconsistent motion within {first}/{second}")
    for key in ("FLOW", "E8H"):
        flags = variants[key].get("layered")
        if (flags is None or flags.shape != (len(variants[key]["values"]),)
                or flags.dtype != np.bool_ or flags[ref]):
            raise ValueError(f"Malformed motion-layer flags for {key}")
    if not np.array_equal(variants["FLOW"]["layered"], variants["E8H"]["layered"]):
        raise ValueError("Inconsistent layer assignment in FLOW/E8H")
    return variants, hashes


def _draw(geometries, ref, keys, data, j):
    worst = 0.
    for i, (method, count, tau) in enumerate(keys):
        geom = geometries["E8G" if method in ("E0", "R2") else method]
        indices = frame_ids(len(geom["values"]), ref, count)
        if method == "E0":
            result = linear.e7(geom, ref, "E0", tau, indices)
        elif method == "R2":
            result = linear.r2(geom, ref, tau=tau, indices=indices)
        else:
            result = previous._candidate(geom, ref, tau, indices)
        worst = max(worst, linear._check(result, geom, ref, indices))
        if count == len(geom["values"]):
            # Different samplers need not produce the same residual. Check each
            # diagnostic against its own observations and propagated variance.
            z = result["z"]
            if z.dtype != np.float32 or not np.array_equal(z, previous._residual(geom, ref)):
                raise ValueError(f"{method} reference-relative residual mismatch")
        linear._store(data, i, j, result, ref)
    return worst


def _paired(data, main):
    def contrast(base):
        # The earlier paired estimator uses only entries 2 and 3.
        other = "E8G" if base == "R2" else "R2"
        idx = [main[k] for k in ("E0", other, base, "E8H")]
        return linear.paired(dict(data, outputs=data["outputs"][idx]))
    return dict(paired=contrast("R2"), paired_e8g=contrast("E8G"))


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
        worst = max(worst, _draw(geometries, ref, keys, data, j))
        # Privileged motion labels enter only after all fusion calls for this draw.
        epe = _motion(scene, geometries, cap)
        for key in ("E8G", "FLOW"):
            if (not {"moving", "static", "subject"} <= epe[key].keys()
                    or not all(np.isfinite(v) and v >= 0 for v in epe[key].values())):
                raise ValueError(f"Invalid motion measurement for {key}")
        inputs.append(dict(seed=seed, dn_sha256=hashlib.sha256(np.ascontiguousarray(cap.dn)).hexdigest(),
                           projection_sha256=hashes["E8G"], projections=hashes, epe=epe))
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
