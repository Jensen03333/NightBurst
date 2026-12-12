"""Stage six paired RAW measurements. All algorithms share one projection per seed."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from contour.benchmark import _points
from contour.scenes import make_holdout as market_scene
from contour.speed import _projection_hash
from learn import benchmark as prior
from nightburst.experiment import write_csv, write_json
from nightburst.metrics import luma
from nightburst.pipeline import Pipeline, frame_ids, source_hash
from nightburst.real import ROOT
from nightburst.sensor import develop, pack
from nightburst.synthetic import simulate

CONFIG = ROOT / "configs/compact.json"
DEFAULT = ROOT / "results/compact/benchmark"
METHODS = ("E0", "E7", "R2", "E8", "E8F")
SOURCES = ("configs/compact.json", "models/e8.json", "models/e8f.json", "refine/scenes.py",
           "refine/real.py", "contour/scenes.py", "contour/fusion.py", "contour/benchmark.py",
           "contour/speed.py", "learn/benchmark.py", "learn/fusion.py", "compact/scenes.py",
           "compact/fusion.py", "compact/benchmark.py")


def config():
    return json.loads(CONFIG.read_text(encoding="utf8"))


def _sources():
    return dict(nightburst=source_hash(), **{key: prior._sha(ROOT / key) for key in SOURCES})


def source(spec):
    if spec["name"] == "market":
        return market_scene("market")
    from .scenes import make_holdout
    return make_holdout(spec["name"])


def conditions(cfg):
    """The condition order is also the first axis of evidence.npz."""
    if (tuple(cfg["methods"]) != METHODS or cfg["counts"] != [2, 4, 8]
            or cfg["tau"] != 1. or cfg["frames"] != 8):
        raise ValueError("Unexpected fixed operating points")
    return [(m, n, cfg["tau"]) for m in METHODS for n in ([1] if m == "E0" else cfg["counts"])]


def _learned(geom, ref, method, tau, indices):
    if method == "E8":
        from learn.fusion import fuse
    elif method == "E8F":
        from .fusion import fuse
    else:
        raise ValueError(method)
    return fuse(geom, ref, tau=tau, indices=indices)


def _draw(geom, ref, keys, data, j):
    """Keep geometry read-only and check weights before discarding the auxiliaries."""
    for array in geom.values():
        array.flags.writeable = False
    worst, residual = 0., None
    for i, (method, n, tau) in enumerate(keys):
        indices = frame_ids(len(geom["values"]), ref, n)
        if method in ("E0", "E7"):
            result = prior.e7(geom, ref, method, tau, indices)
        elif method == "R2":
            result = prior.r2(geom, ref, tau=tau, indices=indices)
        else:
            result = _learned(geom, ref, method, tau, indices)
        worst = max(worst, prior._check(result, geom, ref, indices))
        if n == len(geom["values"]):
            z = result["z"]
            if z.shape != geom["values"].shape or z.dtype != np.float32 or not np.isfinite(z).all():
                raise ValueError(f"Invalid full-burst residual for {method}")
            if method == "E7":
                residual = z
            elif not np.array_equal(z, residual):
                raise ValueError(f"Reference-relative residual mismatch for {method}")
        prior._store(data, i, j, result, ref)
    return worst


def _paired(data, main, baseline):
    # The stage-five routine takes a four-method array, comparing entries 3 and 2.
    indices = [main[k] for k in ("E0", "E7", baseline, "E8F")]
    return prior.paired(dict(data, outputs=data["outputs"][indices]))


def _evaluate(task):
    out, cfg, spec = task
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    keys = conditions(cfg)
    main = {key[0]: i for i, key in enumerate(keys) if prior._is_main(key, cfg)}
    folder = out / spec["name"]
    folder.mkdir(parents=True, exist_ok=True)
    scene, ref = source(spec), cfg["ref"]
    shape = tuple(reversed(cfg["size"]))
    if (scene["ref"] != ref or scene["cfa"] != "RGGB"
            or scene["clean"].shape != (cfg["frames"], *shape)):
        raise ValueError("Unexpected sensor layout")
    seeds = list(range(spec["seed"], spec["seed"] + cfg["repeats"]))
    truth = scene["clean"][ref]
    valid = truth < 1.
    data = dict(truth=truth, valid=valid, **{k: scene["masks"][k] for k in prior.REGIONS})
    data.update(prior._allocate(len(keys), len(seeds), shape))
    inputs, max_error = [], 0.
    for j, seed in enumerate(seeds):
        cap = simulate(scene, seed, spec["a"], spec["b"])
        valid &= cap.dn[ref] < cap.white
        geom = Pipeline(cap).geometry("E7")
        inputs.append(dict(seed=seed, dn_sha256=hashlib.sha256(np.ascontiguousarray(cap.dn)).hexdigest(),
                           projection_sha256=_projection_hash(geom)))
        max_error = max(max_error, _draw(geom, ref, keys, data, j))
        del geom
    pixels = {k: int((valid & data[k]).sum()) for k in prior.REGIONS}
    if not all(pixels.values()):
        raise ValueError("Empty shared measurement region")
    curve, draws = [], []
    target = luma(develop(pack(truth)))
    for i, key in enumerate(keys):
        row, detail = prior._summarize(data, data, i, spec["name"], key, target, seeds)
        curve.append(row)
        draws.extend(detail)
    rows = [curve[main[m]] for m in METHODS]
    archive = folder / "evidence.npz"
    np.savez_compressed(archive, **data)
    report = dict(**spec, seeds=seeds, inputs=inputs, points=_points(scene, valid),
                  valid_pixels=int(valid.sum()), pixels=pixels, curve=curve, rows=rows,
                  paired=_paired(data, main, "R2"), paired_e8=_paired(data, main, "E8"),
                  collapse=prior.collapse(data, rows[-1]), max_reconstruction_error=float(max_error),
                  archives={archive.name: prior._sha(archive)})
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
        scenes = [_evaluate(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            scenes = list(pool.map(_evaluate, tasks))
    if sources != _sources():
        raise ValueError("Code, configuration or models changed during evaluation")
    result = dict(config=cfg, scenes=scenes, sources=sources)
    write_csv(out / "metrics.csv", [r for s in scenes for r in s["curve"]])
    write_json(out / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify:
        run(args.out, args.jobs)
    from .audit import verify
    print(verify(args.out))
