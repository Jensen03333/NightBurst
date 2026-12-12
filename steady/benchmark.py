"""Fixed operating points for E8G (E8.2) and all five archived baselines."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from compact import benchmark as compact
from compact.scenes import make_holdout as lantern_scene
from contour.benchmark import _points
from contour.speed import _projection_hash
from learn import benchmark as linear
from nightburst.experiment import write_csv, write_json
from nightburst.fusion import EPS
from nightburst.metrics import luma
from nightburst.pipeline import Pipeline, frame_ids, source_hash
from nightburst.real import ROOT
from nightburst.sensor import develop, pack
from nightburst.synthetic import simulate

CONFIG = ROOT / "configs/steady.json"
DEFAULT = ROOT / "results/steady/benchmark"
METHODS = (*compact.METHODS, "E8G")
SOURCES = tuple(k for k in compact.SOURCES if k != "configs/compact.json") + (
    "configs/steady.json", "steady/fusion.py", "steady/scenes.py", "steady/benchmark.py")
COMPARISONS = {"paired": "R2", "paired_e8": "E8", "paired_e8f": "E8F"}


def config():
    return json.loads(CONFIG.read_text(encoding="utf8"))


def _sources():
    return dict(nightburst=source_hash(), **{k: linear._sha(ROOT/k) for k in SOURCES})


def source(spec):
    if spec["name"] == "lantern":
        return lantern_scene("lantern")
    from .scenes import make_holdout
    return make_holdout(spec["name"])


def conditions(cfg):
    if tuple(cfg["methods"]) != METHODS:
        raise ValueError("Unexpected E8G method order")
    old = compact.conditions(dict(cfg, methods=list(compact.METHODS)))
    return old + [("E8G", n, cfg["tau"]) for n in cfg["counts"]]


def _candidate(geom, ref, tau, indices):
    from .fusion import fuse
    return fuse(geom, ref, tau=tau, indices=indices)


def _residual(geom, ref):
    """The same unguided diagnostic as E7, independent of any candidate features."""
    u, v, good = (geom[k] for k in ("values", "variance", "valid"))
    use = good & good[ref] & ~geom["saturated"][ref]
    return np.divide(abs(u-u[ref]), np.sqrt(v+v[ref]+EPS), out=np.zeros_like(u), where=use)


def _draw(geom, ref, keys, data, j):
    # All baseline conditions are a prefix. The previous runner freezes the
    # shared projection and checks their eight-frame residuals against E7.
    start = keys.index(("E8G", 2, 1.))
    worst = compact._draw(geom, ref, keys[:start], data, j)
    for i, (_, count, tau) in enumerate(keys[start:], start):
        indices = frame_ids(len(geom["values"]), ref, count)
        result = _candidate(geom, ref, tau, indices)
        worst = max(worst, linear._check(result, geom, ref, indices))
        if count == len(geom["values"]):
            z = result["z"]
            if z.dtype != np.float32 or not np.array_equal(z, _residual(geom, ref)):
                raise ValueError("E8G reference-relative residual mismatch")
        linear._store(data, i, j, result, ref)
    return worst


def _paired(data, main):
    # The common jackknife function expects [single, E7, baseline, candidate].
    def contrast(base):
        indices = [main[k] for k in ("E0", "E7", base, "E8G")]
        return linear.paired(dict(data, outputs=data["outputs"][indices]))
    return {name: contrast(base) for name, base in COMPARISONS.items()}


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
        geom = Pipeline(cap).geometry("E7")
        inputs.append(dict(seed=seed, dn_sha256=hashlib.sha256(np.ascontiguousarray(cap.dn)).hexdigest(),
                           projection_sha256=_projection_hash(geom)))
        worst = max(worst, _draw(geom, ref, keys, data, j))
        del geom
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
