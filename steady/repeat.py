"""Post-hoc sensitivity to new noise draws on the same two motion contours."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np

from contour.speed import _projection_hash
from learn.audit import _require, _table
from nightburst.experiment import write_csv, write_json
from nightburst.pipeline import Pipeline
from nightburst.real import ROOT
from nightburst.sensor import unpack
from nightburst.synthetic import simulate
from refine.real import _read, _sha
from . import benchmark

CONFIG = ROOT / "configs/steady_repeat.json"
DEFAULT = ROOT / "results/steady/repeat"
MAIN = benchmark.DEFAULT
METHODS = ("E8F", "E8G")


def _plan():
    cfg, primary = _read(CONFIG), _read(MAIN / "summary.json")
    frozen = benchmark.config()
    _require(primary["config"] == frozen and primary["sources"] == benchmark._sources(),
             "Primary configuration, code or frozen model changed")
    _require((cfg["blocks"], cfg["block_size"], cfg["count"], cfg["tau"], tuple(cfg["methods"]))
             == (4, 12, 8, 1., METHODS) and (frozen["frames"], frozen["tau"]) == (8, 1.),
             "Post-hoc repeat protocol")
    specs = [s for s in frozen["eval_scenes"] if s["role"] == "holdout"]
    _require(set(cfg["starts"]) == {s["name"] for s in specs}, "Repeat target scenes")
    used = {seed for s in primary["scenes"] for seed in s["seeds"]}
    plans = []
    for spec in specs:
        name = spec["name"]
        start = cfg["starts"][name]
        seeds = list(range(start, start + cfg["blocks"]*cfg["block_size"]))
        _require(start >= 0 and used.isdisjoint(seeds), "Repeated noise seed")
        used.update(seeds)
        record, = (s for s in primary["scenes"] if s["name"] == name)
        _require(all(record[k] == v for k, v in spec.items())
                 and record["seeds"] == list(range(spec["seed"], spec["seed"]+frozen["repeats"])),
                 "Primary noise settings")
        plans.append((spec, seeds, record["archives"]["evidence.npz"]))
    sources = dict(primary_summary=_sha(MAIN/"summary.json"), primary=primary["sources"],
                   protocol=_sha(CONFIG), repeat=_sha(Path(__file__)))
    return cfg, plans, sources


def _support(scene, name, digest):
    path = MAIN/name/"evidence.npz"
    _require(_sha(path) == digest, "Primary evidence digest")
    with np.load(path, allow_pickle=False) as z:
        _require(np.array_equal(z["moving_edge"], scene["masks"]["moving_edge"])
                 and np.array_equal(z["truth"], scene["clean"][scene["ref"]]), "Primary contour or truth")
        mask = z["valid"] & z["moving_edge"]
    _require(mask.any(), "Empty original contour")
    return mask


def _estimate(geom, ref, method, tau):
    if method == "E8F":
        from compact.fusion import fuse
    else:
        from .fusion import fuse
    return fuse(geom, ref, tau=tau)


def _digest(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def _record(cfg, spec, seeds, old_digest):
    scene = benchmark.source(spec)
    ref = scene["ref"]
    mask = _support(scene, spec["name"], old_digest)
    shape = (len(seeds), int(mask.sum()))
    dn = np.empty(shape, np.uint16)
    samples = np.empty((len(METHODS), *shape), np.float32)
    inputs = []
    for j, seed in enumerate(seeds):
        cap = simulate(scene, seed, spec["a"], spec["b"])
        _require(len(cap.dn) == cfg["count"] and cap.white == 4095 and cap.ref == ref
                 and cap.cfa == "RGGB", "Unexpected sensor layout")
        dn[j] = cap.dn[ref][mask]
        geom = Pipeline(cap).geometry("E7")
        inputs.append(dict(seed=seed, dn_sha256=_digest(cap.dn), projection_sha256=_projection_hash(geom)))
        for field in geom.values():
            field.flags.writeable = False
        for m, method in enumerate(METHODS):
            result = _estimate(geom, ref, method, cfg["tau"])
            benchmark.linear._check(result, geom, ref, range(cfg["count"]))
            _require(np.array_equal(unpack(result["invalid"])[mask], dn[j] >= cap.white),
                     "Unexpected invalid sites on prior contour")
            samples[m, j] = unpack(result["image"])[mask]
            del result
    # Use exactly one support for both methods, all four blocks and the pooled result.
    keep = (dn < 4095).all(axis=0)
    _require(keep.any(), "No shared unclipped contour samples")
    return dict(seeds=np.array(seeds, np.int64), raw_shape=np.array(mask.shape, np.int32),
                positions=np.flatnonzero(mask).astype(np.int32), reference_dn=dn, keep=keep,
                outputs=samples), inputs


def _statistics(values, start):
    """Mean of site-specific sample SDs, with a matched delete-one-seed jackknife."""
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 3 or x.shape[0] != 2 or x.shape[1] < 3 or not x.shape[2] or not np.isfinite(x).all():
        raise ValueError("Expected two finite stacks of at least three paired draws")
    n = x.shape[1]
    def measure(samples):
        a, b = samples.std(axis=1, ddof=1).mean(axis=1)
        _require(a > 0., "Undefined E8G/E8F standard deviation ratio")
        return float(a), float(b), float(b/a)
    f, g, ratio = measure(x)
    leave = np.array([measure(np.delete(x, j, axis=1))[2] for j in range(n)])
    se = np.sqrt((n-1)/n * np.square(leave-leave.mean()).sum())
    return dict(start=int(start), count=n, e8f=f, e8g=g, ratio=ratio, ratio_se=float(se))


def _report(out, cfg, spec, seeds, old_digest, verify):
    name = spec["name"]
    data, inputs = _record(cfg, spec, seeds, old_digest)
    keep = data["keep"]
    values = data["outputs"][:, :, keep]
    size = cfg["block_size"]
    blocks = [_statistics(values[:, j:j+size], seeds[j]) for j in range(0, len(seeds), size)]
    pooled = _statistics(values, seeds[0])
    folder = out/name
    path = folder/"evidence.npz"
    if verify:
        with np.load(path, allow_pickle=False) as z:
            _require(set(z.files) == data.keys(), f"{name} array names")
            for key, actual in data.items():
                saved = z[key]
                _require(saved.dtype == actual.dtype and np.array_equal(saved, actual),
                         f"{name} replayed array {key}")
    else:
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **data)
    return dict(name=name, title=spec["title"], a=spec["a"], b=spec["b"], seeds=seeds,
                original_pixels=len(keep), excluded_pixels=int((~keep).sum()), pixels=int(keep.sum()),
                blocks=blocks, pooled=pooled, inputs=inputs, primary_evidence_sha256=old_digest,
                evidence_sha256=_sha(path), arrays_sha256={k: _digest(v) for k, v in data.items()})


def run(out: Path = DEFAULT, verify=False) -> dict:
    """Generate or rerun every draw and compare it read-only with the archived evidence."""
    out = Path(out).resolve()
    main = MAIN.resolve()
    _require(not out.is_relative_to(main) and not main.is_relative_to(out), "Keep primary results separate")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cfg, plans, sources = _plan()
    scenes = [_report(out, cfg, *plan, verify) for plan in plans]
    _require(_plan()[2] == sources, "Frozen inputs changed during repeat")
    summary = dict(posthoc=True, changes_acceptance=False, config=cfg, sources=sources, scenes=scenes)
    rows = [dict(name=s["name"], group=str(j+1) if j < len(s["blocks"]) else "pooled", **stats)
            for s in scenes for j, stats in enumerate([*s["blocks"], s["pooled"]])]
    if verify:
        _require(summary == _read(out/"summary.json"), "Repeat summary or fingerprints differ")
        _table(out/"metrics.csv", rows)
    else:
        write_csv(out/"metrics.csv", rows)
        write_json(out/"summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    report = run(args.out, verify=args.verify)
    for scene in report["scenes"]:
        print(scene["name"], scene["pooled"])
