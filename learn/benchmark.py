"""Paired E0, E7, R2 and E8 RAW measurements on a common projection per draw."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from contour.benchmark import _points
from contour.fusion import fuse as r2
from contour.scenes import make_holdout as market_scene
from contour.speed import _projection_hash
from nightburst.experiment import write_csv, write_json
from nightburst.fusion import fuse as e7
from nightburst.metrics import edge_width, luma, sign_contrast, ssim_y
from nightburst.pipeline import Pipeline, frame_ids, source_hash
from nightburst.real import ROOT
from nightburst.sensor import develop, pack, unpack
from nightburst.synthetic import simulate
from refine.real import _reconstruct

CONFIG = ROOT / "configs/learn.json"
DEFAULT = ROOT / "results/learn/benchmark"
METHODS = ("E0", "E7", "R2", "E8")
REGIONS = ("moving_edge", "moving_dark", "motion", "wall", "sign", "edge", "flat")
FIELDS = ("outputs", "neff", "ref_weight", "fallback")
METRICS = dict(edge_sigma="moving_edge", edge_mae="moving_edge", motion_mae="motion",
               dark_sigma="moving_dark", wall_sigma="wall")
SHIFTS = ("shift_r", "shift_gr", "shift_gb", "shift_b")
INTERPOLATE = ("edge_mae", "motion_mae", "edge_sigma", "sign_contrast", "edge_px")
SOURCES = ("configs/learn.json", "models/e8.json", "refine/scenes.py", "refine/real.py",
           "contour/scenes.py", "contour/fusion.py", "contour/benchmark.py", "contour/speed.py",
           "learn/scenes.py", "learn/fusion.py", "learn/benchmark.py")


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _sources():
    return dict(nightburst=source_hash(), **{key: _sha(ROOT / key) for key in SOURCES})


def config():
    return json.loads(CONFIG.read_text(encoding="utf8"))


def source(spec):
    if spec["name"] == "market":
        return market_scene("market")
    from .scenes import make_holdout
    return make_holdout(spec["name"])


def _prepare(geom, ref, indices):
    from .fusion import Prepared
    return Prepared(geom, ref, indices=indices)


def conditions(cfg):
    yield "E0", 1, cfg["tau"]
    for method in METHODS[1:]:
        for count in cfg["counts"]:
            for tau in (cfg["grid"] if count == cfg["frames"] else [cfg["tau"]]):
                yield method, count, tau


def _is_main(key, cfg):
    method, count, tau = key
    return count == (1 if method == "E0" else cfg["frames"]) and tau == cfg["tau"]


def _allocate(n, repeats, shape):
    return {k: np.empty((n, repeats, *shape), dtype=bool if k == "fallback" else np.float32)
            for k in FIELDS}


def _store(data, i, j, result, ref):
    for k, a in (("outputs", result["image"]), ("neff", result["neff"]),
                 ("ref_weight", result["weights"][ref]), ("fallback", result["fallback"])):
        data[k][i, j] = unpack(a)


def _draws(images, truth, selected, values, target, seeds, fields):
    draws = []
    valid, motion, edge = (selected[k] for k in ("valid", "motion", "moving_edge"))
    for j, seed in enumerate(seeds):
        err = images[j, valid].astype(float) - truth[valid]
        rendered = luma(develop(pack(images[j])))
        draws.append(dict(**fields, seed=seed,
                          psnr_db=float(-10 * np.log10(max(1e-20, np.mean(err*err)))),
                          ssim_y=ssim_y(rendered, target),
                          motion_neff=float(values["neff"][j, motion].mean(dtype=float)),
                          edge_neff=float(values["neff"][j, edge].mean(dtype=float)),
                          edge_ref_weight=float(values["ref_weight"][j, edge].mean(dtype=float)),
                          fallback_rate=float(values["fallback"][j, valid].mean())))
    return draws


def _summarize(data, arrays, idx, name, key, target, seeds):
    method, count, tau = key
    fields = dict(name=name, method=method, count=count, tau=tau)
    selected = {k: data["valid"] & data[k] for k in REGIONS}
    selected["valid"] = data["valid"]
    values = {k: arrays[k][idx] for k in FIELDS}
    images, truth = values["outputs"], data["truth"]
    draws = _draws(images, truth, selected, values, target, seeds, fields)
    mean = images.mean(axis=0, dtype=float)
    sigma = images.std(axis=0, dtype=float, ddof=1)
    error = mean - truth
    row = dict(**fields, repeats=len(seeds))
    for k, region in METRICS.items():
        arr = sigma if k.endswith("_sigma") else np.abs(error)
        row[k] = float(arr[selected[region]].mean())
    row.update(edge_px=edge_width(mean, data["edge"]),
               sign_contrast=sign_contrast(mean, selected["sign"]))
    for k in ("motion_neff", "edge_neff", "edge_ref_weight", "fallback_rate", "psnr_db", "ssim_y"):
        row[k] = float(np.mean([draw[k] for draw in draws]))
    packed, mask = pack(error), pack(selected["flat"])
    for k, ch, use in zip(SHIFTS, np.moveaxis(packed, -1, 0), np.moveaxis(mask, -1, 0), strict=True):
        if not use.any():
            raise ValueError("Missing flat-field Bayer phase")
        row[k] = float(ch[use].mean())
    return row, draws


def paired(data):
    """Joint leave-one-seed-out errors for E8 minus R2, at the deployment point."""
    n = data["outputs"].shape[1]
    if n < 3:
        raise ValueError("At least three paired draws required")
    results = {}
    for key, region in METRICS.items():
        use = data[region] & data["valid"]
        truth = data["truth"][use]

        def stats(method):
            values = data["outputs"][METHODS.index(method)][:, use].astype(float)
            mean = values.mean(axis=0)
            deleted = (n*mean - values) / (n-1)
            if key.endswith("_sigma"):
                ss = np.square(values - mean).sum(axis=0)
                leave_ss = np.maximum(0., ss - (values - mean)*(values - deleted))
                return np.sqrt(ss/(n-1)).mean(), np.sqrt(leave_ss/(n-2)).mean(axis=1)
            return abs(mean-truth).mean(), abs(deleted-truth).mean(axis=1)

        a, leave_a = stats("R2")
        b, leave_b = stats("E8")
        if a <= 0 or (leave_a <= 0).any():
            raise ValueError(f"Undefined ratio for {key}")
        def se(values):
            return float(np.sqrt(n-1) * values.std())
        results[key] = dict(ratio=float(b/a), delta=float(b-a),
                            ratio_se=se(leave_b/leave_a), delta_se=se(leave_b-leave_a))
    return results


def matched(curve, frames=8):
    """Interpolate against achieved wall noise. Never extrapolate, even for a flat curve."""
    traces = {}
    for method in ("R2", "E8"):
        grouped = {}
        for row in curve:
            if row["method"] == method and row["count"] == frames:
                grouped.setdefault(row["wall_sigma"], []).append([row[k] for k in INTERPOLATE])
        if not grouped:
            return None
        # The mean of tied responses does not depend on grid enumeration order.
        traces[method] = [(sigma, np.mean(grouped[sigma], axis=0)) for sigma in sorted(grouped)]
    low = max(a[0][0] for a in traces.values())
    high = min(a[-1][0] for a in traces.values())
    if high < low:
        return None
    target = (low + high) / 2
    interpolated = {}
    for method, trace in traces.items():
        noise, responses = zip(*trace)
        interpolated[method] = {k: float(np.interp(target, noise, values))
                                for k, values in zip(INTERPOLATE, np.array(responses).T, strict=True)}
    base, estimate = (interpolated[k]["edge_mae"] for k in ("R2", "E8"))
    return dict(low=low, high=high, sigma=target, interpolated=interpolated,
                ratio=estimate/base if base > 0 else None, delta=estimate-base)


def collapse(data, row):
    """Check for an identity solution on the moving region, independently of MAE."""
    motion = data["motion"] & data["valid"]
    w = data["ref_weight"][-1][:, motion]
    diff = abs(data["outputs"][-1][:, motion].astype(float) - data["outputs"][0][:, motion])
    return dict(**{k: row[k] for k in ("motion_neff", "edge_neff", "edge_ref_weight", "fallback_rate")},
                motion_ref_ge_95_rate=float((w >= .95).mean()), motion_ref_weight=float(w.mean(dtype=float)),
                ref_only_rate=float((diff == 0).mean()), mean_abs_change=float(diff.mean()),
                max_abs_change=float(diff.max()))


def _solve(geom, ref, keys):
    """Use one prepared E8 model evaluation per frame count and noise draw."""
    prepared, previous = None, None
    for method, count, tau in keys:
        indices = frame_ids(len(geom["values"]), ref, count)
        if method in ("E0", "E7"):
            result = e7(geom, ref, method, tau, indices)
        elif method == "R2":
            result = r2(geom, ref, tau=tau, indices=indices)
        elif method == "E8":
            if previous != count:
                prepared = _prepare(geom, ref, indices)
                previous = count
            result = prepared.result(tau=tau)
        else:
            raise ValueError(method)
        yield result, indices


def _check(result, geom, ref, indices):
    weights = result["weights"]
    disabled = set(range(len(weights))) - set(indices)
    if any(weights[i].any() for i in disabled):
        raise ValueError("Disabled temporal observation was used")
    for i in indices:
        if i != ref and weights[i][geom["consistency"][i] <= 0].any():
            raise ValueError("Zero-confidence temporal observation was used")
    fields = {k: result[k] for k in ("image", "weights", "neff", "fallback", "invalid")}
    return _reconstruct(fields, geom, ref)


def _evaluate(task):
    out, cfg, spec = task
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    name, ref = spec["name"], cfg["ref"]
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    scene = source(spec)
    truth = scene["clean"][ref]
    if (scene["ref"] != ref or scene["cfa"] != "RGGB"
            or scene["clean"].shape != (cfg["frames"], *reversed(cfg["size"]))):
        raise ValueError("Unexpected RAW layout")
    keys = list(conditions(cfg))
    main = [key for key in keys if _is_main(key, cfg)]
    extra = [key for key in keys if key not in main]
    if [key[0] for key in main] != list(METHODS) or len(set(keys)) != len(keys):
        raise ValueError("Incomplete or duplicate condition grid")
    seeds = list(range(spec["seed"], spec["seed"] + cfg["repeats"]))
    valid = truth < 1.
    data = dict(truth=truth, valid=valid, **{k: scene["masks"][k] for k in REGIONS})
    data.update(_allocate(len(main), len(seeds), truth.shape))
    sweep = _allocate(len(extra), len(seeds), truth.shape)
    locations = [(data, main.index(k)) if k in main else (sweep, extra.index(k)) for k in keys]
    max_error = 0.
    inputs = []
    for j, seed in enumerate(seeds):
        cap = simulate(scene, seed, spec["a"], spec["b"])
        valid &= cap.dn[ref] < cap.white
        g = Pipeline(cap).geometry("E7")
        inputs.append(dict(seed=seed, dn_sha256=hashlib.sha256(np.ascontiguousarray(cap.dn)).hexdigest(),
                           projection_sha256=_projection_hash(g)))
        for a in g.values():
            a.flags.writeable = False
        residual = None
        for (result, indices), (arrays, i) in zip(_solve(g, ref, keys), locations, strict=True):
            max_error = max(max_error, _check(result, g, ref, indices))
            if arrays is data and i == 1:
                residual = result["z"]
            if arrays is data and i > 1 and not np.array_equal(residual, result["z"]):
                raise ValueError(f"Reference-relative residual mismatch for {METHODS[i]}")
            _store(arrays, i, j, result, ref)
        del result, g, residual
    if not all((valid & data[k]).any() for k in REGIONS):
        raise ValueError("Empty shared measurement region")
    target = luma(develop(pack(truth)))
    curve, rows, draws = [], [], []
    for key, (arrays, i) in zip(keys, locations, strict=True):
        row, detail = _summarize(data, arrays, i, name, key, target, seeds)
        curve.append(row)
        draws.extend(detail)
        if key in main:
            rows.append(row)
    archives = {}
    for file, arrays in (("evidence.npz", data), ("sweep.npz", sweep)):
        path = folder / file
        np.savez_compressed(path, **arrays)
        archives[file] = _sha(path)
    result = dict(**spec, seeds=seeds, inputs=inputs, points=_points(scene, valid),
                  pixels={k: int((valid & data[k]).sum()) for k in REGIONS}, valid_pixels=int(valid.sum()),
                  rows=rows, curve=curve, paired=paired(data), matched=matched(curve, cfg["frames"]),
                  collapse=collapse(data, rows[-1]), max_reconstruction_error=float(max_error),
                  archives=archives)
    write_csv(folder / "metrics.csv", curve)
    write_csv(folder / "draws.csv", draws)
    write_json(folder / "summary.json", result)
    print(name, len(seeds), "draws across", len(keys), "conditions", flush=True)
    return result


def run(out: Path = DEFAULT, jobs=2) -> dict:
    out = Path(out).resolve()
    if jobs not in (1, 2):
        raise ValueError("Specify one or two workers")
    cfg = config()
    if tuple(cfg["methods"]) != METHODS:
        raise ValueError("Unexpected method order")
    sources = _sources()
    tasks = [(out, cfg, s) for s in cfg["eval_scenes"]]
    if jobs == 1:
        scenes = [_evaluate(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            scenes = list(pool.map(_evaluate, tasks))
    if sources != _sources():
        raise ValueError("Code, configuration or model changed during evaluation")
    result = dict(config=cfg, scenes=scenes, sources=sources)
    write_csv(out / "metrics.csv", [row for scene in scenes for row in scene["curve"]])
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
