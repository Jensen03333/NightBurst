"""Independent read-only replay of the E8 benchmark evidence, without model inference."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from contour.scenes import make_holdout as market_scene
from nightburst.metrics import edge_width, luma, sign_contrast, ssim_y
from nightburst.pipeline import Capture, Pipeline, source_hash
from nightburst.scene import observe
from nightburst.sensor import develop, pack

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/learn.json"
DEFAULT = ROOT / "results/learn/benchmark"
PREVIOUS = ROOT / "results/contour/benchmark"
METHODS = ("E0", "E7", "R2", "E8")
FILES = ("configs/learn.json", "models/e8.json", "refine/scenes.py", "refine/real.py",
         "contour/scenes.py", "contour/fusion.py", "contour/benchmark.py", "contour/speed.py",
         "learn/scenes.py", "learn/fusion.py", "learn/benchmark.py")
REGIONS = ("edge", "sign", "wall", "flat", "motion", "moving_edge", "moving_dark")
MEASURES = {"wall_sigma": "wall", "edge_sigma": "moving_edge", "edge_mae": "moving_edge",
            "dark_sigma": "moving_dark", "motion_mae": "motion"}


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


def _require(ok, msg):
    if not ok:
        raise ValueError(msg)


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _sources():
    return {"nightburst": source_hash(), **{file: _digest(ROOT / file) for file in FILES}}


def _match(actual, expected, label):
    if isinstance(expected, dict):
        _require(isinstance(actual, dict) and actual.keys() == expected.keys(), label + " keys")
        for key, value in expected.items():
            _match(actual[key], value, f"{label}.{key}")
    elif expected is None or isinstance(expected, str):
        _require(actual == expected, label)
    else:
        _require(type(actual) in (float, int) and math.isfinite(actual)
                 and math.isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-12),
                 f"{label} expected {expected}, received {actual}")


def _table(path, rows=None):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        records = list(reader)
    _require(columns and len(set(columns)) == len(columns) and
             all(None not in r and None not in r.values() for r in records), f"Malformed {path}")
    if rows is not None:
        _require(records == [{k: str(v) for k, v in r.items()} for r in rows], f"CSV {path}")
    return records


def _grid(cfg):
    point = cfg["tau"]
    keys = [("E0", 1, point)]
    for method in METHODS[1:]:
        keys.extend((method, n, tau) for n in cfg["counts"]
                    for tau in (cfg["grid"] if n == cfg["frames"] else (point,)))
    primary = [(m, 1 if m == "E0" else cfg["frames"], point) for m in METHODS]
    _require(set(primary) <= set(keys) and len(keys) == len(set(keys)), "Condition grid")
    return keys, primary


def _archive(path, digest, size, repeats, n, main):
    _require(_digest(path) == digest, f"Archive SHA256 {path}")
    shape = tuple(reversed(size))
    masks = ("truth", "valid", *REGIONS) if main else ()
    fields = {k: shape for k in masks}
    fields.update({k: (n, repeats, *shape) for k in ("outputs", "neff", "ref_weight", "fallback")})
    data = {}
    with np.load(path, allow_pickle=False) as z:
        _require(set(z.files) == fields.keys(), f"Archive keys {path}")
        for k, dims in fields.items():
            a = z[k]
            dtype = np.float32 if k in ("truth", "outputs", "neff", "ref_weight") else bool
            _require(a.shape == dims and a.dtype == dtype and np.isfinite(a).all(),
                     f"{path} invalid {k}")
            data[k] = a
    return data


def _scene(name):
    if name == "market":
        return market_scene(name)
    from .scenes import make_holdout
    return make_holdout(name)


def _reference(data, record, cfg):
    """Regenerate the known sensor observations and E7 projection, without any fusion."""
    scene = _scene(record["name"])
    ref, valid = cfg["ref"], data["valid"]
    truth = data["truth"]
    _require(scene["ref"] == ref and scene["cfa"] == "RGGB"
             and scene["clean"].shape == (cfg["frames"], *truth.shape)
             and np.array_equal(scene["clean"][ref], truth), "Reference truth")
    for k in REGIONS:
        _require(np.array_equal(data[k], scene["masks"][k]) and (valid & data[k]).any(),
                 f"Reference mask {k}")
    _require(record["valid_pixels"] == int(valid.sum())
             and record["pixels"] == {k: int((valid & data[k]).sum()) for k in REGIONS}, "ROI sizes")
    points = record["points"]
    _require(all(points.get(k) == v for k, v in scene["points"].items()), "Scene landmarks")
    for key, region in (("dark", "moving_dark"), ("contour", "moving_edge")):
        x, y = points[key]
        _require(0 <= y < truth.shape[0] and 0 <= x < truth.shape[1]
                 and valid[y, x] and data[region][y, x], f"Landmark {key}")
    refs = []
    inputs = []
    for seed in record["seeds"]:
        dn = observe(scene, seed=seed, a=record["a"], b=record["b"])
        refs.append(dn[ref].copy())
        g = Pipeline(Capture(dn, ref=ref, a=record["a"], b=record["b"])).geometry("E7")
        h = hashlib.sha256()
        for key in sorted(g):
            a = g[key]
            h.update(f"{key}:{a.dtype.str}:{a.shape}\n".encode())
            h.update(a.tobytes(order="C"))
        inputs.append(dict(seed=seed, dn_sha256=hashlib.sha256(dn.tobytes()).hexdigest(),
                           projection_sha256=h.hexdigest()))
    _require(inputs == record["inputs"], "Sensor or geometry digest")
    raw = np.stack(refs)
    good = raw < 4095
    _require(np.array_equal(valid, (truth < 1.) & good.all(axis=0)), "Common validity")
    reference = (raw.astype(np.float32)-64) / 4031
    _require(np.array_equal(reference, data["outputs"][0])
             and all(np.array_equal(data[k][0], good) for k in ("neff", "fallback", "ref_weight")),
             "E0 reference trace")
    return good


def _previous(data, record):
    """The reused validation scene must match the previous stage when the seeds coincide."""
    if record["name"] != "market":
        return 0
    cfg = _read(ROOT / "configs/contour.json")
    spec, = (s for s in cfg["scenes"] if s["name"] == "market")
    if any(record[k] != spec[k] for k in ("a", "b", "seed")) or len(record["seeds"]) != cfg["repeats"]:
        return 0
    with np.load(PREVIOUS / "market/evidence.npz", allow_pickle=False) as old:
        for field in ("truth", "valid", "moving_edge", "moving_dark", "motion", "wall", "edge", "sign"):
            _require(np.array_equal(data[field], old[field]), f"Previous validation {field}")
        for field in ("outputs", "neff", "ref_weight", "fallback"):
            old_values = old[field]
            for current, earlier in ((0, 0), (1, 1), (2, 3)):
                _require(np.array_equal(data[field][current], old_values[earlier]),
                         f"Previous validation {field} {METHODS[current]}")
    return 3*len(record["seeds"])


def _support(data, values, good, count):
    images, fallback = values["outputs"], values["fallback"]
    n, w = values["neff"], values["ref_weight"]
    _require((images[~good] == 1.).all() and not fallback[~good].any()
             and (n[~good] == 0).all() and (w[~good] == 0).all(), "Saturation policy")
    _require((images[fallback] == data["outputs"][0][fallback]).all()
             and (w[fallback] == 1.).all() and np.allclose(n[fallback], 1.), "Fallback policy")
    _require(n[good].min() >= .99999 and n.max() <= count + 1.e-5 and 0. <= w.min()
             and w.max() <= 1., "Support bounds")
    if count > 1:
        # For fixed reference weight, the remaining mass can be on one auxiliary
        # or distributed uniformly. These are the two limiting sums of squares.
        n, w = n[good], w[good].astype(float)
        _require((n * (w*w + (1.-w)**2) >= 1.-1e-5).all()
                 and (n * (w*w + (1.-w)**2/(count-1)) <= 1.+1e-5).all(), "Inconsistent support")


def _measure(data, values, row, draws, seeds, target):
    masks = {k: data["valid"] & data[k] for k in REGIONS}
    truth, valid = data["truth"], data["valid"]
    y = values["outputs"]
    avg = np.zeros_like(truth, float)
    m2 = np.zeros_like(avg)
    records = []
    for j, (sample, seed, saved) in enumerate(zip(y, seeds, draws, strict=True)):
        delta = sample - avg
        avg += delta / (j + 1)
        m2 += delta * (sample - avg)
        diff = sample[valid].astype(float) - truth[valid]
        scores = dict(psnr_db=-10 * math.log10(max(1e-20, np.square(diff).mean())),
                      ssim_y=ssim_y(luma(develop(pack(sample))), target),
                      motion_neff=values["neff"][j][masks["motion"]].mean(dtype=float),
                      edge_neff=values["neff"][j][masks["moving_edge"]].mean(dtype=float),
                      edge_ref_weight=values["ref_weight"][j][masks["moving_edge"]].mean(dtype=float),
                      fallback_rate=values["fallback"][j][valid].mean())
        identity = {k: str(row[k]) for k in ("name", "method", "count", "tau")}
        identity["seed"] = str(seed)
        _require(saved.keys() == scores.keys() | identity.keys()
                 and all(saved[k] == v for k, v in identity.items()), "Draw identity")
        _match({k: float(saved[k]) for k in scores}, scores, f"Draw {seed}")
        records.append(scores)
    expected = {k: row[k] for k in ("name", "method", "count", "tau")}
    expected.update(repeats=len(seeds), edge_px=edge_width(avg, data["edge"]),
                    sign_contrast=sign_contrast(avg, masks["sign"]))
    expected.update({k: np.mean([r[k] for r in records]) for k in records[0]})
    bias = avg - truth
    sd = np.sqrt(np.maximum(m2/(len(seeds)-1), 0.))
    for k, region in MEASURES.items():
        expected[k] = (sd if k.endswith("_sigma") else abs(bias))[masks[region]].mean()
    for k, dy, dx in (("r", 0, 0), ("gr", 0, 1), ("gb", 1, 0), ("b", 1, 1)):
        use = masks["flat"][dy::2, dx::2]
        _require(use.any(), f"Missing flat phase {k}")
        expected["shift_" + k] = bias[dy::2, dx::2][use].mean()
    _match(row, expected, f'{row["method"]}/{row["count"]}/{row["tau"]}')


def _paired(data):
    n = data["outputs"].shape[1]
    summary = {}
    for field, region in MEASURES.items():
        use = data[region] & data["valid"]
        samples = data["outputs"][2:, :, use].astype(float)
        def contrast(x):
            if field.endswith("_sigma"):
                base, new = x.std(axis=1, ddof=1).mean(axis=1)
            else:
                base, new = abs(x.mean(axis=1) - data["truth"][use]).mean(axis=1)
            _require(base > 0., f"Undefined ratio {field}")
            return new / base, new - base
        r, d = contrast(samples)
        deleted = np.asarray([contrast(np.delete(samples, i, axis=1)) for i in range(n)])
        sr, sd = np.sqrt((n-1)/n * ((deleted - deleted.mean(axis=0))**2).sum(axis=0))
        summary[field] = dict(ratio=r, delta=d, ratio_se=sr, delta_se=sd)
    return summary


def _matched(curve, frames):
    by_method = {}
    for method in ("R2", "E8"):
        groups = {}
        for row in curve:
            if (row["method"], row["count"]) == (method, frames):
                groups.setdefault(row["wall_sigma"], []).append(row)
        if not groups:
            return None
        by_method[method] = groups
    low = max(min(x) for x in by_method.values())
    high = min(max(x) for x in by_method.values())
    if low > high:
        return None
    sigma = .5*(low+high)
    values = {}
    for method, points in by_method.items():
        lo = max(x for x in points if x <= sigma)
        hi = min(x for x in points if x >= sigma)
        fraction = (sigma-lo)/(hi-lo) if hi > lo else 0.
        metrics = {}
        for k in ("edge_mae", "motion_mae", "edge_sigma", "sign_contrast", "edge_px"):
            a, b = (sum(p[k] for p in points[t])/len(points[t]) for t in (lo, hi))
            metrics[k] = (1-fraction)*a + fraction*b
        values[method] = metrics
    a, b = (values[k]["edge_mae"] for k in ("R2", "E8"))
    return dict(low=low, high=high, sigma=sigma, interpolated=values,
                ratio=b/a if a > 0 else None, delta=b-a)


def _collapse(data):
    valid = data["valid"]
    motion, edge = (valid & data[k] for k in ("motion", "moving_edge"))
    weight = data["ref_weight"][3]
    n = data["neff"][3]
    change = abs(data["outputs"][3].astype(float) - data["outputs"][0])[:, motion]
    return dict(motion_neff=n[:, motion].mean(dtype=float), edge_neff=n[:, edge].mean(dtype=float),
                edge_ref_weight=weight[:, edge].mean(dtype=float),
                fallback_rate=data["fallback"][3][:, valid].mean(),
                motion_ref_ge_95_rate=(weight[:, motion] >= np.float32(.95)).mean(),
                motion_ref_weight=weight[:, motion].mean(dtype=float),
                ref_only_rate=(change == 0).mean(), mean_abs_change=change.mean(),
                max_abs_change=change.max())


def _verify_scene(folder, spec, record, cfg, keys, main):
    name = spec["name"]
    seeds = list(range(spec["seed"], spec["seed"] + cfg["repeats"]))
    _require(all(record.get(k) == v for k, v in spec.items()) and record.get("seeds") == seeds,
             f"{name} scene identity or seeds")
    _require(record == _read(folder / "summary.json"), f"{name} local summary")
    curve = record["curve"]
    _require([(r["method"], r["count"], r["tau"]) for r in curve] == keys
             and all(r["name"] == name for r in curve), f"{name} condition order")
    _require(record["rows"] == [curve[keys.index(k)] for k in main], f"{name} main rows")
    _require(0 <= record["max_reconstruction_error"] <= 2.e-6, "Weight reconstruction bound")
    _table(folder / "metrics.csv", curve)
    draws = _table(folder / "draws.csv")
    _require(len(draws) == len(keys) * len(seeds), "Number of draws")
    paths = record["archives"]
    _require(paths.keys() == {"evidence.npz", "sweep.npz"}, "Archive inventory")
    data = _archive(folder / "evidence.npz", paths["evidence.npz"], cfg["size"], len(seeds), len(main), True)
    good = _reference(data, record, cfg)
    previous = _previous(data, record)
    target = luma(develop(pack(data["truth"])))
    sweep_keys = [key for key in keys if key not in main]
    sweep = _archive(folder / "sweep.npz", paths["sweep.npz"], cfg["size"], len(seeds), len(sweep_keys), False)
    for j, key in enumerate(keys):
        arrays, i = (data, main.index(key)) if key in main else (sweep, sweep_keys.index(key))
        values = {field: arrays[field][i] for field in ("outputs", "neff", "ref_weight", "fallback")}
        _support(data, values, good, key[1])
        start = j*len(seeds)
        _measure(data, values, curve[j], draws[start:start+len(seeds)], seeds, target)
    _match(record["paired"], _paired(data), "paired")
    _match(record["matched"], _matched(curve, cfg["frames"]), "matched")
    _match(record["collapse"], _collapse(data), "collapse")
    return previous


def verify(out: Path = DEFAULT) -> dict:
    """Validate raw trajectories, every reported condition, paired errors and interpolation."""
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    out = Path(out)
    cfg, summary = _read(CONFIG), _read(out / "summary.json")
    _require(summary["config"] == cfg and summary["sources"] == _sources()
             and tuple(cfg["methods"]) == METHODS, "Config or source digest")
    scenes = summary["scenes"]
    _require(len(scenes) == len(cfg["eval_scenes"]), "Scene count")
    _table(out / "metrics.csv", [r for scene in scenes for r in scene["curve"]])
    keys, main = _grid(cfg)
    archived = 0
    for spec, record in zip(cfg["eval_scenes"], scenes, strict=True):
        archived += _verify_scene(out/spec["name"], spec, record, cfg, keys, main)
    n = len(scenes)
    return dict(scenes=n, rows=n*len(keys), draws=n*len(keys)*cfg["repeats"], paired=n*len(MEASURES),
                reference_draws=n*cfg["repeats"], archived_draws=archived,
                matched=sum(s["matched"] is not None for s in scenes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    print(verify(parser.parse_args().out))
