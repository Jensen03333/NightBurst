"""Independent read-only checks on the third-stage synthetic benchmark.

Only the locked configuration, per-run exports and sensor rendering code are used.
Neither the benchmark runner nor its aggregation routines are imported here.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

from nightburst.pipeline import source_hash
from nightburst.scene import make_scene, observe
from nightburst.sensor import develop, pack
from .scenes import make_holdout

CONFIG = Path(__file__).resolve().parents[1] / "configs/refine.json"
MASKS = ("valid", "wall", "motion", "moving_dark", "moving_edge", "sign", "occluded", "revealed", "edge")
TARGETS = ("E7", "R1")


def _require(ok, label):
    if not ok:
        raise ValueError(label)


def _number(value):
    f = float(value)
    _require(math.isfinite(f), "non-finite measurement")
    return f


def _near(value, target, label, *, atol=1e-10, rtol=2e-6):
    _require(math.isclose(_number(value), _number(target), abs_tol=atol, rel_tol=rtol),
             f"{label}: {value} != {target}")


def _rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        names = reader.fieldnames or []
        _require(names and len(set(names)) == len(names), f"{path.name}: invalid header")
        records = list(reader)
        _require(all(None not in r and None not in r.values() for r in records),
                 f"{path.name}: malformed row")
        return records


def _condition(row):
    return (row["method"], int(row["count"]), _number(row["tau"]))


def _expected(cfg):
    point = cfg["tau"]
    grid, counts = cfg["grid"], cfg["counts"]
    conditions = {("E0", 1, point)} | {("E1", 1, t) for t in grid}
    for method in ("E5", "E7", "CTR", "GUARD", "R1"):
        for n in counts:
            conditions.update((method, n, t) for t in (grid if n == 8 else [point]))
    return conditions


def _index(items, key):
    index = {key(row): row for row in items}
    _require(len(index) == len(items), "duplicate condition or repeated seed")
    return index


def _read_evidence(file, cfg):
    width, height = cfg["size"]
    sample = (height, width)
    series = (cfg["repeats"], *sample)
    shapes = {k: sample for k in ("truth", *MASKS)}
    shapes.update({key: series for method in TARGETS for key in (method, method+"_neff")})
    with np.load(file, allow_pickle=False) as archive:
        _require(set(shapes) <= set(archive.files), "missing evidence fields")
        data = {}
        for key, shape in shapes.items():
            array = archive[key]
            dtype = bool if key in MASKS else np.float32
            _require(array.shape == shape and array.dtype == dtype and np.isfinite(array).all(),
                     f"bad evidence {key}")
            data[key] = array
    valid = data["valid"]
    truth = data["truth"]
    _require(truth.min() >= 0 and truth.max() <= 1 and not valid[truth >= 1].any(), "truth range")
    for name in MASKS:
        _require((data[name] & valid).any(), f"empty {name}")
    _require(not (data["occluded"] & data["revealed"]).any(), "overlapping visibility classes")
    _require(np.array_equal(data["occluded"] | data["revealed"], data["motion"]), "motion support")
    for method in TARGETS:
        n = data[method + "_neff"]
        _require(n.min() >= 0 and n.max() <= 8.00001 and n[:,valid].min() >= .99999, "invalid N_eff")
    return data


def _width(raw, mask):
    """Median 10–90% width measured directly on the mean edge image."""
    y, x = np.where(mask)
    selected = raw[y.min():y.max()+1, x.min():x.max()+1]
    widths = []
    for row in selected:
        span = max(2, row.size//5)
        low, high = np.median(row[:span]), np.median(row[-span:])
        if high-low < .05:
            continue
        signal = (row-low)/(high-low)
        crossings = [j for j in range(row.size-1) if signal[j] < .5 <= signal[j+1]]
        if not crossings:
            continue
        middle = min(crossings, key=lambda j: abs(j-(row.size-1)/2))
        i = next((j for j in range(middle,-1,-1) if signal[j] <= .1), None)
        j = next((j for j in range(middle+1,row.size) if signal[j] >= .9), None)
        if i is None or j is None:
            continue
        def crossing(start, level):
            return start + (level-signal[start]) / (signal[start+1]-signal[start])
        widths.append(crossing(j-1,.9)-crossing(i,.1))
    _require(widths, "empty edge")
    return float(np.median(widths))


def _display(raw):
    rgb = develop(pack(raw))
    return cv2.transform(rgb.astype("f4"), np.float32([[.2126,.7152,.0722]]))


def _ssim(x, y):
    def blur(a):
        return cv2.GaussianBlur(a, (11, 11), 1.5)
    u, v = blur(x), blur(y)
    var_x, var_y, cov = blur(x*x)-u*u, blur(y*y)-v*v, blur(x*y)-u*v
    c1, c2 = 2.55**2, 7.65**2
    num = (2*u*v+c1)*(2*cov+c2)
    den = (u*u+v*v+c1)*(var_x+var_y+c2)
    return float((num[5:-5,5:-5]/den[5:-5,5:-5]).mean())


def _jackknife(values):
    omitted = np.asarray(values, dtype=float)
    _require(omitted.size > 1, "need leave-one-out replicates")
    return float(np.sqrt((omitted.size-1)/omitted.size * np.square(omitted-omitted.mean()).sum()))


def _matched(rows):
    """Use a direct piecewise formula inside the measured common noise interval."""
    curves = {m: sorted((r for r in rows if r["method"] == m and r["count"] == 8),
                        key=lambda r:r["wall_sigma"]) for m in TARGETS}
    lo = max(points[0]["wall_sigma"] for points in curves.values())
    hi = min(points[-1]["wall_sigma"] for points in curves.values())
    if lo > hi:
        return None
    x = .5*(lo+hi)
    matches = {}
    for m, curve in curves.items():
        left = max(i for i,r in enumerate(curve) if r["wall_sigma"] <= x)
        a = curve[left]
        b = curve[left+1] if a["wall_sigma"] < x else a
        ratio = (x-a["wall_sigma"])/(b["wall_sigma"]-a["wall_sigma"]) if a is not b else 0.
        matches[m] = {k: (1-ratio)*a[k] + ratio*b[k]
                      for k in ("motion_mae", "sign_contrast", "edge_px")}
    return {"low":lo, "high":hi, "sigma":x, "interpolated":matches}


REGIONS = {"wall_sigma":"wall", "dark_sigma":"moving_dark", "motion_mae":"motion",
           "dark_mae":"moving_dark", "edge_mae":"moving_edge", "edge_sigma":"moving_edge",
           "occluded_mae":"occluded", "revealed_mae":"revealed"}
PAIRED = ("dark_sigma", "wall_sigma", "motion_mae", "edge_mae", "edge_sigma")
AVERAGES = ("psnr_db", "ssim_y", "motion_neff", "ref_weight", "dark_neff",
            "dark_ref_weight", "fallback_rate", "blend")


def _compare(left, right, label):
    if isinstance(right, dict):
        _require(isinstance(left, dict) and left.keys() == right.keys(), f"fields of {label}")
        for k,v in right.items():
            _compare(left[k], v, f"{label}.{k}")
    elif right is None or isinstance(right, bool):
        _require(left is right, label)
    else:
        _near(left, right, label, atol=1e-12, rtol=1e-8)


def _paired(data):
    """Explicit paired deletion, independently recomputing each N−1 draw statistic."""
    result = {}
    for metric in PAIRED:
        mask = data["valid"] & data[REGIONS[metric]]
        target = data["truth"][mask]
        def stat(v):
            if metric.endswith("_sigma"):
                return float(np.std(v, axis=0, ddof=1).mean())
            return float(np.abs(v.mean(0)-target).mean())
        a,b = (data[k][:,mask].astype(float) for k in TARGETS)
        x,y = stat(a),stat(b)
        deltas = [stat(np.delete(b,i,0))-stat(np.delete(a,i,0)) for i in range(len(a))]
        result[metric] = dict(delta=y-x,ratio=y/x if x>0 else None,se=_jackknife(deltas))
    return result


def _checks(a, b, matched, rules):
    points = None if matched is None else matched["interpolated"]
    return dict(dark_sigma=b["dark_sigma"] <= a["dark_sigma"]*rules["dark_sigma_ratio_max"],
                motion_mae=b["motion_mae"] <= a["motion_mae"]*rules["motion_bias_ratio_max"],
                matched_mae=bool(points and points["R1"]["motion_mae"] <=
                                 points["E7"]["motion_mae"]*rules["matched_bias_ratio_max"]),
                edge_px=b["edge_px"] <= a["edge_px"]+rules["edge_growth_max_px"],
                sign_contrast=b["sign_contrast"] >= a["sign_contrast"]*rules["contrast_ratio_min"],
                motion_neff=b["motion_neff"] >= rules["motion_neff_min"])


def _source(data, cfg, scene, spec):
    """Regenerate just the fixed geometry, labels and quantised reference draws (no fusion)."""
    name = spec["name"]
    truth_scene = (make_scene(*cfg["size"], variant=spec["variant"]) if "variant" in spec else
                   make_holdout(name))
    ref = cfg["ref"]
    truth = truth_scene["clean"][ref]
    _require(ref == truth_scene["ref"] and scene["points"] == truth_scene["points"] and
             np.array_equal(data["truth"], truth), f"{name}: truth and landmarks")
    masks = dict(truth_scene["masks"])
    if "moving_dark" not in masks:
        person = masks["person"].astype("u1")
        kernel = np.ones((5,5), "u1")
        inside = cv2.erode(person, kernel).astype(bool)
        masks["moving_edge"] = cv2.dilate(person, kernel).astype(bool) & ~inside
        level = pack(truth).mean(-1).repeat(2,0).repeat(2,1)
        masks["moving_dark"] = inside & ~masks["mixed"] & (level<.05)
    ref_dn = np.stack([observe(truth_scene, seed=seed, a=spec["a"], b=spec["b"])[ref]
                       for seed in scene["seeds"]])
    valid = (truth < 1) & (ref_dn < 4095).all(axis=0)
    _require(np.array_equal(data["valid"], valid) and int(valid.sum()) == scene["valid_pixels"],
             f"{name}: common reference support")
    for key in MASKS[1:]:
        _require(np.array_equal(data[key], masks[key]) and
                 int((masks[key] & valid).sum()) == scene["pixels"][key], f"{name}: region {key}")
    return (ref_dn.astype(np.float32)-64)/(4095-64)


def _image(path, expected):
    actual = cv2.imdecode(np.frombuffer(path.read_bytes(), "u1"), cv2.IMREAD_COLOR)
    _require(actual is not None and np.array_equal(actual[...,::-1], expected), f"render {path.name}")


def _aggregate(row, records, n):
    _require(len(records) == row["repeats"] == n, "repeats")
    for field in AVERAGES:
        values = [_number(v[field]) for v in records]
        if field in ("motion_neff", "dark_neff"):
            _require(min(values)>=.999999 and max(values)<=row["count"]+1.e-6, field)
        if field in ("ref_weight","dark_ref_weight","fallback_rate","blend"):
            _require(min(values)>=0 and max(values)<=1, field)
        _near(row[field], math.fsum(values)/n, field, rtol=1e-10)
    for key in (*REGIONS, "edge_px", "sign_contrast"):
        _require(_number(row[key]) >= 0, key)


def _default(folder, data, row, records, samples, profile):
    name, method = row["name"], row["method"]
    label = name+" "+method+" "
    truth, valid = data["truth"], data["valid"]
    mean = np.mean(samples, axis=0, dtype=float)
    bias = abs(mean-truth)
    sd = np.std(samples, axis=0, dtype=float, ddof=1)
    for key, region in REGIONS.items():
        field = sd if key.endswith("_sigma") else bias
        _near(row[key], field[valid & data[region]].mean(), label+key, rtol=1e-9)
    _near(row["edge_px"], _width(mean, data["edge"]), label+"edge width")
    lo, hi = np.quantile(mean[data["sign"] & valid], [.1,.9])
    _near(row["sign_contrast"], (hi-lo)/max(hi+lo,1e-9), label+"contrast")
    target = _display(truth)
    for i, record in enumerate(records):
        err = samples[i][valid].astype(float)-truth[valid]
        _near(record["psnr_db"], -10*math.log10(max(1e-20, np.mean(err**2))), label+"PSNR", rtol=1e-9)
        _near(record["ssim_y"], _ssim(_display(samples[i]), target), label+"SSIM")
        for key, region in (("motion_neff","motion"), ("dark_neff","moving_dark")):
            expected = (1. if method=="E0" else
                        data[method+"_neff"][i][valid & data[region]].mean(dtype=float))
            _near(record[key], expected, label+key)
    _image(folder/(method+".png"), develop(pack(samples[0])))
    # Recover the mean with the same update order only for exact ties at display thresholds.
    running = np.zeros_like(mean)
    for n, raw in enumerate(samples, 1):
        running += (raw-running)/n
    error = np.where(valid, abs(running-truth), 0.)
    key = np.clip(error/.05,0,1)
    pixels = cv2.applyColorMap((key*255).astype("u1"),cv2.COLORMAP_VIRIDIS)
    _image(folder/f"error_{method}.png", pixels[...,::-1])
    line = _display(running)[profile["y"],profile["x"]].round(4).tolist()
    _require(profile[method] == line, label+"profile")


def _timing(folder, scene):
    times = _index(_rows(folder/"timings.csv"), lambda t:(t["method"], int(t["seed"])))
    _require(set(times) == {(m,s) for m in TARGETS for s in scene["seeds"]}, "timing conditions")
    for m in TARGETS:
        values = []
        for seed in scene["seeds"]:
            record = times[m,seed]
            solve, prep = (_number(record[k]) for k in ("solve_s","prepare_s"))
            _require(min(solve,prep)>=0 and (m!="E7" or prep==0), "timing")
            values.append(solve+prep)
        _near(scene["median_fusion_s"][m], np.median(values), f"{m} median time")


def _scene(folder, cfg, spec, scene, records):
    name = spec["name"]
    n = cfg["repeats"]
    seeds = list(range(spec["seed"],spec["seed"]+n))
    _require(all(scene[k] == v for k,v in spec.items()) and scene["seeds"] == seeds, "scene or seeds")
    _require(json.loads((folder/"summary.json").read_text(encoding="utf8")) == scene,
             f"{name}: local summary")
    expected = _expected(cfg)
    rows = _index(scene["rows"], _condition)
    _require(set(rows)==expected and all(r["name"]==name for r in rows.values()), f"{name}: grid")
    draws = _index(records, lambda r:(_condition(r), int(r["seed"])))
    _require(set(draws) == {(c,seed) for c in expected for seed in seeds}, f"{name}: paired seeds")
    data = _read_evidence(folder/"evidence.npz", cfg)
    refs = _source(data, cfg, scene, spec)
    _image(folder/"truth.png", develop(pack(data["truth"])))
    profile = json.loads((folder/"profile.json").read_text(encoding="utf8"))
    x,y = scene["points"]["motion"]
    xs = list(range(max(0,x-63), min(cfg["size"][0],x+64)))
    _require(profile["x"] == xs and profile["y"] == y and
             profile["truth"] == _display(data["truth"])[y,xs].round(4).tolist(), "profile support")
    for c, row in rows.items():
        group = [draws[c,seed] for seed in seeds]
        _aggregate(row, group, n)
        if c[2] == cfg["tau"] and c[0] in (*TARGETS,"E0") and c[1] in (1,8):
            _default(folder,data,row,group,refs if c[0]=="E0" else data[c[0]],profile)
    _compare(scene["paired"], _paired(data), "paired")
    match = _matched(scene["rows"])
    _compare(scene["matched"], match, "interpolation")
    a,b = (rows[k,8,cfg["tau"]] for k in TARGETS)
    checks = _checks(a,b,match,cfg["acceptance"])
    _compare(scene["checks"], checks, "criteria")
    _require(scene["passed"] is all(checks.values()), f"{name}: scene decision")
    _timing(folder, scene)


def verify(out: Path):
    """Verify saved benchmark arithmetic without re-estimating optical flow or fusion."""
    folder = Path(out)
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    info = json.loads((folder/"summary.json").read_text(encoding="utf8"))
    _require(info["config"] == cfg and info["source_sha256"] == source_hash(), "config or source")
    scenes = info["scenes"]
    _require([s["name"] for s in scenes] == [s["name"] for s in cfg["scenes"]], "scene order")
    rows, draws = _rows(folder/"metrics.csv"), _rows(folder/"draws.csv")
    expected = [r for scene in scenes for r in scene["rows"]]
    _require(rows == [{k:str(v) for k,v in r.items()} for r in expected], "metrics CSV")
    _require(len(draws)==len(rows)*cfg["repeats"], "draw count")
    for spec, scene in zip(cfg["scenes"], scenes, strict=True):
        name = spec["name"]
        _scene(folder/name, cfg, spec, scene, [d for d in draws if d["name"] == name])
    holdout = [s["passed"] for s in scenes if s["role"]=="holdout"]
    _require(holdout and info["passed"] is all(holdout), "holdout decision")
    return dict(scenes=len(scenes), conditions=len(rows), draws=len(draws),
                paired_outputs=len(scenes)*cfg["repeats"]*2, passed=info["passed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    cv2.setNumThreads(1)
    print(verify(parser.parse_args().out))
