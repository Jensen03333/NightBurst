"""Reconstruct the original E7 pilot at its frozen operating points, without refreshing it."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from nightburst.metrics import Repeated, edge_width, luma, sign_contrast, ssim_y
from nightburst.pipeline import Pipeline, source_hash
from nightburst.scene import make_scene
from nightburst.sensor import offsets, pack, unpack
from nightburst.synthetic import simulate
from nightburst.web import png

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "results/pilot"
CONFIG = ROOT / "configs/pilot.json"
OUTPUT = ROOT / "results/delivery/replay.json"
CASES = (("E0", 1), ("E2", 8), ("E7", 2), ("E7", 4), ("E7", 8))
FRAMES = {1: [3], 2: [3, 4], 4: [2, 3, 4, 5], 8: list(range(8))}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def records(path, group):
    """Do not let a duplicate measurement silently replace a previous one."""
    index = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            method, count, tau = row["method"], int(row["count"]), float(row["tau"])
            if (method, count) not in CASES or tau != 1.:
                continue
            key = (row[group], method, count)
            check(key not in index, f"Duplicate entry {key} in {path}")
            index[key] = row
    return index


def compare(actual, archived, context):
    for key, value in actual.items():
        check(np.isfinite(value) and abs(value - float(archived[key])) <= 1.e-9,
              f"Changed {key} in {context}")


def geometry(pipe):
    """Audit bilinear coefficients directly using the returned field, not the aligner's sampler."""
    g, ref = pipe.geometry("E7"), pipe.ref
    v, variance, valid = pipe.inputs
    for key, src in zip(("values", "variance", "valid"), pipe.inputs, strict=True):
        check(np.array_equal(g[key][ref], src[ref]), "Reference reprojection")
        check(np.array_equal(pipe.geometry("E2")[key], src), "E2 should use raw input")
    check(np.all(g["flow"][ref] == 0) and np.all(g["consistency"][ref] == 1), "Reference flow")
    check(all(np.isfinite(g[k]).all() for k in ("flow", "fb", "consistency", "values", "variance"))
          and (g["variance"] >= 0).all() and (g["fb"] >= 0).all(), "Invalid projection")
    _, h, w, _ = v.shape
    y, x = np.indices((h, w), np.float32)
    for i, flow in enumerate(g["flow"]):
        if i == ref:
            continue
        dx, dy = flow.transpose(2, 0, 1) * .5
        inside = (0 <= x+dx) & (x+dx <= w-1) & (0 <= y+dy) & (y+dy <= h-1)
        conf = np.where(inside, 1. / (1. + (g["fb"][i]/1.5)**2), 0.)
        check(np.allclose(conf, g["consistency"][i], rtol=1.e-6, atol=0), "Inconsistent FB confidence")
        for k, (cy, cx) in enumerate(offsets(pipe.capture.cfa, pipe.capture.origin)):
            # Check every CFA phase at its physical position, including the outermost cells.
            delta = cv2.remap(flow * .5, x+(cx-.5)/2, y+(cy-.5)/2, cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
            sx, sy = x + delta[..., 0], y + delta[..., 1]
            good = (0 <= sx) & (sx <= w-1) & (0 <= sy) & (sy <= h-1)
            sx, sy = sx.clip(0, w-1), sy.clip(0, h-1)
            x0, y0 = sx.astype(np.int32), sy.astype(np.int32)
            x1, y1 = (x0+1).clip(max=w-1), (y0+1).clip(max=h-1)
            u, t = sx-x0, sy-y0
            value, noise = np.zeros_like(u), np.zeros_like(t)
            for j, l, a in ((y0,x0,(1-u)*(1-t)), (y0,x1,u*(1-t)),
                            (y1,x0,(1-u)*t), (y1,x1,u*t)):
                value += a * v[i, j, l, k]
                noise += a*a * variance[i, j, l, k]
                good &= (a == 0) | valid[i, j, l, k]
            check(np.array_equal(good, g["valid"][i, ..., k]), "Changed auxiliary validity")
            check(np.allclose(value, g["values"][i, ..., k], rtol=0, atol=3.e-7), "CFA resampling")
            check(np.allclose(noise, g["variance"][i, ..., k], rtol=5.e-7, atol=1.e-12),
                  "Variance propagation")


def weights(g, result, method, count, ref):
    """Re-evaluate the deployed gates and rebuild each supported output with double precision."""
    v, var = g["values"], g["variance"].astype(float)
    valid = g["valid"][ref]
    w = result["weights"].astype(float)
    check(all(np.isfinite(result[key]).all() for key in ("image", "weights", "neff", "z"))
          and (w >= 0).all(), "Non-finite result or negative weight")
    check(np.array_equal(result["invalid"], ~valid), "Bad reference validity")
    expected = np.zeros_like(w)
    for i in FRAMES[count]:
        expected[i] = g["valid"][i] & valid
        if method == "E7":
            # At tau = 1 the residual penalty is 1 / (1 + z^2).
            dz = v[i].astype(float) - v[ref]
            z2 = dz*dz / (var[i] + var[ref] + 1.e-12)
            z = np.where(expected[i] > 0, np.sqrt(z2), 0.)
            check(np.allclose(result["z"][i], z, rtol=5.e-7, atol=0), "Wrong residual")
            expected[i] *= g["consistency"][i, ..., None] / ((1. + z2) * np.maximum(var[i], 1.e-10))
    expected /= np.where(valid, expected.sum(0), 1.)
    check(np.array_equal(w > 0, expected > 0), "Wrong weight support")
    check(np.allclose(w, expected, rtol=1.5e-6, atol=1.e-9), "Wrong weights")
    check(np.max(abs(w.sum(0) - valid)) < 5.e-7, "Unnormalised weights")
    fallback = (np.count_nonzero(w, axis=0) == 1) & valid
    check(np.array_equal(result["fallback"], fallback), "Fallback mismatch")
    preserve = fallback | ~valid
    check(np.array_equal(result["image"][preserve], v[ref][preserve]), "Reference changed on fallback")
    neff = np.divide(1., np.square(w).sum(0), out=np.zeros_like(w[ref]), where=valid)
    check(np.allclose(result["neff"], neff, rtol=1.e-6, atol=0), "Effective count mismatch")
    error = float(abs((w*v).sum(0)[valid] - result["image"][valid]).max())
    check(error <= 5.e-7, "RAW reconstruction mismatch")
    return error


def output_stats(result, masks):
    valid = ~result["invalid"]
    wall = pack(masks["wall"]) & valid
    moving = pack(masks["motion"]) & valid
    neff = result["neff"]
    multi = ~result["fallback"]
    return dict(neff=float(neff[valid].mean()), fallback_rate=float(result["fallback"][valid].mean()),
                invalid_rate=1.-float(valid.mean()), motion_neff=float(neff[moving].mean()),
                wall_neff=float(neff[wall].mean()), motion_multi_rate=float(multi[moving].mean()),
                wall_multi_rate=float(multi[wall].mean()))


def summarize(stack, observations, truth, valid, masks):
    # Use a two-pass stack rather than the pilot's streaming estimator.
    mean = np.mean(stack, axis=0, dtype=float)
    sigma = np.std(stack, axis=0, dtype=float, ddof=1)
    bias = abs(mean - truth)
    stats = {k: float(np.mean([r[k] for r in observations])) for k in observations[0]}
    stats.update(wall_sigma=float(sigma[masks["wall"] & valid].mean()),
                 motion_mae=float(bias[masks["motion"] & valid].mean()),
                 occluded_mae=float(bias[masks["occluded"] & valid].mean()),
                 revealed_mae=float(bias[masks["revealed"] & valid].mean()),
                 edge_px=edge_width(mean, masks["edge"]),
                 sign_contrast=sign_contrast(mean, masks["sign"] & valid),
                 psnr_sd=float(np.std([r["psnr_db"] for r in observations], ddof=1)))
    return stats, mean, sigma

def audit_scene(cfg, spec, saved, aggregates):
    split, variant = spec["split"], spec["variant"]
    folder = PILOT / split
    seeds = [cfg["seed"] + 1000*variant + j for j in range(cfg["repeats"])]
    check(saved == read(folder/"summary.json") and all(saved[k] == v for k, v in spec.items())
          and seeds == saved["seeds"] and saved["ref"] == cfg["ref"], f"Original split changed: {split}")
    check(saved["selected_frames"] == {str(k): FRAMES[k] for k in cfg["frame_counts"]},
          "Original frame IDs changed")
    draws = records(folder/"draws.csv", "seed")
    check(set(draws) == {(str(seed), *case) for seed in seeds for case in CASES}, "Unexpected seed list")
    scene = make_scene(cfg["width"], cfg["height"], variant)
    masks, ref = scene["masks"], scene["ref"]
    check(ref == cfg["ref"] and scene["points"] == saved["points"], "Scene layout changed")
    truth = scene["clean"][ref]
    captures = [simulate(scene, seed, spec["a"], spec["b"]) for seed in seeds]
    valid = truth < 1
    for c in captures:
        valid &= c.dn[ref] < c.white
    check(all(int((valid & masks[k]).sum()) == saved[k + "_pixels"] for k in ("wall", "motion")),
          "Different measurement regions")
    target = luma(captures[0].render(pack(truth)))
    stacks = {key: [] for key in CASES}
    measurements = {key: [] for key in CASES}
    inputs = []
    max_error, pngs = 0., 0
    for j, (seed, capture) in enumerate(zip(seeds, captures, strict=True)):
        pipe = Pipeline(capture)
        geometry(pipe)
        fingerprints = {}
        for key in CASES:
            method, count = key
            result = pipe.result(method, count, cfg["tau"])
            error = weights(pipe.geometry(method), result, method, count, ref)
            max_error = max(max_error, error)
            raw = unpack(result["image"])
            rgb = capture.render(result["image"])
            observe = output_stats(result, masks)
            if method == "E7":
                check(min(observe["motion_multi_rate"], observe["wall_multi_rate"]) > 0,
                      "All sites fell back in an E7 region")
            mse = np.mean((raw[valid].astype(float) - truth[valid])**2)
            score = dict(psnr_db=float(-10*np.log10(max(mse, 1.e-20))), ssim_y=ssim_y(luma(rgb), target))
            row = (str(seed), method, count)
            compare(score, draws[row], row)
            if j == 0 and count in (1, 8):
                check(png(rgb) == (folder / (method+".png")).read_bytes(), f"{split} {method} PNG")
                pngs += 1
            stacks[key].append(raw)
            measurements[key].append({**observe, **score})
            fingerprints[f"{method}_{count}"] = hashlib.sha256(raw.tobytes()).hexdigest()
        inputs.append(dict(seed=seed, dn_sha256=hashlib.sha256(capture.dn.tobytes()).hexdigest(),
                           raw_sha256=fingerprints))
    check(len({s["dn_sha256"] for s in inputs}) == len(seeds), "Duplicate noisy input")
    rows = []
    with np.load(folder/"moments.npz", allow_pickle=False) as moments:
        for name, m in dict(valid=valid, truth=truth, wall=masks["wall"], motion=masks["motion"]).items():
            check(np.array_equal(m, moments[name]), f"{split} {name} changed")
        for key in CASES:
            method, count = key
            idx = (split, method, count)
            archived = aggregates[idx]
            check((int(archived["repeats"]), int(archived["variant"])) == (len(seeds), variant),
                  "Metric identity mismatch")
            stats, mean, sigma = summarize(stacks[key], measurements[key], truth, valid, masks)
            extra = {"motion_multi_rate", "wall_multi_rate", "wall_neff"}
            compare({k: v for k, v in stats.items() if k not in extra}, archived, idx)
            if count in (1, 8):
                # A half-ULP tie may round differently in Welford and two-pass reduction.
                # Recreate the original representation exactly, then test its numeric bound.
                online = Repeated(truth.shape)
                for sample in stacks[key]:
                    online.add_raw(sample)
                for suffix, value, original in (("_mean", mean, online.mean),
                                                ("_sigma", sigma, online.std())):
                    stored = moments[method + suffix]
                    check(np.array_equal(original.astype("f4"), stored)
                          and (abs(value-stored) <= .5*np.spacing(abs(stored))+1.e-14).all(),
                          f"{split} {method}{suffix} changed")
            rows.append(dict(method=method, count=count, **stats))
    return dict(split=split, variant=variant, seeds=seeds, rows=rows, inputs=inputs,
                pngs=pngs, max_raw_error=max_error)


def replay():
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    manifest = read(PILOT/"manifest.json")
    cfg = read(CONFIG)
    source = source_hash()
    check(source == manifest["source_sha256"] and cfg == manifest["config"], "Pilot inputs changed")
    check((cfg["width"], cfg["height"], cfg["ref"], cfg["repeats"], cfg["tau"],
           cfg["frame_counts"]) == (320, 192, 3, 8, 1., [2, 4, 8]), "Unexpected pilot settings")
    splits = ("dev", "test", "unseen", "stress")
    check([(s["variant"], s["split"]) for s in cfg["scenes"]] == list(enumerate(splits)),
          "Unexpected pilot variants")
    aggregates = records(PILOT/"metrics.csv", "split")
    check(set(aggregates) == {(split, *case) for split in splits for case in CASES},
          "Missing or unexpected pilot metrics")
    scenes = []
    for spec, saved in zip(cfg["scenes"], manifest["scenarios"], strict=True):
        report = audit_scene(cfg, spec, saved, aggregates)
        scenes.append(report)
        print(report["split"], len(report["seeds"]), "bursts,", len(report["rows"]), "conditions",
              flush=True)
    check(source == source_hash() and cfg == read(CONFIG), "Changed during replay")
    bursts = sum(len(s["seeds"]) for s in scenes)
    return dict(schema=1, source_sha256=source,
                runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                pilot_config_sha256=hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
                width=cfg["width"], height=cfg["height"], ref=cfg["ref"], tau=cfg["tau"],
                repeats=cfg["repeats"], bursts=bursts, conditions=len(aggregates),
                draws=bursts*len(CASES), pngs=sum(s["pngs"] for s in scenes),
                max_raw_error=max(s["max_raw_error"] for s in scenes), scenes=scenes)


def run(verify=False):
    result = replay()
    if verify:
        check(result == read(OUTPUT), "Delivery replay mismatch")
    else:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(json.dumps(result, allow_nan=False, indent=2)+"\n", encoding="utf8", newline="\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Repeat the checks and compare without writing")
    data = run(parser.parse_args().verify)
    print({k: data[k] for k in ("bursts", "conditions", "draws", "pngs", "max_raw_error")})
