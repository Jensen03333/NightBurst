"""Deterministic CPU pilot with an offline truth-only control and a locked tau grid."""
from __future__ import annotations

import csv
import json
import os
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import psutil

from .metrics import Repeated, fit_noise, luma, matched_curves
from .pipeline import Pipeline, source_hash, frame_ids
from .scene import make_scene
from .sensor import pack, unpack
from .synthetic import simulate, oracle_geometry
from .web import png


def write_json(path, data):
    def convert(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, (np.integer, np.floating)):
            return x.item()
        if isinstance(x, Path):
            return str(x)
        raise TypeError(type(x).__name__)
    path.write_text(json.dumps(data, default=convert, ensure_ascii=False,
                               indent=2, allow_nan=False) + "\n", encoding="utf8")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def hardware():
    p = psutil.Process()
    m = p.memory_info()
    return {"cpu": os.environ.get("PROCESSOR_IDENTIFIER", platform.machine()),
            "python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__,
            "threads": cv2.getNumThreads(), "peak_wset_mib": getattr(m, "peak_wset", m.rss) / 2**20}


def conditions(config):
    tau = config["tau"]
    yield ("E0", 1, tau)
    for t in config["tau_grid"]:
        yield ("E1", 1, t)
    for count in config["frame_counts"]:
        for method in ("E2", "E3", "E4", "IV", "E5", "E6", "E7", "oracle"):
            grid = config["tau_grid"] if count == 8 and method in ("E5", "E6", "E7") else [tau]
            for t in grid:
                yield (method, count, t)


def _scenario(cfg, setting, out):
    start = time.perf_counter()
    tag, variant = setting["split"], setting["variant"]
    folder = out / tag
    folder.mkdir(parents=True, exist_ok=True)
    scene = make_scene(cfg["width"], cfg["height"], variant)
    ref = scene["ref"]
    if cfg["ref"] != ref:
        raise ValueError("The geometry and reference time must agree")
    masks, truth = scene["masks"], scene["clean"][ref]
    motion = pack(masks["motion"])
    seeds = [cfg["seed"] + variant * 1000 + j for j in range(cfg["repeats"])]
    def capture(seed):
        return simulate(scene, seed, setting["a"], setting["b"])
    # A single support for all methods, frames and repeats, computed only here.
    valid = truth < 1
    for seed in seeds:
        c = capture(seed)
        valid &= c.dn[ref] < c.white
    target = luma(c.render(pack(truth)))
    stats = {key: Repeated(truth.shape) for key in conditions(cfg)}
    times, seed_scores = [], []
    for j, seed in enumerate(seeds):
        c = capture(seed)
        pipeline = Pipeline(c)
        oracle = oracle_geometry(pipeline, scene)
        for (name, n, t), stat in stats.items():
            result = (pipeline.result("E7", n, t, oracle=oracle) if name == "oracle"
                      else pipeline.result(name, n, t))
            raw = unpack(result["image"])
            rgb = c.render(result["image"])
            stat.add(raw, result, truth, valid, motion, luma(rgb), target)
            seed_scores.append(dict(seed=seed, method=name, count=n, tau=t,
                                    psnr_db=stat.psnr[-1], ssim_y=stat.ssim[-1]))
            if j == 0 and n in (1, 8) and t == cfg["tau"]:
                (folder / f"{name}.png").write_bytes(png(rgb))
        times.append(pipeline.times.copy())
    tau = cfg["tau"]
    rows = []
    for (method, count, t), stat in stats.items():
        row = dict(split=tag, variant=variant, method=method, count=count, tau=t)
        row.update(stat.summarize(truth, masks, valid))
        rows.append(row)
    profiles = []
    cx, cy = scene["points"]["motion"]
    for x in range(max(cx-54, 0), min(truth.shape[1], cx+55)):
        profiles.append(dict(x=x, y=cy, truth=float(target[cy, x])))
    arrays = dict(truth=truth, valid=valid, wall=masks["wall"], motion=masks["motion"])
    for name in ("E0", "E1", "E2", "E4", "E5", "E6", "E7", "oracle"):
        stat = stats[name, 1 if name in ("E0", "E1") else 8, tau]
        arrays[name + "_mean"] = stat.mean.astype("f4")
        arrays[name + "_sigma"] = stat.std().astype("f4")
        bias = (stat.mean - truth) * valid
        heat = cv2.applyColorMap((np.clip(abs(bias)/0.08, 0, 1)*255).astype("u1"), cv2.COLORMAP_INFERNO)
        (folder / f"bias_{name}.png").write_bytes(png(heat[..., ::-1]))
        line = luma(c.render(pack(stat.mean)))[cy]
        for p in profiles:
            p[name] = float(line[p["x"]])
    # Paired differences here quantify noise-draw variation, not independent scenes.
    e7 = stats["E7", 8, tau]
    paired = {}
    for name in ("E0", "E2", "E4", "E5", "E6"):
        other = stats[name, 1 if name == "E0" else 8, tau]
        delta = np.subtract(e7.psnr, other.psnr)
        paired[name] = dict(mean_db=float(delta.mean()), sd_db=float(delta.std(ddof=1)))
    np.savez_compressed(folder / "moments.npz", **arrays)
    write_csv(folder / "profile.csv", profiles)
    write_csv(folder / "draws.csv", seed_scores)
    info = dict(**setting, seeds=seeds, points=scene["points"], ref=ref,
                selected_frames={k: frame_ids(8, ref, k) for k in cfg["frame_counts"]},
                supported_raw_fraction=float(valid.mean()),
                fit=fit_noise(stats["E0", 1, tau], masks), matched=matched_curves(rows),
                matched_temporal=matched_curves(rows, ("E5", "E6", "E7")),
                e7_paired_psnr=paired, wall_pixels=int((valid & masks["wall"]).sum()),
                motion_pixels=int((valid & masks["motion"]).sum()),
                median_geometry_s={k: float(np.median([t[k] for t in times]))
                                   for k in ("calibration_s", "global_s", "local_s")},
                elapsed_s=time.perf_counter()-start)
    write_json(folder / "summary.json", info)
    return rows, info


def experiment(config, out):
    cfg = json.loads(Path(config).read_text(encoding="utf-8"))
    if cfg["repeats"] < 2 or cfg["tau"] not in cfg["tau_grid"] or 8 not in cfg["frame_counts"]:
        raise ValueError("Need repeats >= 2, the locked tau on the grid, and an 8-frame point")
    if len(set(s["variant"] for s in cfg["scenes"])) != len(cfg["scenes"]):
        raise ValueError("A source scene cannot occur in different splits")
    tags = [s["split"] for s in cfg["scenes"]]
    if len(set(tags)) != len(tags) or any(not tag.isidentifier() for tag in tags):
        raise ValueError("Each split needs a unique folder-safe name")
    if (len(set(cfg["tau_grid"])) != len(cfg["tau_grid"])
            or not all(type(n) is int and 2 <= n <= 8 for n in cfg["frame_counts"])
            or len(set(cfg["frame_counts"])) != len(cfg["frame_counts"])):
        raise ValueError("Invalid tau grid or frame count")
    if min(cfg["width"], cfg["height"]) < 160:
        raise ValueError("Use at least 160 pixels per side to measure the calibration patches")
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    code = source_hash()
    rows, scenarios = [], []
    for s in cfg["scenes"]:
        print(f"{s['split']} • {cfg['repeats']} independent noise draws", flush=True)
        r, detail = _scenario(cfg, s, out)
        rows.extend(r)
        scenarios.append(detail)
        print(f"  {len(r)} conditions in {detail['elapsed_s']:.1f} s", flush=True)
    write_csv(out / "metrics.csv", rows)
    write_json(out / "manifest.json", dict(config=cfg, scenarios=scenarios, source_sha256=code,
                                         hardware=hardware(), elapsed_s=time.perf_counter()-start))
    return rows
