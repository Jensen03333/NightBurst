"""Matched-noise comparison with independent paired noise draws and fixed camera motion."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import time

import cv2
import numpy as np

from nightburst.experiment import hardware, write_csv, write_json
from nightburst.export import heat
from nightburst.metrics import Repeated, edge_width, luma, matched_curves, sign_contrast
from nightburst.pipeline import Pipeline, frame_ids, source_hash
from nightburst.real import ROOT
from nightburst.scene import make_scene
from nightburst.sensor import pack, unpack
from nightburst.synthetic import simulate
from nightburst.web import png
from .causal import _regions
from .fusion import CANDIDATES, Prepared
from .scenes import make_holdout

CONFIG = ROOT / "configs/refine.json"
DEFAULT = ROOT / "results/refine/benchmark"
PAIR = ("E7", "R1")
MASKS = ("wall", "motion", "moving_dark", "moving_edge", "sign", "occluded", "revealed", "edge")


def conditions(config):
    for method in config["methods"]:
        for n in ([1] if method in ("E0","E1") else config["counts"]):
            grid = config["grid"] if n == 8 or method == "E1" else [config["tau"]]
            for tau in grid:
                yield method, n, tau


def _paired(evidence):
    """Standard error of the matched contrast, dropping one shared noise seed at a time."""
    a, b = (evidence[k].astype(float) for k in PAIR)
    n = len(a)
    valid, truth = evidence["valid"], evidence["truth"]
    paired = {}
    for key, region, statistic in (("dark_sigma","moving_dark","sigma"), ("wall_sigma","wall","sigma"),
                                   ("motion_mae","motion","bias"), ("edge_mae","moving_edge","bias"),
                                   ("edge_sigma","moving_edge","sigma")):
        mask = valid & evidence[region]
        def values(samples):
            u = samples[:, mask]
            mean = u.mean(axis=0)
            except_means = (n*mean - u)/(n-1)
            if statistic == "sigma":
                m2 = ((u-mean)**2).sum(axis=0)
                except_m2 = np.maximum(0., m2 - (u-mean)*(u-except_means))
                return np.sqrt(m2/(n-1)).mean(), np.sqrt(except_m2/(n-2)).mean(axis=1)
            target = truth[mask]
            return abs(mean-target).mean(), abs(except_means-target).mean(axis=1)
        x, x_loo = values(a)
        y, y_loo = values(b)
        diff = y_loo-x_loo
        se = np.sqrt((n-1)/n * ((diff-diff.mean())**2).sum())
        paired[key] = dict(delta=float(y-x), se=float(se), ratio=float(y/x) if x>0 else None)
    return paired


def checks(rows, matched, rules):
    a, b = [next(r for r in rows if r["method"] == method and r["tau"] == 1 and r["count"] == 8)
            for method in PAIR]
    interp = matched["interpolated"] if matched else None
    return dict(dark_sigma=b["dark_sigma"] <= rules["dark_sigma_ratio_max"]*a["dark_sigma"],
                motion_mae=b["motion_mae"] <= rules["motion_bias_ratio_max"]*a["motion_mae"],
                matched_mae=bool(interp and interp["R1"]["motion_mae"] <=
                                 rules["matched_bias_ratio_max"]*interp["E7"]["motion_mae"]),
                edge_px=b["edge_px"] <= a["edge_px"]+rules["edge_growth_max_px"],
                sign_contrast=b["sign_contrast"] >= a["sign_contrast"]*rules["contrast_ratio_min"],
                motion_neff=b["motion_neff"] >= rules["motion_neff_min"])


def _scenario(job):
    config, setting, out = job
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    start = time.perf_counter()
    name = setting["name"]
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    scene = (make_scene(*config["size"],setting["variant"]) if "variant" in setting
             else make_holdout(name))
    ref = config["ref"]
    truth, masks = scene["clean"][ref], dict(scene["masks"])
    if ref != scene["ref"] or scene["cfa"] != "RGGB" or tuple(reversed(config["size"])) != truth.shape:
        raise ValueError("Unexpected sensor layout")
    if "moving_dark" not in masks:
        regions = _regions(scene, np.ones_like(truth, bool))
        for k in ("moving_dark","moving_edge"):
            masks[k] = regions[k]
    seeds = list(range(setting["seed"],setting["seed"]+config["repeats"]))
    def capture(seed):
        return simulate(scene, seed, setting["a"], setting["b"])
    valid = truth < 1.
    for seed in seeds:
        cap = capture(seed)
        valid &= cap.dn[ref] < cap.white
    if not all((valid & masks[k]).any() for k in MASKS):
        raise ValueError("Empty measurement region")
    motion = pack(masks["motion"] & valid)
    dark = pack(masks["moving_dark"] & valid)
    full_valid = pack(valid)
    rgb = cap.render(pack(truth))
    target = luma(rgb)
    (folder / "truth.png").write_bytes(png(rgb))
    evidence = dict(truth=truth, valid=valid, **{k:masks[k] for k in MASKS})
    for label in (*PAIR, "E7_neff", "R1_neff"):
        evidence[label] = np.empty((len(seeds), *truth.shape),np.float32)
    stats = {key:Repeated(truth.shape) for key in conditions(config)}
    draws, timing = [], []
    for j, seed in enumerate(seeds):
        cap = capture(seed)
        p = Pipeline(cap)
        geom = p.geometry("E7")
        # Independent auxiliary-to-reference projections can be reused across counts.
        # Recompute every temporal statistic after selecting active frames.
        prepared = {}
        prep_seconds = {}
        for n in config["counts"]:
            t = time.perf_counter()
            prepared[n] = Prepared(geom,ref,frame_ids(8,ref,n))
            prep_seconds[n] = time.perf_counter()-t
        for (method,n,tau), stat in stats.items():
            t = time.perf_counter()
            if method in CANDIDATES:
                r = prepared[n].result(method,tau)
            else:
                r = p.result(method,n,tau)
            elapsed = time.perf_counter()-t
            value = unpack(r["image"])
            display = cap.render(r["image"])
            stat.add(value,r,truth,valid,motion,luma(display),target)
            default = tau == config["tau"] and n in (1,8)
            if default:
                if j == 0:
                    (folder / (method+".png")).write_bytes(png(display))
                if method in PAIR:
                    evidence[method][j] = value
                    evidence[method+"_neff"][j] = unpack(r["neff"])
                    timing.append(dict(seed=seed,method=method,solve_s=elapsed,
                                       prepare_s=prep_seconds[n] if method=="R1" else 0.))
            draws.append(dict(name=name, seed=seed, method=method, count=n, tau=tau,
                              psnr_db=stat.psnr[-1],ssim_y=stat.ssim[-1],
                              motion_neff=stat.motion_neff[-1],
                              ref_weight=float(r["weights"][ref][motion].mean()),
                              dark_neff=float(r["neff"][dark].mean()),
                              dark_ref_weight=float(r["weights"][ref][dark].mean()),
                              fallback_rate=float(r["fallback"][full_valid].mean()),
                              blend=float(r["blend"][dark].mean()) if "blend" in r else 0.))
        del prepared, p, geom
    rows = []
    for (method,n,tau),stat in stats.items():
        records = [d for d in draws if (d["method"],d["count"],d["tau"]) == (method,n,tau)]
        def avg(k):
            return float(np.mean([d[k] for d in records]))
        sd, bias = stat.std(), abs(stat.mean-truth)
        def region(a,k):
            return float(a[valid & masks[k]].mean())
        rows.append(dict(name=name,method=method,count=n,tau=tau,repeats=stat.n,
                         wall_sigma=region(sd,"wall"),dark_sigma=region(sd,"moving_dark"),
                         motion_mae=region(bias,"motion"),dark_mae=region(bias,"moving_dark"),
                         edge_mae=region(bias,"moving_edge"),edge_sigma=region(sd,"moving_edge"),
                         occluded_mae=region(bias,"occluded"),revealed_mae=region(bias,"revealed"),
                         edge_px=edge_width(stat.mean,masks["edge"]),
                         sign_contrast=sign_contrast(stat.mean,masks["sign"] & valid),
                         psnr_db=avg("psnr_db"),ssim_y=avg("ssim_y"),motion_neff=avg("motion_neff"),
                         ref_weight=avg("ref_weight"), dark_neff=avg("dark_neff"),
                         dark_ref_weight=avg("dark_ref_weight"), fallback_rate=avg("fallback_rate"),
                         blend=avg("blend")))
    x,y = scene["points"]["motion"]
    profile = dict(x=list(range(max(x-63,0),min(x+64,truth.shape[1]))),y=y)
    profile["truth"] = target[y,profile["x"]].round(4).tolist()
    for method in config["methods"]:
        n = 1 if method in ("E0","E1") else 8
        stat = stats[method,n,config["tau"]]
        profile[method] = luma(cap.render(pack(stat.mean)))[y,profile["x"]].round(4).tolist()
        error = np.where(valid,abs(stat.mean-truth),0)
        (folder / ("error_"+method+".png")).write_bytes(png(heat(error, .05)))
    np.savez_compressed(folder / "evidence.npz", **evidence)
    write_json(folder/"profile.json",profile)
    write_csv(folder/"timings.csv",timing)
    matched = matched_curves(rows,config["match"])
    passed = checks(rows,matched,config["acceptance"])
    timing_median = {key:float(np.median([d["solve_s"]+d["prepare_s"] for d in timing
                                          if d["method"]==key])) for key in PAIR}
    record = dict(**setting,seeds=seeds,points=scene["points"],rows=rows,
                  matched=matched,checks=passed,passed=all(passed.values()),paired=_paired(evidence),
                  median_fusion_s=timing_median,valid_pixels=int(valid.sum()),
                  pixels={k:int((valid & masks[k]).sum()) for k in MASKS},
                  hardware=hardware(),elapsed_s=time.perf_counter()-start)
    write_json(folder/"summary.json",record)
    print(name,len(rows),len(draws),passed,f"{record['elapsed_s']:.1f} s",flush=True)
    return record, draws


def run(out:Path=DEFAULT, jobs=2):
    out=Path(out).resolve()
    if jobs not in (1,2) or not out.is_relative_to((ROOT/"results").resolve()):
        raise ValueError("Choose one or two workers and a project result directory")
    out.mkdir(parents=True, exist_ok=True)
    config=json.loads(CONFIG.read_text(encoding="utf8"))
    work=[(config,setting,out) for setting in config["scenes"]]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        records=list(pool.map(_scenario,work))
    scenes=[s for s,_ in records]
    write_csv(out/"metrics.csv",[r for s in scenes for r in s["rows"]])
    write_csv(out/"draws.csv",[r for _,draws in records for r in draws])
    holdout=[s for s in scenes if s["role"]=="holdout"]
    summary=dict(config=config,scenes=scenes,source_sha256=source_hash(),
                 passed=bool(holdout) and all(s["passed"] for s in holdout))
    write_json(out/"summary.json",summary)
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=int,choices=[1,2],default=2)
    run(jobs=parser.parse_args().jobs)
