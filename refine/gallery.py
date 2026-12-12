"""Materialize the first noise draw at each measured setting for offline inspection."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from nightburst.experiment import write_json
from nightburst.metrics import luma, ssim_y
from nightburst.pipeline import Pipeline, frame_ids
from nightburst.scene import make_scene
from nightburst.sensor import pack, unpack
from nightburst.synthetic import simulate
from nightburst.web import png
from .benchmark import DEFAULT, CONFIG
from .fusion import Prepared, CANDIDATES
from .scenes import make_holdout


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


def _require(cond, reason):
    if not cond:
        raise ValueError(reason)


def _scene(folder, cfg, scenario, stats, verify):
    name = scenario["name"]
    gallery = folder / "views"
    if not verify:
        gallery.mkdir(exist_ok=True)
    # Recreate input from the recorded seed, never read any privileged field during fusion.
    source = (make_scene(*cfg["size"],scenario["variant"]) if "variant" in scenario
              else make_holdout(name))
    cap = simulate(source, scenario["seed"], scenario["a"], scenario["b"])
    pipeline = Pipeline(cap)
    ref = cap.ref
    geometry = pipeline.geometry("E7")
    prepared = {n:Prepared(geometry,ref,frame_ids(8,ref,n)) for n in cfg["counts"]}
    with np.load(folder / "evidence.npz") as evidence:
        truth, valid, dark = (evidence[key] for key in ("truth","valid","moving_dark"))
    target = luma(cap.render(pack(truth)))
    iy, ix = np.unravel_index(cv2.distanceTransform((dark & valid).astype("uint8"),
                                                    cv2.DIST_L2,5).argmax(), dark.shape)
    points = dict(scenario["points"],dark=[int(ix),int(iy)])
    rows = []
    for j, row in enumerate(scenario["rows"]):
        method, n, tau = row["method"], row["count"], row["tau"]
        res = (prepared[n].result(method, tau) if method in CANDIDATES
               else pipeline.result(method,n,tau))
        image = cap.render(res["image"])
        encoded = png(image)
        if n in (1,8) and tau == cfg["tau"]:
            _require(encoded == (folder/(method+".png")).read_bytes(), "Default image mismatch")
        raw = unpack(res["image"])
        mse = np.mean((raw[valid].astype(float)-truth[valid])**2)
        original = stats[(name,method,n,tau)]
        _require(abs(float(original["psnr_db"])+10*np.log10(max(1e-20,mse)))<1e-8 and
                 abs(float(original["ssim_y"])-ssim_y(luma(image),target))<1.e-8,
                 f"Unexpected replay metrics for {name}/{method}/{n}/{tau}")
        file = f"views/{j:02}.png"
        path = folder / file
        if verify:
            _require(path.read_bytes()==encoded, f"Changed view {path.name}")
        else:
            path.write_bytes(encoded)
        rows.append(dict(method=method,count=n,tau=tau,file=file))
    return dict(name=name,seed=scenario["seed"],points=points,views=rows)


def run(out=DEFAULT, *, verify=False):
    out = Path(out)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cfg = _read(CONFIG)
    summary = _read(out/"summary.json")
    _require(summary["config"] == cfg, "Unexpected configuration")
    with (out/"draws.csv").open(encoding="utf-8-sig", newline="") as stream:
        seeds = {s["name"]:s["seed"] for s in cfg["scenes"]}
        stats = {(r["name"],r["method"],int(r["count"]),float(r["tau"])):r
                 for r in csv.DictReader(stream) if int(r["seed"]) == seeds[r["name"]]}
    results = []
    for spec,scenario in zip(cfg["scenes"],summary["scenes"],strict=True):
        _require(all(scenario[k]==v for k,v in spec.items()), "Scene settings differ")
        results.append(_scene(out/spec["name"],cfg,scenario,stats,verify))
    if verify:
        _require(results == _read(out/"gallery.json"), "Gallery index changed")
    else:
        write_json(out/"gallery.json",results)
    return sum(len(s["views"]) for s in results)


if __name__=="__main__":
    print(run(), "verified first-draw PNGs")
