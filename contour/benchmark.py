"""Seed-paired R2 replay, also used to verify every array and preview by regeneration."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from nightburst.experiment import write_csv, write_json
from nightburst.export import heat
from nightburst.fusion import fuse as e7
from nightburst.metrics import luma
from nightburst.pipeline import Pipeline, source_hash
from nightburst.real import ROOT, fingerprint
from nightburst.sensor import pack, unpack
from nightburst.synthetic import simulate
from nightburst.web import png
from refine.fusion import fuse as r1
from refine.real import _reconstruct
from refine.scenes import make_holdout as old_scene
from .fusion import fuse as r2
from .phone import FIELDS, _traces
from .scenes import make_holdout
from .speed import _projection_hash
from .statistics import summarize, paired

CONFIG = ROOT / "configs/contour.json"
OUT = ROOT / "results/contour"
DEFAULT = OUT / "benchmark"
REGIONS = ("moving_edge", "moving_dark", "motion", "wall", "sign", "edge")
METHODS = ("E0","E7","R1","R2")
LAYERS = ("sample","sigma","bias","neff")
CONTROLS = ("no_guide","no_guard")
LIMITS = {"sigma":.025, "bias":.025, "neff":8.}


def read(path):
    return Path(path).read_text(encoding="utf8")


def config():
    return json.loads(read(CONFIG))


def _sources():
    names = ("refine/fusion.py","refine/scenes.py","refine/real.py","contour/phone.py",
             "contour/benchmark.py","contour/statistics.py","contour/scenes.py",
             "contour/fusion.py","contour/speed.py")
    return dict(nightburst=source_hash(),config=fingerprint(CONFIG),
                **{k:fingerprint(ROOT/k) for k in names})


def _require(condition, text):
    if not condition:
        raise ValueError(text)


def _array_digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def _csv(path, rows, verify):
    if not verify:
        write_csv(path,rows)
        return
    with path.open(encoding="utf-8-sig",newline="") as stream:
        expected = [{k:str(v) for k,v in row.items()} for row in rows]
        _require(list(csv.DictReader(stream))==expected, f"Wrong evidence table {path}")


def _image(folder, name, rgb, verify):
    path = folder/(name+".png")
    data = png(rgb)
    if verify:
        _require(data==path.read_bytes(),f"Changed image {path}")
    else:
        path.write_bytes(data)


def source(spec):
    return (old_scene if spec["name"] in ("tram","rain") else make_holdout)(spec["name"])


def solve(geom, ref, method, tau=1.):
    if method in ("E0","E7"):
        return e7(geom,ref,method,tau)
    if method=="R1":
        return r1(geom,ref,"R1",tau)
    if method not in ("R2",*CONTROLS):
        raise ValueError("Unknown method")
    return r2(geom,ref,tau=tau,guided=method!="no_guide",protect=method!="no_guard")


def _alloc(shape, n, repeats):
    return {k:np.empty((n,repeats,*shape),bool if k=="fallback" else np.float32)
            for k in ("outputs","neff","ref_weight","fallback")}


def _store(data, m, j, result, ref):
    for dst,key in (("outputs","image"),("neff","neff"),("fallback","fallback")):
        data[dst][m,j] = unpack(result[key])
    data["ref_weight"][m,j] = unpack(result["weights"][ref])


def _points(scene, valid):
    def inside(region):
        region = region & valid
        y,x = np.unravel_index(cv2.distanceTransform(region.astype(np.uint8),cv2.DIST_L2,5).argmax(),
                              region.shape)
        return [int(x),int(y)]
    points = dict(scene["points"])
    masks = scene["masks"]
    points["dark"] = inside(masks["moving_dark"])
    # Pick the strongest valid truth gradient in the boundary band, without inspecting estimates.
    clean = scene["clean"][scene["ref"]]
    texture = cv2.GaussianBlur(clean,(5,5),1.)
    strength = cv2.magnitude(cv2.Sobel(texture,cv2.CV_32F,1,0),
                             cv2.Sobel(texture,cv2.CV_32F,0,1))
    border = masks["moving_edge"] & valid
    y,x = np.unravel_index(np.where(border,strength,-1).argmax(),border.shape)
    points["contour"] = [int(x),int(y)]
    return points


def _views(data, cap, points, folder, verify):
    truth, valid = data["truth"], data["valid"]
    tx,ty = points["contour"]
    target = cap.render(pack(truth))
    _image(folder,"truth",target,verify)
    # Use the stronger of the two axial gradients to choose the profile direction.
    yy = luma(target)
    horizontal = abs(cv2.Sobel(yy,cv2.CV_32F,1,0)[ty,tx]) >= abs(cv2.Sobel(yy,cv2.CV_32F,0,1)[ty,tx])
    mid = tx if horizontal else ty
    axis = np.arange(max(0,mid-32),min(truth.shape[1 if horizontal else 0],mid+33))
    ix = (ty,axis) if horizontal else (axis,tx)
    profile = dict(axis="x" if horizontal else "y", positions=axis.tolist(),
                   centre=mid,truth=yy[ix].round(4).tolist())
    for m,key in enumerate(METHODS):
        y = data["outputs"][m].astype(float)
        _image(folder,"sample_"+key,cap.render(pack(data["outputs"][m,0])),verify)
        profile[key] = luma(cap.render(pack(y.mean(axis=0))))[ix].round(4).tolist()
        maps = {"sigma":y.std(axis=0,ddof=1),"bias":np.abs(y.mean(axis=0)-truth),
                "neff":data["neff"][m].mean(axis=0,dtype=float)}
        for view, vals in maps.items():
            _image(folder,view+"_"+key,heat(np.where(valid,vals,0.),LIMITS[view]),verify)
    return profile


def _replay(task):
    out, cfg, spec, verify = task
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    name, ref = spec["name"], cfg["ref"]
    folder = out/name
    if not verify:
        folder.mkdir(parents=True,exist_ok=True)
    scene = source(spec)
    truth = scene["clean"][ref]
    _require(tuple(reversed(cfg["size"]))==truth.shape and scene["cfa"]=="RGGB" and
             scene["ref"]==ref and tuple(cfg["methods"])==METHODS, "Unexpected sensor or method")
    seeds = list(range(spec["seed"],spec["seed"]+cfg["repeats"]))
    def capture(seed):
        return simulate(scene,seed,spec["a"],spec["b"])
    valid = truth < 1.
    for seed in seeds:
        cap = capture(seed)
        valid &= cap.dn[ref] < cap.white
    data = dict(truth=truth, valid=valid, **{k:scene["masks"][k] for k in REGIONS})
    _require(all((valid&data[k]).any() for k in REGIONS), "Empty region")
    points = _points(scene,valid)
    controls = spec["role"]=="development"
    extra = dict(data, **_alloc(truth.shape,len(CONTROLS),len(seeds))) if controls else {}
    data.update(_alloc(truth.shape,len(METHODS),len(seeds)))
    inputs, traces = [], []
    max_error = 0.
    for j, seed in enumerate(seeds):
        cap = capture(seed)
        g = Pipeline(cap).geometry("E7")
        inputs.append(dict(seed=seed,dn_sha256=_array_digest(cap.dn),projection_sha256=_projection_hash(g)))
        results = {}
        for m,method in enumerate(METHODS):
            result = solve(g,ref,method,cfg["tau"])
            reduced = {k:result[k] for k in FIELDS}
            max_error = max(max_error, _reconstruct(reduced,g,ref))
            if method=="E7":
                z = result["z"]
            if method in ("R1","R2"):
                _require(np.array_equal(z,result["z"]),"Incompatible residuals")
            if not j and method!="E0":
                results[method] = reduced
            _store(data,m,j,result,ref)
            del result,reduced
        if not j:
            meta = dict(ref=ref,cfa="RGGB",origin_row_col=(0,0))
            probes,traces = _traces(points,meta,g,results,z)
        if controls:
            for m,key in enumerate(CONTROLS):
                _store(extra,m,j,solve(g,ref,key,cfg["tau"]),ref)
        del g,results
    rows = [summarize(data,name,k,m) for m,k in enumerate(METHODS)]
    ablations = [summarize(extra,name,k,m) for m,k in enumerate(CONTROLS)] if controls else []
    profile = _views(data,cap,points,folder,verify)
    _csv(folder/"points.csv",traces,verify)
    path = folder/"evidence.npz"
    if verify:
        with np.load(path, allow_pickle=False) as z:
            _require(set(z.files)==set(data) and all(np.array_equal(z[k],a) for k,a in data.items()),
                     f"Changed numerical archive {name}")
    else:
        np.savez(path,**data)
    print(name, "replayed" if verify else "measured", len(seeds), "pairs",flush=True)
    return dict(**spec,seeds=seeds,inputs=inputs,points=points,probes=probes,profile=profile,
                rows=rows,paired=paired(data,METHODS),ablations=ablations,
                pixels={k:int((valid&data[k]).sum()) for k in REGIONS},
                max_reconstruction_error=float(max_error))


def run(out=DEFAULT, jobs=2, *, verify=False):
    out = Path(out).resolve()
    _require(out.is_relative_to((ROOT/"results").resolve()) and jobs in (1,2),
             "Select one or two workers in the project result tree")
    cfg = config()
    tasks = [(out,cfg,s,verify) for s in cfg["scenes"]]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        scenes = list(pool.map(_replay,tasks))
    summary = dict(config=cfg,scenes=scenes,sources=_sources(),limits=LIMITS)
    _csv(out/"metrics.csv",[r for s in scenes for r in s["rows"]],verify)
    _csv(out/"controls.csv",[r for s in scenes for r in s["ablations"]],verify)
    path = out/"summary.json"
    if verify:
        _require(summary==json.loads(read(path)),"Benchmark does not match design, inputs or results")
    else:
        write_json(path,summary)
    return summary


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=int,choices=(1,2),default=2)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    run(jobs=args.jobs,verify=args.verify)
    from .audit import verify
    print(verify())
