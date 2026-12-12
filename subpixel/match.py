"""Direct equal-noise comparisons with a fixed target and measured candidate outputs."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from learn.assess import check, read
from learn.audit import _table
from learn.train import sha
from nightburst.experiment import write_csv, write_json
from nightburst.real import ROOT
from nightburst.sensor import unpack
from contour.speed import _projection_hash
from nightburst.pipeline import Pipeline
from nightburst.synthetic import simulate
from steady.match import _measurements, operating_point
from . import benchmark, geometry, motion

OUT = ROOT/"results/subpixel"
METHODS = ("R2", "E8G", "E8H")


def pairs(scene, record):
    """Recreate two deployment paths independently from the ablation runner."""
    for seed, proof in zip(record["seeds"], record["inputs"], strict=True):
        cap = simulate(scene, seed, record["a"], record["b"])
        pipe = Pipeline(cap)
        old, new = pipe.geometry("E7"), geometry.project(pipe)
        for method, g in (("E8G", old), ("E8H", new)):
            check(_projection_hash(g) == proof["projections"][method], "Changed deployed geometry")
        check(motion.measure(scene, dict(E8G=old, FLOW=new), cap) == proof["epe"], "EPE mismatch")
        yield old, new


def _scene(out, cfg, s, verify):
    name,spec = s["name"],cfg["match"]
    archive = out/"benchmark"/name/"evidence.npz"
    check(sha(archive)==s["archives"][archive.name],"Changed evidence")
    with np.load(archive,allow_pickle=False) as data:
        truth = data["truth"]
        masks = {k:data[k]&data["valid"] for k in ("wall","motion","moving_edge")}
        saved = data["outputs"]
    geometries = list(pairs(benchmark.source(s), s))
    rows,methods,matched = [],{},{}
    target = None
    for key in METHODS:
        group = [new if key == "E8H" else old for old, new in geometries]
        measure = _measurements(group, cfg["ref"], "E8G" if key == "E8H" else key, masks, truth)
        curve = []
        for tau in spec["grid"]:
            row,stack = measure(tau)
            if tau==cfg["tau"]:
                idx, = [i for i,r in enumerate(s["curve"]) if r["method"]==key and r["count"]==cfg["frames"]]
                check(np.array_equal(saved[idx],stack),"Default stack differs")
            curve.append(row)
            rows.append(dict(name=name,method=key,**row))
        noise = [dict(tau=r["tau"],wall_sigma=r["wall_sigma"]) for r in curve]
        target,size,status = operating_point(noise,key,spec,target,lambda t:measure(t)[0]["wall_sigma"])
        actual = None
        if status["tau"] is not None:
            actual,matched[key] = measure(status["tau"])
            check(abs(actual["wall_sigma"]/target-1.)<=spec["relative_tolerance"],"Noise target missed")
        methods[key] = dict(curve=curve,branch_size=size,search=status,actual=actual)
        del measure
    ratio = None
    if "R2" in matched and "E8H" in matched and methods["R2"]["actual"]["edge_mae"]>0.:
        ratio = methods["E8H"]["actual"]["edge_mae"]/methods["R2"]["actual"]["edge_mae"]
    file = out/"match"/name/"matched.npz"
    if verify:
        with np.load(file,allow_pickle=False) as archive:
            check(set(matched)==set(archive.files) and
                  all(np.array_equal(matched[k],archive[k]) for k in matched),"Matched RAW differs")
    else:
        file.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(file,**matched)
    return dict(name=name,target=target,methods=methods,ratio=ratio,matched_sha256=sha(file)),rows


def run(out=OUT,verify=False):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    out = Path(out)
    cfg = benchmark.config()
    bench = read(out/"benchmark/summary.json")
    check(bench["config"]==cfg and bench["sources"]==benchmark._sources(),"Stale measurements")
    rows,scenes = [],[]
    for s,spec in zip(bench["scenes"],cfg["eval_scenes"],strict=True):
        check(all(s[k]==v for k,v in spec.items()),"Different scene")
        report,grid = _scene(out,cfg,s,verify)
        scenes.append(report)
        rows.extend(grid)
        print(s["name"], "E8H / R2 at matched wall noise", report["ratio"],flush=True)
    file,table = out/"match/summary.json",out/"match/grid.csv"
    result = dict(settings=cfg["match"],scenes=scenes,steady_fusion_sha256=sha(ROOT/"steady/fusion.py"))
    if verify:
        _table(table,rows)
        check(read(file)==result,"Match or search trace changed")
    else:
        write_csv(table,rows)
        write_json(file,result)
    return result


if __name__=="__main__":
    run()
