"""Direct wall-noise matching on the first decreasing branch. Never sort by sigma."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from contour.fusion import fuse as r2
from contour.speed import _projection_hash
from learn import fusion as e8
from learn.assess import check, read
from learn.train import sha
from nightburst.experiment import write_json, write_csv
from nightburst.pipeline import Pipeline
from nightburst.sensor import unpack
from nightburst.synthetic import simulate
from . import benchmark, fusion
from .fusion import ROOT

OUT = ROOT/"results/compact"
METHODS = ("R2","E8","E8F")


def first_branch(curve):
    """Include the turning point, never a row on the rising side."""
    if any(not np.isfinite(r["tau"]) or r["tau"]<=0 or not np.isfinite(r["wall_sigma"])
           or r["wall_sigma"]<0 for r in curve):
        raise ValueError("Invalid noise curve")
    if not curve or any(b["tau"]<=a["tau"] for a,b in zip(curve,curve[1:])):
        raise ValueError("Expected increasing tau")
    for i,(a,b) in enumerate(zip(curve,curve[1:])):
        if b["wall_sigma"]>a["wall_sigma"]:
            return curve[:i+1]
    return curve


def locate(curve, target, settings, measure):
    """No access to edge bias when finding or choosing the working point."""
    if not np.isfinite(target) or target <= 0.:
        raise ValueError("Invalid target")
    allowed = first_branch(curve)
    observations = []
    def response(a,b,row=None,reason=None):
        return dict(interval=[a["tau"],b["tau"]],trace=observations,
                    tau=None if row is None else row["tau"],reason=reason)
    if not allowed[-1]["wall_sigma"] <= target <= allowed[0]["wall_sigma"]:
        return response(allowed[0],allowed[-1],reason="outside_branch")
    for row in allowed:
        if abs(row["wall_sigma"]/target-1.) <= settings["relative_tolerance"]:
            return response(row,row,row)
    for left,right in zip(allowed,allowed[1:]):
        if left["wall_sigma"]>target>right["wall_sigma"]:
            a,b = left,right
            for _ in range(settings["max_iterations"]):
                tau = .5*(a["tau"]+b["tau"])
                mid = dict(tau=tau,wall_sigma=measure(tau))
                observations.append(mid)
                if not a["wall_sigma"] >= mid["wall_sigma"] >= b["wall_sigma"]:
                    return response(left,right,reason="nonmonotone")
                if abs(mid["wall_sigma"]/target-1.) <= settings["relative_tolerance"]:
                    return response(left,right,mid)
                if mid["wall_sigma"]>target:
                    a = mid
                else:
                    b = mid
            return response(left,right,reason="tolerance")
    raise ValueError("Missing bracket")


def _geometry(scene,record,*,diagnostics=False):
    for seed,expected in zip(record["seeds"],record["inputs"],strict=True):
        cap = simulate(scene,seed,record["a"],record["b"])
        g = Pipeline(cap).geometry("E7")
        check(_projection_hash(g)==expected["projection_sha256"],"Changed registration")
        if diagnostics:
            yield g
        else:
            yield {k:g[k] for k in ("values","variance","valid","saturated","consistency")}


def _measurements(g, ref, key, masks, truth):
    nets = None if key=="R2" else [(e8 if key=="E8" else fusion).Prepared(obs,ref) for obs in g]
    def predict(tau):
        return np.stack([unpack((r2(obs,ref,tau) if nets is None else nets[i].result(tau))["image"])
                         for i,obs in enumerate(g)])

    def measure(tau):
        stack = predict(tau)
        noise = stack.std(0,dtype=np.float64,ddof=1)
        error = np.abs(stack.mean(0,dtype=np.float64)-truth)
        row = dict(tau=tau,wall_sigma=float(noise[masks["wall"]].mean()),
                   edge_mae=float(error[masks["moving_edge"]].mean()),
                   motion_mae=float(error[masks["motion"]].mean()),
                   edge_sigma=float(noise[masks["moving_edge"]].mean()))
        return row,stack
    return measure


def _scene(out,s,cfg,verify):
    spec = cfg["match"]
    name,ref = s["name"],cfg["ref"]
    folder = out/"match"/name
    path = out/"benchmark"/name/"evidence.npz"
    check(sha(path)==s["archives"][path.name],"Changed evidence")
    with np.load(path,allow_pickle=False) as z:
        truth = z["truth"]
        masks = {k:z[k]&z["valid"] for k in ("wall","moving_edge","motion")}
        saved = z["outputs"]
    geom = list(_geometry(benchmark.source(s),s))
    results,matched,grids = {},{},[]
    for key in METHODS:
        measure = _measurements(geom,ref,key,masks,truth)
        curve = []
        for tau in spec["grid"]:
            row,stack = measure(tau)
            curve.append(row)
            grids.append(dict(name=name,method=key,**row))
            if tau==cfg["tau"]:
                idx, = [i for i,r in enumerate(s["curve"]) if r["method"]==key and r["count"]==8]
                check(np.array_equal(saved[idx],stack),"Default projection mismatch")
        noise_curve = [dict(tau=r["tau"],wall_sigma=r["wall_sigma"]) for r in curve]
        branch = first_branch(noise_curve)
        if key=="R2":
            point, = [r for r in noise_curve if r["tau"]==spec["target_r2_tau"]]
            target = point["wall_sigma"]
            status = dict(tau=point["tau"] if point in branch else None,
                          interval=[point["tau"]]*2,trace=[],
                          reason=None if point in branch else "target_after_turn")
        else:
            status = locate(noise_curve,target,spec,lambda t:measure(t)[0]["wall_sigma"])
        actual = None
        if status["tau"] is not None:
            actual,raw = measure(status["tau"])
            check(abs(actual["wall_sigma"]/target-1.)<=spec["relative_tolerance"],"Unmatched noise")
            matched[key] = raw
        results[key] = dict(curve=curve,branch_size=len(branch),search=status,actual=actual)
        del measure
    ratio = None
    if "R2" in matched and "E8F" in matched:
        base = results["R2"]["actual"]["edge_mae"]
        if base>0.:
            ratio = results["E8F"]["actual"]["edge_mae"]/base
    archive = folder/"matched.npz"
    if verify:
        with np.load(archive,allow_pickle=False) as z:
            check(set(z.files)==set(matched) and all(np.array_equal(z[k],v) for k,v in matched.items()),
                  "Changed direct measurements")
    else:
        folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(archive,**matched)
    return dict(name=name,target=target,ratio=ratio,methods=results,
                matched_sha256=sha(archive)),grids


def run(out=OUT,verify=False):
    out = Path(out)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    b = read(out/"benchmark/summary.json")
    cfg = benchmark.config()
    check(b["sources"]==benchmark._sources() and b["config"]==cfg,"Changed benchmark")
    results,rows = [],[]
    for s in b["scenes"]:
        item, grid = _scene(out,s,cfg,verify)
        print("Direct noise target",s["name"],item["target"],"E8F/R2",item["ratio"],flush=True)
        results.append(item)
        rows.extend(grid)
    result = dict(settings=cfg["match"],scenes=results,model_sha256=sha(fusion.MODEL))
    file = out/"match/summary.json"
    table = out/"match/grid.csv"
    if verify:
        from learn.audit import _table
        _table(table,rows)
        check(read(file)==result,"Changed tau search or match")
    else:
        write_csv(table,rows)
        write_json(file,result)
    return result


if __name__=="__main__":
    run()
