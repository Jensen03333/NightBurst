"""Direct equal-noise comparisons with a fixed target and measured candidate outputs."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from compact import match as previous
from learn.assess import check, read
from learn.audit import _table
from learn.train import sha
from nightburst.experiment import write_csv, write_json
from nightburst.real import ROOT
from nightburst.sensor import unpack
from . import benchmark, fusion

OUT = ROOT/"results/steady"
METHODS = (*previous.METHODS, "E8G")


def _measurements(geometries, ref, method, masks, truth):
    if method in previous.METHODS:
        return previous._measurements(geometries, ref, method, masks, truth)
    check(method == "E8G", "Unknown matching method")
    solvers = [fusion.Prepared(g,ref) for g in geometries]

    def measure(tau):
        stack = np.stack([unpack(net.result(tau)["image"]) for net in solvers])
        sigma = stack.std(0, dtype=np.float64, ddof=1)
        bias = abs(stack.mean(0, dtype=np.float64)-truth)
        return dict(tau=tau, wall_sigma=float(sigma[masks["wall"]].mean()),
                    edge_mae=float(bias[masks["moving_edge"]].mean()),
                    motion_mae=float(bias[masks["motion"]].mean()),
                    edge_sigma=float(sigma[masks["moving_edge"]].mean())), stack

    return measure


def operating_point(noise_curve, method, spec, target, measure):
    """Allow the matcher to see wall sigma alone, never an edge statistic."""
    branch = previous.first_branch(noise_curve)
    if method == "R2":
        point, = [r for r in noise_curve if r["tau"]==spec["target_r2_tau"]]
        target = point["wall_sigma"]
        check(np.isfinite(target) and target>0., "Empty noise target")
        status = dict(tau=point["tau"] if point in branch else None,interval=[point["tau"]]*2,
                      trace=[], reason=None if point in branch else "target_after_turn")
    else:
        status = previous.locate(noise_curve,target,spec,measure)
    return target,len(branch),status


def _scene(out, cfg, s, verify):
    name,spec = s["name"],cfg["match"]
    archive = out/"benchmark"/name/"evidence.npz"
    check(sha(archive)==s["archives"][archive.name],"Changed evidence")
    with np.load(archive,allow_pickle=False) as data:
        truth = data["truth"]
        masks = {k:data[k]&data["valid"] for k in ("wall","motion","moving_edge")}
        saved = data["outputs"]
    geometries = list(previous._geometry(benchmark.source(s),s))
    rows,methods,matched = [],{},{}
    target = None
    for key in METHODS:
        measure = _measurements(geometries,cfg["ref"],key,masks,truth)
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
    if "R2" in matched and "E8G" in matched and methods["R2"]["actual"]["edge_mae"]>0.:
        ratio = methods["E8G"]["actual"]["edge_mae"]/methods["R2"]["actual"]["edge_mae"]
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
        print(s["name"], "E8G / R2 at matched wall noise", report["ratio"],flush=True)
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
