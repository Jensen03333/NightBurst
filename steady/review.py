"""Stage seven acceptance, ablations and end-to-end pixel evidence."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from compact import match as original, review as baseline
from contour.phone import _traces, FIELDS
from learn import assess, benchmark as prior
from learn.assess import check, read
from learn.report import edge_profile
from learn.train import sha
from nightburst.experiment import write_json
from nightburst.metrics import luma
from nightburst.pipeline import frame_ids
from nightburst.real import ROOT, frozen_config
from nightburst.sensor import develop, offsets, pack, unpack
from refine.real import REAL, _inputs
from . import benchmark, fusion, match
from .match import OUT, METHODS


def verdict(bench, matching, timing):
    """The post hoc noise repeat and phone observations have no vote."""
    limits = bench["config"]["acceptance"]
    extra = ("wall_vs_e8_max", "speedup_vs_e8_min", "edge_sigma_vs_e8f_max", "edge_bias_vs_e8f_max")
    checks = []
    for s,m,t in zip(bench["scenes"],matching["scenes"],timing["scenes"][:-1],strict=True):
        check(s["name"]==m["name"]==t["name"] and
              t["projection_sha256"]==s["inputs"][0]["projection_sha256"], "Mixed evidence")
        rows = {r["method"]:r for r in s["rows"]}
        cur,prev = rows["E8G"],rows["E8F"]
        # Use the common ten R2 tests with the actual direct match.
        shadow = dict(s,rows=[rows["R2"],dict(cur,method="E8")],matched=dict(ratio=m["ratio"]))
        group = assess.criteria(shadow,{k:v for k,v in limits.items() if k not in extra})
        def ratio(num,den):
            return num/den if den>0. else None
        values = (ratio(cur["wall_sigma"],rows["E8"]["wall_sigma"]),t["speedup_vs_e8"],
                  ratio(cur["edge_sigma"],prev["edge_sigma"]),ratio(cur["edge_mae"],prev["edge_mae"]))
        for key,value in zip(extra,values,strict=True):
            passed = value is not None and np.isfinite(value) and (
                value<=limits[key] if key.endswith("_max") else value>=limits[key])
            group["tests"][key] = dict(value=value,limit=limits[key],passed=bool(passed))
        group["passed"] = all(r["passed"] for r in group["tests"].values())
        group["successes"] = sum(r["passed"] for r in group["tests"].values())
        checks.append(group)
    check([(c["name"],c["role"]) for c in checks] ==
          [("lantern","development"), ("umbrella","holdout"), ("skater","holdout")],
          "Unexpected holdout split")
    held = [c for c in checks if c["role"]=="holdout"]
    return dict(scenes=checks,holdouts=len(held),successful=sum(c["passed"] for c in held),
                passed=all(c["passed"] for c in held))


def settings(scene,matched):
    entries = []
    for count in (2,4,8):
        indices = {r["method"]:i for i,r in enumerate(scene["curve"]) if r["count"] in (1,count)}
        check(set(indices)==set(benchmark.METHODS),"Missing condition")
        entries.append(dict(count=count,tau=1.,indices=indices,widths={m:1. for m in METHODS}))
    widths = {key:matched["methods"][key]["search"]["tau"] for key in METHODS}
    if all(v is not None for v in widths.values()):
        indices = {key:len(scene["curve"])+j for j,key in enumerate(METHODS)}
        entries.append(dict(count=8,tau=widths["R2"],indices=indices,widths=widths))
    return entries


def solve(geometry,ref,setting):
    results = baseline.solve(geometry,ref,setting)
    indices = frame_ids(len(geometry["values"]),ref,setting["count"])
    solver = fusion.Prepared(geometry,ref,indices,diagnostics=True)
    results["E8G"] = solver.result(setting["widths"]["E8G"])
    return results,solver.factors


def probes(points,meta,geometry,results,factors):
    """Include the *pre*-normalization adjustment alongside the final temporal weights."""
    traces,_ = _traces(points,meta,geometry,results,results["E7"]["z"])
    phases = offsets(meta["cfa"],meta["origin_row_col"])
    for record in traces.values():
        x,y = record["point"]
        idx = (y//2,x//2,phases.index((y%2,x%2)))
        record["adjustments"] = [[float(a[idx]) for a in factors[i]] if i in factors else None
                                 for i in range(len(record["values"]))]
    return traces


def _controls(clean,s,data,main):
    """Ablate only the development burst. Verify disabled and deployed settings exactly."""
    check(s["name"]=="lantern" and s["role"]=="development","Not a development image")
    variants = list(fusion.VARIANTS)
    stored = prior._allocate(len(variants),len(s["seeds"]),data["truth"].shape)
    for j,geom in enumerate(original._geometry(clean,s)):
        for i,name in enumerate(variants):
            result = fusion.fuse(geom,clean["ref"],variant=name)
            prior._store(stored,i,j,result,clean["ref"])
            if name in ("off","main"):
                idx = main["E8F" if name=="off" else "E8G"]
                for field in stored:
                    check(np.array_equal(stored[field][i,j],data[field][idx,j]),"Calibration control mismatch")
    target = luma(develop(pack(data["truth"])))
    controls = []
    for i,name in enumerate(variants):
        row,_ = prior._summarize(data,stored,i,s["name"],("E8G",8,1.),target,s["seeds"])
        controls.append(dict(name=name,pivot=fusion.VARIANTS[name],metrics=row))
    return controls


def _scene(out, s, m, verify):
    name = s["name"]
    folder = out/"analysis"/name
    if not verify:
        folder.mkdir(parents=True,exist_ok=True)
    data = assess._archive(out/"benchmark"/name/"evidence.npz",s["archives"]["evidence.npz"])
    direct = assess._archive(out/"match"/name/"matched.npz",m["matched_sha256"])
    clean = benchmark.source(s)
    ref = clean["ref"]
    shots = settings(s,m)
    main = shots[2]["indices"]
    stacks = list(data["outputs"])
    if len(shots)==4:
        stacks.extend(direct[k] for k in METHODS)
    assess._png(folder/"truth.png",develop(pack(data["truth"])),verify)
    for idx,stack in enumerate(stacks):
        assess._previews(folder,idx,stack,data,verify)
    profile = edge_profile(folder,dict(s,curve=stacks))
    regions = {}
    for key in ("wall","moving_edge","moving_dark","motion"):
        use = data[key]&data["valid"]
        regions[key] = {m:{k:float(data[k][main[m]][:,use].mean(dtype=float))
                           for k in ("ref_weight","neff")} for m in METHODS}

    meta = dict(ref=ref,cfa="RGGB",origin_row_col=[0,0])
    for j,geom in enumerate(original._geometry(clean,s,diagnostics=True)):
        for item in shots:
            if j==0:
                results,factors = solve(geom,ref,item)
                for method,idx in item["indices"].items():
                    if method!="E0":
                        check(np.array_equal(unpack(results[method]["image"]),stacks[idx][j]),
                              "Wrong setting for image")
                item["probes"] = probes(s["points"],meta,geom,results,factors)
                candidate = results["E8G"]
            elif item["tau"]==1.:
                candidate = fusion.fuse(geom,ref,indices=frame_ids(len(geom["values"]),ref,item["count"]))
            if item["tau"]==1.:
                idx = item["indices"]["E8G"]
                for k,a in (("outputs",candidate["image"]),("neff",candidate["neff"]),
                            ("ref_weight",candidate["weights"][ref]),("fallback",candidate["fallback"])):
                    check(np.array_equal(unpack(a),data[k][idx,j]),"Candidate replay mismatch")
    controls = _controls(clean,s,data,main) if s["role"]=="development" else []
    paired = None
    if "R2" in direct and "E8G" in direct:
        arrays = np.stack([stacks[main["E0"]],stacks[main["E7"]],direct["R2"],direct["E8G"]])
        paired = prior.paired(dict(data,outputs=arrays))
        check(paired["edge_mae"]["ratio"]==m["ratio"],"Direct and paired bias disagree")
    return dict(name=name,profile=profile,inspections=shots,regions=regions,controls=controls,
                matched_paired=paired)


def phone_solution(s,spec):
    """Replay the archived projection and verify every method before inspecting a site."""
    import hashlib
    meta,geom,_ = _inputs(REAL/s["id"],spec,1.)
    setting = dict(count=s["frames"],widths={m:1. for m in METHODS})
    results,factors = solve(geom,meta["ref"],setting)
    for method,r in results.items():
        for k in FIELDS:
            digest = hashlib.sha256(np.ascontiguousarray(r[k])).hexdigest()
            check(digest==s["result_sha256"][method][k],"Phone array digest mismatch")
    return meta,geom,results,factors


def _phone(out,s,spec,verify):
    from . import spots
    check(s["id"]==spec["id"],"Bad phone order")
    meta,geom,results,factors = phone_solution(s,spec)
    overlay,stats,extra = spots.compare(meta,results,s)
    folder = out/"analysis"/s["id"]
    if not verify:
        folder.mkdir(parents=True,exist_ok=True)
    assess._png(folder/"changes.png",overlay,verify)
    points = dict(s["points"],**extra)
    traces = probes(points,meta,geom,results,factors)
    for k,v in s["probes"].items():
        check(v=={key:val for key,val in traces[k].items() if key!="adjustments"},"Saved point differs")
    return dict(id=s["id"],changes=stats,points=points,probes=traces)


def run(out=OUT,verify=False):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    out = Path(out)
    b,m,p = (read(out/k/"summary.json") for k in ("benchmark","match","phone"))
    source = sha(ROOT/"steady/fusion.py")
    check(b["config"]==benchmark.config() and b["sources"]==benchmark._sources() and
          p["steady_fusion_sha256"]==m["steady_fusion_sha256"]==source,"Stale review inputs")
    scenes = []
    for s,d in zip(b["scenes"],m["scenes"],strict=True):
        check(s["name"]==d["name"],"Mismatched order")
        scenes.append(_scene(out,s,d,verify))
        print("Pixel replay",s["name"],flush=True)
    mobile = [_phone(out,s,spec,verify)
              for s,spec in zip(p["scenes"],frozen_config()["scenes"],strict=True)]
    totals = {k:sum(s["changes"][k] for s in mobile) for k in ("added","removed","shared")}
    check(totals["shared"]+totals["added"]==p["spots"]["E8G"]["spot_count"] and
          totals["shared"]+totals["removed"]==p["spots"]["E8F"]["spot_count"],"Wrong spot totals")
    print("Phone spot changes",totals,flush=True)
    result = dict(scenes=scenes,mobile=mobile,changes=totals,steady_fusion_sha256=source)
    file = out/"analysis/summary.json"
    if verify:
        check(read(file)==result,"Analysis changed")
    else:
        write_json(file,result)
    return result


if __name__=="__main__":
    run()
