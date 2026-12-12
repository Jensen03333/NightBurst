"""Adoption, training controls and image evidence for the compact study."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from contour.fusion import fuse as r2
from contour.phone import _traces
from learn import assess, benchmark as prior, fusion as e8
from learn.assess import check,read
from learn.report import edge_profile
from learn.train import sha
from nightburst.experiment import write_json
from nightburst.fusion import fuse as e7
from nightburst.metrics import luma
from nightburst.pipeline import frame_ids
from nightburst.sensor import develop,pack,unpack
from . import benchmark, fusion, match, train
from .fusion import ROOT
from .match import OUT

VARIANTS = ROOT/"models/e8f-variants.json"
OPTIONS = ("R2","E8","E8F")


def verdict(bench,matching,timing):
    limits = bench["config"]["acceptance"]
    extra = ("wall_vs_e8_max","speedup_vs_e8_min")
    checks = []
    for s, m, t in zip(bench["scenes"],matching["scenes"],timing["scenes"][:-1],strict=True):
        check(s["name"]==m["name"]==t["name"]
              and t["projection_sha256"]==s["inputs"][0]["projection_sha256"],"Mixed evidence")
        rows = {r["method"]:r for r in s["rows"]}
        # Stage five has the same ten tests. Use its candidate slot, with a direct match.
        shadow = dict(s, rows=[rows["R2"],dict(rows["E8F"],method="E8")],
                      matched=dict(ratio=m["ratio"]))
        group = assess.criteria(shadow,{k:v for k,v in limits.items() if k not in extra})
        check(rows["E8"]["wall_sigma"] > 0., "Invalid baseline noise")
        for key,value in zip(extra,(rows["E8F"]["wall_sigma"]/rows["E8"]["wall_sigma"],
                                    t["speedup_vs_e8"]),strict=True):
            passed = value<=limits[key] if key.endswith("_max") else value>=limits[key]
            group["tests"][key] = dict(value=value,limit=limits[key],passed=bool(np.isfinite(value) and passed))
        group["passed"] = all(v["passed"] for v in group["tests"].values())
        checks.append(group)
    held = [c for c in checks if c["role"]=="holdout"]
    check([s["name"] for s in held]==["express","lantern"],"Changed held-out groups")
    return dict(scenes=checks,holdouts=len(held),successful=sum(c["passed"] for c in held),
                passed=all(c["passed"] for c in held))


def variants():
    rows = read(VARIANTS)
    check([r["stability"] for r in rows]==[0.,.12,.20],"Unexpected training controls")
    for r in rows:
        check([item["epoch"] for item in r["history"]] ==
              list(range(benchmark.config()["training"]["epochs"]+1)),"Incomplete training history")
        raw = json.dumps(r["model"],separators=(",",":"))+"\n"
        check(hashlib.sha256(raw.encode()).hexdigest()==r["model_sha256"],"Unexpected control weights")
        check(r["selected"]==min(r["history"][1:],key=lambda v:v["validation"])["epoch"],"Wrong epoch")
    check(rows[1]["model_sha256"]==sha(fusion.MODEL),"Deployed control mismatch")
    return rows


def replay_variants():
    for row in variants():
        if row["stability"] == train.STABILITY:
            train.replay(ROOT/".local/phase6/retrain")
        else:
            fresh = train.train(ROOT/".local/phase6"/f"variant-{row['stability']}",row["stability"])
            check(all(fresh[k]==row[k] for k in ("model_sha256","history","selected")),
                  "Training variant mismatch")


def settings(s,matched):
    """Only fully attained settings are offered for image comparisons."""
    items = []
    for n in (2,4,8):
        indices = {row["method"]:j for j,row in enumerate(s["curve"]) if row["count"] in (1,n)}
        items.append(dict(count=n,tau=1.,indices=indices,widths={m:1. for m in OPTIONS}))
    widths = {m:matched["methods"][m]["search"]["tau"] for m in OPTIONS}
    if all(t is not None for t in widths.values()):
        items.append(dict(count=8,tau=widths["R2"],widths=widths,
                          indices={m:len(s["curve"])+j for j,m in enumerate(OPTIONS)}))
    return items


def solve(g,ref,setting):
    ids = frame_ids(len(g["values"]),ref,setting["count"])
    widths = setting["widths"]
    return dict(E7=e7(g,ref,"E7",1.,ids), R2=r2(g,ref,widths["R2"],ids),
                E8=e8.fuse(g,ref,widths["E8"],ids),E8F=fusion.fuse(g,ref,widths["E8F"],ids))


def _scene(out,s,m,verify,reserved):
    name = s["name"]
    folder = out/"analysis"/name
    if not verify:
        folder.mkdir(parents=True,exist_ok=True)
    data = assess._archive(out/"benchmark"/name/"evidence.npz",s["archives"]["evidence.npz"])
    direct = assess._archive(out/"match"/name/"matched.npz",m["matched_sha256"])
    clean = benchmark.source(s)
    ref = clean["ref"]
    digest = hashlib.sha256(np.ascontiguousarray(clean["clean"])).hexdigest()
    check((digest in reserved)==(s["role"]=="validation"),"Unexpected content reuse")
    reserved.add(digest)
    preview = develop(pack(data["truth"]))
    assess._png(folder/"truth.png",preview,verify)
    stacks = list(data["outputs"])
    inspections = settings(s,m)
    if len(inspections)==4:
        stacks.extend(direct[k] for k in OPTIONS)
    for idx,stack in enumerate(stacks):
        assess._previews(folder,idx,stack,data,verify)
    profile = edge_profile(folder,dict(s,curve=stacks))
    controls = variants() if name=="market" else []
    stored = prior._allocate(len(controls),len(s["seeds"]),data["truth"].shape)
    max_identity,ref_sums,activity = 0.,{},{}
    common = {k:pack(data[k]&data["valid"]) for k in ("wall","moving_edge","moving_dark")}
    for j,g in enumerate(match._geometry(clean,s,diagnostics=True)):
        if not j:
            for item in inspections:
                result = solve(g,ref,item)
                for method,idx in item["indices"].items():
                    if method!="E0":
                        check(np.array_equal(unpack(result[method]["image"]),stacks[idx][0]),
                              f"Different preview for {method}")
                traces,_ = _traces(s["points"],dict(ref=ref,cfa="RGGB",origin_row_col=[0,0]),
                                   g,result,result["E7"]["z"])
                item["probes"] = traces
        identity = fusion.fuse(g,ref,model=train.initial())
        max_identity = max(max_identity,float(np.abs(unpack(identity["image"])-stacks[6][j]).max()))
        check(max_identity<=1.e-6,"Identity differs from R2")
        for count in (2,4,8):
            ids = frame_ids(len(g["values"]),ref,count)
            prepared = fusion.Prepared(g,ref,ids)
            result = prepared.result()
            idx = next(i for i,row in enumerate(s["curve"]) if row["method"]=="E8F" and row["count"]==count)
            for k,a in (("outputs",result["image"]),("neff",result["neff"]),
                        ("ref_weight",result["weights"][ref]),("fallback",result["fallback"])):
                check(np.array_equal(unpack(a),data[k][idx,j]),"E8F archive mismatch")
        for region,use in common.items():
            activity.setdefault(region,[]).append(float(prepared.activity[use].mean(dtype=float)))
            for k,i in (("R2",6),("E8",9),("E8F",12)):
                ref_sums.setdefault(region,{}).setdefault(k,[]).append(
                    float(pack(data["ref_weight"][i,j])[use].mean(dtype=float)))
        for i,r in enumerate(controls):
            ctrl = fusion.fuse(g,ref,model=r["model"])
            prior._store(stored,i,j,ctrl,ref)
            if r["stability"] == train.STABILITY:
                check(np.array_equal(stored["outputs"][i,j],stacks[12][j]),"Different selected control")
    comparison = []
    for i,r in enumerate(controls):
        row,_ = prior._summarize(data,stored,i,name,("E8F",8,1.),luma(preview),s["seeds"])
        comparison.append(dict(stability=r["stability"],epoch=r["selected"],metrics=row))
    paired = None
    if "R2" in direct and "E8F" in direct:
        # Fixed matched taus. This jackknife does not vary the selected operating point.
        paired = prior.paired(dict(data,outputs=np.stack((stacks[0],stacks[3],direct["R2"],direct["E8F"]))))
    regions = {k:dict(activity=float(np.mean(activity[k])),
                      reference={m:float(np.mean(v)) for m,v in by.items()}) for k,by in ref_sums.items()}
    return dict(name=name,clean_sha256=digest,profile=profile,inspections=inspections,
                controls=comparison,regions=regions,max_identity_error=max_identity,matched_paired=paired)


def run(out=OUT,verify=False):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    out = Path(out)
    record = train.record()
    reserved = {r["clean_sha256"] for r in record["draws"]}
    b,m = (read(out/k/"summary.json") for k in ("benchmark","match"))
    check(b["sources"]==benchmark._sources() and m["model_sha256"]==record["model_sha256"],
          "Mismatched review inputs")
    scenes = []
    for s,r in zip(b["scenes"],m["scenes"],strict=True):
        check(s["name"]==r["name"],"Inconsistent scene order")
        scenes.append(_scene(out,s,r,verify,reserved))
        print("Control and preview replay",s["name"],flush=True)
    result = dict(scenes=scenes,model_sha256=record["model_sha256"])
    file = out/"analysis/summary.json"
    if verify:
        check(result==read(file),"Changed control or inspection measurements")
    else:
        write_json(file,result)
    return result


if __name__=="__main__":
    run()
