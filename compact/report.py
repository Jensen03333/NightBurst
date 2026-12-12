"""Render a local study with an optional, read-only live RAW pixel inspector."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import threading

import cv2
import numpy as np

from contour.phone import FIELDS,_traces
from learn import assess,report as previous
from learn.assess import check,read
from learn.train import sha
from nightburst.real import frozen_config, fingerprint
from nightburst.sensor import develop
from nightburst.web import make_server,png
from refine.real import REAL,_inputs
from . import benchmark, fusion, match, review, speed, train
from .match import OUT

HERE = Path(__file__).resolve().parent
INDEX = "report.html"
PHONE_LAYERS = ("E7","R2","E8","E8F","delta","neff","fallback")


def payload(out):
    b,a,p,m = (read(out/k/"summary.json") for k in ("benchmark","analysis","phone","match"))
    t,training = speed.verify(out/"speed"),train.record()
    check(b["sources"]==benchmark._sources() and b["config"]==benchmark.config(),"Stale measurements")
    check(all(v["model_sha256"]==training["model_sha256"] for v in (a,p,m,t)),"Wrong E8F checkpoint")
    check(p["e8_model_sha256"]==t["e8_model_sha256"]==sha(match.e8.MODEL),"Wrong baseline")
    check(m["settings"]==b["config"]["match"] and p["config_sha256"]==fingerprint()
          and [s["id"] for s in frozen_config()["scenes"]]==[s["id"] for s in p["scenes"]]
          and p["frames"]==74,"Changed study configuration")
    for s,c,d in zip(b["scenes"],a["scenes"],m["scenes"],strict=True):
        check(s["name"]==c["name"]==d["name"],"Different scene order")
        check(d["matched_sha256"]==sha(out/"match"/s["name"]/"matched.npz"),"Changed matched RAW")
        if d["ratio"] is not None:
            check(c["matched_paired"]["edge_mae"]["ratio"]==d["ratio"],"Matched estimates disagree")
    return dict(bench=b,analysis=a,phone=p,matching=m,timing=t,training=training,
                model=read(fusion.MODEL),decision=review.verdict(b,m,t))


def images(analysis):
    for s in analysis["scenes"]:
        prefix = "analysis/"+s["name"]+"/"
        yield prefix+"truth.png"
        for i in range(len(s["profile"]["curves"])):
            for kind in assess.VIEWS:
                yield prefix+f"{i}-{kind}.png"
    for s in frozen_config()["scenes"]:
        for layer in PHONE_LAYERS:
            yield "phone/"+s["id"]+"/"+layer+".png"


def render(data):
    raw = json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":"))
    template = (previous.HERE/"study.html").read_text(encoding="utf8")
    style = (previous.HERE/"study.css").read_text(encoding="utf8")+"\n"+(HERE/"study.css").read_text(encoding="utf8")
    return (template.replace("05 <span>/</span> E8","06 <span>/</span> E8.1")
            .replace("NightBurst · 05","NightBurst · 06").replace("E8 学习式融合","E8.1 紧凑融合")
            .replace("E8 图像","E8.1 图像").replace("__STYLE__",style)
            .replace("__SCRIPT__",(HERE/"study.js").read_text(encoding="utf8"))
            .replace("__DATA__",raw.replace("<",r"\u003c")))


def manifest(out,data):
    files = set(images(data["analysis"])) | {INDEX,"decision.json","benchmark/metrics.csv","match/grid.csv",
                                            "speed/full.csv","speed/timings.csv"}
    for group in ("benchmark","analysis","match","speed","phone"):
        files.add(group+"/summary.json")
    for spec in benchmark.config()["eval_scenes"]:
        name = spec["name"]
        files.add(f"match/{name}/matched.npz")
        for fn in ("summary.json","metrics.csv","draws.csv","evidence.npz"):
            files.add(f"benchmark/{name}/{fn}")
    for spec in frozen_config()["scenes"]:
        files.add("phone/"+spec["id"]+"/points.csv")
    check(all((out/k).resolve().is_relative_to(out.resolve()) for k in files),"Unexpected report path")
    code = [p for p in HERE.iterdir() if p.suffix in (".py",".js",".css")]
    code += [previous.HERE/k for k in ("report.py","assess.py","study.css","study.html")]
    return dict(weights=sha(fusion.MODEL),record=sha(train.RECORD),controls=sha(review.VARIANTS),
                sources={p.relative_to(fusion.ROOT).as_posix():fingerprint(p) for p in sorted(code)},
                evidence={k:sha(out/k) for k in sorted(files)})


def build(out=OUT):
    data = payload(out)
    previous._write(out/INDEX,render(data))
    previous._write(out/"decision.json",json.dumps(data["decision"],indent=2)+"\n")
    previous._write(out/"manifest.json",json.dumps(manifest(out,data),indent=2)+"\n")
    return out/INDEX


def verify(out=OUT):
    data = payload(out)
    inventory = manifest(out,data)
    check(inventory==read(out/"manifest.json"),"Changed report or inputs")
    check(read(out/"decision.json")==data["decision"] and
          render(data).encode()==(out/INDEX).read_bytes(),"Report regeneration mismatch")
    return dict(files=len(inventory["evidence"]),images=len(list(images(data["analysis"]))),
                holdouts=data["decision"]["holdouts"],passed=data["decision"]["successful"])


class Viewer(previous.Viewer):
    """Inherit the locked request parser, bounds checks, and single-setting cache."""
    def __init__(self,out=OUT):
        self.root = Path(out).resolve()
        analysis = read(self.root/"analysis/summary.json")
        self.files = set(images(analysis)) | {INDEX}
        self.cfg = benchmark.config()
        self.cfg["grid"] = [1.,self.cfg["match"]["target_r2_tau"]]
        self.sim = {s["name"]:s for s in read(self.root/"benchmark/summary.json")["scenes"]}
        self.mobile = {s["id"]:s for s in read(self.root/"phone/summary.json")["scenes"]}
        self.spec = {s["id"]:s for s in frozen_config()["scenes"]}
        self.saved = {s["name"]:s for s in analysis["scenes"]}
        self.lock = threading.Lock()
        self.cache = None

    def _prepare(self,name,count,tau):
        if name in self.sim:
            s = self.sim[name]
            setting, = [r for r in self.saved[name]["inspections"] if (r["count"],r["tau"])==(count,tau)]
            geom = next(match._geometry(benchmark.source(s),s,diagnostics=True))
            meta = dict(ref=self.cfg["ref"],cfa="RGGB",origin_row_col=[0,0])
            expected = setting["probes"]
        else:
            s = self.mobile[name]
            setting = dict(count=count,widths={m:1. for m in review.OPTIONS})
            meta,geom,_ = _inputs(REAL/name,self.spec[name],1.)
            expected = s["probes"]
        results = review.solve(geom,meta["ref"],setting)
        for method,r in results.items():
            if name in self.mobile:
                for k in FIELDS:
                    check(hashlib.sha256(np.ascontiguousarray(r[k])).hexdigest()==s["result_sha256"][method][k],
                          "Live phone digest mismatch")
            elif method in setting["indices"]:
                idx = setting["indices"][method]
                stored = self.root/"analysis"/name/f"{idx}-sample.png"
                check(png(develop(r["image"]))==stored.read_bytes(),"Live sample mismatch")
        z = results["E7"]["z"]
        probes,_ = _traces(s["points"],meta,geom,results,z)
        check(probes==expected,"Live and recorded probes differ")
        return (name,count,tau),meta,geom,results,z


def serve(port=8770,launch=False):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    if not (OUT/INDEX).is_file():
        raise FileNotFoundError("Run run.bat -m compact run first")
    with make_server(Viewer(),port) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print("NightBurst · E8.1 ·",url,"· Ctrl+C to stop",flush=True)
        if launch:
            import webbrowser
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
