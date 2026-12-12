"""Offline E8.2 evidence and a loopback-only live inspector."""
from __future__ import annotations

import json
from pathlib import Path
import threading

import cv2

from compact import match as original, report as compact
from learn import assess, report as previous
from learn.assess import check,read
from learn.train import sha
from nightburst.real import ROOT, fingerprint, frozen_config
from nightburst.sensor import develop
from nightburst.web import make_server,png
from . import benchmark, fusion, match, phone, repeat, review, speed
from .match import OUT

HERE = Path(__file__).resolve().parent
INDEX = "report.html"
PHONE_LAYERS = (*phone.METHODS,"delta","neff","fallback")


def payload(out):
    b,a,p,m,r = (read(out/k/"summary.json") for k in ("benchmark","analysis","phone","match","repeat"))
    t = speed.verify(out/"speed")
    cfg = benchmark.config()
    check(b["sources"]==benchmark._sources() and b["config"]==cfg and
          m["settings"]==cfg["match"],"Stale benchmark")
    check(all(v["steady_fusion_sha256"]==sha(HERE/"fusion.py") for v in (a,m,p,t)) and
          p["model_sha256"]==t["model_sha256"]==sha(fusion.base.MODEL),"Candidate or base changed")
    check(p["config_sha256"]==fingerprint() and p["spot_rule"]==phone.SPOT_RULE and
          p["steady_config_sha256"]==sha(benchmark.CONFIG) and
          p["frames"]==74 and p["trace_rows"]==835,"Changed phone protocol")
    check(r["posthoc"] and not r["changes_acceptance"] and r["config"]==read(repeat.CONFIG)
          and r["sources"]==repeat._plan()[2],"Changed supplementary trial")
    for s,c,d in zip(b["scenes"],a["scenes"],m["scenes"],strict=True):
        check(s["name"]==c["name"]==d["name"],"Scene order")
        check(d["matched_sha256"]==sha(out/"match"/s["name"]/"matched.npz") and
              s["archives"]["evidence.npz"]==sha(out/"benchmark"/s["name"]/"evidence.npz"),"RAW mismatch")
        if d["ratio"] is not None:
            check(c["matched_paired"]["edge_mae"]["ratio"]==d["ratio"],"Matched bias ratio")
    held = [s for s in b["scenes"] if s["role"]=="holdout"]
    for s,c in zip(held,r["scenes"],strict=True):
        check(s["name"]==c["name"] and c["primary_evidence_sha256"]==s["archives"]["evidence.npz"]
              and c["evidence_sha256"]==sha(out/"repeat"/s["name"]/"evidence.npz"),"Repeat archive mismatch")
    check([s["id"] for s in a["mobile"]]==[s["id"] for s in p["scenes"]]==
          [s["id"] for s in frozen_config()["scenes"]],"Phone order")
    return dict(bench=b,analysis=a,phone=p,matching=m,timing=t,repeat=r,
                rule=dict(pivot=fusion.PIVOT,cap=fusion.CAP,offset=fusion.OFFSET),
                decision=review.verdict(b,m,t))


def images(analysis):
    for s in analysis["scenes"]:
        prefix = "analysis/"+s["name"]+"/"
        yield prefix+"truth.png"
        for i in range(len(s["profile"]["curves"])):
            for kind in assess.VIEWS:
                yield prefix+f"{i}-{kind}.png"
    for s in analysis["mobile"]:
        yield "analysis/"+s["id"]+"/changes.png"
        for layer in PHONE_LAYERS:
            yield "phone/"+s["id"]+"/"+layer+".png"


def render(data):
    raw = json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":"))
    template = (previous.HERE/"study.html").read_text(encoding="utf8")
    style = "\n".join((f/"study.css").read_text(encoding="utf8") for f in (previous.HERE,compact.HERE,HERE))
    return (template.replace("05 <span>/</span> E8","07 <span>/</span> E8.2")
            .replace("NightBurst · 05","NightBurst · 07").replace("E8 学习式融合","E8.2 运动边缘复核")
            .replace("E8 图像","E8.2 图像").replace("__STYLE__",style)
            .replace("__SCRIPT__",(HERE/"study.js").read_text(encoding="utf8"))
            .replace("__DATA__",raw.replace("<",r"\u003c")))


def manifest(out,data):
    files = set(images(data["analysis"])) | {INDEX,"decision.json","benchmark/metrics.csv","match/grid.csv",
                                            "speed/full.csv","speed/timings.csv","repeat/metrics.csv"}
    for group in ("benchmark","analysis","match","speed","phone","repeat"):
        files.add(group+"/summary.json")
    for spec in benchmark.config()["eval_scenes"]:
        name = spec["name"]
        files.add(f"match/{name}/matched.npz")
        if spec["role"]=="holdout":
            files.add(f"repeat/{name}/evidence.npz")
        for fn in ("summary.json","metrics.csv","draws.csv","evidence.npz"):
            files.add(f"benchmark/{name}/{fn}")
    for spec in frozen_config()["scenes"]:
        files.add("phone/"+spec["id"]+"/points.csv")
    check(all((out/k).resolve().is_relative_to(out.resolve()) for k in files),"Unexpected report path")
    code = [p for p in HERE.iterdir() if p.suffix in (".py",".js",".css")]
    code += [f/k for f,names in ((previous.HERE,("report.py","assess.py","study.css","study.html")),
                                  (compact.HERE,("match.py","review.py","phone.py","study.css")))
             for k in names]
    code.extend([benchmark.CONFIG,repeat.CONFIG,ROOT/"models/e8.json",fusion.base.MODEL])
    return dict(sources={p.relative_to(ROOT).as_posix():fingerprint(p) for p in sorted(code)},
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
    """Reuse the read-only request parser. Cache exactly one projection and setting."""
    def __init__(self,out=OUT):
        self.root = Path(out).resolve()
        analysis = read(self.root/"analysis/summary.json")
        self.files = set(images(analysis)) | {INDEX}
        self.cfg = benchmark.config()
        self.sim = {s["name"]:s for s in read(self.root/"benchmark/summary.json")["scenes"]}
        self.mobile = {s["id"]:s for s in read(self.root/"phone/summary.json")["scenes"]}
        self.spec = {s["id"]:s for s in frozen_config()["scenes"]}
        self.saved = {s["name"]:s for s in analysis["scenes"]}
        self.photos = {s["id"]:s for s in analysis["mobile"]}
        self.lock = threading.Lock()
        self.cache = None

    def _prepare(self,name,count,tau):
        if name in self.sim:
            s = self.sim[name]
            item, = [r for r in self.saved[name]["inspections"] if (r["count"],r["tau"])==(count,tau)]
            geom = next(original._geometry(benchmark.source(s),s,diagnostics=True))
            meta = dict(ref=self.cfg["ref"],cfa="RGGB",origin_row_col=[0,0])
            results,factors = review.solve(geom,meta["ref"],item)
            for method,idx in item["indices"].items():
                if method!="E0":
                    stored = self.root/"analysis"/name/f"{idx}-sample.png"
                    check(png(develop(results[method]["image"]))==stored.read_bytes(),"Live sample mismatch")
            expected,points = item["probes"],s["points"]
        else:
            meta,geom,results,factors = review.phone_solution(self.mobile[name],self.spec[name])
            expected,points = self.photos[name]["probes"],self.photos[name]["points"]
        check(review.probes(points,meta,geom,results,factors)==expected,"Live and saved points differ")
        return (name,count,tau),meta,geom,results,factors

    def pixel(self,name,x,y,count,tau):
        if name in self.sim:
            w,h = self.cfg["size"]
            check(any((count,tau)==(r["count"],r["tau"]) for r in self.saved[name]["inspections"]),
                  "Setting unavailable")
        elif name in self.mobile:
            w,h = self.mobile[name]["roi"][2:]
            check(count==self.mobile[name]["frames"] and tau==1.,"Bad phone setting")
        else:
            raise ValueError("Bad scene")
        check(0<=x<w and 0<=y<h,"Bad coordinate")
        with self.lock:
            if self.cache is None or self.cache[0]!=(name,count,tau):
                self.cache = None
                self.cache = self._prepare(name,count,tau)
            return review.probes({"picked":[x,y]},*self.cache[1:])["picked"]


def serve(port=8771,launch=False):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    if not (OUT/INDEX).is_file():
        raise FileNotFoundError("Run run.bat -m steady run first")
    with make_server(Viewer(),port) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print("NightBurst · E8.2 ·",url,"· Ctrl+C to stop",flush=True)
        if launch:
            import webbrowser
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
