"""Offline R2 study plus a loopback-only, verified per-site inspector."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import threading
from urllib.parse import urlsplit, parse_qs

import cv2

from nightburst.pipeline import Pipeline
from nightburst.real import frozen_config, fingerprint
from nightburst.synthetic import simulate
from nightburst.web import make_server
from refine.real import REAL, _inputs, _sha
from . import benchmark as bench
from . import speed
from .phone import _traces, FIELDS
from .statistics import checks

OUT = bench.OUT
HERE = Path(__file__).resolve().parent
PHONE_IMAGES = ("E7","R1","R2","delta","neff","fallback")
COMPARISONS = ("E7","R1","R2")
INDEX = "report.html"


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def _check(value, message):
    if not value:
        raise ValueError(message)


def _joined(b, t):
    """The same projection must underlie the quality result and timing sample."""
    timing = {s["name"]:s for s in t["scenes"] if s["kind"]=="synthetic"}
    settings = b["config"]["scenes"]
    decisions = []
    for s,spec in zip(b["scenes"],settings,strict=True):
        name = s["name"]
        cost = timing[name]
        _check(all(s[k]==v for k,v in spec.items()) and cost["seed"]==s["seed"]
               and cost["projection_sha256"]==s["inputs"][0]["projection_sha256"],
               f"Quality and timing mismatch for {name}")
        ratio = cost["r1_over_r2"]
        gates = checks(s["rows"],ratio,b["config"]["acceptance"])
        decisions.append(dict(name=name,role=s["role"],checks=gates,passed=all(gates.values())))
    holdout = [d for d in decisions if d["role"]=="holdout"]
    _check(len(holdout)==2,"Expected two held-out evaluations")
    return dict(scenes=decisions,passed=all(d["passed"] for d in holdout),
                holdouts=len(holdout),successful=sum(d["passed"] for d in holdout))


def payload(out):
    b,d,p = (_read(out/k/"summary.json") for k in ("benchmark","diagnose","phone"))
    t = speed.verify(out/"speed")
    _check(b["sources"]==bench._sources() and b["config"]==bench.config(),"Stale benchmark")
    _check([v["id"] for v in p["scenes"]]==[s["id"] for s in frozen_config()["scenes"]]
           and p["frames"]==74 and p["config_sha256"]==fingerprint(), "Phone scene list")
    verdict = _joined(b,t)
    signature = hashlib.sha256(json.dumps(b["sources"],sort_keys=True).encode()).hexdigest()
    return dict(bench=b,phone=p,diagnosis=d,timing=t,verdict=verdict,signature=signature)


def images():
    items = set()
    for spec in bench.config()["scenes"]:
        path = f"benchmark/{spec['name']}/"
        items.add(path+"truth.png")
        items.update(path+layer+"_"+m+".png" for layer in bench.LAYERS for m in bench.METHODS)
    for spec in frozen_config()["scenes"]:
        items.update(f"phone/{spec['id']}/{m}.png" for m in PHONE_IMAGES)
    return items


def render(data):
    html = (HERE/"lab.html").read_text(encoding="utf8")
    raw = json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    return (html.replace("__STYLE__",(HERE/"lab.css").read_text(encoding="utf8"))
            .replace("__SCRIPT__",(HERE/"lab.js").read_text(encoding="utf8"))
            .replace("__DATA__",raw.replace("<",r"\u003c")))


def _manifest(out):
    files = [INDEX,"decision.json",*sorted(images())]
    for group in ("benchmark","phone","diagnose","speed"):
        files.extend(str(p.relative_to(out).as_posix()) for p in (out/group).rglob("*")
                     if p.suffix in (".json",".csv",".npz"))
    _check(all((out/k).resolve().is_relative_to(out.resolve()) for k in files),"Unexpected data path")
    code = [p for p in HERE.iterdir() if p.suffix in (".py",".html",".css",".js")]
    return dict(schema=1, sources={p.name:fingerprint(p) for p in sorted(code)},
                evidence={key:_sha(out/key) for key in sorted(files)})


def _write(path, text):
    pending = path.with_name("."+path.name+".part")
    with pending.open("x",encoding="utf8",newline="\n") as f:
        f.write(text)
    pending.replace(path)


def build(out=OUT):
    out = Path(out)
    data = payload(out)
    _write(out/INDEX,render(data))
    _write(out/"decision.json",json.dumps(data["verdict"],indent=2)+"\n")
    _write(out/"manifest.json",json.dumps(_manifest(out),indent=2)+"\n")
    return out/INDEX


def verify(out=OUT):
    out = Path(out)
    data = payload(out)
    record = _read(out/"manifest.json")
    _check(record==_manifest(out),"Changed report, evidence or implementation")
    _check(_read(out/"decision.json")==data["verdict"] and
           (out/INDEX).read_text(encoding="utf8")==render(data),"Report does not match the experiment")
    return dict(files=len(record["evidence"]),images=len(images()),passed=data["verdict"]["passed"])


class Viewer:
    """Lazy, single-scene cache. No query parameter becomes a filesystem path."""
    def __init__(self, out=OUT):
        self.root = Path(out).resolve()
        self.files = images() | {INDEX}
        self.lock = threading.Lock()
        self.cache = None
        self.sim = {s["name"]:s for s in _read(self.root/"benchmark/summary.json")["scenes"]}
        self.mobile = {s["id"]:s for s in _read(self.root/"phone/summary.json")["scenes"]}
        self.frozen = {s["id"]:s for s in frozen_config()["scenes"]}
        self.tau = bench.config()["tau"]

    def _prepare(self, name):
        if name in self.sim:
            s = self.sim[name]
            ref = bench.config()["ref"]
            cap = simulate(bench.source(s),s["seed"],s["a"],s["b"])
            meta = dict(cfa=cap.cfa,origin_row_col=cap.origin,ref=ref)
            geom = Pipeline(cap).geometry("E7")
            _check(speed._projection_hash(geom)==s["inputs"][0]["projection_sha256"],"Projection changed")
            e7 = bench.solve(geom,ref,"E7",self.tau)
        else:
            s = self.mobile[name]
            meta, geom, e7 = _inputs(REAL/name,self.frozen[name],self.tau)
            ref = meta["ref"]
        z = e7["z"]
        results = {}
        for key in COMPARISONS:
            v = e7 if key=="E7" else bench.solve(geom,ref,key,self.tau)
            results[key] = {field:v[field] for field in FIELDS}
            if name in self.mobile:
                _check(all(bench._array_digest(v[k])==s["result_sha256"][key][k] for k in FIELDS),
                       "Phone diagnostics no longer match")
            else:
                rgb = cap.render(v["image"])
                _check(bench.png(rgb)==(self.root/"benchmark"/name/("sample_"+key+".png")).read_bytes(),
                       "Live sample differs from the preview")
            del v
        probes,_ = _traces(s["points"],meta,geom,results,z)
        _check(probes==s["probes"],"Precomputed and live probes disagree")
        return name,meta,geom,results,z

    def pixel(self,name,x,y):
        if name in self.sim:
            w,h = bench.config()["size"]
        elif name in self.mobile:
            w,h = self.mobile[name]["roi"][2:]
        else:
            raise ValueError("Unknown scene")
        if not (0 <= x < w and 0 <= y < h):
            raise ValueError("Coordinate outside the frame")
        with self.lock:
            if self.cache is None or self.cache[0]!=name:
                self.cache = None
                self.cache = self._prepare(name)
            _,meta,g,results,z = self.cache
            probes,_ = _traces({"picked":[x,y]},meta,g,results,z)
            return probes["picked"]

    def request(self, path):
        u = urlsplit(path)
        if u.netloc or u.scheme or not path.startswith("/") or path.startswith("//"):
            raise FileNotFoundError
        if u.path=="/pixel":
            q = parse_qs(u.query,keep_blank_values=True,strict_parsing=True,max_num_fields=3)
            if set(q)!={"scene","x","y"} or any(len(v)!=1 for v in q.values()):
                raise ValueError("Invalid probe parameters")
            def coord(k):
                s = q[k][0]
                if not re.fullmatch("[0-9]{1,4}",s):
                    raise ValueError("Invalid coordinate")
                return int(s)
            site = self.pixel(q["scene"][0],coord("x"),coord("y"))
            return "application/json; charset=utf-8",json.dumps(site,allow_nan=False).encode()
        key = INDEX if u.path=="/" else u.path[1:]
        if key not in self.files:
            raise FileNotFoundError
        file = (self.root/key).resolve()
        if not file.is_relative_to(self.root):
            raise FileNotFoundError
        return ("text/html; charset=utf-8" if key==INDEX else "image/png"),file.read_bytes()


def serve(port=8768, launch=False):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    if not (OUT/INDEX).is_file():
        raise FileNotFoundError("Run the study with run.bat -m contour run")
    with make_server(Viewer(),port) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print("NightBurst · R2 ·",url,"· Ctrl+C to stop",flush=True)
        if launch:
            import webbrowser
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
