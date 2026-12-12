"""Offline study and optional read-only, loopback pixel inspector."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import threading
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

from contour.phone import _traces, FIELDS
from nightburst.metrics import luma
from nightburst.real import frozen_config, fingerprint
from nightburst.sensor import develop
from nightburst.web import make_server, png
from refine.real import REAL, _inputs, _sha
from . import assess, benchmark, endtoend, fusion, speed
from .assess import OUT, check, read

HERE = Path(__file__).resolve().parent
INDEX = "report.html"
PHONE_LAYERS = ("E7", "R2", "E8", "delta", "neff", "fallback")


def edge_profile(folder, scene):
    """Choose a cross section using only target gradients, in shared display space."""
    def luminance(name):
        raw = np.frombuffer((folder/name).read_bytes(), dtype=np.uint8)
        rgb = cv2.cvtColor(cv2.imdecode(raw, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        return luma(rgb)
    x, y = scene["points"]["contour"]
    clean = luminance("truth.png")
    gx, gy = (cv2.Sobel(clean,cv2.CV_32F,*d)[y,x] for d in ((1,0),(0,1)))
    horizontal = abs(gx) >= abs(gy)
    mid = x if horizontal else y
    end = clean.shape[1 if horizontal else 0]
    positions = np.arange(max(0,mid-24),min(mid+25,end))
    ix = (y,positions) if horizontal else (positions,x)
    return dict(axis="x" if horizontal else "y", centre=mid, positions=positions.tolist(),
                truth=clean[ix].round(4).tolist(),
                curves=[luminance(f"{i}-mean.png")[ix].round(4).tolist()
                        for i in range(len(scene["curve"]))])


def payload(out):
    b, v, p = [read(out/k/"summary.json") for k in ("benchmark", "analysis", "phone")]
    t = speed.verify(out/"speed")
    full = endtoend.verify(out/"endtoend")
    check(full["projection_sha256"] == t["scenes"][-1]["projection_sha256"]
          and full["name"] == p["scenes"][0]["id"], "Full path mismatch")
    r = read(out/"rematch.json")
    train = assess.training_record()
    check(b["config"] == benchmark.config() and b["sources"] == benchmark._sources(), "Benchmark")
    check(v["verdict"] == assess.verdict(b), "Changed decision")
    check(all(x["model_sha256"] == train["model_sha256"] for x in (v,p,t,r,full)), "Model mismatch")
    check([s["id"] for s in p["scenes"]] == [s["id"] for s in frozen_config()["scenes"]]
          and p["frames"] == 74 and p["config_sha256"] == fingerprint(), "Phone inventory")
    for s, spec, a, timing, direct in zip(b["scenes"], b["config"]["eval_scenes"], v["scenes"],
                                         t["scenes"][:-1], r["scenes"], strict=True):
        check(s["name"] == a["name"] == timing["name"] == direct["name"]
              and all(s[k]==val for k,val in spec.items())
              and s["inputs"][0]["projection_sha256"] == timing["projection_sha256"]
              and direct["target"] == (s["matched"] or {}).get("sigma"), "Scene mismatch")
    profiles = [edge_profile(out/"analysis"/s["name"], s) for s in b["scenes"]]
    return dict(bench=b, analysis=v, phone=p, timing=t, direct=r, training=train,
                profiles=profiles, full=full)


def images():
    cfg = benchmark.config()
    for s in cfg["eval_scenes"]:
        prefix = "analysis/"+s["name"]+"/"
        yield prefix+"truth.png"
        yield prefix+"initial.png"
        for i,_ in enumerate(benchmark.conditions(cfg)):
            for view in assess.VIEWS:
                yield prefix+f"{i}-{view}.png"
    for spec in frozen_config()["scenes"]:
        for layer in PHONE_LAYERS:
            yield "phone/"+spec["id"]+"/"+layer+".png"


def render(data):
    raw = json.dumps(data, ensure_ascii=False, separators=(",",":"), allow_nan=False)
    page = (HERE/"study.html").read_text(encoding="utf8")
    return (page.replace("__STYLE__", (HERE/"study.css").read_text(encoding="utf8"))
            .replace("__SCRIPT__", (HERE/"study.js").read_text(encoding="utf8"))
            .replace("__DATA__",raw.replace("<", r"\u003c")))


def _manifest(out):
    cfg = benchmark.config()
    files = set(images()) | {INDEX, "decision.json", "rematch.json", "analysis/summary.json",
                            "benchmark/summary.json", "benchmark/metrics.csv", "phone/summary.json",
                            "speed/summary.json", "speed/timings.csv",
                            "endtoend/summary.json", "endtoend/full.csv"}
    for s in cfg["eval_scenes"]:
        for f in ("evidence.npz","sweep.npz","draws.csv","metrics.csv","summary.json"):
            files.add("benchmark/"+s["name"]+"/"+f)
    for spec in frozen_config()["scenes"]:
        files.add("phone/"+spec["id"]+"/points.csv")
    check(all((out/k).resolve().is_relative_to(out.resolve()) for k in files), "Unexpected path")
    code = [p for p in HERE.iterdir() if p.suffix in (".py",".html",".css",".js")]
    return dict(model=_sha(fusion.MODEL), history=_sha(assess.RECORD), initial=_sha(assess.INITIAL),
                sources={p.name:fingerprint(p) for p in sorted(code)},
                evidence={key:_sha(out/key) for key in sorted(files)})


def _write(path, body):
    temp = path.with_suffix(path.suffix+".part")
    temp.write_bytes(body.encode("utf8"))
    temp.replace(path)


def build(out=OUT):
    data = payload(out)
    _write(out/INDEX, render(data))
    _write(out/"decision.json", json.dumps(data["analysis"]["verdict"],indent=2)+"\n")
    _write(out/"manifest.json", json.dumps(_manifest(out),indent=2)+"\n")
    return out/INDEX


def verify(out=OUT):
    data = payload(out)
    manifest = _manifest(out)
    check(manifest == read(out/"manifest.json"), "Changed implementation or evidence")
    check(render(data) == (out/INDEX).read_bytes().decode("utf8"), "Stale page")
    check(read(out/"decision.json") == data["analysis"]["verdict"], "Stale decision")
    return dict(images=len(set(images())), files=len(manifest["evidence"]),
                holdouts_passed=data["analysis"]["verdict"]["successful"])


class Viewer:
    """Cache only one setting and never use query strings as file names."""
    def __init__(self, out=OUT):
        self.root = Path(out).resolve()
        self.files = set(images()) | {INDEX}
        self.lock = threading.Lock()
        self.cache = None
        self.cfg = benchmark.config()
        self.sim = {s["name"]:s for s in read(self.root/"benchmark/summary.json")["scenes"]}
        self.mobile = {s["id"]:s for s in read(self.root/"phone/summary.json")["scenes"]}
        self.spec = {s["id"]:s for s in frozen_config()["scenes"]}
        self.saved = {s["name"]:s for s in read(self.root/"analysis/summary.json")["scenes"]}

    def _prepare(self, name, count, tau):
        if name in self.sim:
            s = self.sim[name]
            meta, geom = assess.first_input(s)
            expected, = [v["probes"] for v in self.saved[name]["inspections"]
                         if (v["count"],v["tau"]) == (count,tau)]
        else:
            s = self.mobile[name]
            meta, geom, _ = _inputs(REAL/name, self.spec[name], 1.)
            expected = s["probes"]
        results = assess.solve(geom, meta["ref"], count, tau)
        for key, result in results.items():
            if name in self.sim:
                idx, = [i for i,r in enumerate(s["curve"]) if (r["method"],r["count"],r["tau"])
                        == (key,count,tau)]
                path = self.root/"analysis"/name/f"{idx}-sample.png"
                check(png(develop(result["image"])) == path.read_bytes(), "Different live sample")
            else:
                for k in FIELDS:
                    digest = hashlib.sha256(np.ascontiguousarray(result[k])).hexdigest()
                    check(digest == s["result_sha256"][key][k], "Different live phone data")
        z = results["E7"]["z"]
        probes,_ = _traces(s["points"], meta, geom, results, z)
        check(probes == expected, "Live and saved points differ")
        return (name,count,tau),meta,geom,results,z

    def pixel(self, name, x, y, count, tau):
        if name in self.sim:
            w,h = self.cfg["size"]
            check(count in self.cfg["counts"] and tau in self.cfg["grid"]
                  and (count == 8 or tau == 1.), "Bad setting")
        elif name in self.mobile:
            scene = self.mobile[name]
            w,h = scene["roi"][2:]
            check(count == scene["frames"] and tau == 1., "Bad phone setting")
        else:
            raise ValueError("Bad scene")
        check(0 <= x < w and 0 <= y < h, "Bad coordinate")
        with self.lock:
            if self.cache is None or self.cache[0] != (name,count,tau):
                self.cache = None
                self.cache = self._prepare(name,count,tau)
            _,meta,geom,results,z = self.cache
            points,_ = _traces({"picked":[x,y]},meta,geom,results,z)
            return points["picked"]

    def request(self, path):
        u = urlsplit(path)
        if u.netloc or u.scheme or not path.startswith("/") or path.startswith("//"):
            raise FileNotFoundError
        if u.path == "/pixel":
            q = parse_qs(u.query, keep_blank_values=True, strict_parsing=True, max_num_fields=5)
            check(set(q) == {"scene","x","y","count","tau"} and all(len(v)==1 for v in q.values()),
                  "Invalid parameters")
            check(all(re.fullmatch("[0-9]{1,4}",q[k][0]) for k in ("x","y","count")), "Invalid integer")
            p = self.pixel(q["scene"][0], int(q["x"][0]), int(q["y"][0]), int(q["count"][0]),
                           float(q["tau"][0]))
            return "application/json; charset=utf-8",json.dumps(p,allow_nan=False).encode()
        key = INDEX if u.path == "/" else u.path[1:]
        if key not in self.files or u.query:
            raise FileNotFoundError
        file = (self.root/key).resolve()
        if not file.is_relative_to(self.root):
            raise FileNotFoundError
        return ("text/html; charset=utf-8" if key==INDEX else "image/png"),file.read_bytes()


def serve(port=8769, launch=False):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    if not (OUT/INDEX).is_file():
        raise FileNotFoundError("Build the study with run.bat -m learn run")
    with make_server(Viewer(),port) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print("NightBurst · E8 ·",url,"· Ctrl+C to stop",flush=True)
        if launch:
            import webbrowser
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
