"""Offline geometry evidence and local read-only per-method pixel replay."""
from __future__ import annotations

import json
from pathlib import Path
import threading

import cv2

from compact import report as compact
from learn import assess, report as previous
from learn.assess import check, read
from learn.train import sha
from nightburst.real import ROOT, fingerprint, frozen_config
from nightburst.sensor import develop
from nightburst.web import make_server, png
from . import benchmark, phone, review, speed
from .match import OUT

HERE = Path(__file__).resolve().parent
INDEX = "report.html"
PHONE_LAYERS = (*phone.METHODS, "delta", "flow", "neff", "fallback")


def payload(out):
    b, a, p, m, q = (read(out/k/"summary.json") for k in ("benchmark", "analysis", "phone", "match", "peaks"))
    t = speed.verify(out/"speed")
    cfg = benchmark.config()
    check(b["sources"] == benchmark._sources() and b["config"] == cfg and
          m["settings"] == cfg["match"], "Stale benchmark")
    check(m["steady_fusion_sha256"] == sha(ROOT/"steady/fusion.py") and
          all(r["geometry_sha256"] == sha(HERE/"geometry.py") for r in (t, p, q)), "Geometry changed")
    check(p["config_sha256"] == fingerprint() and p["subpixel_config_sha256"] == sha(benchmark.CONFIG)
          and p["frames"] == 74 and p["trace_rows"] == 334, "Phone source changed")
    check(q["phone_sha256"] == sha(out/"phone/summary.json") and
          q["auxiliary_frames"] == p["frames"]-len(p["scenes"]) and
          q["layered_frames"] == p["layered_frames"], "Mismatch in peak diagnostics")
    for s, c, d in zip(b["scenes"], a["scenes"], m["scenes"], strict=True):
        check(s["name"] == c["name"] == d["name"] and c["epe"] == review.errors(s), "Scene or EPE changed")
        check(d["matched_sha256"] == sha(out/"match"/s["name"]/"matched.npz") and
              s["archives"]["evidence.npz"] == sha(out/"benchmark"/s["name"]/"evidence.npz"), "RAW mismatch")
        if d["ratio"] is not None:
            check(c["matched_paired"]["edge_mae"]["ratio"] == d["ratio"], "Matched bias ratio")
    check([s["id"] for s in p["scenes"]] == [s["id"] for s in frozen_config()["scenes"]] ==
          [s["id"] for s in q["scenes"]], "Phone order")
    decision = review.verdict(b, m)
    check(decision == a["decision"], "Different decision")
    return dict(bench=b, analysis=a, phone=p, matching=m, timing=t, peaks=q, decision=decision)


def images(data):
    for s in data["analysis"]["scenes"]:
        prefix = "analysis/"+s["name"]+"/"
        yield prefix+"truth.png"
        for key in review.PAIR:
            yield prefix+key+"-epe.png"
        for i in range(len(s["profile"]["curves"])):
            for kind in assess.VIEWS:
                yield prefix+f"{i}-{kind}.png"
    for s in data["phone"]["scenes"]:
        for layer in PHONE_LAYERS:
            yield "phone/"+s["id"]+"/"+layer+".png"


def render(data):
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    template = (previous.HERE/"study.html").read_text(encoding="utf8")
    style = "\n".join((f/"study.css").read_text(encoding="utf8") for f in (previous.HERE, compact.HERE, HERE))
    return (template.replace("05 <span>/</span> E8", "08 <span>/</span> E8.3")
            .replace("NightBurst · 05", "NightBurst · 08").replace("E8 学习式融合", "E8.3 斜向运动与亚像素配准")
            .replace("E8 图像", "E8.3 图像").replace("__STYLE__", style)
            .replace("__SCRIPT__", (HERE/"study.js").read_text(encoding="utf8"))
            .replace("__DATA__", raw.replace("<", r"\u003c")))


def manifest(out, data):
    files = set(images(data)) | {INDEX, "decision.json", "benchmark/metrics.csv", "match/grid.csv",
                                 "speed/full.csv", "peaks/frames.csv"}
    for group in ("benchmark", "analysis", "match", "speed", "phone", "peaks"):
        files.add(group+"/summary.json")
    for spec in benchmark.config()["eval_scenes"]:
        name = spec["name"]
        files.add(f"match/{name}/matched.npz")
        for fn in ("summary.json", "metrics.csv", "draws.csv", "evidence.npz"):
            files.add(f"benchmark/{name}/{fn}")
    for spec in frozen_config()["scenes"]:
        for key in phone.METHODS:
            files.add("phone/"+spec["id"]+"/"+key+".csv")
    check(all((out/k).resolve().is_relative_to(out.resolve()) for k in files), "Unexpected report path")
    code = [p for p in HERE.iterdir() if p.suffix in (".py", ".js", ".css")]
    for folder, names in ((previous.HERE, ("report.py", "assess.py", "study.css", "study.html")),
                          (compact.HERE, ("match.py", "study.css")), (ROOT/"steady", ("match.py", "fusion.py"))):
        code.extend(folder/k for k in names)
    code.extend([benchmark.CONFIG, ROOT/"models/e8f.json"])
    return dict(sources={p.relative_to(ROOT).as_posix(): fingerprint(p) for p in sorted(code)},
                evidence={k: sha(out/k) for k in sorted(files)})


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
    return dict(files=len(inventory["evidence"]),images=len(list(images(data))),
                holdouts=data["decision"]["holdouts"],passed=data["decision"]["successful"])


class Viewer(previous.Viewer):
    """Keep a single burst resident. Every selected method has its own geometry."""
    def __init__(self, out=OUT):
        self.root = Path(out).resolve()
        analysis = read(self.root/"analysis/summary.json")
        phones = read(self.root/"phone/summary.json")
        self.files = set(images(dict(analysis=analysis, phone=phones))) | {INDEX}
        self.cfg = benchmark.config()
        self.sim = {s["name"]: s for s in read(self.root/"benchmark/summary.json")["scenes"]}
        self.mobile = {s["id"]: s for s in phones["scenes"]}
        self.spec = {s["id"]: s for s in frozen_config()["scenes"]}
        self.saved = {s["name"]: s for s in analysis["scenes"]}
        self.lock = threading.Lock()
        self.cache = None

    def _prepare(self, name, count, tau):
        if name in self.sim:
            s = self.sim[name]
            item, = [r for r in self.saved[name]["inspections"] if (r["count"], r["tau"]) == (count, tau)]
            cap, gs = review.regenerate(benchmark.source(s), s, 0)
            solution = review.solve(gs, cap.ref, item)
            for method, result in solution[2].items():
                idx = item["indices"][method]
                stored = self.root/"analysis"/name/f"{idx}-sample.png"
                check(png(develop(result["image"])) == stored.read_bytes(), "Live sample mismatch")
            expected = item["probes"]
        else:
            s = self.mobile[name]
            solution = phone.solution(s, self.spec[name])
            expected = s["probes"]
        check(review.probes(s["points"], *solution) == expected, "Live and saved points differ")
        return (name, count, tau), solution

    def pixel(self, name, x, y, count, tau):
        if name in self.sim:
            w, h = self.cfg["size"]
            check(any((count, tau) == (r["count"], r["tau"]) for r in self.saved[name]["inspections"]),
                  "Unavailable setting")
        elif name in self.mobile:
            w, h = self.mobile[name]["roi"][2:]
            check(count == self.mobile[name]["frames"] and tau == 1., "Bad phone setting")
        else:
            raise ValueError("Unknown scene")
        check(0 <= x < w and 0 <= y < h, "Bad coordinate")
        with self.lock:
            if self.cache is None or self.cache[0] != (name, count, tau):
                self.cache = None
                self.cache = self._prepare(name, count, tau)
            rows = review.probes({"picked": [x, y]}, *self.cache[1])
            return {method: v["picked"] for method, v in rows.items()}


def serve(port=8772,launch=False):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    if not (OUT/INDEX).is_file():
        raise FileNotFoundError("Run run.bat -m subpixel run first")
    with make_server(Viewer(),port) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print("NightBurst · E8.3 ·",url,"· Ctrl+C to stop",flush=True)
        if launch:
            import webbrowser
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
