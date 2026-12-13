"""Offline geometry evidence and local read-only per-method pixel replay."""
from __future__ import annotations

import json
from pathlib import Path

import cv2

from compact import report as compact
from learn import assess, report as previous
from learn.assess import check, read
from learn.train import sha
from nightburst.real import ROOT, fingerprint, frozen_config
from nightburst.sensor import develop
from nightburst.web import make_server, png
from subpixel import report as earlier
from . import benchmark, phone, review, speed
from .match import OUT

HERE = Path(__file__).resolve().parent
INDEX = "report.html"
PHONE_LAYERS = (*phone.METHODS, "delta", "flow", "neff", "fallback")


def payload(out):
    b, a, p, m, controls = (read(out/k/"summary.json") for k in
                            ("benchmark", "analysis", "phone", "match", "controls"))
    auxiliary = read(out/"phone/consensus.json")
    t = speed.verify(out/"speed")
    cfg = benchmark.config()
    check(b["sources"] == benchmark._sources() and b["config"] == cfg and
          m["settings"] == cfg["match"], "Stale benchmark")
    check(m["steady_fusion_sha256"] == sha(ROOT/"steady/fusion.py") and
          all(r["geometry_sha256"] == sha(HERE/"geometry.py") for r in (t, p)), "Geometry changed")
    check(p["config_sha256"] == fingerprint() and p["boundary_config_sha256"] == sha(benchmark.CONFIG)
          and p["frames"] == 74 and p["trace_rows"] == 334 + sum(2*s["frames"] for s in p["scenes"] if "flow_peak" in s["points"]), "Phone source changed")
    check(auxiliary["posthoc"] and not auxiliary["used_for_decision"] and
          len(auxiliary["rows"]) == p["local_frames"] and
          p["auxiliary_frames"] == p["frames"]-len(p["scenes"]), "Auxiliary support mismatch")
    check(all(p.get(key) == value for key, value in phone._sources().items()), "Changed phone source")
    for s, c, d in zip(b["scenes"], a["scenes"], m["scenes"], strict=True):
        check(s["name"] == c["name"] == d["name"] and c["epe"] == review.errors(s), "Scene or EPE changed")
        check(d["matched_sha256"] == sha(out/"match"/s["name"]/"matched.npz") and
              s["archives"]["evidence.npz"] == sha(out/"benchmark"/s["name"]/"evidence.npz"), "RAW mismatch")
        if d["ratio"] is not None:
            check(c["matched_paired"]["edge_mae"]["ratio"] == d["ratio"], "Matched bias ratio")
    check([s["id"] for s in p["scenes"]] == [s["id"] for s in frozen_config()["scenes"]], "Phone order")
    decision = review.verdict(b, m)
    check(decision == a["decision"], "Different decision")
    return dict(bench=b, analysis=a, phone=p, matching=m, timing=t, controls=controls,
                agreement=auxiliary, decision=decision)


def images(data):
    for s in data["analysis"]["scenes"]:
        prefix = "analysis/"+s["name"]+"/"
        for name in ("truth", "regions", "change"):
            yield prefix+name+".png"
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
    style = "\n".join((f/"study.css").read_text(encoding="utf8") for f in (previous.HERE, compact.HERE, earlier.HERE, HERE))
    return (template.replace("05 <span>/</span> E8", "09 <span>/</span> E9")
            .replace("NightBurst · 05", "NightBurst · 09").replace("E8 学习式融合", "E9 运动边界与小目标")
            .replace("E8 图像", "E9 图像").replace("__STYLE__", style)
            .replace("__SCRIPT__", (HERE/"study.js").read_text(encoding="utf8"))
            .replace("__DATA__", raw.replace("<", r"\u003c")))


def manifest(out, data):
    files = set(images(data)) | {INDEX, "decision.json", "benchmark/metrics.csv", "match/grid.csv",
                                 "speed/full.csv", "phone/consensus.json"}
    for group in ("benchmark", "analysis", "match", "speed", "phone", "controls"):
        files.add(group+"/summary.json")
    for spec in benchmark.config()["eval_scenes"]:
        name = spec["name"]
        files.add(f"match/{name}/matched.npz")
        for fn in ("summary.json", "metrics.csv", "draws.csv", "evidence.npz"):
            files.add(f"benchmark/{name}/{fn}")
    for spec in frozen_config()["scenes"]:
        for key in (*phone.METHODS, "frames"):
            files.add("phone/"+spec["id"]+"/"+key+".csv")
    check(all((out/k).resolve().is_relative_to(out.resolve()) for k in files), "Unexpected report path")
    code = [p for p in HERE.iterdir() if p.suffix in (".py", ".js", ".css")]
    for folder, names in ((previous.HERE, ("report.py", "assess.py", "study.css", "study.html")),
                          (compact.HERE, ("match.py", "study.css")), (ROOT/"steady", ("match.py", "fusion.py")),
                          (ROOT/"subpixel", ("motion.py", "geometry.py", "review.py", "report.py",
                                             "phone.py", "speed.py", "scenes.py", "study.css"))):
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


class Viewer(earlier.Viewer):
    """Use the prior strict request parser and replace the evidence inventory."""
    def __init__(self, out=OUT):
        super().__init__(out)
        self.cfg = benchmark.config()
        info = dict(analysis=dict(scenes=list(self.saved.values())), phone=dict(scenes=list(self.mobile.values())))
        self.files = set(images(info)) | {INDEX}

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


def serve(port=8773,launch=False):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    if not (OUT/INDEX).is_file():
        raise FileNotFoundError("Run run.bat -m boundary run first")
    with make_server(Viewer(),port) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print("NightBurst · E9 ·",url,"· Ctrl+C to stop",flush=True)
        if launch:
            import webbrowser
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
