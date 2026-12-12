"""Reproducible offline reports and a read-only loopback viewer for the R1 study."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from nightburst.pipeline import source_hash
from nightburst.real import ROOT, frozen_config, fingerprint
from nightburst.web import make_server
from . import real_page

OUTPUT = ROOT / "results/refine"
CODE = Path(__file__).resolve().parent
STUDY = ("fusion.py", "scenes.py", "benchmark.py", "real.py", "causal.py",
         "attribution.py", "gallery.py")
ASSETS = ("overview.html", "overview.css", "overview.js", "real_page.py")
INDEX = "report.html"


def _load(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def signature():
    """Bind the experimental implementation separately from the unmodified E7 sources."""
    digest = hashlib.sha256()
    digest.update(source_hash().encode())
    for path in [ROOT/"configs/refine.json",ROOT/"configs/real_scenes.json",
                 *[CODE/name for name in STUDY], ROOT/"tools/real_diagnostics.py"]:
        digest.update(path.name.encode())
        digest.update(path.read_bytes().replace(b"\r\n",b"\n"))
    return digest.hexdigest()


def payload(out):
    benchmark = out / "benchmark"
    summary = _load(benchmark / "summary.json")
    real = _load(out / "real/summary.json")
    views = _load(benchmark / "gallery.json")
    if (summary["config"] != _load(ROOT / "configs/refine.json")
            or summary["source_sha256"] != source_hash() or real["source_sha256"] != source_hash()
            or real["config_sha256"] != fingerprint()):
        raise ValueError("The input configuration or E7 sources have changed")
    for scene, spec, index in zip(summary["scenes"],summary["config"]["scenes"],views,strict=True):
        name = spec["name"]
        if scene["name"] != name or index["name"] != name or index["seed"] != spec["seed"]:
            raise ValueError("Image gallery is associated with another scene")
        for i, (row, img) in enumerate(zip(scene["rows"],index["views"],strict=True)):
            if (img["file"] != f"views/{i:02}.png" or
                    any(row[k]!=img[k] for k in ("method","count","tau"))):
                raise ValueError("Unsupported preview index")
        scene["profile"] = _load(benchmark / name / "profile.json")
    first = real["scenes"][0]
    if first["id"] != frozen_config()["scenes"][0]["id"] or "shoe" not in first["regions"]:
        raise ValueError("Missing shoe diagnostic")
    return dict(bench=summary,gallery=views,causal=_load(out/"causal/summary.json"),
                attribution=_load(out/"attribution/summary.json"),phone=first,digest=signature())


def render(data):
    html = (CODE/"overview.html").read_text(encoding="utf8")
    raw = json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":"))
    return (html.replace("__STYLE__",(CODE/"overview.css").read_text(encoding="utf8"))
            .replace("__SCRIPT__",(CODE/"overview.js").read_text(encoding="utf8"))
            .replace("__DATA__",raw.replace("<",r"\u003c")))


def public_files():
    files = {INDEX, "real/"+INDEX}
    for scene in frozen_config()["scenes"]:
        files.update(f"real/{scene['id']}/{name}.png" for name in real_page.ASSETS)
    cfg = _load(ROOT / "configs/refine.json")
    from .benchmark import conditions
    for spec in cfg["scenes"]:
        prefix = f"benchmark/{spec['name']}/"
        files.add(prefix+"truth.png")
        files.update(prefix+f"views/{i:02}.png" for i,_ in enumerate(conditions(cfg)))
        files.update(prefix+f"error_{name}.png" for name in cfg["methods"])
    return files


def _manifest(out):
    files = sorted(public_files())
    for name in files:
        if not (out / name).resolve().is_relative_to(out.resolve()):
            raise ValueError("Gallery outside the study directory")
    return dict(study_sha256=signature(),base_sha256=source_hash(),phase="R1",
                presentation_sources={k:fingerprint(CODE/k) for k in ASSETS},
                public_files={k:digest_file(out/k) for k in files},
                summaries={k:digest_file(out/k/"summary.json") for k in
                           ("benchmark","causal","real","attribution")})


def _replace(path, text):
    pending = path.with_name("."+path.name+".part")
    with pending.open("x",encoding="utf8",newline="\n") as stream:
        stream.write(text)
    pending.replace(path)


def build(out=OUTPUT):
    out = Path(out)
    page = render(payload(out))
    real_page.build(out/"real")
    _replace(out/INDEX,page)
    _replace(out/"manifest.json",json.dumps(_manifest(out),indent=2,ensure_ascii=False)+"\n")
    return out/INDEX


def verify(out=OUTPUT):
    out = Path(out)
    actual = _manifest(out)
    if actual != _load(out/"manifest.json"):
        raise ValueError("Changed report, scene evidence or source fingerprint")
    if (out/INDEX).read_text(encoding="utf8") != render(payload(out)):
        raise ValueError("The report does not encode the study records")
    text = (out/"real"/INDEX).read_text(encoding="utf8")
    match = re.search(r'<script type="application/json" id="data">(.*?)</script>',text)
    if not match or json.loads(match[1]) != _load(out/"real/summary.json"):
        raise ValueError("Real report does not encode the recorded comparisons")
    return dict(assets=len(actual["public_files"]), digest=actual["study_sha256"])


class ReportServer:
    """Serve only the generated pages and their images. Never expose RAW or project files."""
    def __init__(self, out=OUTPUT):
        self.root = Path(out).resolve()
        self.files = public_files()

    def request(self, path):
        url = urlsplit(path)
        key = INDEX if url.path=="/" else url.path.removeprefix("/")
        if url.scheme or url.netloc or not url.path.startswith("/") or key not in self.files:
            raise FileNotFoundError
        file = (self.root/key).resolve()
        if not file.is_relative_to(self.root):
            raise FileNotFoundError
        mime = "text/html; charset=utf-8" if key.endswith(".html") else "image/png"
        return mime, file.read_bytes()


def serve(port, launch):
    if not (OUTPUT/INDEX).is_file():
        raise FileNotFoundError("Build the study first with run.bat -m refine run")
    with make_server(ReportServer(),port) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print("NightBurst · R1 ·",url,"· Ctrl+C to stop",flush=True)
        if launch:
            import webbrowser
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
