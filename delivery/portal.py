"""Build the file:// index dataset and a self-contained, network-free presentation."""
from __future__ import annotations

import argparse
import base64
import hashlib
from html.parser import HTMLParser
import json

from nightburst.pipeline import source_hash
from . import checks, snapshot
from .checks import ROOT, OUT, digest
from .snapshot import publish, read, require

PREVIEW = ROOT/"results/release/NightBurst-Preview.html"
REPORTS = (
    ("pilot", "合成街口与消融", "从 E0 到 E7，200 个条件与 1,600 条逐次记录。"),
    ("real", "十组手机连拍", "74 张 DNG，同窗比较九种方法与失败位置。"),
    ("phase_sweep", "双帧插值实验", "固定位移真值，检查细线、斜边与噪声。"),
    ("refine", "R1 · 运动区融合", "移动暗部降噪没有在两幅新图中同时达标。"),
    ("refine/real", "R1 · 实拍复核", "回到同一个鞋面位置，比较权重分配。"),
    ("contour", "R2 · 运动轮廓", "两幅留出图通过当期门槛，记录速度和细节代价。"),
    ("learn", "E8 · 学习式融合", "对照轻量网络，检查同噪声条件和参考帧依赖。"),
    ("compact", "E8.1 · 六参数模型", "对照权重、速度，以及暗部与边缘的波动。"),
    ("steady", "E8.2 · 边缘与色点", "原始验收和追加噪声重复分开呈现。"),
    ("subpixel", "E8.3 · 亚像素配准", "把运动场和同色插值拆开，检查主体与背景。"),
    ("boundary", "E9 · 边界与小目标", "巡检车主体对得更准，两项边缘偏差仍未达标。"),
)
LINKS = (
    ("面试与演示", "docs/FINAL_DEMO.md"), ("需求核对", "docs/FINAL_CHECKLIST.md"),
    ("复测记录", "docs/FINAL_REPLAY.md"), ("复现说明", "README.md"),
    ("源码与离线包", "docs/FINAL_PACKAGE.md"), ("数据与许可", "docs/SOURCES.md"),
    ("默认线性 RAW", "results/sample_0_42/fused_linear.npy"),
    ("RAW 元数据", "results/sample_0_42/metadata.json"),
    ("逐帧读数", "results/sample_0_42/points.csv"), ("复算明细", "results/delivery/replay.json"),
)


def catalog():
    entries = []
    for key, title, note in REPORTS:
        base = ROOT/"results"/key
        vote = ""
        if key == "refine":
            held = [s for s in read(base/"benchmark/summary.json")["scenes"] if s["role"] == "holdout"]
            vote = f'{sum(s["passed"] for s in held)} / {len(held)}'
        elif key in checks.STAGES[3:]:
            decision = read(base/"decision.json")
            vote = f'{decision["successful"]} / {decision["holdouts"]}'
        path = base/"report.html"
        require(path.is_file(), f"Missing report {key}")
        entries.append(dict(title=title, note=note, file=path.relative_to(ROOT).as_posix(), vote=vote))
    return entries


def payload():
    checks.validate(read(OUT/"checks.json"))
    capture = read(OUT/"captures.json")
    replay = read(OUT/"replay.json")
    pilot = read(ROOT/"results/pilot/manifest.json")
    require(capture["source_sha256"] == replay["source_sha256"] == pilot["source_sha256"]
            == source_hash(), "Mismatched E7 source")
    require(replay["runner_sha256"] == digest(ROOT/"delivery/replay.py")
            and replay["pilot_config_sha256"] == digest(ROOT/"configs/pilot.json"),
            "Changed replay or pilot setup")
    require((replay["bursts"],replay["draws"],replay["repeats"]) == (32,160,8), "Incomplete replay")
    scenes = []
    for saved, measured in zip(pilot["scenarios"], replay["scenes"], strict=True):
        require(saved["split"] == measured["split"] and saved["seeds"] == measured["seeds"],
                "Replayed scene mismatch")
        require([(r["method"],r["count"]) for r in measured["rows"]] ==
                [("E0",1), ("E2",8), ("E7",2), ("E7",4), ("E7",8)], "Changed method order")
        scenes.append(dict(split=saved["split"], seeds=saved["seeds"], matched=saved["matched"],
                           rows=measured["rows"]))
    require([s["split"] for s in scenes] == ["dev","test","unseen","stress"], "Missing scene")
    require(set(capture["images"]) == snapshot.files(capture["street"]) | snapshot.files(capture["mobile"]),
            "Incomplete image index")
    for path, sha in capture["images"].items():
        absolute = (ROOT/path).resolve()
        require(absolute.is_relative_to(ROOT/"results") and absolute.suffix == ".png"
                and digest(absolute) == sha, "Changed or misplaced demo image")
    for _, name in LINKS:
        require((ROOT/name).is_file(), f"Missing documentation or evidence {name}")
    return dict(schema=1, captures=capture, catalog=catalog(), links=LINKS, scenes=scenes,
                bursts=replay["bursts"], draws=replay["draws"], error=replay["max_raw_error"])


def script(data):
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return "window.NIGHTBURST="+text.replace("<",r"\u003c")+";\n"


def single_file(template, css, js, data):
    embeds = {p:"data:image/png;base64,"+base64.b64encode((ROOT/p).read_bytes()).decode("ascii")
              for p in data["captures"]["images"]}
    inline = dict(data, inline=embeds)
    # Disallow background requests. The two visible source links still work on user click.
    policy = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
              "img-src data:; base-uri 'none'; form-action 'none'")
    head = '<meta charset="utf-8">'
    replacements = ((head, head+f'\n<meta http-equiv="Content-Security-Policy" content="{policy}">'),
                    ('<link rel="stylesheet" href="delivery/style.css">', f"<style>{css}</style>"),
                    ('<script src="delivery/portal.js"></script>', f"<script>{js}</script>"),
                    ('<script src="results/delivery/data.js"></script>', f"<script>{script(inline)}</script>"))
    for needle, replacement in replacements:
        require(template.count(needle) == 1, f"Expected one {needle} in page")
        template = template.replace(needle, replacement)
    return template.encode("utf8")


class Resources(HTMLParser):
    """Verify standalone assets from the finished document, without a browser or server."""
    def __init__(self):
        super().__init__()
        self.scripts = []
        self.inside = False

    def handle_starttag(self, tag, attrs):
        keys = dict(attrs)
        require("src" not in keys and "srcset" not in keys and not (tag=="link" and "href" in keys),
                "External dependency in preview")
        if tag == "script":
            self.inside = True

    def handle_endtag(self, tag):
        if tag == "script":
            self.inside = False

    def handle_data(self, text):
        if self.inside:
            self.scripts.append(text)


def verify_single_file(preview, data, js):
    parser = Resources()
    parser.feed(preview.decode("utf8"))
    parser.close()
    require(len(parser.scripts) == 2 and parser.scripts[1] == js, "Incomplete preview scripts")
    start = "window.NIGHTBURST="
    raw = parser.scripts[0].strip()
    require(raw.startswith(start) and raw.endswith(";"), "Missing preview data")
    loaded = json.loads(raw[len(start):-1])
    embeds = loaded.pop("inline")
    require(loaded == json.loads(json.dumps(data)) and set(embeds) == set(data["captures"]["images"]),
            "Preview does not match the archive index")
    for path, url in embeds.items():
        tag, encoded = url.split(",", 1)
        content = base64.b64decode(encoded, validate=True)
        require(tag == "data:image/png;base64" and content.startswith(b"\x89PNG\r\n\x1a\n")
                and hashlib.sha256(content).hexdigest() == data["captures"]["images"][path],
                f"Bad embedded image {path}")


def build(verify=False):
    # Recompute all presentation settings and compare them with the saved records.
    snapshot.build(verify=True)
    data = payload()
    page, css, js = ((ROOT/p).read_text(encoding="utf8") for p in
                     ("NightBurst.html", "delivery/style.css", "delivery/portal.js"))
    preview = single_file(page, css, js, data)
    verify_single_file(preview, data, js)
    sha = hashlib.sha256(preview).hexdigest()
    publish(OUT/"data.js", script(data).encode("utf8"), verify)
    publish(PREVIEW, preview, verify)
    publish(PREVIEW.with_suffix(".html.sha256"), f"{sha}  {PREVIEW.name}\n".encode(), verify)
    return dict(reports=len(data["catalog"]), pictures=len(data["captures"]["images"]),
                preview_bytes=len(preview), preview_sha256=sha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    print(build(parser.parse_args().verify))
