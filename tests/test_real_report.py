"""Offline report fixtures use generated colour patches, never external images."""
from __future__ import annotations

import base64
from html.parser import HTMLParser
import json
import re
from pathlib import Path

from PIL import Image
import pytest

from tools.real_report import ASSETS, METHODS, build_report


def _fixture(folder: Path, count=2):
    scenes = []
    for i in range(count):
        sid = f"demo_{i:02d}"
        target = folder / sid
        target.mkdir()
        for index, (key, name) in enumerate(ASSETS.items()):
            size = (24, 18) if key == "context" else (64, 48)
            Image.new("RGB", size, (20*i, 14*index, 30)).save(target / name)
        scenes.append({
            "id": sid, "title": f"窗口 {i}", "category": "单元测试", "observation": "测试观察",
            "limitation": "仅用于测试", "model": "Fixture", "iso": 400,
            "exposure_s": 0.02, "frames": i+3, "ref": 1, "roi": [1, 5, 64, 48],
            "excluded": [{"file": "payload_N3.dng", "reason": "exposure"}],
            "warnings": ["</script><script>throw 'untrusted'</script>"],
            "neff": [1, 1.4, 2], "fallback_rate": 0.1, "invalid_rate": 0.01,
            "timings": {"decode_s": 0.001, "calibration_s": 0.001, "local_s": 0.001,
                        "fusion_E7_s": 0.001, "isp_s": 0.001, "total_with_input_s": 0.005},
            "peak_mib": 80, "flat_ratio": 0.72 if i else None,
            "points": {"detail": [11, 22], "shadow": [43, 11]}, "decoder": "test",
            "shading": False, "internal_path": "unneeded-private-field",
        })
    obj = {"source_sha256": "a"*64, "tau": 1.0, "scenes": scenes,
           "license_url": "https://creativecommons.org/licenses/by-sa/4.0/"}
    _save(folder, obj)
    return obj


def _save(folder, obj):
    (folder / "manifest.json").write_text(json.dumps(obj, ensure_ascii=False), encoding="utf8")


class _Tags(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids, self.external, self.links = [], [], []

    def handle_starttag(self, tag, attrs):
        data = dict(attrs)
        if "id" in data:
            self.ids.append(data["id"])
        if tag in ("img", "script") and data.get("src"):
            self.external.append(data["src"])
        if tag == "a":
            self.links.append(data["href"])


def test_standalone_report_preserves_every_png_and_safe_scene_text(tmp_path):
    manifest = _fixture(tmp_path)
    path = build_report(tmp_path)
    assert path == tmp_path / "report.html"
    html = path.read_text(encoding="utf8")
    tags = _Tags()
    tags.feed(html)
    assert len(tags.ids) == len(set(tags.ids))
    assert not tags.external
    assert manifest["license_url"] in tags.links and "https://www.hdrplusdata.org/dataset.html" in tags.links
    assert "unneeded-private-field" not in html and "PSNR" not in html
    assert "</script><script>throw" not in html
    info = json.loads(re.search(r'<script id="index" type="application/json">(.*?)</script>', html)[1])
    assert info["methods"] == METHODS
    assert info["scenes"][0]["warnings"] == manifest["scenes"][0]["warnings"]
    assert info["scenes"][0]["flat_ratio"] is None
    assert info["scenes"][1]["flat_ratio"] == 0.72
    for i, scene in enumerate(info["scenes"]):
        for key, name in ASSETS.items():
            tag = f'photo-{i}-{key}'
            payload = re.search(fr'<script id="{tag}" [^>]+>data:image/[^;]+;base64,(.*?)</script>', html)
            assert base64.b64decode(payload[1], validate=True) == (tmp_path / scene["id"] / name).read_bytes()
    assert build_report(tmp_path).read_text(encoding="utf8") == html


def test_incomplete_scene_cannot_replace_previous_report(tmp_path):
    _fixture(tmp_path, count=1)
    target = build_report(tmp_path)
    original = target.read_bytes()
    Image.new("RGB", (4, 5)).save(tmp_path / "demo_00/E7.png")
    with pytest.raises(ValueError, match="ROI dimensions"):
        build_report(tmp_path)
    assert target.read_bytes() == original
    assert not (tmp_path / ".report.html.part").exists()


@pytest.mark.parametrize("invalid", ("id", "empty", "duplicate", "roi", "ref", "href"))
def test_manifest_validation(tmp_path, invalid):
    obj = _fixture(tmp_path, count=1)
    if invalid == "id":
        obj["scenes"][0]["id"] = "../elsewhere"
    elif invalid == "empty":
        obj["scenes"] = []
    elif invalid == "duplicate":
        obj["scenes"] += obj["scenes"]
    elif invalid == "roi":
        obj["scenes"][0]["roi"] = [0, 1, -2, 20]
    elif invalid == "ref":
        obj["scenes"][0]["ref"] = 10
    else:
        obj["license_url"] = "javascript:alert(1)"
    _save(tmp_path, obj)
    with pytest.raises(ValueError):
        build_report(tmp_path)
    assert not (tmp_path / "report.html").exists()
