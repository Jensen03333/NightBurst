"""Check the portable phone comparison using synthetic PNGs and diagnostic rows."""
from __future__ import annotations

from html.parser import HTMLParser
import json
from pathlib import Path
import re

from PIL import Image
import pytest

from refine.real_page import ASSETS, METHODS, build


def _save(path, item):
    path.write_text(json.dumps(item, ensure_ascii=False), encoding="utf8")


def _fixture(out):
    sid, n, ref = "fixture_01", 3, 1
    images = out / sid
    images.mkdir()
    for i, name in enumerate(ASSETS):
        Image.new("RGB", (48,32), (10*i,30,100)).save(images / (name+".png"))
    points = {"detail":[20,15], "shadow":[30,25], "posthoc":[13,17]}
    probes = {}
    for name, xy in points.items():
        methods = {k:dict(neff=2., ref_weight=.5, output=.01, fallback=False, blend=.25,
                          weights=[.5,.5,0.]) for k in METHODS}
        probes[name] = dict(point=xy, channel="Gb", invalid=False, methods=methods, centre=.012,
                            values=[.011,.01,.0], variance=[1.e-5]*n, z=[.6,0.,0.],
                            valid=[True,True,False], centre_z=[.3,.6,0.], fb=[1.,0.,1.])
    stats = {m:dict(neff=[1.,2.,2.8],ref_weight=.36,fallback_rate=.2,invalid_rate=.04)
             for m in METHODS}
    regions = {"flat":dict(box=[0,0,16,16],mad_ratio={m:.65 for m in METHODS},
                           chroma_mad={m:.03 for m in METHODS},r1_over_e7=.6,
                           chroma_r1_over_e7=.7)}
    scene = dict(id=sid, frames=n, ref=ref, roi=[0,0,48,32], category="测试组",
                 display_gain=1., points=points, probes=probes, metrics=stats,
                 regions=regions, title="测试</script><script>throw 1</script>")
    data = dict(frames=n, tau=1., scenes=[scene])
    _save(out / "summary.json",data)
    return data


class _Scan(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.links = []
        self.assets = []

    def handle_starttag(self,tag,attrs):
        d = dict(attrs)
        if d.get("id"):
            self.ids.append(d["id"])
        if tag == "a":
            self.links.append(d["href"])
        if tag in ("script","img","iframe") and "src" in d:
            self.assets.append(d["src"])


def test_offline_document_and_review_payload(tmp_path):
    original = _fixture(tmp_path)
    path = build(tmp_path)
    assert path == tmp_path / "report.html"
    body = path.read_text(encoding="utf8")
    scan = _Scan()
    scan.feed(body)
    assert len(scan.ids) == len(set(scan.ids))
    assert not scan.assets and "fetch(" not in body and "data:image/" not in body
    assert "../report.html" in scan.links
    assert "https://creativecommons.org/licenses/by-sa/4.0/" in scan.links
    assert "https://www.hdrplusdata.org/dataset.html" in scan.links
    assert "Hasinoff" in body
    payload = re.search(r'<script type="application/json" id="data">(.*?)</script>',body)[1]
    assert json.loads(payload) == original
    assert "</script><script>throw 1" not in body
    assert "PSNR" not in body and "没有干净真值" in body
    assert all(f'value="{key}"' in body for key in ASSETS if key not in ("E7", "R1"))
    assert build(tmp_path).read_bytes() == body.encode()


@pytest.mark.parametrize("field", ["duplicate", "id", "point", "weights", "frames", "box", "invalid_ref"])
def test_invalid_summary_cannot_replace_report(tmp_path,field):
    data = _fixture(tmp_path)
    target = build(tmp_path)
    expected = target.read_bytes()
    scene = data["scenes"][0]
    if field == "duplicate":
        data["scenes"].append(scene)
    elif field == "id":
        scene["id"] = "../outside"
    elif field == "point":
        scene["probes"]["detail"]["point"] = [-1,8]
    elif field == "weights":
        scene["probes"]["shadow"]["methods"]["R1"]["weights"][1] = .9
    elif field == "frames":
        scene["probes"]["detail"]["fb"].pop()
    elif field == "box":
        scene["regions"]["flat"]["box"] = [0,3,60,32]
    elif field == "invalid_ref":
        scene["ref"] = scene["frames"]
    _save(tmp_path/"summary.json",data)
    with pytest.raises(ValueError):
        build(tmp_path)
    assert target.read_bytes() == expected


def test_rejects_a_mismatched_diagnostic_image(tmp_path):
    _fixture(tmp_path)
    Image.new("RGB", (42,32)).save(tmp_path/"fixture_01/blend.png")
    with pytest.raises(ValueError, match="size"):
        build(tmp_path)
    assert not (tmp_path/"report.html").exists()


def test_missing_optional_regions_and_posthoc(tmp_path):
    data = _fixture(tmp_path)
    scene = data["scenes"][0]
    scene["regions"].clear()
    scene["probes"].pop("posthoc")
    scene["points"].pop("posthoc")
    _save(tmp_path/"summary.json",data)
    assert build(tmp_path).is_file()


def test_in_progress_file_is_never_overwritten(tmp_path):
    _fixture(tmp_path)
    pending = tmp_path/".real-page.part"
    pending.write_bytes(b"another writer")
    with pytest.raises(FileExistsError):
        build(tmp_path)
    assert pending.read_bytes() == b"another writer"
