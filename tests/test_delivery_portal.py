"""Offline release tests use synthetic records and do not require archived captures."""
import base64
import hashlib
import json
from html.parser import HTMLParser
from types import SimpleNamespace

import numpy as np
import pytest

from delivery import checks, portal, snapshot


def small():
    cap = SimpleNamespace(cfa="RGGB", origin=(0,0), ref=1, dn=range(3))
    shape = (3,1,1,4)
    valid = np.ones(shape, bool)
    x = np.zeros(shape)
    x[:,0,0,0] = [.125,.25,.375]
    g = dict(values=x, valid=valid, variance=np.ones(shape)*1e-5, fb=np.zeros(shape[:3]),
             consistency=np.ones(shape[:3]))
    w = np.zeros(shape)
    w[:,0,0,0] = [0.,.75,.25]
    result = dict(z=np.zeros(shape), weights=w, image=(w*x).sum(0), neff=np.full(shape[1:],1.6),
                  invalid=np.zeros(shape[1:],bool),fallback=np.zeros(shape[1:],bool))
    return cap, {"spot":[0,0]}, g, result


def test_pixel_uses_raw_phases_and_selected_frame_range():
    p = snapshot.traces(*small(), 2)["spot"]
    assert p["channel"] == "R"
    assert p["neff"] == 1.6 and p["output"] == .28125
    assert [r["selected"] for r in p["rows"]] == [False, True, True]


@pytest.mark.parametrize("issue",["weight", "value", "not_selected", "neff", "nan", "negative",
                                  "invalid", "saturated"])
def test_bad_weight_reconstruction_cannot_be_published(issue):
    cap, points, g, res = small()
    if issue == "weight":
        res["weights"][2] += .1
    elif issue == "value":
        g["values"][1] *= 2
    elif issue == "not_selected":
        res["weights"][0] = .01
    elif issue == "neff":
        res["neff"] *= 2
    elif issue == "nan":
        res["weights"][1] = np.nan
    elif issue == "negative":
        res["weights"][1] = -.1
    elif issue == "invalid":
        res["invalid"][:] = True
    else:
        g["valid"][1] = False
    with pytest.raises(ValueError):
        snapshot.traces(cap, points, g, res, 2)


def test_only_verifying_never_writes(tmp_path):
    file = tmp_path/"capture/demo.png"
    with pytest.raises(FileNotFoundError):
        snapshot.publish(file,b"one",True)
    assert not file.parent.exists()
    snapshot.publish(file,b"one",False)
    snapshot.publish(file,b"one",True)
    with pytest.raises(ValueError):
        snapshot.publish(file,b"two",True)
    assert file.read_bytes() == b"one"


def test_verify_all_nine_stages_and_sweep_in_order(tmp_path):
    for stage in checks.STAGES + ("phase_sweep",):
        path = tmp_path/"results"/stage
        path.mkdir(parents=True)
        (path/"report.html").write_bytes(stage.encode())
    files = ("measurements.csv","profiles.csv","report.html","summary.json")
    for name in files:
        (path/name).write_bytes(name.encode())
    (tmp_path/"delivery").mkdir()
    (tmp_path/"delivery/checks.py").write_bytes(b"version")
    data = dict(schema=1,stages=[checks.stamp(s,tmp_path) for s in checks.STAGES],
                phase_sweep={f:checks.digest(path/f) for f in files},
                runner_sha256=hashlib.sha256(b"version").hexdigest())
    checks.validate(data,tmp_path)
    for bad in (dict(data,stages=data["stages"][:-1]),dict(data,runner_sha256=""),
                dict(data,phase_sweep={}),dict(data,stages=data["stages"][::-1])):
        with pytest.raises(ValueError):
            checks.validate(bad,tmp_path)
    (tmp_path/"results/learn/report.html").write_bytes(b"changed")
    with pytest.raises(ValueError):
        checks.validate(data,tmp_path)


def test_stage_commands_are_always_read_only():
    assert len(checks.STAGES) == 9
    for name in checks.STAGES:
        commands = checks.arguments(name)
        assert commands[-1] == "verify" or commands[0].startswith("tools.verify_")
        assert "--retrain" not in commands
    with pytest.raises(ValueError):
        checks.arguments("other")


def test_embedded_json_cannot_terminate_script():
    data = {"value":"</script><h1>结果</h1>"}
    code = portal.script(data)
    assert "</script>" not in code
    assert json.loads(code.removeprefix("window.NIGHTBURST=").removesuffix(";\n")) == data
    with pytest.raises(ValueError):
        portal.script({"value":float("inf")})


class Dependencies(HTMLParser):
    def __init__(self):
        super().__init__()
        self.loaded = []
        self.ids = []

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key == "src" or tag=="link" and key=="href":
                self.loaded.append(value)
            if key == "id":
                self.ids.append(value)


def test_standalone_preview_replaces_dependencies_exactly_once(tmp_path,monkeypatch):
    html = (checks.ROOT/"NightBurst.html").read_text(encoding="utf8")
    src = Dependencies()
    src.feed(html)
    assert len(src.ids) == len(set(src.ids))
    assert set(src.loaded) == {"results/delivery/data.js","delivery/style.css","delivery/portal.js"}
    (tmp_path/"one.png").write_bytes(b"picture")
    monkeypatch.setattr(portal,"ROOT",tmp_path)
    tiny = {"captures":{"images":{"one.png":"verified"}}}
    page = portal.single_file(html,"body{}","const foo=1",tiny).decode()
    final = Dependencies()
    final.feed(page)
    assert not final.loaded and src.ids == final.ids
    assert "data:image/png;base64,"+base64.b64encode(b"picture").decode() in page
    assert "default-src 'none'" in page
    with pytest.raises(ValueError):
        portal.single_file(html+html,"","",tiny)


def test_embedded_image_bytes_are_verified_independently(tmp_path,monkeypatch):
    html = (checks.ROOT/"NightBurst.html").read_text(encoding="utf8")
    monkeypatch.setattr(portal,"ROOT",tmp_path)
    original = b"\x89PNG\r\n\x1a\npixels"
    (tmp_path/"one.png").write_bytes(original)
    data = dict(captures=dict(images={"one.png":hashlib.sha256(original).hexdigest()}))
    page = portal.single_file(html, "body{}", "let test = 1", data)
    portal.verify_single_file(page, data, "let test = 1")
    with pytest.raises(ValueError):
        portal.verify_single_file(page, data, "let test = 2")
    edited = page.replace(base64.b64encode(original),base64.b64encode(original[:-1]+b"!"))
    with pytest.raises(ValueError, match="Bad embedded"):
        portal.verify_single_file(edited, data, "let test = 1")
    with pytest.raises(ValueError, match="External dependency"):
        portal.verify_single_file(page+b'<img src="another.png">', data, "let test = 1")
