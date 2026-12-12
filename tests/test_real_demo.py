"""Small in-memory captures check isolation of scenes and read-only web routes."""
from concurrent.futures import ThreadPoolExecutor
import json
from threading import Thread
from urllib.request import urlopen

import cv2
import numpy as np
import pytest

from nightburst.pipeline import Capture
from nightburst.web import make_server
from tools import real_demo


@pytest.fixture
def app(monkeypatch):
    settings = {"tau": 1.0, "scenes": [
        {"id": "first", "title": "第一组", "points": {"detail": [12, 5], "shadow": [3, 4]},
         "display_gain": 2.0, "category": "暗处"},
        {"id": "second", "title": "第二组", "points": {"detail": [3, 8], "shadow": [7, 1]},
         "display_gain": 1.0, "category": "细节"},
    ]}
    reads = []

    def load(spec):
        reads.append(spec["id"])
        n, value = (3, 325) if spec["id"] == "first" else (5, 2300)
        raw = np.full((n, 48, 64), value, np.uint16)
        return Capture(raw, n//2, metadata={"source": "dng"})

    monkeypatch.setattr(real_demo, "frozen_config", lambda: settings)
    monkeypatch.setattr(real_demo, "load_scene", load)
    return real_demo.RealWorkbench(), reads


def test_metadata_and_bounded_capture_cache(app):
    api, reads = app
    meta = json.loads(api.request("/api/meta")[1])
    assert meta["scene_id"] == "first"
    assert meta["scene"] == "第一组" and meta["category"] == "暗处"
    assert meta["display_gain"] == 2.0 and meta["points"]["detail"] == [12, 5]
    assert meta["points"]["center"] == [32, 24]
    assert [item["id"] for item in meta["scenes"]] == ["first", "second"]
    api.request("/api/image?method=E0&scene=first")
    assert reads == ["first"]
    second = json.loads(api.request("/api/meta?scene=second")[1])
    assert second["frames"] == 5 and second["ref"] == 2
    assert json.loads(api.request("/api/meta")[1])["scene_id"] == "first"
    assert reads == ["first", "second", "first"]


@pytest.mark.parametrize("path", ["/api/meta?scene=", "/api/meta?scene=bad",
                                  "/api/image?scene=first&scene=second",
                                  "/api/pixel?scene=..%2Fother", "/?scene=missing"])
def test_reject_unlisted_id_before_loading(app, path):
    api, reads = app
    with pytest.raises(ValueError):
        api.request(path)
    assert not reads


def test_safe_routes_do_not_decode_dng(app, tmp_path, monkeypatch):
    api, reads = app
    html = api.request("/?scene=second")[1].decode("utf-8")
    assert 'id="scene-list"' in html and 'href="/phase"' in html and 'href="/real"' in html
    assert 'href="/report"' in html and "Google HDR+" in html
    with pytest.raises(FileNotFoundError):
        api.request("/../configs/real_scenes.json")
    monkeypatch.setattr(real_demo, "ROOT", tmp_path)
    for url, filename in real_demo.REPORTS.items():
        path = tmp_path / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("报告" + url, encoding="utf8")
        assert api.request(url)[1].decode("utf-8") == "报告" + url
    assert not reads


def test_separate_tabs_get_their_own_observations(app):
    api, _ = app
    keys = ["first", "second"] * 4

    def read(key):
        return json.loads(api.request(f"/api/pixel?scene={key}&method=E7&count=1&tau=1&x=4&y=5")[1])

    with ThreadPoolExecutor(max_workers=3) as pool:
        samples = list(pool.map(read, keys))
    for key, row in zip(keys, samples):
        assert len(row["rows"]) == (3 if key == "first" else 5)
        assert row["profile"]["truth"] is None
        assert row["output"] == pytest.approx(((325 if key == "first" else 2300)-64)/4031)


def test_loopback_on_ephemeral_port_and_aligned_frame(app):
    api, reads = app
    with make_server(api, 0) as server:
        thread = Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            assert server.server_address[0] == "127.0.0.1"
            base = f"http://127.0.0.1:{server.server_port}"
            with urlopen(base + "/api/image?scene=second&method=aligned&frame=4", timeout=5) as r:
                frame = cv2.imdecode(np.frombuffer(r.read(), np.uint8), cv2.IMREAD_COLOR)
            with urlopen(base + "/api/image?scene=first&method=E0", timeout=5) as r:
                ref = cv2.imdecode(np.frombuffer(r.read(), np.uint8), cv2.IMREAD_COLOR)
            assert frame.shape == ref.shape == (48, 64, 3)
            assert frame.mean() > ref.mean() and reads == ["second", "first"]
        finally:
            server.shutdown()
            thread.join(timeout=2)
