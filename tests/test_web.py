import json
import numpy as np
import pytest
from nightburst.pipeline import Capture, METHODS
from nightburst.web import Inspector


@pytest.fixture(scope="module")
def app():
    x = np.random.default_rng(12).integers(100, 3000, (8, 96, 112), dtype=np.uint16)
    return Inspector(Capture(x, 3, cfa="GBRG", origin=(1, 1)), points={}, title="case")


def test_meta_and_image(app):
    assert json.loads(app.request("/api/meta")[1])["width"] == 112
    for method in (*METHODS, "neff", "aligned"):
        mime, content = app.request(f"/api/image?method={method}&count=2&frame=1")
        assert mime == "image/png" and content.startswith(b"\x89PNG")


def test_pixel_profiles_and_cfa(app):
    p = json.loads(app.request("/api/pixel?x=1&y=0&count=2")[1])
    assert p["channel"] == "R" and len(p["rows"]) == 8
    assert [r["frame"] for r in p["rows"] if r["selected"]] == [3, 4]
    assert sum(r["weight"] for r in p["rows"]) == pytest.approx(1)
    assert p["profile"]["truth"] is None
    assert len(p["profile"]["single"]) == len(p["profile"]["x"]) == 54
    p = json.loads(app.request("/api/pixel?x=1&y=2&count=1")[1])
    assert p["neff"] == 1 and p["profile"]["single"] == p["profile"]["result"]


@pytest.mark.parametrize("path", ["/api/pixel?x=-1&y=4", "/api/image?method=foo",
                                  "/api/image?count=0", "/api/image?tau=nan",
                                  "/api/image?frame=8", "/api/image?method=diff"])
def test_reject_bad_parameters(app, path):
    with pytest.raises(ValueError):
        app.request(path)


def test_static_allowlist(app):
    with pytest.raises(FileNotFoundError):
        app.request("/../requirements.lock")
