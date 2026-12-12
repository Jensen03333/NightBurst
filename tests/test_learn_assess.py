"""Adoption cannot depend on validation or post-hoc branch selection."""
import json
import numpy as np
import pytest

from learn import assess, benchmark, rematch, report
from nightburst.web import png


def example(name, ratio=.9):
    row = dict(edge_sigma=1., motion_mae=1., edge_mae=1., wall_sigma=1., dark_sigma=1.,
               edge_px=1., sign_contrast=1., motion_neff=1.5)
    return dict(rows=[dict(row, method=m) for m in ("R2","E8")],
                collapse=dict(motion_ref_ge_95_rate=.4), name=name,
                matched=None if ratio is None else dict(ratio=ratio),
                role="validation" if name=="market" else "holdout")


def test_validation_never_overrides_holdouts():
    cfg = benchmark.config()
    scenes = [example(n) for n in ("market","gondola","parade")]
    scenes[0]["matched"] = None
    b = dict(config=cfg,scenes=scenes)
    assert assess.verdict(b)["passed"]
    scenes[2]["rows"][-1]["wall_sigma"] = 1.051
    assert not assess.verdict(b)["passed"]
    assert assess.verdict(b)["successful"] == 1
    scenes[1]["matched"] = None
    assert assess.verdict(b)["successful"] == 0


@pytest.mark.parametrize("k,v", [("motion_neff",1.49),("edge_sigma",1.04),("motion_mae",1.12),
                                 ("dark_sigma",1.051),("sign_contrast",.97),("edge_mae",1.11)])
def test_default_limits(k,v):
    s = example("gondola")
    s["rows"][-1][k] = v
    result = assess.criteria(s, benchmark.config()["acceptance"])
    assert not result["passed"] and len(result["tests"]) == 10


def test_reversals_have_distinct_intervals():
    curve = [dict(tau=t, wall_sigma=v, count=8,method="R2")
             for t,v in zip([1., .5, 2., 3.], [1., 2., 2., 2.5])]
    found = rematch.brackets(curve, "R2", 1.5)
    assert [(a["tau"],b["tau"]) for a,b in found] == [(.5,1.), (1.,2.)]
    assert not rematch.brackets(curve,"E8",1.)
    assert not rematch.brackets(curve,"R2",3.)
    exact, = rematch.brackets(curve,"R2",1.)
    assert exact[0] == exact[1]


@pytest.mark.parametrize("sign", [-1., 1.])
def test_rematch_uses_only_noise(sign):
    def measure(t):
        return dict(tau=t, wall_sigma=1.+sign*(t-.6413), edge_mae=t)
    got = rematch.bisect(measure(.5),measure(.75),1.,measure)
    assert got["reached"] and abs(got["result"]["tau"]-.6413) <= rematch.TOL
    assert all(.5 <= r["tau"] <= .75 for r in got["history"])


def test_frozen_training_record_without_torch():
    r = assess.training_record()
    assert r["selected"] == 14 and r["patches"] == {"train":960,"validation":160}
    assert r["initial_sha256"] != r["model_sha256"]
    assert r["history"][-1]["validation"] < r["history"][0]["validation"]
    paths = list(report.images())
    assert len(set(paths)) == len(paths) == 402


@pytest.mark.parametrize("axis", [0,1])
def test_profile_follows_clean_gradient_and_current_setting(tmp_path, axis):
    target = np.zeros((64,64,3), dtype=np.uint8)
    np.moveaxis(target,axis,0)[32:] = 230
    (tmp_path/"truth.png").write_bytes(png(target))
    (tmp_path/"0-mean.png").write_bytes(png(np.roll(target,1,axis=axis)))
    p=report.edge_profile(tmp_path,dict(points={"contour":[32,32]},curve=[{}]))
    assert p["axis"] == ("y","x")[axis] and len(p["positions"]) == 49
    assert p["truth"][24] > 225 and p["curves"][0][24] == 0


@pytest.mark.parametrize("path", ["//other", "/../models/e8.json", "/report.html?bad",
                                  "/phone/test/../../secret", "http://outside/report.html"])
def test_loopback_only_serves_the_allowlist(path):
    viewer = object.__new__(report.Viewer)
    viewer.files = {"report.html"}
    with pytest.raises(FileNotFoundError):
        viewer.request(path)


@pytest.mark.parametrize("query", ["scene=gondola&x=-1&y=2&count=8&tau=1",
                                   "scene=unknown&x=0&y=2&count=8&tau=1",
                                   "scene=gondola&x=320&y=1&count=8&tau=1",
                                   "scene=gondola&x=1&y=1&count=4&tau=2",
                                   "scene=gondola&x=1&y=1&count=8&tau=nan",
                                   "scene=gondola&x=1&y=1&x=4&count=8&tau=1"])
def test_bad_probe(query):
    viewer = object.__new__(report.Viewer)
    viewer.cfg = benchmark.config()
    viewer.sim, viewer.mobile = {"gondola":{}}, {}
    with pytest.raises(ValueError):
        viewer.request("/pixel?"+query)


def test_static_html_escapes_embedded_markup():
    s = report.render({"example":"</script><unexpected>"})
    assert "<unexpected>" not in s
    assert json.loads(s.split('type="application/json">',1)[1].split('</script>',1)[0])["example"] == "</script><unexpected>"
