"""Acceptance must not depend on the development scene or the post hoc repeat."""
import json

import numpy as np
import pytest

from steady import benchmark, match, review, report


def evidence():
    cfg = benchmark.config()
    primary = dict(scenes=[],config=cfg)
    direct = dict(scenes=[])
    timing = dict(scenes=[])
    for spec in cfg["eval_scenes"]:
        m = spec["name"]
        ref = dict(method="R2",wall_sigma=.95, motion_mae=1., edge_mae=1.,
                   edge_sigma=1.,dark_sigma=1.,edge_px=0.,sign_contrast=1.)
        old = dict(ref,method="E8F")
        new = dict(ref,method="E8G",motion_neff=1.5,edge_px=.1,sign_contrast=.98,
                   edge_sigma=.99,edge_mae=1.05)
        primary["scenes"].append(dict(spec,inputs=[dict(projection_sha256=m)],
            rows=[ref,dict(method="E8",wall_sigma=1.),old,new],
            collapse=dict(motion_ref_ge_95_rate=.4)))
        direct["scenes"].append(dict(name=m,ratio=.97))
        timing["scenes"].append(dict(name=m,projection_sha256=m,speedup_vs_e8=2.))
    timing["scenes"].append(dict(name="mobile"))
    return primary,direct,timing


def test_inclusive_thresholds_and_development_exclusion():
    b,m,t = evidence()
    m["scenes"][0]["ratio"] = None
    b["scenes"][0]["posthoc"] = {"ratio":.1}
    d = review.verdict(b,m,t)
    assert d["successful"]==d["holdouts"]==2 and d["passed"]
    assert d["scenes"][0]["successes"]==13
    assert d["scenes"][1]["successes"]==14
    assert set(d["scenes"][2]["tests"])==set(b["config"]["acceptance"])


@pytest.mark.parametrize("condition", [
    "edge_sigma_vs_e8f_max","edge_bias_vs_e8f_max","speedup_vs_e8_min",
    "wall_vs_e8_max","matched_edge_bias_ratio_max","motion_neff_min",
])
def test_failure_is_not_rounded_away_or_overruled_by_repeat(condition):
    b,m,t = evidence()
    scene = b["scenes"][1]
    scene["posthoc"] = {"ratio":.50,"passed":True}
    if condition=="edge_sigma_vs_e8f_max":
        scene["rows"][-1]["edge_sigma"] = np.nextafter(.99,1.)
    elif condition=="edge_bias_vs_e8f_max":
        scene["rows"][-1]["edge_mae"] = 1.0500001
    elif condition=="wall_vs_e8_max":
        scene["rows"][1]["wall_sigma"] = .9999
    elif condition=="speedup_vs_e8_min":
        t["scenes"][1]["speedup_vs_e8"] = 1.99999
    elif condition=="matched_edge_bias_ratio_max":
        m["scenes"][1]["ratio"] = None
    else:
        scene["rows"][-1]["motion_neff"] = 1.499999
    d = review.verdict(b,m,t)
    assert d["successful"]==1 and not d["passed"]
    assert [k for k,v in d["scenes"][1]["tests"].items() if not v["passed"]]==[condition]


@pytest.mark.parametrize("bad", ["timing","projection","split","order"])
def test_identity_mismatch_is_an_error(bad):
    b,m,t = evidence()
    if bad=="timing":
        t["scenes"].pop()
    elif bad=="projection":
        t["scenes"][1]["projection_sha256"] = "other"
    elif bad=="split":
        b["scenes"][0]["role"] = "holdout"
    else:
        m["scenes"].reverse()
    with pytest.raises(ValueError):
        review.verdict(b,m,t)


@pytest.mark.parametrize("metric",["edge_sigma","edge_mae"])
def test_missing_denominator_never_passes(metric):
    b,m,t = evidence()
    b["scenes"][1]["rows"][-2][metric] = 0.
    assert not review.verdict(b,m,t)["passed"]


def test_matching_bracket_is_not_chosen_by_edge_error():
    curve = [dict(tau=t,wall_sigma=s) for t,s in ((.25,2.),(.5,1.5),(.75,1.),(1.,1.6),(1.5,.5))]
    target,size,result = match.operating_point(curve,"E8G",benchmark.config()["match"],1.25,
                                               lambda t:2.5-2*t)
    assert size==3 and target==1.25 and result["tau"]==.625
    assert result["interval"]==[.5,.75] and len(result["trace"])==1
    _,_,missing = match.operating_point(curve,"E8G",benchmark.config()["match"],.75,
                                        lambda t:pytest.fail("Should not extrapolate"))
    assert missing["reason"]=="outside_branch"


def test_target_after_turn_does_not_define_reference_output():
    curve = [dict(tau=t,wall_sigma=s) for t,s in ((.25,2.),(.5,1.),(.625,1.5))]
    goal,size,status = match.operating_point(curve,"R2",benchmark.config()["match"],None,None)
    assert size==2 and goal==1.5
    assert status["tau"] is None and status["reason"]=="target_after_turn"


def test_saved_widths_and_indices_are_unambiguous():
    s = dict(curve=[dict(method=m,count=n) for m,n,_ in benchmark.conditions(benchmark.config())])
    widths = dict(R2=.625,E8=1.5,E8F=.635,E8G=.64)
    m = dict(methods={k:dict(search=dict(tau=v)) for k,v in widths.items()})
    items = review.settings(s,m)
    assert [a["count"] for a in items]==[2,4,8,8]
    assert items[0]["indices"]==dict(E0=0,E7=1,R2=4,E8=7,E8F=10,E8G=13)
    assert items[-1]==dict(count=8,tau=.625,widths=widths,
                           indices=dict(R2=16,E8=17,E8F=18,E8G=19))
    m["methods"]["E8"]["search"]["tau"] = None
    assert review.settings(s,m)==items[:3]


def test_presentation_data_is_escaped_and_finite():
    raw = {"label":"</script><em>label</em>"}
    page = report.render(raw)
    assert "<em>label" not in page and "NightBurst · E8.2" in page
    assert "07 <span>/</span> E8.2" in page and "<script src=" not in page
    assert json.loads(page.split('type="application/json">',1)[1].split("</script>",1)[0])==raw
    with pytest.raises(ValueError):
        report.render({"v":np.inf})


@pytest.fixture
def viewer(tmp_path):
    site = dict(name="umbrella",inspections=[dict(count=8,tau=.625),dict(count=4,tau=1.)],
                profile=dict(curves=[]))
    mobile = dict(id="demo",frames=9,roi=[0,0,768,512])
    for name,data in (("analysis",dict(scenes=[site],mobile=[mobile])),
                      ("phone",dict(scenes=[mobile])),("benchmark",dict(scenes=[site]))):
        (tmp_path/name).mkdir()
        (tmp_path/name/"summary.json").write_text(json.dumps(data),encoding="utf8")
    (tmp_path/"report.html").write_bytes(b"study")
    return report.Viewer(tmp_path)


def test_allowlist_includes_overlay_but_not_numerical_archives(viewer):
    assert viewer.request("/")[1]==b"study"
    assert "analysis/demo/changes.png" in viewer.files and "phone/demo/E8G.png" in viewer.files
    for path in ("/decision.json","/manifest.json","/phone/summary.json","/analysis/demo/points.csv"):
        with pytest.raises(FileNotFoundError):
            viewer.request(path)


@pytest.mark.parametrize("scene,x,y,frames,tau",[
    ("umbrella",320,0,8,.625),("umbrella",0,192,8,.625),("umbrella",0,0,4,.625),
    ("umbrella",0,1,8,1.),("umbrella",16,32,8,np.nan),("demo",0,0,8,1.),
    ("demo",0,0,9,.625),("demo",0,512,9,1.),("invalid",0,0,9,1.),
])
def test_live_pixel_only_accepts_saved_images(viewer,scene,x,y,frames,tau):
    with pytest.raises(ValueError):
        viewer.pixel(scene,x,y,frames,tau)


def test_inspector_retains_only_one_setting_and_returns_factors(viewer,monkeypatch):
    calls = []
    def prepare(name,count,tau):
        calls.append((name,count,tau))
        return calls[-1],None,None,None,{"gain":1.5}
    def inspect(points,meta,g,r,factors):
        return {"picked":dict(factors,x=points["picked"][0])}
    monkeypatch.setattr(viewer,"_prepare",prepare)
    monkeypatch.setattr(review,"probes",inspect)
    for x,count,tau in ((3,8,.625),(10,8,.625),(12,4,1.),(1,8,.625)):
        path = f"/pixel?scene=umbrella&count={count}&tau={tau}&x={x}&y=2"
        assert json.loads(viewer.request(path)[1])==dict(gain=1.5,x=x)
    assert calls==[("umbrella",8,.625),("umbrella",4,1.),("umbrella",8,.625)]
