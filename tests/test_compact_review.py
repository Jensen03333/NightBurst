"""Protocol-level checks for the compact model's working points and acceptance."""
import json

import numpy as np
import pytest

from compact import benchmark, match, report, review, train


def curve(*values):
    return [dict(tau=i+1., wall_sigma=v) for i,v in enumerate(values)]


SPEC = dict(relative_tolerance=.0005, max_iterations=12)


def no_measurement(tau):
    raise AssertionError(f"Unexpected search at {tau}")


@pytest.mark.parametrize("bad", [
    [], curve(float("nan")), curve(-1.), [dict(tau=0.,wall_sigma=1.)],
    [dict(tau=float("inf"),wall_sigma=1.)], curve(3.,2.)[::-1], curve(2.)*2,
])
def test_invalid_grid(bad):
    with pytest.raises(ValueError):
        match.first_branch(bad)


@pytest.mark.parametrize("target", [0., -1., np.inf, np.nan])
def test_invalid_target(target):
    with pytest.raises(ValueError):
        match.locate(curve(2.,1.),target,SPEC,no_measurement)


def test_first_decreasing_branch_is_contiguous_and_includes_turn():
    data = curve(4.,3.,3.,2.,2.1,1.)
    assert match.first_branch(data)==data[:4]
    result = match.locate(data,1.5,SPEC,no_measurement)
    assert result["reason"]=="outside_branch" and result["tau"] is None
    assert result["interval"]==[1.,4.] and result["trace"]==[]


@pytest.mark.parametrize("target,tau", [(4.,1.),(3.,2.),(2.,4.),(3.0001,2.)])
def test_exact_grid_point_and_first_tie(target,tau):
    result = match.locate(curve(4.,3.,3.,2.,4.),target,SPEC,no_measurement)
    assert result==dict(interval=[tau,tau],tau=tau,reason=None,trace=[])


@pytest.mark.parametrize("target", [2.0001,.9999,.5,10.])
def test_no_extrapolation_even_just_outside_tolerance(target):
    assert match.locate(curve(2.,1.),target,SPEC,no_measurement)["reason"]=="outside_branch"


def test_midpoints_recomputed_from_neighbors_no_bias_input():
    calls = []
    def sample(tau):
        calls.append(tau)
        return 6.-tau
    result = match.locate(curve(5.,4.,3.,2.,3.),3.25,SPEC,sample)
    assert result["tau"]==2.75 and result["interval"]==[2.,3.]
    assert calls==[2.5,2.75]
    assert result["trace"]==[dict(tau=t,wall_sigma=6.-t) for t in calls]


@pytest.mark.parametrize("value", [2.1,.8,np.nan])
def test_reject_nonmonotone_measurement(value):
    result = match.locate(curve(2.,1.),1.75,SPEC,lambda t:value)
    assert result["reason"]=="nonmonotone" and result["tau"] is None


def test_do_not_substitute_nearest_point_when_iteration_limit_expires():
    settings = dict(SPEC,max_iterations=2)
    result = match.locate(curve(2.,1.),1.44,settings,lambda t:3.-t)
    assert result["tau"] is None and result["reason"]=="tolerance"
    assert [o["tau"] for o in result["trace"]]==[1.5,1.75]


def evidence():
    config = benchmark.config()
    bench,matched,timing = dict(config=config,scenes=[]),dict(scenes=[]),dict(scenes=[])
    for spec in config["eval_scenes"]:
        name = spec["name"]
        base = dict(method="R2",wall_sigma=.95,edge_sigma=1.,motion_mae=1.,
                    edge_mae=1.,dark_sigma=1.,edge_px=0.,sign_contrast=1.)
        model = dict(base,method="E8F",motion_neff=1.5,edge_sigma=1.03,
                     edge_px=.10,sign_contrast=.98)
        bench["scenes"].append(dict(spec,rows=[base,dict(method="E8",wall_sigma=1.),model],
            collapse=dict(motion_ref_ge_95_rate=.40), inputs=[dict(projection_sha256=name)]))
        matched["scenes"].append(dict(name=name,ratio=.97))
        timing["scenes"].append(dict(name=name,projection_sha256=name,speedup_vs_e8=2.))
    timing["scenes"].append(dict(name="phone"))
    return bench,matched,timing


def test_thresholds_inclusive_and_validation_does_not_vote():
    b,m,t = evidence()
    m["scenes"][0]["ratio"] = None
    outcome = review.verdict(b,m,t)
    assert outcome["successful"]==outcome["holdouts"]==2 and outcome["passed"]
    assert not outcome["scenes"][0]["passed"]
    assert set(outcome["scenes"][1]["tests"])==set(b["config"]["acceptance"])
    assert len(outcome["scenes"][1]["tests"])==12


@pytest.mark.parametrize("condition", [
    "speedup_vs_e8_min","wall_vs_e8_max","matched_edge_bias_ratio_max","edge_sigma_ratio_max",
])
def test_each_holdout_must_pass_every_check(condition):
    b,m,t = evidence()
    if condition=="speedup_vs_e8_min":
        t["scenes"][1]["speedup_vs_e8"] = 1.999
    elif condition=="wall_vs_e8_max":
        b["scenes"][1]["rows"][1]["wall_sigma"] = .999
    elif condition=="matched_edge_bias_ratio_max":
        m["scenes"][1]["ratio"] = None
    else:
        b["scenes"][1]["rows"][2]["edge_sigma"] = 1.030001
    outcome = review.verdict(b,m,t)
    assert not outcome["passed"] and outcome["successful"]==1
    assert [k for k,v in outcome["scenes"][1]["tests"].items() if not v["passed"]]==[condition]


def test_mixed_speed_inputs_are_rejected():
    b,m,t = evidence()
    t["scenes"][2]["projection_sha256"] = "different"
    with pytest.raises(ValueError,match="Mixed evidence"):
        review.verdict(b,m,t)


def test_missing_scene_is_rejected():
    b,m,t = evidence()
    m["scenes"].pop()
    with pytest.raises(ValueError):
        review.verdict(b,m,t)


def test_match_selector_uses_distinct_widths_and_archive_indices():
    scene = dict(curve=[dict(method=m,count=n) for m,n,_ in benchmark.conditions(benchmark.config())])
    widths = dict(R2=.625,E8=1.3125,E8F=.63671875)
    matched = dict(methods={k:dict(search=dict(tau=v)) for k,v in widths.items()})
    items = review.settings(scene,matched)
    assert [r["count"] for r in items]==[2,4,8,8]
    assert items[0]["indices"]==dict(E0=0,E7=1,R2=4,E8=7,E8F=10)
    assert items[-1]==dict(count=8,tau=.625,widths=widths,indices=dict(R2=13,E8=14,E8F=15))
    matched["methods"]["E8"]["search"]["tau"] = None
    assert review.settings(scene,matched)==items[:3]


def test_frozen_training_and_three_controls_agree():
    assert review.variants()[1]["model_sha256"]==train.record()["model_sha256"]


@pytest.mark.parametrize("change", ["coefficients","epoch","missing","order"])
def test_invalid_control_archive_rejected(change,tmp_path,monkeypatch):
    rows = review.variants()
    if change=="coefficients":
        rows[0]["model"]["corners"][0][0] += .1
    elif change=="epoch":
        rows[2]["selected"] = 0
    elif change=="missing":
        rows[2]["history"].pop()
    else:
        rows.reverse()
    file = tmp_path/"variants.json"
    file.write_text(json.dumps(rows),encoding="utf8")
    monkeypatch.setattr(review,"VARIANTS",file)
    with pytest.raises(ValueError):
        review.variants()

def test_report_is_standalone_and_escapes_embedded_json():
    data = {"title":"</script><script>unsafe</script>"}
    page = report.render(data)
    assert "NightBurst · E8.1" in page and "06 <span>/</span> E8.1" in page
    assert "<script>unsafe" not in page and "__DATA__" not in page
    assert json.loads(page.split('type="application/json">',1)[1].split("</script>",1)[0])==data
    assert "<script src=" not in page
    with pytest.raises(ValueError):
        report.render(dict(value=np.nan))


@pytest.fixture
def viewer(tmp_path):
    for name,scenes in (("analysis",[]),("benchmark",[dict(name="express")]),
                        ("phone",[dict(id="phone",frames=9,roi=[0,0,768,512])])):
        (tmp_path/name).mkdir()
        (tmp_path/name/"summary.json").write_text(json.dumps(dict(scenes=scenes)),encoding="utf8")
    (tmp_path/"report.html").write_bytes(b"study")
    return report.Viewer(tmp_path)


def test_read_only_page_and_pixel_parser(viewer,monkeypatch):
    assert viewer.request("/")[1]==b"study"
    monkeypatch.setattr(viewer,"pixel",lambda *args:args)
    mime,data = viewer.request("/pixel?scene=express&x=10&y=20&count=8&tau=0.625")
    assert mime.startswith("application/json") and json.loads(data)==["express",10,20,8,.625]


@pytest.mark.parametrize("path", [
    "/benchmark/summary.json","/report.html?debug=1","/decision.json","/manifest.json",
])
def test_only_public_image_and_page_paths_are_served(viewer,path):
    with pytest.raises(FileNotFoundError):
        viewer.request(path)


@pytest.mark.parametrize("name,x,y,count,tau", [
    ("express",0,0,2,.625),("express",0,0,8,1.5),("express",320,0,8,1.),
    ("express",0,192,4,1.),("phone",0,0,8,1.),("phone",0,0,9,.625),
    ("phone",768,0,9,1.),("unknown",0,0,8,1.),
])
def test_unsupported_probe_rejected_before_reconstruction(viewer,name,x,y,count,tau):
    with pytest.raises(ValueError):
        viewer.pixel(name,x,y,count,tau)
