"""Stage nine acceptance, spatial overlays, cross-frame diagnostics and replay."""
import json

import numpy as np
import pytest

from boundary import benchmark, consensus, review, report


def evidence():
    cfg = benchmark.config()
    primary, direct = dict(config=cfg, scenes=[]), dict(scenes=[])
    for spec in cfg["eval_scenes"]:
        ref = dict(method="R2", wall_sigma=1., motion_mae=1., edge_mae=1.,
                   edge_sigma=1., dark_sigma=1., edge_px=0., sign_contrast=1.)
        old = dict(ref, method="E8H")
        new = dict(ref, method="E9", motion_neff=1.5, edge_px=.1, sign_contrast=.98,
                   edge_sigma=1.03, edge_mae=1.05)
        epe = {k: dict(moving=1., subject=1., static=0., near=1., far=1.)
               for k in benchmark.VARIANTS}
        epe["E9"].update(moving=.8, static=.1, near=.75, subject=.75)
        primary["scenes"].append(dict(spec, inputs=[dict(epe=epe)], rows=[ref, old, new],
                                     collapse=dict(motion_ref_ge_95_rate=.4)))
        direct["scenes"].append(dict(name=spec["name"], ratio=.97))
    return primary, direct


def test_development_failure_does_not_vote():
    b, m = evidence()
    m["scenes"][0]["ratio"] = None
    d = review.verdict(b, m)
    assert d["passed"] and d["successful"] == d["holdouts"] == 2
    assert [s["successes"] for s in d["scenes"]] == [14, 15, 15]
    assert set(d["scenes"][2]["tests"]) == set(b["config"]["acceptance"])


@pytest.mark.parametrize("key", ["moving_epe_vs_e8g_max", "static_epe_growth_max_px",
                                 "edge_sigma_vs_e8h_max", "edge_bias_vs_e8h_max",
                                 "matched_edge_bias_ratio_max", "motion_neff_min"])
def test_each_exact_gate_can_veto_deployment(key):
    b, m = evidence()
    s = b["scenes"][2]
    g = s["inputs"][0]["epe"]["E9"]
    if key == "moving_epe_vs_e8g_max":
        g["moving"] = np.nextafter(.8, 1.)
    elif key == "static_epe_growth_max_px":
        g["static"] = np.nextafter(.1, 1.)
    elif key == "edge_sigma_vs_e8h_max":
        s["rows"][1]["edge_sigma"] = .999999
    elif key == "edge_bias_vs_e8h_max":
        s["rows"][-1]["edge_mae"] = 1.0500001
    elif key == "matched_edge_bias_ratio_max":
        m["scenes"][2]["ratio"] = None
    else:
        s["rows"][-1]["motion_neff"] = 1.49999
    decision = review.verdict(b, m)
    assert not decision["passed"] and decision["successful"] == 1
    assert [k for k, x in decision["scenes"][2]["tests"].items() if not x["passed"]] == [key]


@pytest.mark.parametrize("change", ["zero", "order", "split", "missing"])
def test_bad_geometry_reference_or_scene_identity(change):
    b, m = evidence()
    if change == "zero":
        b["scenes"][1]["inputs"][0]["epe"]["E8G"]["moving"] = 0.
        assert not review.verdict(b, m)["passed"]
        return
    if change == "order":
        m["scenes"].reverse()
    elif change == "split":
        b["scenes"][1]["role"] = "development"
    else:
        m["scenes"].pop()
    with pytest.raises(ValueError):
        review.verdict(b, m)


def test_saved_settings_exclude_unmatched_geometry():
    s = dict(curve=[dict(method=k, count=n) for k, n, _ in benchmark.conditions(benchmark.config())])
    widths = dict(R2=.625, E8H=.64, E9=.615)
    m = dict(methods={k:dict(search=dict(tau=v)) for k,v in widths.items()})
    items = review.settings(s, m)
    assert [a["count"] for a in items] == [2, 4, 8, 8]
    assert items[0]["indices"] == dict(E0=0, R2=1, E8G=4, E8H=7, EDGE=10, LOCAL=13, E9=16)
    assert items[-1] == dict(count=8, tau=.625, widths=widths, indices=dict(R2=19, E8H=20, E9=21))
    m["methods"]["E9"]["search"]["tau"] = None
    assert review.settings(s, m) == items[:3]


def test_presentation_data_is_escaped_and_finite():
    raw = {"label":"</script><em>label</em>"}
    page = report.render(raw)
    assert "<em>label" not in page and "NightBurst · E9" in page
    assert "09 <span>/</span> E9" in page and "<script src=" not in page
    assert json.loads(page.split('type="application/json">',1)[1].split("</script>",1)[0])==raw
    with pytest.raises(ValueError):
        report.render({"v":np.inf})


@pytest.fixture
def viewer(tmp_path):
    site = dict(name="rover",inspections=[dict(count=8,tau=.625),dict(count=4,tau=1.)],
                profile=dict(curves=[]))
    mobile = dict(id="demo",frames=9,roi=[0,0,768,512])
    for name,data in (("analysis",dict(scenes=[site])),
                      ("phone",dict(scenes=[mobile])),("benchmark",dict(scenes=[site]))):
        (tmp_path/name).mkdir()
        (tmp_path/name/"summary.json").write_text(json.dumps(data),encoding="utf8")
    (tmp_path/"report.html").write_bytes(b"study")
    return report.Viewer(tmp_path)


def test_allowlist_includes_overlay_but_not_numerical_archives(viewer):
    assert viewer.request("/")[1]==b"study"
    assert "analysis/rover/E8H-epe.png" in viewer.files and "phone/demo/E9.png" in viewer.files
    assert {"analysis/rover/regions.png", "analysis/rover/change.png"} <= viewer.files
    for path in ("/decision.json","/manifest.json","/phone/summary.json","/phone/demo/E9.csv"):
        with pytest.raises(FileNotFoundError):
            viewer.request(path)


@pytest.mark.parametrize("scene,x,y,frames,tau",[
    ("rover",320,0,8,.625),("rover",0,192,8,.625),("rover",0,0,4,.625),
    ("rover",0,1,8,1.),("rover",16,32,8,np.nan),("demo",0,0,8,1.),
    ("demo",0,0,9,.625),("demo",0,512,9,1.),("invalid",0,0,9,1.),
])
def test_live_pixel_only_accepts_saved_images(viewer,scene,x,y,frames,tau):
    with pytest.raises(ValueError):
        viewer.pixel(scene,x,y,frames,tau)


@pytest.mark.parametrize("index,area,other", [(1,"near","subject"),(2,"subject","near")])
def test_only_preregistered_region_can_veto(index, area, other):
    b, m = evidence()
    s = b["scenes"][index]
    e = s["inputs"][0]["epe"]["E9"]
    e[other] = 5.
    assert review.verdict(b, m)["passed"]
    e[area] = np.nextafter(.75, 1.)
    decision = review.verdict(b, m)
    assert not decision["passed"] and decision["successful"] == 1
    assert not decision["scenes"][index]["tests"]["task_epe_vs_e8h_max"]["passed"]
    s["task"] = "small" if index == 1 else "boundary"
    with pytest.raises(ValueError):
        review.verdict(b, m)


def test_spatial_overlay_counts_signed_changes_and_excludes_occlusions(monkeypatch):
    actor = np.indices((16, 16))[1] < 5
    scene = dict(masks=dict(person=actor, moving_edge=actor), ref=0,
                 clean=np.full((1,16,16),.1,np.float32))
    seen = np.ones((16,16), np.int32)
    seen[0,0] = 0
    before = seen.astype(float)
    after = before.copy()
    after[0,:4] = [10, .5, 1.5, .51]
    maps = {"E8H":(before,seen), "E9":(after,seen.copy())}
    output = {}
    def capture(path, rgb, verify):
        output[path.name] = rgb
    monkeypatch.setattr(review.assess, "_png", capture)
    _, info = review._spatial(maps, scene, review.Path("."), False)
    assert info == dict(improved=1, degraded=1, support=255)
    assert output["change.png"][0,1].tolist() == [55,222,181]
    assert output["change.png"][0,2].tolist() == [255,99,65]
    maps["E9"][1][1,1] = 0
    with pytest.raises(ValueError):
        review._spatial(maps, scene, review.Path("."), False)


def test_real_agreement_excludes_reference_tested_frame_and_unreliable_voters():
    dims = (6,1,1,4)
    old = dict(flow=np.zeros((6,1,1,2)), valid=np.ones(dims,bool),
               consistency=np.ones(dims[:3]), values=np.zeros(dims))
    old["values"][:,0,0] = np.array([99.,20.,2.,4.,6.,77.])[:,None]
    old["consistency"][5] = 0.
    old["valid"][2,...,1] = False
    new = {k:v.copy() for k,v in old.items()}
    new["flow"][1,...,0] = .5
    new["values"][1] = 3.
    new["values"][2:] = 55.
    new["valid"][1,...,2] = False
    gs = dict(E8H=old,E9=new)
    results = {k: dict(weights=np.full(dims,1./6), z=np.ones(dims)) for k in gs}
    rec = dict(frame=1, changed_cells=1, peak_x=0, peak_y=0)
    a = consensus.assess(dict(ref=0),gs,results,rec)
    assert a["sites"] == 2
    assert a["methods"]["E8H"]["mean"] == 16.
    assert a["methods"]["E9"]["mean"] == 1.
    old["valid"][2] = False
    assert not consensus.assess(dict(ref=0),gs,results,rec)["methods"]
    with pytest.raises(ValueError):
        consensus.assess(dict(ref=1),gs,results,rec)
