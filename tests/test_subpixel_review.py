"""Stage eight acceptance must use the preregistered geometry and image comparisons."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from subpixel import benchmark, motion, review, report


def evidence():
    cfg = benchmark.config()
    primary, direct = dict(config=cfg, scenes=[]), dict(scenes=[])
    for spec in cfg["eval_scenes"]:
        ref = dict(method="R2", wall_sigma=1., motion_mae=1., edge_mae=1.,
                   edge_sigma=1., dark_sigma=1., edge_px=0., sign_contrast=1.)
        old = dict(ref, method="E8G")
        new = dict(ref, method="E8H", motion_neff=1.5, edge_px=.1, sign_contrast=.98,
                   edge_sigma=.99, edge_mae=1.05)
        epe = dict(E8G=dict(moving=1., subject=1., static=0.),
                   FLOW=dict(moving=.95, subject=1., static=.1))
        primary["scenes"].append(dict(spec, inputs=[dict(epe=epe)], rows=[ref, old, new],
                                     collapse=dict(motion_ref_ge_95_rate=.4)))
        direct["scenes"].append(dict(name=spec["name"], ratio=.97))
    return primary, direct


def test_development_failure_does_not_vote():
    b, m = evidence()
    m["scenes"][0]["ratio"] = None
    d = review.verdict(b, m)
    assert d["passed"] and d["successful"] == d["holdouts"] == 2
    assert [s["successes"] for s in d["scenes"]] == [13, 14, 14]
    assert set(d["scenes"][2]["tests"]) == set(b["config"]["acceptance"])


@pytest.mark.parametrize("key", ["moving_epe_ratio_max", "static_epe_growth_max_px",
                                 "edge_sigma_vs_e8g_max", "edge_bias_vs_e8g_max",
                                 "matched_edge_bias_ratio_max", "motion_neff_min"])
def test_each_exact_gate_can_veto_deployment(key):
    b, m = evidence()
    s = b["scenes"][2]
    g = s["inputs"][0]["epe"]["FLOW"]
    if key == "moving_epe_ratio_max":
        g["moving"] = np.nextafter(.95, 1.)
    elif key == "static_epe_growth_max_px":
        g["static"] = np.nextafter(.1, 1.)
    elif key == "edge_sigma_vs_e8g_max":
        s["rows"][-1]["edge_sigma"] = .9900001
    elif key == "edge_bias_vs_e8g_max":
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


def test_interleaved_sites_use_correct_physical_flow():
    cap = SimpleNamespace(cfa="GBRG", origin=(1, 1), ref=0)
    top = np.indices((6, 6))[0] < 3
    g = dict(flow=np.zeros((2, 3, 3, 2), np.float32))
    g["flow"][1, ..., 0] = [0, 4, 8]
    scene = dict(visible=np.ones((2, 6, 6), bool), flow=np.zeros((2, 6, 6, 2), np.float32),
                 masks=dict(person=top, moving_edge=top, mixed=np.zeros_like(top)))
    _, distance, _ = next(motion.samples(scene, g, cap))
    assert distance[2].tolist() == [0., 1., 3., 5., 7., 8.]
    g["layered"] = [False, True]
    _, distance, _ = next(motion.samples(scene, g, cap))
    assert distance[2].tolist() == [0., 0., 4., 4., 8., 8.]


def test_directional_partition_with_common_mask():
    actor = np.indices((14, 14))[1] < 7
    scene = dict(masks=dict(person=actor))
    kept = np.ones_like(actor)
    kept[:, 10] = False
    data = dict(moving_edge=np.ones_like(actor), valid=kept, truth=actor.astype(float),
                outputs=np.stack([np.stack([actor]*3)]*4))
    result = review.orientations(scene, data, {m:i for i,m in enumerate(benchmark.VARIANTS)})
    assert "vertical" in result and "horizontal" not in result
    assert sum(q["pixels"] for q in result.values()) == kept.sum()
    assert result["vertical"]["methods"]["FLOW"] == dict(bias=0., sigma=0.)


def test_saved_settings_exclude_unmatched_geometry():
    s = dict(curve=[dict(method=k, count=n) for k, n, _ in benchmark.conditions(benchmark.config())])
    widths = dict(R2=.625, E8G=.64, E8H=.615)
    m = dict(methods={k:dict(search=dict(tau=v)) for k,v in widths.items()})
    items = review.settings(s, m)
    assert [a["count"] for a in items] == [2, 4, 8, 8]
    assert items[0]["indices"] == dict(E0=0, R2=1, E8G=4, FLOW=7, CUBIC=10, E8H=13)
    assert items[-1] == dict(count=8, tau=.625, widths=widths, indices=dict(R2=16, E8G=17, E8H=18))
    m["methods"]["E8H"]["search"]["tau"] = None
    assert review.settings(s, m) == items[:3]


def test_presentation_data_is_escaped_and_finite():
    raw = {"label":"</script><em>label</em>"}
    page = report.render(raw)
    assert "<em>label" not in page and "NightBurst · E8.3" in page
    assert "08 <span>/</span> E8.3" in page and "<script src=" not in page
    assert json.loads(page.split('type="application/json">',1)[1].split("</script>",1)[0])==raw
    with pytest.raises(ValueError):
        report.render({"v":np.inf})


@pytest.fixture
def viewer(tmp_path):
    site = dict(name="umbrella",inspections=[dict(count=8,tau=.625),dict(count=4,tau=1.)],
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
    assert "analysis/umbrella/E8H-epe.png" in viewer.files and "phone/demo/E8G.png" in viewer.files
    for path in ("/decision.json","/manifest.json","/phone/summary.json","/phone/demo/E8G.csv"):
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


def test_viewer_caches_one_setting_and_keeps_separate_projections(viewer, monkeypatch):
    calls = []
    def prepare(name, count, tau):
        calls.append((name, count, tau))
        return calls[-1], (None, {"E8G": 1, "E8H": 2}, None)
    def inspect(points, meta, gs, results):
        return {k: {"picked": dict(geometry=v, x=points["picked"][0])} for k, v in gs.items()}
    monkeypatch.setattr(viewer, "_prepare", prepare)
    monkeypatch.setattr(review, "probes", inspect)
    for x, count, tau in ((3, 8, .625), (10, 8, .625), (12, 4, 1.), (1, 8, .625)):
        path = f"/pixel?scene=umbrella&count={count}&tau={tau}&x={x}&y=2"
        assert json.loads(viewer.request(path)[1]) == dict(E8G=dict(geometry=1,x=x), E8H=dict(geometry=2,x=x))
    assert calls == [("umbrella", 8, .625), ("umbrella", 4, 1.), ("umbrella", 8, .625)]
