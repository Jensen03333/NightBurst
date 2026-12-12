from html.parser import HTMLParser
import json
from pathlib import Path
import re

import numpy as np
import pytest

from contour import benchmark as bench, report
from contour.statistics import checks, paired, summarize


def records():
    r = dict(edge_sigma=1.,edge_mae=1.,motion_mae=1.,wall_sigma=1.,dark_sigma=1.,
             edge_px=1.,sign_contrast=1.,motion_neff=2.)
    return [dict(r,method="E7"),dict(r,method="R1"),dict(r,method="R2",edge_sigma=.95)]


@pytest.mark.parametrize("field,bad,rule",[
    ("edge_sigma",.95001,"edge_sigma"),("edge_mae",1.15001,"edge_mae"),
    ("motion_mae",1.10001,"motion_mae"),("motion_mae",1.00001,"motion_vs_e7"),
    ("wall_sigma",1.05001,"wall_sigma"),("dark_sigma",1.03001,"dark_sigma"),
    ("edge_px",1.10001,"edge_px"),("sign_contrast",.97999,"sign_contrast"),
    ("motion_neff",1.499,"motion_neff"),("speed",1.999,"fusion_speed")])
def test_gate_boundaries(field,bad,rule):
    rows = records()
    cfg = bench.config()["acceptance"]
    assert len(checks(rows,2.,cfg)) == 10 and all(checks(rows,2.,cfg).values())
    rows[-1][field] = bad
    assert not checks(rows,bad if field=="speed" else 2.,cfg)[rule]


def test_errors_and_paired_deletions_use_the_scene_as_the_unit():
    a = np.arange(1.,8.)[:,None,None] * np.ones((7,4,5))
    area = np.ones(a.shape[1:],bool)
    d = {k:area for k in ("valid",*bench.REGIONS)}
    d["truth"] = np.zeros_like(area,float)
    d["outputs"] = np.array((.5*a,a))
    contrast = paired(d,["R2","R1"])
    for key,stats in contrast.items():
        assert stats["ratio"]==pytest.approx(.5)
        assert stats["ratio_se"]==pytest.approx(0.)
        assert stats["delta"]<0. and stats["delta_se"]>0.
    d["outputs"][0] = a
    assert all(abs(s["delta"])<1e-13 and s["delta_se"]==0. for s in paired(d,["R2","R1"]).values())
    d["outputs"] = d["outputs"][:,:2]
    with pytest.raises(ValueError):
        paired(d,["R2","R1"])


def test_one_site_is_one_observation_even_when_values_average_to_truth():
    cfg = bench.config()
    shape = (12,18)
    truth = np.full(shape,.025,dtype="f4")
    truth[:,9:] = .28
    output = np.stack([truth+.02,truth-.02,truth+.02,truth-.02])
    d = {k:np.ones(shape,bool) for k in (*bench.REGIONS,"valid")}
    d.update(truth=truth,outputs=output[None],neff=np.ones_like(output[None]),
             ref_weight=np.ones_like(output[None]),fallback=np.ones_like(output[None],bool))
    r = summarize(d,"demo",cfg["methods"][0],0)
    assert r["motion_mae"]<1.e-7 and r["edge_sigma"]==pytest.approx(.02*np.sqrt(4/3),rel=1e-5)
    assert r["fallback_rate"]==1. and r["edge_ref_weight"]==1.


def joined():
    cfg = bench.config()
    b = dict(config=cfg,scenes=[dict(s,rows=records(),inputs=[dict(projection_sha256=s["name"])])
                                for s in cfg["scenes"]])
    t = dict(scenes=[dict(s,kind="synthetic",projection_sha256=s["name"],r1_over_r2=2.) for s in cfg["scenes"]])
    return b,t


def test_only_holdouts_decide_and_speed_cannot_be_substituted():
    b,t = joined()
    t["scenes"][0]["r1_over_r2"]=1.2
    assert report._joined(b,t)["passed"]
    t["scenes"][3]["r1_over_r2"]=1.2
    assert not report._joined(b,t)["passed"]
    assert report._joined(b,t)["successful"]==1
    t["scenes"][3]["projection_sha256"]="unmatched"
    with pytest.raises(ValueError,match="mismatch"):
        report._joined(b,t)


@pytest.fixture
def viewer(tmp_path):
    for name,entries in (("phone",[]),("benchmark",[{"name":"ferry"}])):
        path = tmp_path/name
        path.mkdir()
        (path/"summary.json").write_text(json.dumps(dict(scenes=entries)),encoding="utf8")
    (tmp_path/"report.html").write_text("hello",encoding="utf8")
    return report.Viewer(tmp_path)


def test_local_route_inventory_and_default(viewer):
    assert len(viewer.files)==129
    assert viewer.request("/")==("text/html; charset=utf-8",b"hello")
    assert viewer.request("/report.html?x=1")==viewer.request("/")
    assert "benchmark/ferry/truth.png" in viewer.files
    assert not any(k.endswith((".json",".py",".npz",".csv")) for k in viewer.files)


@pytest.mark.parametrize("path",["../README.md","/%2e%2e/README.md","//server/report.html",
        "/benchmark/market/evidence.npz","/decision.json","/phone/summary.json","/manifest.json",
        "/report.html.bak","/pixel/../report.html","///report.html"])
def test_viewer_does_not_serve_project_files(viewer,path):
    with pytest.raises(FileNotFoundError):
        viewer.request(path)


@pytest.mark.parametrize("args",["x=1&y=2","scene=rain&x=1&y=2","scene=ferry&x=-1&y=2",
    "scene=ferry&x=1.2&y=1","scene=ferry&x=0&y=192","scene=ferry&x=320&y=0",
    "scene=..&x=0&y=0","scene=ferry&x=1&y=2&x=3","scene=ferry&x=3&y=inf","scene=ferry&x=0&y="])
def test_invalid_probe_inputs_are_rejected_before_cache_fill(viewer,args):
    with pytest.raises(ValueError):
        viewer.request("/pixel?"+args)
    assert viewer.cache is None


def test_valid_click_returns_only_site_data(viewer,monkeypatch):
    monkeypatch.setattr(viewer,"pixel",lambda name,x,y:dict(point=[x,y],scene=name))
    mime,body = viewer.request("/pixel?scene=ferry&x=319&y=191")
    assert mime=="application/json; charset=utf-8"
    assert json.loads(body)=={"point":[319,191],"scene":"ferry"}


def test_html_embeds_one_json_payload_and_escapes_inline_data():
    data = {"title":"</script><script>alert(1)</script>"}
    html = report.render(data)
    raw = re.search(r'<script id="data" type="application/json">(.*?)</script>',html)[1]
    assert json.loads(raw)==data and "<" not in raw
    class Inventory(HTMLParser):
        def __init__(self):
            super().__init__()
            self.ids=[]
        def handle_starttag(self,tag,attrs):
            args=dict(attrs)
            if "id" in args:
                self.ids.append(args["id"])
            if tag in ("img","script"):
                assert not args.get("src","").startswith("http")
    parser = Inventory()
    parser.feed(html)
    assert len(parser.ids)==len(set(parser.ids))
    assert {"cards","photos","profile","stages","weights","controls"}<=set(parser.ids)
    for key in re.findall(r'\$\("([A-Za-z]+)"\)',(Path(report.HERE)/"lab.js").read_text(encoding="utf8")):
        assert key in parser.ids
