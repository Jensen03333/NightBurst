import json
from html.parser import HTMLParser
import re
from pathlib import Path

import numpy as np
import pytest

from nightburst.metrics import matched_curves
from refine import benchmark, report


def test_conditions_are_the_predeclared_grid():
    cfg = json.loads(benchmark.CONFIG.read_text(encoding="utf8"))
    conditions = list(benchmark.conditions(cfg))
    assert len(conditions) == len(set(conditions)) == 53
    assert sum(tag=="E1" for tag,_,_ in conditions)==7
    assert all(t==1. for _,n,t in conditions if n in (2,4))
    assert all(("R1",8,t) in conditions and ("E7",8,t) in conditions for t in cfg["grid"])


def test_jackknife_uses_the_same_seed_in_both_methods():
    val=np.random.default_rng(42).normal(.02,.01,(7,6,4)).astype("f4")
    mask=np.ones((6,4),bool)
    d=dict(valid=mask,wall=mask,moving_dark=mask,motion=mask,moving_edge=mask,
           truth=np.full_like(mask,.03,dtype="f4"),E7=val,R1=val.copy())
    stats=benchmark._paired(d)
    assert all(k["delta"]==0 and k["se"]==0 for k in stats.values())
    d["R1"]=val*.5
    assert benchmark._paired(d)["dark_sigma"]["ratio"]==pytest.approx(.5)


def test_no_extrapolation_and_each_acceptance_limit():
    cfg=json.loads(benchmark.CONFIG.read_text(encoding="utf8"))
    a=dict(method="E7",count=8,tau=1.,motion_mae=.1,dark_sigma=.01,wall_sigma=.02,
           edge_px=1.,sign_contrast=.7,motion_neff=2.)
    b=dict(a,method="R1",dark_sigma=.0095)
    assert all(benchmark.checks([a,b],matched_curves([a,b],benchmark.PAIR),cfg["acceptance"]).values())
    for key,v in (("dark_sigma",.009501),("motion_mae",.11),("sign_contrast",.68),
                  ("edge_px",1.10001),("motion_neff",1.49),("wall_sigma",.03)):
        trial=[a,dict(b,**{key:v})]
        match=matched_curves(trial,benchmark.PAIR)
        assert not all(benchmark.checks(trial,match,cfg["acceptance"]).values())
        if key=="wall_sigma":
            assert match is None


@pytest.mark.parametrize("path", ["/../README.md","//example.org/report.html","/real/summary.json",
     "/%2e%2e/README.md","/benchmark/tram/evidence.npz","/manifest.json","/real/report.html.bak"])
def test_read_only_routes_are_restricted(tmp_path,path):
    with pytest.raises(FileNotFoundError):
        report.ReportServer(tmp_path).request(path)


def test_public_route_inventory_and_default_file(tmp_path):
    front=report.ReportServer(tmp_path)
    assert len(front.files)==2+8*10+4*(53+7+1)
    assert {f"benchmark/{scene}/truth.png" for scene in ("dev","flicker","tram","rain")} <= front.files
    (tmp_path/"report.html").write_bytes(b"test")
    assert front.request("/?scene=other")==("text/html; charset=utf-8",b"test")
    assert front.request("/report.html")[1]==b"test"


def test_embedded_json_and_markup():
    example={"note":"</script><script>alert(0)</script>"}
    html=report.render(example)
    assert 'data-mode="truth"' in html and 'data-mode="bias"' in html
    assert "__SCRIPT__" not in html and "</script><script>alert(0)" not in html
    data=re.search(r'<script type="application/json" id="data">(.*?)</script>',html)[1]
    assert json.loads(data)==example
    class IdCheck(HTMLParser):
        def __init__(self):
            super().__init__()
            self.ids=[]
        def handle_starttag(self,tag,attrs):
            attr=dict(attrs)
            if "id" in attr:
                self.ids.append(attr["id"])
            if tag in ("script","link","img"):
                assert not attr.get("src","").startswith("http")
    parser=IdCheck()
    parser.feed(html)
    assert len(parser.ids)==len(set(parser.ids))
    assert all(k in parser.ids for k in ("photos","frame","causal","geometry","curve","zoom"))
    assert re.fullmatch("[a-f0-9]{64}",report.signature())
