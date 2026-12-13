"""Test the serial timing protocol with stub DNG, projection, gate, ISP, PNG and clock."""
import hashlib
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from boundary import speed as app


@pytest.fixture()
def rig(tmp_path,monkeypatch):
    spec = app.frozen_config()["scenes"][0]
    name = spec["id"]
    phone = tmp_path / "phone"
    (phone/name).mkdir(parents=True)
    s = SimpleNamespace(out=tmp_path/"timing", events=[], calls=[], now=0, reads=0, fault=None)
    identities = {k:hashlib.sha256(k.encode()).hexdigest() for k in app.IDENTITIES}
    shape = (9,256,384,4)
    dn = np.zeros((9,512,768),np.uint8)
    arrays = np.zeros(shape,np.uint8)
    planes = np.zeros(shape[1:],np.uint8)
    rgb = np.zeros((512,768,3),np.uint8)
    scene = dict(id=name,roi=spec["roi"],frames=9,ref=4,display_gain=spec["display_gain"],
                 local_frames=1,layered_frames=1,dn_sha256=app._digest(dn),projection_sha256={},result_sha256={},z_sha256={})
    images, projections, outputs, pngs = {}, {}, {}, {}
    for j,method in enumerate(app.METHODS,1):
        images[method] = planes+j
        projections[method] = dict(values=arrays,tag=np.array([j]))
        if method == "E9":
            local = np.arange(9) == 1
            projections[method].update(local=local, layered=local.copy())
        outputs[method] = dict(image=images[method],weights=arrays,invalid=planes,fallback=planes,
                               neff=planes,z=arrays)
        scene["projection_sha256"][method] = app.timing._projection_hash(projections[method])
        scene["result_sha256"][method] = {k:app._digest(outputs[method][k]) for k in app.FIELDS}
        scene["z_sha256"][method] = app._digest(arrays)
        pngs[method] = ("encoded "+method).encode()
        (phone/name/(method+".png")).write_bytes(pngs[method])
    app.write_json(phone/"summary.json",dict(tau=1.,scenes=[scene],**identities))

    def tick(label,ms):
        s.events.append(label)
        s.now += ms*1_000_000

    def render(image):
        assert np.shares_memory(image,images[s.calls[-1]]) or s.fault == "image"
        tick("isp",2)
        return rgb

    def encode(image):
        assert image is rgb
        tick("png",1 if s.calls[-1] == "E8H" else 3)
        return b"wrong" if s.fault == "png" else pngs[s.calls[-1]]

    def load(setting):
        assert setting == spec
        tick("DNG",[100,100,10,11,12,13,14,15][s.reads])
        s.reads += 1
        return SimpleNamespace(dn=dn+1 if s.fault == "dn" else dn,ref=4,render=render,
                               metadata=dict(display_roi=spec["roi"],burst_folder=name))

    class MockPipeline:
        def __init__(self,cap):
            assert cap.ref == 4
            self.used = False
            tick("new",0)

        @property
        def inputs(self):
            tick("calibrate",2)

        @property
        def saturated(self):
            tick("saturated",1)

    def prior_project(pipe):
        assert not pipe.used
        pipe.used = True
        tick("old",4)
        return projections["E8H"]

    def project(pipe):
        assert not pipe.used
        pipe.used = True
        tick("new-projection",7)
        geom = projections["E9"]
        if s.fault == "counter":
            return dict(geom,local=np.zeros(9,bool))
        return dict(geom,other=np.array([0])) if s.fault == "projection" else geom

    def fuse(geom,ref,*,tau):
        assert ref == 4 and tau == 1.
        method = app.METHODS[int(geom["tag"][0])-1]
        s.calls.append(method)
        tick("same-gate",5)
        result = dict(outputs[method])
        if s.fault in (*app.FIELDS,"z"):
            result[s.fault] = result[s.fault]+1
        if s.fault == "changed":
            identities["model_sha256"] = "0"*64
        return result

    monkeypatch.setattr(app,"PHONE",phone)
    monkeypatch.setattr(app.phone,"_sources",lambda:dict(identities))
    monkeypatch.setattr(app,"load_scene",load)
    monkeypatch.setattr(app,"Pipeline",MockPipeline)
    monkeypatch.setattr(app.baseline,"project",prior_project)
    monkeypatch.setattr(app.geometry,"project",project)
    monkeypatch.setattr(app.fusion,"fuse",fuse)
    monkeypatch.setattr(app,"png",encode)
    monkeypatch.setattr(app,"perf_counter_ns",lambda:s.now)
    threads,opencl = cv2.getNumThreads(),cv2.ocl.useOpenCL()
    try:
        yield s
    finally:
        cv2.setNumThreads(threads)
        cv2.ocl.setUseOpenCL(opencl)


def test_fresh_dng_and_complete_alternating_runs(rig):
    s = rig
    summary = app.run(s.out)
    assert app.verify(s.out) == summary
    assert summary["local_frames"] == summary["layered_frames"] == 1
    assert summary["rounds"] == 3 and summary["warmup"] == 1
    assert summary["hardware"]["threads"] == summary["hardware"]["processes"] == 1
    assert summary["hardware"]["opencl"] is False
    assert s.calls == ["E9","E8H","E8H","E9","E9","E8H","E8H","E9"]
    assert s.reads == 8
    for i,method in enumerate(s.calls):
        projection = "old" if method == "E8H" else "new-projection"
        assert s.events[8*i:8*i+8] == [
            "DNG","new","calibrate","saturated",projection,"same-gate","isp","png"]
    rows = app.timing._read(s.out/"full.csv")
    assert [r["method"] for r in rows] == s.calls[2:]
    assert [int(r["total_ns"])//1_000_000 for r in rows] == [25,31,32,28,29,35]
    old,new = (summary["methods"][m] for m in app.METHODS)
    assert old["median_ms"] == dict(decode=13,calibration=3,local=4,fusion=5,isp=2,png=1,total=28)
    assert new["median_ms"] == dict(decode=12,calibration=3,local=7,fusion=5,isp=2,png=3,total=32)
    assert new["p90_ms"]["total"] == pytest.approx(34.4)
    assert summary["e9_over_e8h"] == pytest.approx(32/28)


@pytest.mark.parametrize(("fault","reason"), [
    ("counter","motion counters"), ("invalid","invalid_sha256"), ("fallback","fallback_sha256"),
    ("dn","decoded DN"), ("projection","projection_sha256"), ("png","byte comparison"),
    ("image","image_sha256"), ("weights","weights_sha256"), ("z","z_sha256"),
    ("neff","neff_sha256"), ("changed","sources changed")])
def test_checks_warmup_and_measurements_before_export(rig,fault,reason):
    rig.fault = fault
    with pytest.raises(ValueError,match=reason):
        app.run(rig.out)
    assert rig.reads == (8 if fault == "changed" else 1)
    assert not rig.out.exists()


def test_verify_rejects_partial_or_modified_records_without_inference(rig):
    summary = app.run(rig.out)
    path = rig.out/"full.csv"
    rows = app.timing._read(path)
    for key,value,reason in [
        ("position","2","rotation"),("method","E9","rotation"),("dn_sha256","x","digest"),
        ("png_sha256","x","digest"),("projection_sha256","x","digest"),("total_ns","7","sum"),
        ("png_ns","0","invalid")]:
        app.write_csv(path,[dict(rows[0],**{key:value}),*rows[1:]])
        with pytest.raises(ValueError,match=reason):
            app.verify(rig.out)
    app.write_csv(path,rows[:-1])
    with pytest.raises(ValueError,match="trial count"):
        app.verify(rig.out)
    app.write_csv(path,rows)
    summary["e9_over_e8h"] = .001
    app.write_json(rig.out/"summary.json",summary)
    with pytest.raises(ValueError,match="summary"):
        app.verify(rig.out)
    assert rig.reads == 8


def test_refuses_previous_archives_before_reading(rig):
    for destination in (app.PHONE, app.PHONE.parent, app.PHONE/"candidate", app.phone.PREVIOUS):
        with pytest.raises(ValueError, match="separate"):
            app.run(destination)
    assert not rig.reads


def test_verify_rejects_modified_source_png_without_a_new_trial(rig):
    data = app.run(rig.out)
    (app.PHONE/data["name"]/"E8H.png").write_bytes(b"modified")
    with pytest.raises(ValueError, match="trial digest"):
        app.verify(rig.out)
    assert rig.reads == 8
