"""Protocol-only checks with synthetic byte buffers, stubbed DNG, model and clock."""
import hashlib
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from learn import endtoend as app


@pytest.fixture()
def fake(monkeypatch, tmp_path):
    cfg = app.frozen_config()
    spec = cfg["scenes"][0]
    sid = spec["id"]
    model = tmp_path / "placeholder.json"
    model.write_bytes(b"placeholder parameters")
    phone, speed = tmp_path / "phone", tmp_path / "speed"
    (phone / sid).mkdir(parents=True)
    speed.mkdir()
    state = SimpleNamespace(now=0, reads=0, events=[], mode=None, out=tmp_path/"end",
                            png=phone/sid/"E8.png", model=model)
    shape = (9,256,384,4)
    geom = {"values":np.broadcast_to(np.uint8(9),shape)}
    image = np.zeros(shape[1:],np.float32)
    rgb = np.zeros((512,768,3),np.uint8)
    state.png.write_bytes(app.png(rgb))
    sources = {"nightburst":"snapshot","configs/learn.json":"config","real_projection":"archive"}
    meta = dict(name=sid,kind="real",width=768,height=512,frames=9,ref=4,
                projection_sha256=app.timing._projection_hash(geom))
    bench = dict(tau=1.,scenes=[meta],model_sha256=app._sha(model),sources_sha256=sources)
    app.write_json(speed/"summary.json",bench)
    scene = dict(id=sid,roi=spec["roi"],frames=9,ref=4,source_files={"projection.npz":"archive"},
                 result_sha256={"E8":{"image":hashlib.sha256(image).hexdigest()}})
    report = dict(tau=1.,scenes=[scene],model_sha256=app._sha(model),source_sha256="snapshot",
                  config_sha256=app.fingerprint(),learn_config_sha256="config")
    app.write_json(phone/"summary.json",report)

    def step(label, ms):
        state.now += ms*1_000_000
        state.events.append(label)

    def render(raw):
        assert raw.shape == shape[1:]
        step("isp",5)
        return rgb + 1 if state.mode == "png" else rgb

    def load(s):
        assert s == spec
        step("DNG",[10,20,31][state.reads])
        state.reads += 1
        roi = [0,0,768,512] if state.mode == "roi" else spec["roi"]
        return SimpleNamespace(ref=4,dn=np.broadcast_to(np.uint8(0),(9,512,768)),render=render,
                               metadata=dict(display_roi=roi,burst_folder=sid))

    class Pipeline:
        def __init__(self, capture):
            step("new",0)
            assert capture.ref == 4

        @property
        def inputs(self):
            step("calibration",2)

        @property
        def saturated(self):
            step("saturated",1)

        def geometry(self, method):
            assert method == "E7"
            step("local",4)
            value = 8 if state.mode == "projection" else 9
            return {"values":np.broadcast_to(np.uint8(value),shape)}

    def fuse(g, ref, *, tau):
        assert ref == 4 and tau == 1.
        step("E8",[7,10,1][state.reads-1])
        if state.mode == "model":
            model.write_bytes(b"changed model")
        return dict(image=image+1 if state.mode == "linear" else image,neff=image,invalid=image,
                    fallback=image,weights=g["values"],z=g["values"])

    threads, opencl = cv2.getNumThreads(), cv2.ocl.useOpenCL()
    monkeypatch.setattr(app, "load_scene", load)
    monkeypatch.setattr(app, "Pipeline", Pipeline)
    monkeypatch.setattr(app, "perf_counter_ns", lambda:state.now)
    monkeypatch.setattr(app, "PHONE", phone)
    monkeypatch.setattr(app.speed, "DEFAULT", speed)
    monkeypatch.setattr(app.speed, "verify", lambda:bench)
    monkeypatch.setattr(app.fusion, "MODEL", model)
    monkeypatch.setattr(app.fusion, "fuse", fuse)
    try:
        yield state
    finally:
        cv2.setNumThreads(threads)
        cv2.ocl.setUseOpenCL(opencl)


def test_three_independent_dng_passes_and_stats(fake):
    report = app.run(fake.out)
    assert report == app.verify(fake.out)
    assert report["hardware"]["opencl"] is False
    assert report["hardware"]["threads"] == 1
    assert fake.reads == report["rounds"] == 3
    assert fake.events == ["DNG","new","calibration","saturated","local","E8","isp"]*3
    assert report["median_ms"] == dict(decode=20,calibration=3,local=4,fusion_E8=7,isp=5,total=42)
    assert report["p90_ms"]["total"] == pytest.approx(43.6)
    assert report["model_sha256"] == app._sha(fake.model)
    assert report["png_sha256"] == app._sha(fake.png)
    rows = app.timing._read(fake.out/"full.csv")
    assert [int(row["total_ns"]) for row in rows] == [29_000_000,42_000_000,44_000_000]
    assert all(row[k] == report[k] for row in rows for k in app.DIGESTS)


@pytest.mark.parametrize(("mode","reason"), [("projection","projection hash"), ("png","byte"),
                                             ("linear","linear E8"), ("model","model changed"),
                                             ("roi","decoded burst")])
def test_mismatch_aborts_before_export(fake, mode, reason):
    fake.mode = mode
    with pytest.raises(ValueError, match=reason):
        app.run(fake.out)
    assert not fake.out.exists() and fake.reads == 1


@pytest.mark.parametrize(("change","reason"), [("round","order"),("decode_ns","stage sum"),
                                               ("projection_sha256","trial digest"),("png","trial digest"),
                                               ("model","model or tau"),("summary","summary"),
                                               ("missing","trial count")])
def test_verify_rejects_changed_artifacts_without_redecoding(fake, change, reason):
    report = app.run(fake.out)
    path = fake.out/"full.csv"
    if change in ("model","png"):
        getattr(fake,change).write_bytes(b"replacement")
    elif change == "summary":
        report["median_ms"]["total"] += 1
        app.write_json(fake.out/"summary.json",report)
    else:
        rows = app.timing._read(path)
        if change == "missing":
            rows.pop()
        else:
            rows[0][change] = "2"
        app.write_csv(path,rows)
    with pytest.raises(ValueError, match=reason):
        app.verify(fake.out)
    assert fake.reads == 3
