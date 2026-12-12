"""Exercise the complete timing protocol with a fake clock, camera, pipeline and fusers."""
import json
import sys
from collections import Counter
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from contour import speed
from nightburst import fusion as baseline
from refine import fusion as previous


@pytest.fixture()
def measured(tmp_path, monkeypatch):
    now = 0
    camera_reads = []
    projections = []
    seeds = []
    stages = []
    original_threads, original_opencl = cv2.getNumThreads(), cv2.ocl.useOpenCL()

    def advance(ms):
        nonlocal now
        now += int(ms * 1_000_000)

    def render(image):
        assert image.shape == (256, 384, 4)
        advance(5)
        stages.append("isp")
        return np.empty((512, 768, 3), np.uint8)

    def capture(shape, ref):
        return SimpleNamespace(dn=np.broadcast_to(np.uint8(0), shape), ref=ref, render=render)

    def mock_load(spec):
        camera_reads.append(spec["id"])
        advance(10)
        stages.append("decode")
        return capture((9, 512, 768), 4)

    def mock_synthetic(setting):
        seeds.append((setting["name"], setting["seed"]))
        return capture((8, 192, 320), 3)

    class MockPipeline:
        def __init__(self, cap):
            self.cap = cap

        @property
        def inputs(self):
            advance(2)
            stages.append("calibrate")

        @property
        def saturated(self):
            advance(1)
            stages.append("saturated")

        def geometry(self, method):
            assert method == "E7"
            advance(4)
            stages.append("local")
            n, h, w = self.cap.dn.shape
            projections.append([])
            return {"values": np.full((n, h//2, w//2, 4), n, np.uint8)}

    def mock_fuse(geom, ref, method, tau):
        a = geom["values"]
        assert tau == 1. and ref == (3 if len(a) == 8 else 4)
        calls = projections[-1]
        calls.append((method, id(geom)))
        iteration = sum(m == method for m, _ in calls)
        if len(projections) > 5:
            assert method == "R2"
            stages.append("R2")
            advance(2)
        else:
            assert not a.flags.writeable
            # Discard two very slow warmups. Vary measured durations to check linear P90.
            base = {"E7": 1, "R1": 6, "R2": 2}[method]
            advance(100 if iteration <= 2 else base + (iteration-3) / 10)
        return dict(image=a[ref], neff=a[ref], invalid=a[ref], fallback=a[ref], weights=a, z=a)

    def mock_r2(geom, ref, *, tau):
        return mock_fuse(geom, ref, "R2", tau)

    monkeypatch.setattr(speed, "Pipeline", MockPipeline)
    monkeypatch.setattr(speed, "load_scene", mock_load)
    monkeypatch.setattr(speed, "_synthetic", mock_synthetic)
    monkeypatch.setattr(speed, "perf_counter_ns", lambda: now)
    monkeypatch.setattr(speed, "_sources", lambda: {"mock": "only"})
    monkeypatch.setattr(baseline, "fuse", mock_fuse)
    monkeypatch.setattr(previous, "fuse", mock_fuse)
    monkeypatch.setitem(sys.modules, "contour.fusion", SimpleNamespace(fuse=mock_r2))
    try:
        report = speed.run(tmp_path)
        yield SimpleNamespace(report=report, out=tmp_path, projections=projections,
                              stages=stages, seeds=seeds, camera_reads=camera_reads)
    finally:
        cv2.setNumThreads(original_threads)
        cv2.ocl.setUseOpenCL(original_opencl)


def test_complete_timing_and_verification_are_separate(measured):
    m = measured
    assert m.seeds == [("tram", 44000), ("rain", 45000), ("ferry", 53000), ("market", 54000)]
    assert m.report == speed.verify(m.out)
    assert m.report == json.loads((m.out / "summary.json").read_text(encoding="utf8"))
    assert m.report["hardware"]["threads"] == 1
    assert m.report["hardware"]["opencl"] is False
    assert m.report["hardware"]["cpu"]
    assert len(m.projections) == 8
    assert m.camera_reads == ["0127_20161107_171749_524"] * 4
    assert m.stages == ["local"]*4 + ["decode", "local"] + [
        "decode", "calibrate", "saturated", "local", "R2", "isp"] * 3
    assert len(speed._read(m.out / "timings.csv")) == 225
    assert len(speed._read(m.out / "full.csv")) == 3
    for calls in m.projections[:5]:
        assert len({id_ for _, id_ in calls}) == 1
        methods = [method for method, _ in calls]
        assert methods[:6] == ["E7", "R1", "R2", "R1", "R2", "E7"]
        assert len(methods) == 51
        for pos in range(3):
            assert Counter(methods[6+pos::3]) == {"E7": 5, "R1": 5, "R2": 5}
    for s in m.report["scenes"]:
        assert s["methods"]["R1"] == pytest.approx({"median_ms": 6.7, "p90_ms": 7.26})
        assert s["methods"]["R2"]["median_ms"] == pytest.approx(2.7)
        assert s["r1_over_r2"] == pytest.approx(6.7/2.7)
    phone = m.report["scenes"][-1]
    assert [phone[k] for k in ("width", "height", "frames", "ref")] == [768, 512, 9, 4]
    assert m.report["full"]["median_ms"] == dict(decode=10, calibration=3, local=4,
                                                fusion_R2=2, isp=5, total=24)


@pytest.mark.parametrize("file,key,changed,expected", [
    ("timings.csv", "position", "2", "rotation"),
    ("timings.csv", "projection_sha256", "a"*64, "projection"),
    ("timings.csv", "elapsed_ns", "0", "invalid"),
    ("timings.csv", "elapsed_ns", "1000001", "digest"),  # robust statistics alone miss this
    ("full.csv", "total_ns", "25000000", "stage sum"),
    ("full.csv", "projection_sha256", "0"*64, "projection"),
    ("full.csv", "isp_ns", "-1", "invalid"),
])
def test_rejects_corrupt_raw_records(measured, file, key, changed, expected):
    path = measured.out / file
    rows = speed._read(path)
    rows[0][key] = changed
    speed.write_csv(path, rows)
    with pytest.raises(ValueError, match=expected):
        speed.verify(measured.out)


def test_rejects_incomplete_round_and_invented_result(measured):
    path = measured.out / "summary.json"
    measured.report["scenes"][0]["r1_over_r2"] = 987.
    speed.write_json(path, measured.report)
    with pytest.raises(ValueError, match="summary"):
        speed.verify(measured.out)
    path = measured.out / "timings.csv"
    speed.write_csv(path, speed._read(path)[:-1])
    with pytest.raises(ValueError, match="sample count"):
        speed.verify(measured.out)


def test_refuses_partial_output():
    shape = (8, 2, 3, 4)
    patch = np.empty(shape[1:])
    incomplete = dict(image=patch, invalid=patch, neff=patch, fallback=patch, weights=patch)
    with pytest.raises(ValueError, match="weights"):
        speed._validate(incomplete, shape)
    incomplete["weights"] = np.empty(shape)
    with pytest.raises(ValueError, match="incomplete z"):
        speed._validate(incomplete, shape)
