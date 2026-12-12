"""Timing-protocol tests. No DNG, learned model, real scene, registration, or inference."""
from collections import Counter
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from learn import speed


@pytest.fixture
def experiment(monkeypatch, tmp_path):
    state = SimpleNamespace(now=0, draws=[], calls=[], phone_reads=0, out=tmp_path / "run",
                            model=tmp_path / "fake_model.json", archive=tmp_path / "archive")
    state.model.write_text("mock parameters", encoding="utf8")
    phone = "0127_20161107_171749_524"
    folder = state.archive / phone
    folder.mkdir(parents=True)
    state.projection = folder / "projection.npz"
    state.projection.write_bytes(b"mock archived projection")
    threads, opencl = cv2.getNumThreads(), cv2.ocl.useOpenCL()

    def projection(shape):
        state.calls.append([])
        return {"values": np.broadcast_to(np.uint8(len(state.calls)), shape)}

    def simulate(name, seed, a, b):
        state.draws.append((name, seed, a, b))
        return SimpleNamespace(ref=3)

    class Pipeline:
        def __init__(self, cap):
            assert cap.ref == 3

        def geometry(self, method):
            assert method == "E7"
            return projection((8,96,160,4))

    def phone_archive(path, spec, tau):
        assert path == folder and spec["id"] == phone and tau == 1.
        state.phone_reads += 1
        return {"ref":4}, projection((9,256,384,4)), {}

    def mock_call(g, ref, method, tau):
        assert tau == 1. and ref == (4 if len(state.calls) == 4 else 3)
        a, calls = g["values"], state.calls[-1]
        assert not a.flags.writeable
        calls.append((method, id(g)))
        trial = sum(name == method for name, _ in calls)
        # The first two calls are deliberately much slower than the recorded trials.
        base = {"E7":2, "R2":5, "E8":11}[method]
        state.now += 90_000_000 if trial <= 2 else base*1_000_000 + (trial-3)*100_000
        return dict(image=a[ref], neff=a[ref], fallback=a[ref], invalid=a[ref], weights=a, z=a)

    monkeypatch.setattr(speed, "perf_counter_ns", lambda: state.now)
    monkeypatch.setattr(speed.old_scenes, "make_holdout", lambda name: "validation/"+name)
    monkeypatch.setattr(speed.scenes, "make_holdout", lambda name: "holdout/"+name)
    monkeypatch.setattr(speed, "simulate", simulate)
    monkeypatch.setattr(speed, "Pipeline", Pipeline)
    monkeypatch.setattr(speed.real, "REAL", state.archive)
    monkeypatch.setattr(speed.real, "_inputs", phone_archive)
    monkeypatch.setattr(speed.e8, "MODEL", state.model)
    monkeypatch.setattr(speed.baseline, "fuse", mock_call)
    monkeypatch.setattr(speed.r2, "fuse", lambda g, ref, *, tau: mock_call(g,ref,"R2",tau))
    monkeypatch.setattr(speed.e8, "fuse", lambda g, ref, *, tau: mock_call(g,ref,"E8",tau))
    try:
        yield state
    finally:
        cv2.setNumThreads(threads)
        cv2.ocl.setUseOpenCL(opencl)


def test_round_robin_full_calls_and_recomputed_summary(experiment):
    s = experiment
    report = speed.run(s.out)
    assert report == speed.verify(s.out)
    assert report["hardware"]["threads"] == report["hardware"]["processes"] == 1
    assert report["hardware"]["opencl"] is False
    assert report["model_sha256"] == speed._sha(s.model)
    assert report["warmup"] == 2 and report["rounds"] == 9
    assert s.draws == [("validation/market",65000,.00075,.000008),
                       ("holdout/gondola",66000,.00045,.000004),
                       ("holdout/parade",67000,.00130,.000020)]
    assert len(s.calls) == 4 and s.phone_reads == 1
    assert len(speed.timing._read(s.out / "timings.csv")) == 108
    assert len({scene["projection_sha256"] for scene in report["scenes"]}) == 4
    for calls, scene in zip(s.calls, report["scenes"], strict=True):
        assert len({identity for _, identity in calls}) == 1
        ordered = [name for name, _ in calls]
        assert ordered[:6] == ["E7","R2","E8","R2","E8","E7"]
        assert len(ordered) == 33
        for pos in range(3):
            assert Counter(ordered[6+pos::3]) == {"E7":3,"R2":3,"E8":3}
        assert scene["methods"]["E8"] == pytest.approx(dict(median_ms=11.4, p90_ms=11.72))
        assert scene["e8_over_r2"] == pytest.approx(11.4/5.4)
        assert scene["e8_over_e7"] == pytest.approx(11.4/2.4)
    real = report["scenes"][-1]
    assert (real["kind"],real["width"],real["height"],real["frames"],real["ref"]) == (
        "real",768,512,9,4)


@pytest.mark.parametrize(("field","value","reason"), [
    ("method","E8","rotation"), ("position","3","rotation"),
    ("elapsed_ns","0","invalid"), ("elapsed_ns","2000001","digest"),
    ("projection_sha256","0"*64,"projection"), ("model_sha256","a"*64,"model"),
])
def test_verify_rejects_log_changes(experiment, field, value, reason):
    speed.run(experiment.out)
    path = experiment.out / "timings.csv"
    rows = speed.timing._read(path)
    rows[0][field] = value
    speed.write_csv(path, rows)
    with pytest.raises(ValueError, match=reason):
        speed.verify(experiment.out)


@pytest.mark.parametrize("change", ["model","projection","summary","missing"])
def test_verify_rejects_changes_to_inputs_or_report(experiment, change):
    report = speed.run(experiment.out)
    if change == "summary":
        report["scenes"][1]["e8_over_r2"] = 100.
        speed.write_json(experiment.out / "summary.json", report)
    elif change == "missing":
        path = experiment.out / "timings.csv"
        speed.write_csv(path, speed.timing._read(path)[1:])
    else:
        getattr(experiment, change).write_bytes(b"changed")
    with pytest.raises(ValueError):
        speed.verify(experiment.out)


def test_changed_model_interrupts_timing_before_export(experiment, monkeypatch):
    original = speed.e8.fuse

    def mutate(*args, **kwargs):
        experiment.model.write_bytes(b"new model")
        return original(*args, **kwargs)

    monkeypatch.setattr(speed.e8, "fuse", mutate)
    with pytest.raises(ValueError, match="changed model"):
        speed.run(experiment.out)
    assert not experiment.out.exists()
