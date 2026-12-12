"""Controlled clock and tiny archives. No real DNG, model, scene or timed algorithm."""
from collections import Counter
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from nightburst.sensor import unpack
from steady import speed as s


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    original = cv2.getNumThreads(), cv2.ocl.useOpenCL()
    state = SimpleNamespace(out=tmp_path/"run", now=0, calls=[], loads=0, geom={}, phase=None, bad=None)
    cfg = s._read(s.CONFIG)
    cfg.update(size=[16, 12], eval_scenes=[dict(name=k, title=k, role="toy", seed=i)
                                           for i, k in enumerate(("A", "B", "C"))])
    spec = dict(id="test", title="Fake phone", files=list(range(9)), reference_file=4, roi=[2, 4, 20, 16])
    for name in ("models", "steady", "benchmark", "phone/test", "real/test"):
        (tmp_path/name).mkdir(parents=True)
    for path in ("models/e8.json", "models/e8f.json", "steady/fusion.py"):
        (tmp_path/path).write_bytes(path.encode()+b"\r\n")
    for key, value in (("ROOT", tmp_path), ("CONFIG", tmp_path/"settings.json"),
                       ("BENCHMARK", tmp_path/"benchmark"), ("PHONE", tmp_path/"phone"),
                       ("SOURCES", ("settings.json", "steady/fusion.py")), ("_settings", lambda: (cfg, spec)),
                       ("source_hash", lambda: "sensor"), ("fingerprint", lambda: "phone-config")):
        monkeypatch.setattr(s, key, value)
    monkeypatch.setattr(s.real, "REAL", tmp_path/"real")
    monkeypatch.setattr(s.previous, "ROOT", tmp_path)
    s.write_json(s.CONFIG, cfg)

    def image(geom, ref, method):
        return geom["values"][ref] + np.float32((s.METHODS.index(method)+1)/32)

    scenes = []
    for i, desc in enumerate(s.timing._descriptions(dict(cfg, scenes=cfg["eval_scenes"]), spec)):
        shape = (desc["frames"], desc["height"]//2, desc["width"]//2, 4)
        geom = {"values": np.full(shape, (i+1)/16, np.float32)}
        state.geom[desc["name"]] = geom
        if desc["kind"] == "real":
            break
        raw = np.zeros((16, 1, 12, 16), np.float32)
        for idx, m in zip((6, 9, 12, 15), s.METHODS, strict=True):
            raw[idx, 0] = unpack(image(geom, desc["ref"], m))
        folder = s.BENCHMARK / desc["name"]
        folder.mkdir()
        np.savez(folder/"evidence.npz", outputs=raw)
        scenes.append(dict(name=desc["name"], inputs=[dict(seed=desc["seed"],
                           projection_sha256=s.timing._projection_hash(geom))],
                           archives={"evidence.npz": s._sha(folder/"evidence.npz")}))
    sources = {k: s._sha(tmp_path/k) for k in ("models/e8.json", "models/e8f.json", "steady/fusion.py")}
    s.write_json(s.BENCHMARK/"summary.json", dict(config=cfg, scenes=scenes, sources=dict(sources, nightburst="sensor")))
    path = s.real.REAL / "test/projection.npz"
    np.savez(path, **geom)
    output = {m: dict(image=s.previous._digest(image(geom, 4, m))) for m in s.METHODS}
    phone = dict(id="test", ref=4, frames=9, roi=spec["roi"], result_sha256=output,
                 source_files={"projection.npz": s._sha(path)})
    s.write_json(s.PHONE/"summary.json", dict(tau=1., steady_config_sha256=s._sha(s.CONFIG),
                 config_sha256="phone-config", source_sha256="sensor", scenes=[phone], **s._identities()))
    rgb = np.full((16, 20, 3), 63, np.uint8)
    (s.PHONE/"test/E8G.png").write_bytes(s.png(rgb))

    def projection(setting):
        state.phase = setting.get("id", setting.get("name"))
        return state.geom[state.phase], 4 if state.phase == "test" else 3

    def bind(method):
        def fuse(geom, ref, *, tau):
            assert tau == 1.
            if state.phase == "DNG":
                assert method == "E8G"
                state.now += 4_000_000
            else:
                assert geom is state.geom[state.phase] and not geom["values"].flags.writeable
                state.calls.append((state.phase, method))
                trial = state.calls.count((state.phase, method))
                base = {"R2":2, "E8":12, "E8F":5, "E8G":4}[method]
                state.now += 99_000_000 if trial <= 2 else base*1_000_000 + (trial-3)*100_000
            a = geom["values"]
            raw = image(geom, ref, method)
            if state.bad == state.phase:
                raw += .02
            return dict(image=raw, weights=a, z=a, invalid=a[ref], fallback=a[ref], neff=a[ref])
        return fuse

    def load(actual):
        assert actual is spec
        state.phase = "DNG"
        state.now += (6 + state.loads)*1_000_000
        state.loads += 1
        def render(raw):
            state.now += 2_000_000
            return rgb+1 if state.bad == "png" else rgb
        return SimpleNamespace(ref=4, dn=np.zeros((9, 16, 20), np.uint16), render=render,
                               metadata=dict(burst_folder="test", display_roi=spec["roi"]))

    class FakePipe:
        def __init__(self, cap):
            state.now += 1_000_000
            self.inputs = self.saturated = None

        def geometry(self, mode):
            assert mode == "E7"
            state.now += 3_000_000
            return state.geom["test"]

    for key, value in (("_projection", projection), ("_methods", lambda: {m: bind(m) for m in s.METHODS}),
                       ("Pipeline", FakePipe), ("load_scene", load), ("perf_counter_ns", lambda: state.now)):
        monkeypatch.setattr(s, key, value)
    try:
        yield state
    finally:
        cv2.setNumThreads(original[0])
        cv2.ocl.setUseOpenCL(original[1])


def test_twelve_balanced_trials_and_three_complete_passes(experiment):
    a = experiment
    report = s.run(a.out)
    assert report == s.verify(a.out)
    assert len(a.calls) == 4*4*(2+12) and a.loads == 3
    assert report["hardware"]["threads"] == report["hardware"]["processes"] == 1
    assert report["hardware"]["opencl"] is False
    for desc in report["scenes"]:
        order = [m for name, m in a.calls if name == desc["name"]]
        assert order[:8] == ["R2", "E8", "E8F", "E8G", "E8", "E8F", "E8G", "R2"]
        for pos in range(4):
            assert Counter(order[8+pos::4]) == {"R2":3, "E8":3, "E8F":3, "E8G":3}
        assert desc["methods"]["E8G"] == pytest.approx(dict(median_ms=4.55, p90_ms=4.99))
        assert desc["speedup_vs_e8"] == pytest.approx(12.55/4.55)
        assert desc["speedup_vs_e8f"] == pytest.approx(5.55/4.55)
    assert report["full"]["median_ms"] == dict(decode=7., calibration=1., local=3., fusion_E8G=4., isp=2., total=17.)
    assert report["full"]["p90_ms"]["total"] == pytest.approx(17.8)
    assert len(s.timing._read(a.out/"timings.csv")) == 192
    assert len(s.timing._read(a.out/"full.csv")) == 3


@pytest.mark.parametrize("file,key,value,reason", [
    ("timings", "method", "E8", "rotation"), ("timings", "elapsed_ns", "0", "invalid"),
    ("timings", "steady_fusion_sha256", "x", "fusion digest"), ("timings", "elapsed_ns", "9010", "digest"),
    ("timings", "projection_sha256", "x", "fusion digest"), ("timings", "image_sha256", "x", "fusion digest"),
    ("full", "total_ns", "1", "stage sum"), ("full", "png_sha256", "x", "DNG order"),
    ("full", "fusion_E8G_ns", "-1", "invalid"), ("full", "model_sha256", "x", "DNG order"),
])
def test_replay_rejects_changed_records(experiment, file, key, value, reason):
    out = experiment.out
    s.run(out)
    path = out / (file+".csv")
    rows = s.timing._read(path)
    rows[0][key] = value
    s.write_csv(path, rows)
    with pytest.raises(ValueError, match=reason):
        s.verify(out)


@pytest.mark.parametrize("change", ["A", "test", "DNG", "png"])
def test_different_output_aborts_before_export(experiment, change):
    experiment.bad = change
    with pytest.raises(ValueError, match="output|png"):
        s.run(experiment.out)
    assert not (experiment.out/"summary.json").exists()


@pytest.mark.parametrize("change", ["models/e8.json", "models/e8f.json", "steady/fusion.py",
                                    "phone/test/E8G.png", "real/test/projection.npz", "benchmark/A/evidence.npz"])
def test_verify_checks_frozen_artifacts(experiment, change):
    s.run(experiment.out)
    (s.ROOT/change).write_bytes(b"changed")
    with pytest.raises(ValueError):
        s.verify(experiment.out)
