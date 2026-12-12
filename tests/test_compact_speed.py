"""Clock-driven protocol tests. All observations, archives, model calls and DNG reads are fake."""
from collections import Counter
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from compact import speed as s
from nightburst.sensor import unpack


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    old_threading = cv2.getNumThreads(), cv2.ocl.useOpenCL()
    cfg = s._read(s.CONFIG)
    cfg.update(size=[16, 12], eval_scenes=[dict(name=name, title=name, role="test", seed=i)
                                           for i, name in enumerate(("A", "B", "C"), 10)])
    spec = dict(id="phone", title="Phone", files=list(range(9)), reference_file=4, roi=[1, 3, 20, 16])
    state = SimpleNamespace(out=tmp_path/"out", now=0, calls=[], loads=0, phase=None, bad=None,
                            counts=Counter(), projections={})
    for name in ("models", "benchmark", "phone/phone", "real/phone"):
        (tmp_path / name).mkdir(parents=True)
    for key in ("e8", "e8f"):
        (tmp_path / f"models/{key}.json").write_bytes(key.encode() + b"\r\n")
    for key, path in (("ROOT", tmp_path), ("CONFIG", tmp_path/"settings.json"),
                      ("BENCHMARK", tmp_path/"benchmark"), ("PHONE", tmp_path/"phone")):
        monkeypatch.setattr(s, key, path)
    monkeypatch.setattr(s, "SOURCES", ("settings.json",))
    monkeypatch.setattr(s.real, "REAL", tmp_path/"real")
    monkeypatch.setattr(s, "_settings", lambda: (cfg, spec))
    monkeypatch.setattr(s, "source_hash", lambda: "sensor")
    monkeypatch.setattr(s, "fingerprint", lambda: "phone-config")
    s.write_json(s.CONFIG, cfg)

    def image(geom, ref, method):
        return geom["values"][ref] + np.float32((s.METHODS.index(method)+1)/32)

    scenes = []
    for i, desc in enumerate(s.timing._descriptions(dict(cfg, scenes=cfg["eval_scenes"]), spec)):
        shape = (desc["frames"], desc["height"]//2, desc["width"]//2, 4)
        geom = {"values": np.full(shape, (i+1)/16, np.float32)}
        state.projections[desc["name"]] = geom
        if desc["kind"] == "real":
            break
        raw = np.zeros((13, 1, desc["height"], desc["width"]), np.float32)
        for idx, m in zip((6, 9, 12), s.METHODS, strict=True):
            raw[idx, 0] = unpack(image(geom, desc["ref"], m))
        folder = s.BENCHMARK / desc["name"]
        folder.mkdir()
        np.savez(folder/"evidence.npz", outputs=raw)
        scenes.append(dict(name=desc["name"], inputs=[dict(seed=desc["seed"],
                           projection_sha256=s.timing._projection_hash(geom))],
                           archives={"evidence.npz": s._sha(folder/"evidence.npz")}))
    sources = {key: s._sha(tmp_path/key) for key in ("models/e8.json", "models/e8f.json")}
    s.write_json(s.BENCHMARK/"summary.json", dict(config=cfg, scenes=scenes, sources=dict(sources, nightburst="sensor")))
    projection = s.real.REAL / "phone/projection.npz"
    np.savez(projection, **geom)
    outputs = {m: dict(image=s._digest(image(geom, 4, m))) for m in s.METHODS}
    phone = dict(id="phone", ref=4, frames=9, roi=spec["roi"], result_sha256=outputs,
                 source_files={"projection.npz": s._sha(projection)})
    s.write_json(s.PHONE/"summary.json", dict(tau=1., compact_config_sha256=s._sha(s.CONFIG),
                 config_sha256="phone-config", source_sha256="sensor", scenes=[phone], **s._models()))
    rgb = np.full((16, 20, 3), 63, np.uint8)
    (s.PHONE/"phone/E8F.png").write_bytes(s.png(rgb))

    def projection_for(setting):
        state.phase = setting.get("id", setting.get("name"))
        return state.projections[state.phase], 4 if state.phase == "phone" else 3

    def fuse(geom, ref, method, tau):
        assert tau == 1.
        if state.phase == "DNG":
            assert method == "E8F"
            state.now += 4_000_000
        else:
            assert not geom["values"].flags.writeable
            assert geom is state.projections[state.phase]
            state.calls.append((state.phase, method))
            state.counts[state.phase, method] += 1
            k = state.counts[state.phase, method]
            base = {"R2": 2, "E8": 11, "E8F": 4}[method]
            state.now += 99_000_000 if k <= 2 else base*1_000_000 + (k-3)*100_000
        a = geom["values"]
        result = image(geom, ref, method)
        if state.bad == state.phase:
            result += .05
        return dict(image=result, weights=a, z=a, invalid=a[ref], fallback=a[ref], neff=a[ref])

    def calls():
        def bind(m):
            return lambda g, ref, tau: fuse(g, ref, m, tau)
        return {m: bind(m) for m in s.METHODS}

    def load(actual):
        assert actual is spec
        state.phase = "DNG"
        state.now += (6 + state.loads)*1_000_000
        state.loads += 1
        def render(raw):
            state.now += 2_000_000
            return rgb+1 if state.bad == "png" else rgb
        return SimpleNamespace(ref=4, dn=np.zeros((9, 16, 20), np.uint16), render=render,
                               metadata=dict(burst_folder="phone", display_roi=spec["roi"]))

    class FakePipeline:
        def __init__(self, cap):
            state.now += 1_000_000
            self.inputs = self.saturated = None

        def geometry(self, mode):
            assert mode == "E7"
            state.now += 3_000_000
            return state.projections["phone"]

    for field, value in (("_projection", projection_for), ("_methods", calls), ("Pipeline", FakePipeline),
                         ("load_scene", load), ("perf_counter_ns", lambda: state.now)):
        monkeypatch.setattr(s, field, value)
    try:
        yield state
    finally:
        cv2.setNumThreads(old_threading[0])
        cv2.ocl.setUseOpenCL(old_threading[1])


def test_rotating_fresh_calls_end_to_end_and_read_only_replay(experiment):
    a = experiment
    report = s.run(a.out)
    assert report == s.verify(a.out)
    assert len(a.calls) == 4*3*(2+9) and a.loads == 3
    assert report["hardware"]["threads"] == report["hardware"]["processes"] == 1
    assert report["hardware"]["opencl"] is False
    for desc in report["scenes"]:
        ordered = [m for phase, m in a.calls if phase == desc["name"]]
        assert ordered[:6] == ["R2", "E8", "E8F", "E8", "E8F", "R2"]
        for pos in range(3):
            assert Counter(ordered[6+pos::3]) == {"R2":3, "E8":3, "E8F":3}
        assert desc["methods"]["E8F"] == pytest.approx(dict(median_ms=4.4, p90_ms=4.72))
        assert desc["speedup_vs_e8"] == pytest.approx(11.4 / 4.4)
    full = report["full"]
    assert full["median_ms"] == dict(decode=7., calibration=1., local=3., fusion_E8F=4., isp=2., total=17.)
    assert full["p90_ms"]["total"] == pytest.approx(17.8)
    assert len(s.timing._read(a.out/"timings.csv")) == 108
    assert len(s.timing._read(a.out/"full.csv")) == 3


@pytest.mark.parametrize("file,key,value,reason", [
    ("timings", "method", "E8", "rotation"), ("timings", "elapsed_ns", "0", "invalid"),
    ("timings", "image_sha256", "x", "fusion digest"), ("timings", "e8_model_sha256", "x", "fusion digest"),
    ("timings", "projection_sha256", "x", "fusion digest"), ("timings", "elapsed_ns", "1234567", "digest"),
    ("full", "total_ns", "1", "stage sum"), ("full", "png_sha256", "x", "DNG order"),
    ("full", "fusion_E8F_ns", "-1", "invalid"), ("full", "model_sha256", "x", "DNG order"),
])
def test_replay_rejects_edited_timing_rows(experiment, file, key, value, reason):
    out = experiment.out
    s.run(out)
    path = out / (file+".csv")
    rows = s.timing._read(path)
    rows[0][key] = value
    s.write_csv(path, rows)
    with pytest.raises(ValueError, match=reason):
        s.verify(out)


@pytest.mark.parametrize("change", ["A", "phone", "DNG", "png"])
def test_changed_output_is_rejected_before_export(experiment, change):
    experiment.bad = change
    with pytest.raises(ValueError, match="image|png"):
        s.run(experiment.out)
    assert not (experiment.out/"summary.json").exists()


@pytest.mark.parametrize("change", ["models/e8.json", "models/e8f.json", "phone/phone/E8F.png",
                                    "real/phone/projection.npz", "benchmark/A/evidence.npz"])
def test_replay_checks_original_artifacts(experiment, change):
    s.run(experiment.out)
    (s.ROOT/change).write_bytes(b"changed")
    with pytest.raises(ValueError):
        s.verify(experiment.out)
