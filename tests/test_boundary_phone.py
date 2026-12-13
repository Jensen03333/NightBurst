"""Tiny synthetic DNG fixtures only. No pair is drawn from the evaluation set."""
import csv

import cv2
import numpy as np
import pytest

from boundary import phone
from nightburst.experiment import write_json
from nightburst.sensor import offsets
from refine import real
from subpixel import phone as prior
from tests.test_compact_phone import replay  # noqa: F401
from tests.test_contour_phone import exported  # noqa: F401
from tests.test_learn_phone import regression  # noqa: F401
from tests.test_refine_real import paired  # noqa: F401
from tests.test_steady_phone import steady_case  # noqa: F401
from tests.test_subpixel_phone import example, _same  # noqa: F401


def _unchanged(pipe):
    g = {k: a.copy() for k, a in _same(pipe).items()}
    return dict(g, local=np.zeros(pipe.n, bool), discrete=np.zeros(g["flow"].shape[:-1], bool))


def _local(pipe):
    g = _unchanged(pipe)
    g["local"][2] = g["layered"][2] = True
    g["discrete"][2, 17:23, 27:34] = True
    g["flow"][2, 17:23, 27:34, 0] += 2.
    g["flow"][2, 20, 30, 0] += 1.
    for name in ("values", "variance", "valid"):
        g[name][2, 17:23, 27:34] = g[name][2, 17:23, 28:35].copy()
    g["fb"][2, 17:23, 27:34] += 1
    g["consistency"][2, 17:23, 27:34] *= .5
    return g


@pytest.fixture
def case(example, monkeypatch):
    old, src, _, cap, spec, reads = example
    monkeypatch.setattr(prior, "_project", _same)
    prior.run(old)
    reads.clear()
    config = prior.CONFIG.with_name("test-boundary-config.json")
    algorithm = prior.CONFIG.with_name("test-boundary.py")
    write_json(config, {"tau": 1., "methods": list(phone.METHODS)})
    algorithm.write_bytes(b"# mock projection\n")
    monkeypatch.setattr(phone, "GEOMETRY", algorithm)
    monkeypatch.setattr(phone, "CONFIG", config)
    monkeypatch.setattr(phone, "PREVIOUS", old)
    monkeypatch.setattr(phone, "_project", _local)
    return old.parent/"boundary", src, old, cap, spec, reads


def _files(*dirs):
    return {p: real._sha(p) for folder in dirs for p in folder.rglob("*") if p.is_file()}


def test_replay_and_probes(case):
    out, src, old, cap, spec, reads = case
    before = _files(src, old)
    summary = phone.run(out)
    exported = _files(out)
    assert summary == phone.verify(out) == real._read(out/"summary.json")
    assert _files(out) == exported and _files(src, old) == before
    assert summary["frames"] == 3 and summary["auxiliary_frames"] == 2
    assert summary["layered_frames"] == summary["local_frames"] == 1
    assert summary["e8h_layered_frames"] == 0
    assert summary["max_reconstruction_error"] < 1.e-6
    assert summary["changed_cells"] == 42 and summary["flow_samples"] == 2*24*36
    assert summary["changed_rate"] == 42/(2*24*36)
    assert summary["trace_rows"] == 24
    assert summary["support"] == summary["short_support"] and summary["other_support"] == {}
    scene = summary["scenes"][0]
    assert scene["probes"]["E9"]["posthoc"]["invalid"]
    assert scene["metrics"]["E9"]["clipped_sites"] == 1
    assert scene["points"]["flow_peak"] == [60, 41]  # Gr at (row=1, col=0) in BGGR
    assert scene["flow_delta"]["peak_point"] == scene["points"]["flow_peak"]
    assert scene["flow_delta"]["peak_frame"] == 2
    assert scene["flow_delta"]["max"] == pytest.approx(3.)
    assert scene["frame_changes"][0]["peak_x"] is None
    assert scene["frame_changes"][1]["discrete_cells"] == 42
    assert scene["regions"]["flat"]["chroma_e9_over_e8h"] > 0
    assert not scene["same_projection"]
    assert scene["z_sha256"]["E8H"] != scene["z_sha256"]["E9"]
    for k in ("flow", "values", "consistency", "fb", "weights", "z"):
        assert scene["probes"]["E8H"]["shadow"][k] != scene["probes"]["E9"]["shadow"][k]
    folder = out/src.name
    assert (folder/"E8H.png").read_bytes() == (old/src.name/"E8H.png").read_bytes()
    with (folder/"frames.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["frame"]) for r in rows] == [0, 2]
    assert rows[1]["file"] == spec["files"][2] and rows[1]["local"] == "True"
    assert int(rows[1]["changed_cells"]) == 42
    meta, geometries, results = phone.solution(scene, spec)
    assert reads == [src.name]*3
    for m in phone.METHODS:
        assert (folder/f"{m}.png").read_bytes() == phone.png(cap.render(results[m]["image"]))
        with (folder/f"{m}.csv").open(encoding="utf-8-sig", newline="") as f:
            records = list(csv.DictReader(f))
        assert len(records) == 12
        for row in records:
            assert row["method"] == m
            x, y, i = map(int, (row["x"], row["y"], row["frame"]))
            channel = offsets(meta["cfa"], meta["origin_row_col"]).index((y%2, x%2))
            index = i, y//2, x//2, channel
            assert float(row["value"]) == geometries[m]["values"][index]
            assert float(row["z"]) == results[m]["z"][index]
            assert float(row["weight"]) == results[m]["weights"][index]
    for key in ("delta", "flow", "neff", "fallback"):
        assert cv2.imread(str(folder/f"{key}.png")).shape == (48, 72, 3)


def test_identical_paths_have_no_spurious_peak(case, monkeypatch):
    out, src, *_ = case
    monkeypatch.setattr(phone, "_project", _unchanged)
    summary = phone.run(out)
    s = summary["scenes"][0]
    assert s["same_projection"] and s["local_frames"] == 0
    assert s["flow_delta"]["max"] == 0
    assert s["flow_delta"]["peak_frame"] is None and s["flow_delta"]["peak_point"] is None
    assert s["metrics"]["E8H"] == s["metrics"]["E9"]
    assert s["spots"]["E8H"] == s["spots"]["E9"]
    assert s["probes"]["E8H"] == s["probes"]["E9"]
    assert s["regions"]["flat"]["chroma_e9_over_e8h"] == 1.
    assert summary["trace_rows"] == 18 and "flow_peak" not in s["points"]
    assert not cv2.imread(str(out/src.name/"delta.png")).any()


@pytest.mark.parametrize("cfa", ["RGGB", "BGGR", "GRBG", "GBRG"])
@pytest.mark.parametrize("origin", [(0, 0), (1, 1), (1, 0), (0, 1)])
def test_magnitude_threshold_and_gr_peak(cfa, origin):
    base = dict(flow=np.zeros((3, 4, 5, 2), np.float32), layered=np.zeros(3, bool))
    new = dict(flow=base["flow"].copy(), layered=np.array([True, False, True]),
               local=np.array([True, False, True]), discrete=np.ones((3, 4, 5), bool))
    new["flow"][0, 2, 4] = [.3, -.4]
    new["flow"][0, 3, 4] = [0., .5]
    new["flow"][2, 1, 2] = [-.5, 0.]
    new["flow"][2, 0, 1] = [.499, 0.]
    meta = dict(cfa=cfa, origin_row_col=origin, ref=1)
    stats, rows, image = phone._changes({"E8H": base, "E9": new}, meta, ["a", "b", "c"])
    assert stats["samples"] == 40 and stats["changed_rate"] == 3/40
    assert stats["changed_cells"] == 3
    assert rows[0]["changed_cells"] == 2 and rows[1]["changed_cells"] == 1
    assert stats["peak_frame"] == 0
    y, x = offsets(cfa, origin)[1]
    assert stats["peak_point"] == [8+x, 4+y]
    assert image.shape == (8, 10, 3)


@pytest.mark.parametrize("field", ["ref", "layered", "discrete", "local", "fb", "flow", "consistency",
                                   "values", "variance", "valid"])
def test_reject_malformed_or_leaking_local_masks(case, monkeypatch, field):
    out, *_ = case

    def broken(pipe):
        g = _local(pipe)
        if field == "ref":
            g["local"][pipe.ref] = True
        elif field == "layered":
            g["layered"].fill(False)
        elif field == "discrete":
            g["discrete"][pipe.ref, 0, 0] = True
        elif field == "local":
            g["local"] = g["local"].astype(np.uint8)
        elif field == "valid":
            g["valid"][2, 4, 2] ^= True
        elif field == "consistency":
            g["consistency"][2, 4, 2] = .123
        else:
            g[field][2, 4, 2] += .01
        return g

    monkeypatch.setattr(phone, "_project", broken)
    with pytest.raises(ValueError):
        phone.run(out)
    assert not (out/"summary.json").exists()


@pytest.mark.parametrize("target", ["old_png", "old_hash", "z", "geometry", "local_frames", "frames.csv",
                                    "E8H.png", "E9.csv", "flow.png", "source", "gain", "roi"])
def test_changed_provenance_or_evidence_fails(case, target):
    out, src, old, cap, spec, _ = case
    summary = phone.run(out)
    scene = summary["scenes"][0]
    if target == "old_png":
        (old/src.name/"E8H.png").write_bytes(b"changed")
    elif target == "old_hash":
        data = real._read(old/"summary.json")
        data["scenes"][0]["projection_sha256"]["E8H"] = "wrong"
        write_json(old/"summary.json", data)
        with pytest.raises(ValueError, match="archived E8H projection"):
            phone.run(out)
    elif target == "source":
        cap.dn[2, 10, 11] += 1
    elif target == "gain":
        cap.gains[0, 2, 3, 0] += .1
    elif target == "geometry":
        phone.GEOMETRY.write_bytes(b"changed")
    elif target in ("z", "local_frames", "roi"):
        if target == "z":
            scene["z_sha256"]["E9"] = "wrong"
        elif target == "local_frames":
            scene["local_frames"] = 0
        else:
            scene["regions"]["flat"]["box"][0] += 1
        write_json(out/"summary.json", summary)
        if target != "roi":
            with pytest.raises(ValueError, match="solution"):
                phone.solution(scene, spec)
    else:
        (out/src.name/target).write_bytes(b"tampered")
    with pytest.raises(ValueError):
        phone.verify(out)


def test_no_overlap_with_sources(case):
    out, src, old, *_ = case
    for folder in (src.parent, old, old/src.name, phone.CONFIG.parent, old.parent):
        with pytest.raises(ValueError, match="separate"):
            phone.run(folder)
    assert not out.exists()


def test_real_projectors_with_mock_dn(example, monkeypatch):
    from subpixel import geometry
    old, _, _, _, spec, _ = example
    monkeypatch.setattr(prior, "_project", geometry.project)
    prior.run(old)
    monkeypatch.setattr(phone, "PREVIOUS", old)
    out = old.parent/"live-synthetic"
    actual = phone.run(out)
    assert phone.verify(out) == actual
    _, gs, results = phone.solution(actual["scenes"][0], spec)
    assert gs["E9"]["local"].shape == (3,)
    for m in phone.METHODS:
        assert gs[m]["flow"].shape == (3, 24, 36, 2)
        assert results[m]["z"].shape == (3, 24, 36, 4)
        assert int(results[m]["invalid"].sum()) == 1
