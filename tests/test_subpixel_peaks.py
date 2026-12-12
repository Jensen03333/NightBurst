"""Boundary and provenance checks for post-hoc peak diagnostics, using synthetic arrays."""
import csv
import hashlib

import numpy as np
import pytest

from nightburst.experiment import write_json
from subpixel import peaks


def _surface(*entries):
    a = np.zeros((72, 90), np.float32)
    for x, y, height in entries:
        a[y+36, x+45] = height
    return a


@pytest.mark.parametrize("height,expected", [(21.99, "relative_height"), (22., "relative_height"),
                                              (22.01, "accepted")])
def test_strict_floor_and_unscreened_runner_up(height, expected):
    q, shifts = peaks._explain(_surface((0, 0, 100), (3, 4, height)))
    assert q["first_failure"] == expected
    assert q["primary"] == 100 and q["secondary"] == pytest.approx(height)
    assert q["secondary_ratio"] == pytest.approx(height/100)
    assert q["separation_cells"] == 5 and q["separation_px"] == 10
    assert q["above_floor"] == (1 if expected == "relative_height" else 2)
    assert (shifts is not None) == (expected == "accepted")


def test_third_peak_must_pass_initial_floor():
    # 21 is 70% of 30, but this third peak is excluded before ambiguity is tested.
    q, _ = peaks._explain(_surface((0, 0, 100), (6, 4, 30), (-6, 4, 21)))
    assert q["third_ratio"] == .7 and q["above_floor"] == 2 and q["layered"]
    q, _ = peaks._explain(_surface((0, 0, 100), (6, 4, 60), (-6, 4, 42)))
    assert q["first_failure"] == "third_peak" and q["above_floor"] == 3


def test_first_failure_order():
    assert peaks._explain(np.ones((14, 20)))[0]["first_failure"] == "too_small"
    ramp = np.arange(72*90, dtype="f4").reshape(72, 90)
    assert peaks._explain(ramp)[0]["first_failure"] == "no_pair"
    corr = _surface((0, 0, 100), (30, 0, 60), (-6, 4, 45))
    corr[1::2] = -100
    q, _ = peaks._explain(corr)
    assert q["secondary_sigma"] < 7 and q["first_failure"] == "secondary_sigma"
    assert peaks._explain(_surface((0, 0, 100), (30, 0, 60)))[0]["first_failure"] == "shift_limit"
    assert peaks._explain(_surface((0, 0, 100), (1, 0, 100)))[0]["first_failure"] == "separation"
    q, shifts = peaks._explain(_surface((0, 0, 100), (3, 0, 100)))
    assert q["first_failure"] == "accepted"
    assert shifts.tolist() == [[3., 0.], [0., 0.]]


def test_disagreement_with_original_function_is_fatal(monkeypatch):
    a = np.zeros((32, 32), "f4")
    monkeypatch.setattr(peaks.geometry, "_peaks", lambda spectrum, source: np.ones((2, 2), "f4"))
    with pytest.raises(ValueError, match="frozen _peaks"):
        peaks._frame(peaks._spectrum(a), a)


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    data, phone, out = (tmp_path / k for k in ("data", "phone", "peaks"))
    sid = "raw-fixture"
    (data / sid).mkdir(parents=True)
    phone.mkdir()
    archive = data / sid / "acquisition.npz"
    rng = np.random.default_rng(42)
    dn = rng.integers(0, 1000, size=(3, 72, 96), dtype=np.uint16)
    green = rng.uniform(.02, .4, size=(36, 48, 4)).astype("f4")
    values = np.stack([green]*3)
    valid = np.ones_like(values, bool)
    np.savez(archive, dn=dn, values=values, valid=valid)
    spec = dict(id=sid, title="Synthetic", roi=[0, 0, 96, 72], files=["a", "b", "c"],
                reference_file="b")
    scene = dict(id=sid, roi=spec["roi"], frames=3, ref=1, layered_frames=0,
                 source_files={"acquisition.npz": peaks._sha(archive)},
                 dn_sha256=hashlib.sha256(dn.tobytes()).hexdigest())
    report = dict(scenes=[scene], frames=3, layered_frames=0, config_sha256="cfg",
                  source_sha256=peaks.source_hash(), geometry_sha256=peaks._sha(peaks.GEOMETRY))
    write_json(phone / "summary.json", report)
    monkeypatch.setattr(peaks, "PHONE", phone)
    monkeypatch.setattr(peaks, "REAL", data)
    monkeypatch.setattr(peaks, "frozen_config", lambda: {"scenes": [spec]})
    monkeypatch.setattr(peaks, "fingerprint", lambda: "cfg")
    return out, archive, phone / "summary.json"


def test_csv_and_read_only_verify(tiny):
    out, archive, report = tiny
    before = (peaks._sha(archive), peaks._sha(report))
    result = peaks.run(out)
    paths = (out / "frames.csv", out / "summary.json")
    assert set(out.iterdir()) == set(paths)
    modified = [p.stat().st_mtime_ns for p in paths]
    assert peaks.run(out, verify=True) == result
    assert modified == [p.stat().st_mtime_ns for p in paths]
    assert before == (peaks._sha(archive), peaks._sha(report))
    assert result["frames_sha256"] == peaks._sha(paths[0])
    assert result["auxiliary_frames"] == result["reasons"]["relative_height"] == 2
    assert result["layered_frames"] == 0 and result["secondary_ratio"]["count"] == 2
    with paths[0].open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["file"] for r in rows] == ["a", "c"]
    assert [r["frame"] for r in rows] == ["0", "2"]
    for dst in (archive.parent, report.parent, out.parent):
        with pytest.raises(ValueError, match="separate"):
            peaks.run(dst)


@pytest.mark.parametrize("target", ["archive", "reference", "scene_trigger", "total_trigger",
                                    "fingerprint", "summary.json", "frames.csv"])
def test_detect_changed_results(tiny, target):
    out, archive, report = tiny
    peaks.run(out)
    if target == "archive":
        with archive.open("ab") as stream:
            stream.write(b"edited")
    elif target.endswith((".json", ".csv")):
        (out / target).write_bytes(b"{}")
    else:
        data = peaks._read(report)
        if target == "reference":
            data["scenes"][0]["ref"] = 0
        elif target == "scene_trigger":
            data["scenes"][0]["layered_frames"] = 1
        elif target == "total_trigger":
            data["layered_frames"] = 1
        else:
            data["geometry_sha256"] = "wrong"
        write_json(report, data)
    with pytest.raises(ValueError):
        peaks.run(out, verify=True)
