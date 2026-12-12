"""Check the fixed colour diagnostic and a five-method miniature replay using test doubles."""
import csv
from statistics import median

import cv2
import numpy as np
import pytest

from compact import phone as compact
from nightburst.experiment import write_json
from refine import real
from steady import phone
from tests.test_compact_phone import replay  # noqa: F401
from tests.test_contour_phone import exported  # noqa: F401
from tests.test_learn_phone import regression  # noqa: F401
from tests.test_refine_real import paired  # noqa: F401


@pytest.mark.parametrize("component,expected", [(0, (1, 0, 0)), (1, (1, 1, 1)),
                                                 (2, (1, 1, 1)), (3, (0, 1, 0))])
def test_one_vote_per_complete_cell(component, expected):
    image = np.zeros((5, 5, 4), dtype="f4")
    image[2, 2, component] = .1
    invalid = np.zeros_like(image, bool)
    q = phone._spots(image, invalid, [1., 1., 1.])
    assert q["valid_cells"] == 25 and q["eligible_cells"] == 9
    assert (q["rg_count"], q["bg_count"], q["both_count"]) == expected
    assert q["spot_count"] == 1 and q["spot_rate"] == 1/9
    invalid[2, 3, 0] = True
    q = phone._spots(image, invalid, [1., 1., 1.])
    assert q["valid_cells"] == 24 and q["eligible_cells"] == 3
    assert q["spot_count"] == 0 and q["spot_rate"] == 0


@pytest.mark.parametrize("value,gain,expected", [(.01, 1., 0), (-.01, 1., 0),
                                                 (.010001, 1., 1), (.009, 2., 1)])
def test_threshold_is_strict_and_in_linear_balanced_units(value, gain, expected):
    image = np.zeros((3, 3, 4), float)
    image[1, 1, 0] = value
    ok = np.zeros_like(image, bool)
    assert phone._spots(image, ok, [gain, 1., 1.])["spot_count"] == expected
    image[0, 1, 0] = value  # Same-colour plateau, never a strict extremum.
    assert phone._spots(image, ok, [gain, 1., 1.])["spot_count"] == 0


def test_texture_guard_and_no_edge_padding():
    a = np.zeros((3, 3, 4))
    a[..., 3] = [[-.05, -.05, -.05], [-.05, .2, .05], [.05, .05, .05]]
    flags = np.zeros_like(a, bool)
    wb = [1., 1., 1., 1.]
    # Median 0, MAD .05, hence .2 does not clear the robust threshold.
    assert phone._spots(a, flags, wb)["spot_count"] == 0
    a[1, 1, 3] = .3
    assert phone._spots(a, flags, wb)["spot_count"] == 1
    flags[1, 1, 3] = True
    assert phone._spots(a, flags, wb)["spot_rate"] is None
    assert phone._spots(a[:2], flags[:2], wb)["eligible_cells"] == 0


def test_independent_scalar_spot_oracle():
    rng = np.random.default_rng(198)
    image = rng.normal(0, .04, (23, 31, 4)).astype("f4")
    invalid = rng.random(image.shape) < .006
    wb = [1.9, 1.2, 1.3, 2.]
    good = ~invalid.any(-1)
    valid = n = rg = bg = both = 0
    for y in range(len(image)):
        for x in range(image.shape[1]):
            if good[y, x]:
                valid += 1
            if not (0 < y < len(image)-1 and 0 < x < image.shape[1]-1):
                continue
            if not good[y-1:y+2, x-1:x+2].all():
                continue
            n += 1
            flags = []
            for k in (0, 3):
                values = []
                for row in image[y-1:y+2, x-1:x+2]:
                    for a in row.tolist():
                        values.append(wb[k]*a[k] - (wb[1]*a[1]+wb[2]*a[2])*.5)
                center = values.pop(4)
                m = median(values)
                deviation = median(abs(v-m) for v in values)
                flags.append((center < min(values) or center > max(values))
                             and abs(center-m) > max(.01, 3.5*1.4826*deviation))
            rg += flags[0]
            bg += flags[1]
            both += all(flags)
    q = phone._spots(image, invalid, wb)
    assert q == dict(valid_cells=valid, eligible_cells=n, rg_count=rg, bg_count=bg,
                     both_count=both, spot_count=rg+bg-both, spot_rate=(rg+bg-both)/n)


def test_count_pooling_and_zero_denominator():
    def scene(n, count):
        return {"spots": {"E8G": phone._spot_counts(n+10, n, count, 0, 0)}}
    q = phone._pool_spots([scene(10, 2), scene(90, 3), scene(0, 0)], "E8G")
    assert q["spot_count"] == 5 and q["spot_rate"] == .05
    assert phone._pool_spots([scene(0, 0)], "E8G")["spot_rate"] is None


def _mock(geom, ref, tau):
    return real._fuse(geom, ref, "E7", tau)


@pytest.fixture
def steady_case(replay, monkeypatch):
    stage_six, src, _ = replay
    compact.run(stage_six)
    config = compact.CONFIG.with_name("steady-fixture.json")
    algorithm = compact.CONFIG.with_name("steady-fixture.py")
    write_json(config, {"tau": 1., "methods": list(phone.METHODS)})
    algorithm.write_bytes(b"# This test injects E7 instead of a trained model.\n")
    monkeypatch.setattr(phone, "PREVIOUS", stage_six)
    monkeypatch.setattr(phone, "CONFIG", config)
    monkeypatch.setattr(phone, "ALGORITHM", algorithm)
    monkeypatch.setattr(phone, "_candidate", _mock)
    return stage_six.parent / "steady", src, stage_six / src.name


def _files(*paths):
    return {p: real._sha(p) for d in paths for p in d.rglob("*") if p.is_file()}


def test_complete_export_preserves_history(steady_case):
    out, src, old = steady_case
    before = _files(src.parent, old.parent)
    summary = phone.run(out)
    dest = _files(out)
    assert summary == phone.verify(out) == real._read(out / "summary.json")
    assert dest == _files(out) and before == _files(src.parent, old.parent)
    assert summary["frames"] == 3 and summary["trace_rows"] == 45
    assert summary["max_reconstruction_error"] < 1.e-6
    assert summary["model_sha256"] == real._sha(compact.MODEL)
    assert summary["steady_config_sha256"] == real._sha(phone.CONFIG)
    assert summary["steady_fusion_sha256"] == real._sha(phone.ALGORITHM)
    assert summary["config_sha256"] == real.fingerprint()
    assert summary["compact_summary_sha256"] == real._sha(old.parent / "summary.json")
    scene, folder = summary["scenes"][0], out / src.name
    archived = real._read(old.parent / "summary.json")["scenes"][0]
    for m in compact.METHODS:
        assert (folder / f"{m}.png").read_bytes() == (old / f"{m}.png").read_bytes()
        assert scene["result_sha256"][m] == archived["result_sha256"][m]
    assert scene["metrics"]["E8G"] == scene["metrics"]["E7"]
    assert scene["regions"]["flat"]["chroma_e8g_over_e7"] == 1.
    assert scene["spots"] == summary["spots"]
    assert {v["valid_cells"] for v in scene["spots"].values()} == {24*36-1}
    assert {v["eligible_cells"] for v in scene["spots"].values()} == {22*34-9}
    assert summary["short_support"] == summary["support"]
    assert summary["other_support"] == {}
    assert summary["flat_support"]["E8G"] == summary["flat_support"]["E7"]
    assert scene["probes"]["posthoc"]["methods"]["E8G"]["weights"] == [0., 0., 0.]
    rgb = {m: cv2.imread(str(folder / f"{m}.png")) for m in ("E8F", "E8G", "delta")}
    assert np.array_equal(rgb["delta"], np.minimum(255, 8*abs(rgb["E8F"].astype(int)-rgb["E8G"])))
    with (folder / "points.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 45 and {r["method"] for r in rows} == set(phone.METHODS)


def test_archive_and_source_guard(steady_case):
    out, src, old = steady_case
    for p in (src, src.parent, old, old.parent, compact.PREVIOUS, phone.ALGORITHM.parent, out.parent):
        with pytest.raises(ValueError, match="separate"):
            phone.run(p)
    assert not out.exists()


@pytest.mark.parametrize("target", ["algorithm", "config", "model", "old_weights", "old_image",
                                    "rule", "spots", "hash", "E8G.png", "delta.png", "neff.png",
                                    "fallback.png", "points.csv"])
def test_reject_modified_evidence(steady_case, target):
    out, src, old = steady_case
    summary = phone.run(out)
    if target in ("algorithm", "config", "model"):
        file = {"algorithm": phone.ALGORITHM, "config": phone.CONFIG, "model": compact.MODEL}[target]
        file.write_bytes(file.read_bytes()+b" ")
    elif target == "old_image":
        (old / "E8F.png").write_bytes(b"wrong image")
    elif target == "old_weights":
        path = old.parent / "summary.json"
        old_report = real._read(path)
        old_report["scenes"][0]["result_sha256"]["E8F"]["weights"] = "edited"
        write_json(path, old_report)
        with pytest.raises(ValueError, match="E8F digest"):
            phone.run(out)
    elif target in ("rule", "spots", "hash"):
        if target == "rule":
            summary["spot_rule"]["min_abs"] = 0
        elif target == "spots":
            summary["spots"]["E8G"]["eligible_cells"] = 0
        else:
            summary["scenes"][0]["result_sha256"]["E8G"]["weights"] = "wrong"
        write_json(out / "summary.json", summary)
    else:
        (out / src.name / target).write_bytes(b"wrong")
    with pytest.raises(ValueError):
        phone.verify(out)


@pytest.mark.parametrize("field", ["weights", "image", "neff", "fallback", "invalid", "z"])
def test_reject_corrupted_candidate(steady_case, monkeypatch, field):
    out, _, _ = steady_case

    def bad(geom, ref, tau):
        result = _mock(geom, ref, tau)
        a = result[field].copy()
        a.flat[0] = not a.flat[0] if a.dtype == bool else -1
        result[field] = a
        return result

    monkeypatch.setattr(phone, "_candidate", bad)
    with pytest.raises(ValueError):
        phone.run(out)
    assert not (out / "summary.json").exists()
