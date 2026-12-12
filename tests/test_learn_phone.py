"""Test the E8 reporting path with mock gates. No model, training or download needed."""
import csv

import cv2
import numpy as np
import pytest

from contour import phone as archive
from learn import phone
from nightburst.experiment import write_json
from refine import real
from tests.test_contour_phone import exported  # noqa: F401
from tests.test_refine_real import paired  # noqa: F401


def _mock(geom, ref, tau):
    return real._fuse(geom, ref, "E7", tau)


@pytest.fixture
def regression(exported, monkeypatch):
    stage_four, source, _ = exported
    monkeypatch.setattr(archive, "_candidate", lambda g, r, t: real._fuse(g, r, "R1", t))
    archive.run(stage_four)
    base = stage_four.parent
    models = base / "fixture-models"
    models.mkdir()
    model, config = models / "fake.json", models / "config.json"
    write_json(model, {"mock": 1})
    write_json(config, {"tau": 1., "methods": list(phone.METHODS)})
    monkeypatch.setattr(phone, "PREVIOUS", stage_four)
    monkeypatch.setattr(phone, "MODEL", model)
    monkeypatch.setattr(phone, "CONFIG", config)
    monkeypatch.setattr(phone, "_candidate", _mock)
    return base / "learned", source, stage_four / source.name


def _digests(*paths):
    return {p: real._sha(p) for d in paths for p in d.rglob("*") if p.is_file()}


def test_full_replay_and_verification(regression):
    out, source, prior = regression
    before = _digests(source.parent, prior.parent)
    report = phone.run(out=out)
    files = _digests(out)
    assert report == phone.verify(out=out) == real._read(out / "summary.json")
    assert files == _digests(out)
    assert before == _digests(source.parent, prior.parent)
    assert report["frames"] == 3 and report["trace_rows"] == 27
    assert report["model_sha256"] == real._sha(phone.MODEL)
    assert report["learn_config_sha256"] == real._sha(phone.CONFIG)
    assert report["max_reconstruction_error"] < 1e-6
    assert not list(out.rglob("*.npz"))
    scene = report["scenes"][0]
    assert scene["result_sha256"]["E7"] == scene["result_sha256"]["E8"]
    assert scene["result_sha256"]["E7"] != scene["result_sha256"]["R2"]
    assert scene["metrics"]["E8"] == scene["metrics"]["E7"]
    for m in phone.METHODS:
        probe = scene["probes"]["posthoc"]
        assert probe["invalid"] and probe["methods"][m]["weights"] == [0., 0., 0.]
        assert probe["methods"][m]["neff"] == 0 and not probe["methods"][m]["fallback"]
        q = report["support"][m]
        assert q["total_sites"] == 72*48 and q["valid_sites"] == 72*48-1
        assert 0 < q["eligible_sites"] < q["valid_sites"]
        assert q["eligible_multi_rate"] == 1
        assert q["multi_rate"] == pytest.approx(1-q["fallback_rate"])
        assert 0 <= q["eligible_ref_ge_95_rate"] <= q["ref_ge_95_rate"] < 1
        assert len(scene["metrics"][m]["ref_weight_percentiles"]) == 3
        assert q["ref_weight"] == pytest.approx(scene["metrics"][m]["ref_weight"])
    region = scene["regions"]["flat"]
    assert region["e8_over_e7"] == region["chroma_e8_over_e7"] == 1
    assert region["chroma_e8_over_r2"] == region["chroma_mad"]["E8"]/region["chroma_mad"]["R2"]
    folder = out / source.name
    for name in ("E7", "R2"):
        assert (folder / f"{name}.png").read_bytes() == (prior / f"{name}.png").read_bytes()
    assert (folder / "E8.png").read_bytes() == (source / "E7.png").read_bytes()
    rgb = {m: cv2.imread(str(folder / (m + ".png"))) for m in ("E8", "R2", "delta")}
    assert np.array_equal(rgb["delta"], np.minimum(255, 8*abs(rgb["E8"].astype(int)-rgb["R2"])))
    with (folder / "points.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 27 and {r["method"] for r in rows} == set(phone.METHODS)


def test_reference_only_gate_is_reported(regression, monkeypatch):
    out, _, _ = regression

    def ref_only(geom, ref, tau):
        result = _mock(geom, ref, tau)
        valid = ~result["invalid"]
        result["weights"].fill(0)
        result["weights"][ref] = valid
        result["neff"] = valid.astype(np.float32)
        result["fallback"] = valid
        result["image"] = geom["values"][ref].copy()
        return result

    monkeypatch.setattr(phone, "_candidate", ref_only)
    summary = phone.run(out)
    q = summary["support"]["E8"]
    assert q["eligible_sites"] > 0
    assert q["multi_rate"] == q["eligible_multi_rate"] == 0
    assert q["fallback_rate"] == q["ref_ge_95_rate"] == q["eligible_ref_ge_95_rate"] == 1
    assert summary["scenes"][0]["metrics"]["E8"]["neff"] == [1., 1., 1.]


@pytest.mark.parametrize("reference", [.95, 1-1e-7])
def test_tiny_auxiliary_contribution_distinct_from_real_support(reference):
    # Two eligible sites, one unavailable site and one clipped site.
    valid = np.ones((2, 1, 1, 4), bool)
    valid[1, 0, 0, 2] = valid[0, 0, 0, 3] = False
    geom = dict(valid=valid, saturated=~valid, consistency=np.ones((2, 1, 1), "f4"))
    eligible = phone._eligible(geom, 0)
    assert eligible.ravel().tolist() == [True, True, False, False]
    weights = np.array([[reference, .5, 1, 0], [1-reference, .5, 0, 0]], "f4").reshape(valid.shape)
    result = dict(weights=weights, invalid=~valid[0], neff=np.array([1., 2., 1., 0.]).reshape(1, 1, 4),
                  fallback=np.array([0, 0, 1, 0], bool).reshape(1, 1, 4))
    q = phone._stats(result, 0, eligible)
    assert q["eligible_multi_rate"] == 1 and q["eligible_ref_ge_95_rate"] == .5
    assert q["multi_rate"] == pytest.approx(2/3) and q["ref_ge_95_rate"] == pytest.approx(2/3)
    geom["consistency"][1] = 0
    eligible = phone._eligible(geom, 0)
    assert not eligible.any()
    with pytest.raises(ValueError, match="ineligible"):
        phone._stats(result, 0, eligible)
    result["fallback"] = valid[0]
    weights[0] = valid[0]
    weights[1] = 0
    result["neff"] = valid[0].astype("f4")
    q = phone._stats(result, 0, eligible)
    assert q["eligible_multi_rate"] is None and q["eligible_ref_ge_95_rate"] is None


def test_preserve_baselines_and_model(regression):
    out, source, prior = regression
    for p in (source, source.parent, prior, prior.parent, phone.MODEL.parent, out.parent):
        with pytest.raises(ValueError, match="separate"):
            phone.run(p)
    assert not out.exists()


@pytest.mark.parametrize("where", ["model", "config", "weights", "digest", "projection", "old_hit",
                                    "old_image", "E8.png", "delta.png", "neff.png", "fallback.png",
                                    "points.csv", "pooled"])
def test_reject_changes(regression, where, monkeypatch):
    out, source, prior = regression
    summary = phone.run(out)
    if where in ("model", "config"):
        path = phone.MODEL if where == "model" else phone.CONFIG
        path.write_bytes(path.read_bytes()+b" ")
    elif where == "projection":
        with (source / "projection.npz").open("ab") as stream:
            stream.write(b"trailer")
    elif where == "old_image":
        (prior / "R2.png").write_bytes(b"edited")
    elif where == "old_hit":
        path = prior.parent / "summary.json"
        old = real._read(path)
        old["scenes"][0]["result_sha256"]["R2"]["weights"] = "wrong"
        write_json(path, old)
        with pytest.raises(ValueError, match="R2 array digest"):
            phone.run(out)
    elif where == "weights":
        def corrupt(g, ref, tau):
            result = _mock(g, ref, tau)
            aux = result["weights"][0]
            idx = np.flatnonzero(aux > 0)[0]
            aux.flat[idx] = np.nextafter(aux.flat[idx], np.float32(0))
            return result

        monkeypatch.setattr(phone, "_candidate", corrupt)
    elif where in ("digest", "pooled"):
        if where == "digest":
            summary["scenes"][0]["result_sha256"]["E8"]["weights"] = "wrong"
        else:
            summary["support"]["E8"]["multi_sites"] = -1
        write_json(out / "summary.json", summary)
    else:
        (out / source.name / where).write_bytes(b"edited")
    with pytest.raises(ValueError):
        phone.verify(out)


@pytest.mark.parametrize("field", ["image", "weights", "z", "invalid", "neff", "fallback"])
def test_bad_candidate(regression, monkeypatch, field):
    out, _, _ = regression

    def corrupt(g, ref, tau):
        result = _mock(g, ref, tau)
        a = result[field]
        a.flat[0] = not a.flat[0] if a.dtype == bool else -2
        return result

    monkeypatch.setattr(phone, "_candidate", corrupt)
    with pytest.raises(ValueError):
        phone.run(out)
    assert not (out / "summary.json").exists()


def test_mismatched_protocol_is_rejected_before_inference(regression):
    out, _, _ = regression
    write_json(phone.CONFIG, {"tau": 2., "methods": list(phone.METHODS)})
    with pytest.raises(ValueError, match="learning protocol"):
        phone.run(out)
    assert not out.exists()


def test_model_changes_while_running(regression, monkeypatch):
    out, _, _ = regression

    def changing(geom, ref, tau):
        phone.MODEL.write_bytes(phone.MODEL.read_bytes()+b" ")
        return _mock(geom, ref, tau)

    monkeypatch.setattr(phone, "_candidate", changing)
    with pytest.raises(ValueError, match="changed during inference"):
        phone.run(out)
    assert not (out / "summary.json").exists()
