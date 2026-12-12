"""Miniature archived phone fixture. Never loads the real E8.1 model."""
import csv

import cv2
import numpy as np
import pytest

from compact import phone
from learn import phone as prior
from nightburst.experiment import write_json
from refine import real
from tests.test_contour_phone import exported  # noqa: F401
from tests.test_learn_phone import regression  # noqa: F401
from tests.test_refine_real import paired  # noqa: F401


def _reference_only(geom, ref, tau):
    result = real._fuse(geom, ref, "E7", tau)
    valid = ~result["invalid"]
    result["image"] = geom["values"][ref]
    result["weights"].fill(0)
    result["weights"][ref] = valid
    result["neff"] = valid.astype("f4")
    result["fallback"] = valid
    return result


@pytest.fixture
def replay(regression, monkeypatch):
    stage_five, source, _ = regression
    prior.run(stage_five)
    model = prior.MODEL.with_name("tiny-model.json")
    config = prior.MODEL.with_name("tiny-config.json")
    write_json(model, {"fixture": True})
    write_json(config, {"tau": 1., "methods": list(phone.METHODS)})
    monkeypatch.setattr(phone, "PREVIOUS", stage_five)
    monkeypatch.setattr(phone, "MODEL", model)
    monkeypatch.setattr(phone, "CONFIG", config)
    monkeypatch.setattr(phone, "_candidate", _reference_only)
    return stage_five.parent / "compact", source, stage_five / source.name


def _files(*paths):
    return {f: real._sha(f) for p in paths for f in p.rglob("*") if f.is_file()}


def test_previous_arrays_and_images_preserved(replay):
    out, src, old = replay
    inputs = _files(src.parent, old.parent)
    summary = phone.run(out=out)
    dest = _files(out)
    assert summary == phone.verify(out=out) == real._read(out / "summary.json")
    assert inputs == _files(src.parent, old.parent)
    assert dest == _files(out)
    assert summary["frames"] == 3 and summary["trace_rows"] == 36
    assert summary["max_reconstruction_error"] < 1e-6
    assert summary["model_sha256"] == real._sha(phone.MODEL)
    assert summary["e8_model_sha256"] == real._sha(prior.MODEL)
    assert summary["learn_summary_sha256"] == real._sha(old.parent / "summary.json")
    assert not list(out.rglob("*.npz"))
    scene, folder = summary["scenes"][0], out / src.name
    prev = real._read(old.parent / "summary.json")["scenes"][0]
    for m in prior.METHODS:
        assert (folder / f"{m}.png").read_bytes() == (old / f"{m}.png").read_bytes()
        assert scene["metrics"][m] == prev["metrics"][m]
        assert scene["result_sha256"][m] == prev["result_sha256"][m]
    assert (folder / "E8F.png").read_bytes() == (src / "E0.png").read_bytes()
    rgb = {m: cv2.imread(str(folder / f"{m}.png")) for m in ("E8F", "E8", "delta", "fallback")}
    assert np.array_equal(rgb["delta"], np.minimum(255, 8*abs(rgb["E8F"].astype(int)-rgb["E8"])))
    assert np.all(rgb["fallback"][14, 8] == 0)
    assert (rgb["fallback"] == 255).sum() == 3*(72*48-1)
    point = scene["probes"]["posthoc"]
    assert point["invalid"] and point["methods"]["E8F"]["weights"] == [0., 0., 0.]
    with (folder / "points.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 36 and {r["method"] for r in rows} == set(phone.METHODS)
    assert all(float(r["weight"]) == 0 for r in rows if r["invalid"] == "True")


def test_short_sequence_and_flat_reference_dependence(replay):
    out, src, _ = replay
    summary = phone.run(out)
    assert summary["short_scene_ids"] == summary["flat_scene_ids"] == [src.name]
    assert summary["short_support"] == summary["support"]
    assert summary["other_support"] == {}
    flat = summary["scenes"][0]["regions"]["flat"]
    q = summary["flat_support"]["E8F"]
    assert q["valid_sites"] == flat["samples"]
    assert q["ref_weight"] == q["fallback_rate"] == q["eligible_ref_ge_95_rate"] == 1
    assert q["eligible_multi_rate"] == q["multi_rate"] == 0
    assert flat["neff"]["E8F"] == flat["ref_weight"]["E8F"] == 1
    assert flat["eligible_ref_ge_95_rate"]["E8F"] == 1
    assert flat["mad_ratio"]["E8F"] == 1
    assert flat["chroma_e8f_over_e8"] == flat["chroma_mad"]["E8F"]/flat["chroma_mad"]["E8"]
    assert flat["chroma_e8f_over_r2"] == flat["chroma_mad"]["E8F"]/flat["chroma_mad"]["R2"]
    assert summary["support"]["E8"]["eligible_multi_rate"] == 1


def test_pool_counts_samples_instead_of_averaging_rates():
    def group(n, multi, near, weight):
        return {m: dict(total_sites=n+1, valid_sites=n, eligible_sites=n, multi_sites=multi,
                        ref_ge_95_sites=near, eligible_ref_ge_95_sites=near,
                        ref_weight_sum=weight*n) for m in phone.METHODS}
    pooled = phone._pool([group(1, 0, 1, 1.), group(9, 9, 0, .2)])["E8F"]
    assert pooled["eligible_ref_ge_95_rate"] == .1
    assert pooled["ref_weight"] == pytest.approx(.28)
    assert pooled["multi_rate"] == .9 and pooled["invalid_rate"] == pytest.approx(2/12)


@pytest.mark.parametrize("cfa", ["BGGR", "GBRG", "GRBG", "RGGB"])
def test_odd_physical_box_and_masked_auxiliary(cfa):
    raw = np.random.default_rng(7).uniform(0, 1, (32, 38)).astype("f4")
    shape = (3, 32, 38)
    meta = dict(cfa=cfa, origin_row_col=(1, 0), ref=0, shape=shape, wb=[1., 2., 2.])
    values = real.pack(np.stack([raw]*3), cfa, meta["origin_row_col"])
    eligible = np.zeros_like(raw, bool)
    eligible[7:26, 3:23] = True
    eligible[7, 3] = False
    eligible = real.pack(eligible, cfa, meta["origin_row_col"])
    weights = np.zeros_like(values)
    weights[0] = 1.
    weights[:, eligible] = 1./3
    results = {m: dict(image=values[0]*v, invalid=np.zeros_like(eligible), fallback=~eligible,
                       weights=weights, neff=np.where(eligible, 3, 1).astype("f4"))
               for m, v in zip(phone.METHODS, (1., 1., .5, .25), strict=True)}
    region = phone._region([3, 7, 20, 19], meta, dict(values=values), results, eligible)
    assert region["samples"] == 380 and region["complete_cells"] == 81
    assert region["support"]["E8F"]["eligible_sites"] == 379
    assert region["fallback_rate"]["E8F"] == pytest.approx(1/380)
    assert region["eligible_ref_ge_95_rate"]["E8F"] == 0
    assert region["e8f_over_e8"] == pytest.approx(.5)
    assert region["chroma_e8f_over_e7"] == pytest.approx(.25)


def test_preserve_every_input_and_model(replay):
    out, src, old = replay
    for p in (old, old.parent, src.parent, prior.PREVIOUS, phone.MODEL.parent, out.parent):
        with pytest.raises(ValueError, match="separate"):
            phone.run(p)
    assert not out.exists()


@pytest.mark.parametrize("target", ["input", "old_png", "old_weights", "old_metric", "old_model",
                                    "model", "flat", "digest", "E8F.png", "neff.png",
                                    "fallback.png", "delta.png", "points.csv"])
def test_tampering(replay, target):
    out, src, old = replay
    summary = phone.run(out)
    if target == "input":
        with (src / "projection.npz").open("ab") as f:
            f.write(b"added after valid archive")
    elif target == "old_png":
        (old / "E8.png").write_bytes(b"changed")
    elif target in ("old_weights", "old_metric"):
        path = old.parent / "summary.json"
        report = real._read(path)
        scene = report["scenes"][0]
        if target == "old_weights":
            scene["result_sha256"]["E8"]["weights"] = "wrong"
        else:
            scene["metrics"]["E8"]["eligible_multi_rate"] = -1
        write_json(path, report)
        with pytest.raises(ValueError):
            phone.run(out)
    elif target in ("old_model", "model"):
        path = prior.MODEL if target == "old_model" else phone.MODEL
        path.write_bytes(path.read_bytes()+b" ")
    elif target in ("flat", "digest"):
        if target == "flat":
            summary["flat_support"]["E8F"]["eligible_sites"] = -1
        else:
            summary["scenes"][0]["result_sha256"]["E8F"]["weights"] = "wrong"
        write_json(out / "summary.json", summary)
    else:
        (out / src.name / target).write_bytes(b"changed")
    with pytest.raises(ValueError):
        phone.verify(out)


@pytest.mark.parametrize("field", ["image", "weights", "z", "neff", "invalid", "fallback"])
def test_bad_inference_is_rejected(replay, monkeypatch, field):
    out, _, _ = replay

    def corrupt(geom, ref, tau):
        result = _reference_only(geom, ref, tau)
        a = result[field].copy()
        a.flat[0] = not a.flat[0] if a.dtype == bool else -2
        result[field] = a
        return result

    monkeypatch.setattr(phone, "_candidate", corrupt)
    with pytest.raises(ValueError):
        phone.run(out)
    assert not (out / "summary.json").exists()
