"""Two synthetic projections of the same miniature sensor burst. No DNG downloads."""
import csv

import cv2
import numpy as np
import pytest

from nightburst.experiment import write_json
from nightburst.pipeline import Capture
from refine import real
from steady import phone as prior
from subpixel import phone
from tests.test_compact_phone import replay  # noqa: F401
from tests.test_contour_phone import exported  # noqa: F401
from tests.test_learn_phone import regression  # noqa: F401
from tests.test_refine_real import paired  # noqa: F401
from tests.test_steady_phone import steady_case  # noqa: F401


def _same(pipe):
    return dict(pipe.geometry("E7"), layered=np.zeros(pipe.n, bool))


def _shifted(pipe):
    geom = {k: a.copy() for k, a in _same(pipe).items()}
    for i in range(pipe.n):
        if i == pipe.ref:
            continue
        geom["layered"][i] = True
        geom["flow"][i, ..., 0] += 2
        geom["fb"][i] += .125
        geom["consistency"][i] *= .5
        for name in ("values", "variance", "valid"):
            geom[name][i] = np.roll(geom[name][i], -1, axis=1)
        geom["valid"][i, :, -1] = False
    return geom


@pytest.fixture
def example(steady_case, monkeypatch):
    stage_seven, source, _ = steady_case
    prior.run(stage_seven)
    config = prior.CONFIG.with_name("subpixel-fixture.json")
    geometry = prior.CONFIG.with_name("subpixel-fixture.py")
    write_json(config, {"tau": 1., "methods": list(phone.METHODS)})
    geometry.write_bytes(b"# injected synthetic projection\n")
    meta = real._read(source / "metadata.json")
    spec = real.frozen_config()["scenes"][0]
    with np.load(source / "acquisition.npz") as archive:
        cap = Capture(archive["dn"], meta["ref"], cfa=meta["cfa"], origin=tuple(meta["origin_row_col"]),
                      gains=archive["gains"], metadata=meta["input"],
                      **{k: np.asarray(meta[k]) for k in ("a", "b", "black", "white", "wb", "ccm")})
    reads = []

    def decode(scene):
        assert scene == spec
        reads.append(scene["id"])
        return cap

    monkeypatch.setattr(phone, "PREVIOUS", stage_seven)
    monkeypatch.setattr(phone, "CONFIG", config)
    monkeypatch.setattr(phone, "GEOMETRY", geometry)
    monkeypatch.setattr(phone, "load_scene", decode)
    monkeypatch.setattr(phone, "_project", _shifted)
    return stage_seven.parent / "new-projection", source, stage_seven / source.name, cap, spec, reads


def _files(*paths):
    return {p: real._sha(p) for d in paths for p in d.rglob("*") if p.is_file()}


def test_redecode_and_geometry_specific_evidence(example):
    out, source, old, cap, spec, reads = example
    before = _files(source.parent, old.parent)
    summary = phone.run(out)
    files = _files(out)
    assert summary == phone.verify(out) == real._read(out / "summary.json")
    assert before == _files(source.parent, old.parent) and files == _files(out)
    assert summary["frames"] == 3 and summary["trace_rows"] == 18
    assert summary["layered_frames"] == 2
    assert summary["max_reconstruction_error"] < 1e-6
    assert summary["config_sha256"] == real.fingerprint()
    assert summary["geometry_sha256"] == real._sha(phone.GEOMETRY)
    assert summary["short_support"] == summary["support"]
    assert summary["other_support"] == {}
    scene, folder = summary["scenes"][0], out / source.name
    meta, geometries, results = phone.solution(scene, spec)
    assert reads == [source.name]*3 and meta["ref"] == cap.ref
    assert not scene["same_projection"] and scene["flow_delta"]["median"] == pytest.approx(2.)
    assert scene["flow_delta"]["samples"] == 2*24*36
    assert (folder / "E8G.png").read_bytes() == (old / "E8G.png").read_bytes()
    assert scene["projection_sha256"]["E8G"] != scene["projection_sha256"]["E8H"]
    assert scene["z_sha256"]["E8G"] != scene["z_sha256"]["E8H"]
    for key in ("values", "variance", "flow", "z", "weights", "fb", "consistency"):
        assert scene["probes"]["E8H"]["shadow"][key] != scene["probes"]["E8G"]["shadow"][key]
    for method in phone.METHODS:
        assert (folder / (method+".png")).read_bytes() == phone.png(cap.render(results[method]["image"]))
        trace = scene["probes"][method]
        assert trace["posthoc"]["invalid"] and trace["posthoc"]["weights"] == [0., 0., 0.]
        with (folder / f"{method}.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 9 and {r["method"] for r in rows} == {method}
        for row in rows:
            p = trace[row["point"]]
            i = int(row["frame"])
            x, y = p["point"]
            j = real.CHANNELS.index(row["channel"])
            loc = (i, y//2, x//2, j)
            assert float(row["value"]) == float(geometries[method]["values"][loc])
            assert float(row["z"]) == float(results[method]["z"][loc])
            assert float(row["weight"]) == float(results[method]["weights"][loc])
            assert float(row["dx"]) == float(geometries[method]["flow"][loc[:-1]][0])
            assert row["valid"] == str(bool(geometries[method]["valid"][loc]))
        assert scene["metrics"][method]["clipped_sites"] == 1
        assert 0 <= scene["metrics"][method]["aux_valid_rate"] <= 1
    for name in ("flow", "neff", "fallback", "delta"):
        assert cv2.imread(str(folder / f"{name}.png")).shape == (48, 72, 3)


def test_equal_projections_allowed(example, monkeypatch):
    out, source, _, _, _, _ = example
    monkeypatch.setattr(phone, "_project", _same)
    scene = phone.run(out)["scenes"][0]
    assert scene["same_projection"] and scene["layered_frames"] == 0
    assert scene["flow_delta"]["max"] == 0
    assert scene["regions"]["flat"]["chroma_e8h_over_e8g"] == 1
    assert scene["metrics"]["E8G"] == scene["metrics"]["E8H"]
    assert scene["probes"]["E8G"] == scene["probes"]["E8H"]
    assert not cv2.imread(str(out / source.name / "delta.png")).any()


def test_auxiliary_eligibility_depends_on_projection(example, monkeypatch):
    out, *_ = example

    def unavailable(pipe):
        geom = _shifted(pipe)
        geom["valid"][np.arange(pipe.n) != pipe.ref] = False
        return geom

    monkeypatch.setattr(phone, "_project", unavailable)
    report = phone.run(out)
    g, h = (report["support"][m] for m in phone.METHODS)
    assert g["eligible_sites"] > 0 and h["eligible_sites"] == h["aux_valid"] == 0
    assert h["fallback_rate"] == 1 and h["eligible_ref_ge_95_rate"] is None
    assert report["eligibility_change"] == dict(shared=0, lost=g["eligible_sites"], gained=0)


def test_preserve_inputs(example):
    out, source, old, *_ = example
    for directory in (source.parent, old, old.parent, out.parent, phone.CONFIG.parent):
        with pytest.raises(ValueError, match="separate"):
            phone.run(directory)
    assert not out.exists()


@pytest.mark.parametrize("field", ["projection", "reference", "flow", "layered", "confidence"])
def test_reject_projector_errors(example, monkeypatch, field):
    out, *_ = example

    def bad(pipe):
        result = _shifted(pipe)
        if field == "projection":
            pipe.geometry("E7")["flow"][0].fill(42)
        elif field == "reference":
            result["values"][pipe.ref, 0, 0, 0] += 1
        elif field == "flow":
            result["flow"][0, 0, 0, 0] = np.nan
        elif field == "layered":
            result["layered"][pipe.ref] = True
        else:
            result["consistency"][0, 0, 0] = 1.5
        return result

    monkeypatch.setattr(phone, "_project", bad)
    with pytest.raises(ValueError):
        phone.run(out)
    assert not (out / "summary.json").exists()


def test_z_cannot_be_reused_across_geometries(example, monkeypatch):
    out, *_ = example
    saved_z = []

    def wrong_residual(g, ref, tau):
        calc = real._fuse(g, ref, "E7", tau)
        saved_z.append(calc["z"])
        calc["z"] = saved_z[0]
        return calc

    monkeypatch.setattr(prior, "_candidate", wrong_residual)
    with pytest.raises(ValueError, match="projection-specific residual"):
        phone.run(out)


@pytest.mark.parametrize("target", ["dn", "gain", "projection.npz", "E8G.png", "E8H.png", "flow.png",
                                    "E8G.csv", "E8H.csv", "z_hash", "geometry", "layered_count"])
def test_verify_rejects_modified_data(example, target):
    out, source, old, cap, spec, _ = example
    summary = phone.run(out)
    if target == "dn":
        cap.dn[0, 0, 0] += 1
    elif target == "gain":
        cap.gains[0, 0, 0, 0] = 2.
    elif target == "projection.npz":
        with (source / target).open("ab") as f:
            f.write(b"trailer")
    elif target == "E8G.png":
        (old / target).write_bytes(b"edited")
    elif target == "geometry":
        phone.GEOMETRY.write_bytes(b"changed geometry file")
    elif target in ("z_hash", "layered_count"):
        scene = summary["scenes"][0]
        if target == "z_hash":
            scene["z_sha256"]["E8H"] = scene["z_sha256"]["E8G"]
        else:
            scene["layered_frames"] = 0
        write_json(out / "summary.json", summary)
        with pytest.raises(ValueError, match="solution"):
            phone.solution(scene, spec)
    else:
        (out / source.name / target).write_bytes(b"edited")
    with pytest.raises(ValueError):
        phone.verify(out)


def test_real_projector_on_synthetic_dn():
    from subpixel.geometry import project
    rng = np.random.default_rng(53)
    base = rng.integers(170, 390, (64, 96), dtype=np.uint16)
    dn = np.stack([np.roll(base, -2, 1), base, np.roll(base, 2, 0)])
    dn[1, 21, 15] = 4095
    pipe = phone.Pipeline(Capture(dn, 1, cfa="BGGR"))
    old = pipe.geometry("E7")
    initial = phone._projection_hash(old)
    for a in (*pipe.inputs, pipe.saturated, *old.values()):
        a.flags.writeable = False
    new = project(pipe)
    assert phone._projection_hash(old) == initial
    assert new["layered"].shape == (3,) and not new["layered"][1]
    for g in (old, new):
        result, z, digest, hashes, error = phone._solve(g, pipe, 1.)
        assert result["invalid"].sum() == 1
        assert z.shape == g["values"].shape and digest == phone._projection_hash(g)
        assert set(hashes) == set(phone.export.FIELDS)
        assert error < 2.e-6
