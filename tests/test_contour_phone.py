"""Exercise the known-burst replay on miniature mock exports, with E7 as the candidate."""
import csv

import cv2
import numpy as np
import pytest

from contour import phone
from nightburst.experiment import write_json
from nightburst.sensor import pack
from refine import real
from tests.test_refine_real import paired  # noqa: F401  stage-two fixture


def _mock_candidate(geom, ref, tau):
    return real._fuse(geom, ref, "E7", tau)


@pytest.fixture
def exported(paired, monkeypatch):
    stage_three, source = paired
    real.run(stage_three)
    out = stage_three.parent / "phone"
    monkeypatch.setattr(phone, "PREVIOUS", stage_three)
    monkeypatch.setattr(phone, "_candidate", _mock_candidate)
    return out, source, stage_three / source.name


def _digests(*folders):
    return {p: real._sha(p) for d in folders for p in d.rglob("*") if p.is_file()}


def test_end_to_end(exported):
    out, source, archived = exported
    before = _digests(source.parent, archived.parent)
    result = phone.run(out=out)
    written = _digests(out)
    assert result == phone.verify(out=out) == real._read(out / "summary.json")
    assert written == _digests(out)
    assert before == _digests(source.parent, archived.parent)
    assert result["frames"] == 3 and result["trace_rows"] == 27
    assert result["max_reconstruction_error"] < 1e-6
    assert not list(out.rglob("*.npz"))
    item, folder = result["scenes"][0], out / source.name
    for key in ("metrics", "result_sha256"):
        assert item[key]["R2"] == item[key]["E7"]
    assert item["metrics"]["R2"]["fallback_rate"] > 0
    assert item["metrics"]["R2"]["invalid_rate"] == pytest.approx(1/(72*48))
    assert item["regions"]["flat"]["r2_over_e7"] == pytest.approx(1.)
    assert item["regions"]["flat"]["chroma_r2_over_e7"] == pytest.approx(1.)
    assert item["probes"]["posthoc"]["invalid"]
    for method in phone.METHODS:
        clipped = item["probes"]["posthoc"]["methods"][method]
        assert clipped["weights"] == [0., 0., 0.] and clipped["neff"] == 0
        assert not clipped["fallback"]
        assert len(item["result_sha256"][method]["weights"]) == 64
    for name in ("E7", "R1"):
        assert (folder / f"{name}.png").read_bytes() == (archived / f"{name}.png").read_bytes()
    assert (folder / "R2.png").read_bytes() == (source / "E7.png").read_bytes()
    for name in ("delta", "neff", "fallback"):
        assert cv2.imread(str(folder / f"{name}.png")).shape == (48, 72, 3)
    with (folder / "points.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 27 and {r["method"] for r in rows} == set(phone.METHODS)
    assert sum(r["reference"] == "True" for r in rows) == 9
    assert sum(r["invalid"] == "True" for r in rows) == 9


def test_only_separate_output(exported):
    out, source, archived = exported
    for path in (source, source.parent, archived, archived.parent, out.parent):
        with pytest.raises(ValueError, match="separate"):
            phone.run(path)
    path = archived.parent / "summary.json"
    summary = real._read(path)
    summary["source_sha256"] = "changed"
    write_json(path, summary)
    with pytest.raises(ValueError, match="fingerprint"):
        phone.run(out)
    assert not out.exists()


@pytest.mark.parametrize("kind", ["projection.npz", "R1.npz", "E7.png", "R1.png", "R2.png",
                                  "neff.png", "fallback.png", "delta.png", "points.csv",
                                  "digest", "region", "old_stat"])
def test_verify_rejects_tampering(exported, kind):
    out, source, archived = exported
    summary = phone.run(out)
    if kind == "projection.npz":
        with (source / kind).open("ab") as stream:
            stream.write(b"extra bytes leave npz arrays unchanged")
    elif kind == "R1.npz":
        with np.load(archived / kind) as saved:
            replacement = dict(saved)
        replacement["weights"][0, 0, 0, 2] = -1
        np.savez(archived / kind, **replacement)
    elif kind == "digest":
        summary["scenes"][0]["result_sha256"]["R2"]["weights"] = "changed"
        write_json(out / "summary.json", summary)
    elif kind == "region":
        summary["scenes"][0]["regions"]["flat"]["chroma_r2_over_r1"] = 0
        write_json(out / "summary.json", summary)
    elif kind == "old_stat":
        path = archived.parent / "summary.json"
        summary = real._read(path)
        summary["scenes"][0]["metrics"]["R1"]["ref_weight"] = 0
        write_json(path, summary)
    elif kind == "E7.png":
        (source / kind).write_bytes(b"broken")
    elif kind == "R1.png":
        (archived / kind).write_bytes(b"broken")
    else:
        (out / source.name / kind).write_bytes(b"broken")
    with pytest.raises(ValueError):
        phone.verify(out)


@pytest.mark.parametrize("key", ["weights", "z", "neff", "invalid", "fallback", "image"])
def test_bad_candidate_outside_probes(exported, monkeypatch, key):
    out, _, _ = exported

    def corrupted(geom, ref, tau):
        result = _mock_candidate(geom, ref, tau)
        a = result[key]
        a.flat[0] = not a.flat[0] if a.dtype == bool else -1
        return result

    monkeypatch.setattr(phone, "_candidate", corrupted)
    with pytest.raises(ValueError):
        phone.run(out)
    assert not (out / "summary.json").exists()


@pytest.mark.parametrize("cfa", ["BGGR", "RGGB", "GRBG", "GBRG"])
def test_odd_crop_uses_exact_physical_sites(cfa):
    raw = np.random.default_rng(320).uniform(0, 1, (32, 38)).astype("f4")
    a = pack(raw, cfa)
    meta = dict(cfa=cfa, ref=0, origin_row_col=(0, 0), wb=[1., 1., 1.], shape=(3, 32, 38))
    mask = np.zeros_like(a, bool)
    values = np.stack([a]*3)
    results = {k: dict(image=a * factor, invalid=mask, fallback=mask, neff=np.ones_like(a)*3,
                       weights=np.ones_like(values)/3)
               for k, factor in zip(phone.METHODS, (1., .5, .25), strict=True)}
    region = phone._region([3, 7, 20, 19], meta, dict(values=values), results)
    assert region["samples"] == 380 and region["complete_cells"] == 81
    assert region["r2_over_r1"] == pytest.approx(.5)
    assert region["chroma_r2_over_e7"] == pytest.approx(.25)
    assert region["neff"]["R2"] == 3.
    assert region["ref_weight"]["R2"] == pytest.approx(1/3)


def test_full_weight_digest_catches_off_probe_rounding_change(exported, monkeypatch):
    out, _, _ = exported
    phone.run(out)

    def perturbed(geom, ref, tau):
        result = _mock_candidate(geom, ref, tau)
        # A one-ULP perturbation to an auxiliary contribution preserves the reconstruction
        # tolerances, all scalar summaries, and all PNGs. Only the full weight digest changes.
        weights = result["weights"][0]
        eligible = weights > 0
        for x, y in [(9, 10), (62, 43), (8, 14)]:
            eligible[y//2, x//2] = False
        i = np.flatnonzero(eligible)[0]
        weights.flat[i] = np.nextafter(weights.flat[i], np.float32(0))
        return result

    monkeypatch.setattr(phone, "_candidate", perturbed)
    with pytest.raises(ValueError, match="result digest"):
        phone.verify(out)
