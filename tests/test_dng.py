"""Local uncompressed and lossless miniature Bayer DNGs, independent of network access."""

import json
import struct

import numpy as np
import pytest
import tifffile

from nightburst.dng import audit_burst, load_burst
from nightburst.pipeline import Pipeline, calibrate
from nightburst.sensor import pack


def _dng(root, index, *, exposure=30, iso=800, cfa="GRBG", profile=True,
         wb=True, shape=(40, 48), active=None, label=None, opcode=False,
         colors=(0, 1, 2), lossless=False, default_crop=None, orientation=1):
    h, w = shape
    data = (np.arange(h * w, dtype=np.uint32).reshape(h, w) % 2000 + 100 + index).astype(np.uint16)
    tags = [
        (50706, "B", 4, (1, 4, 0, 0), False),
        (50708, "s", 0, "NightBurst synthetic fixture", False),
        (33421, "H", 2, (2, 2), False),
        (33422, "B", 4, tuple("RGB".index(x) for x in cfa), False),
        (50710, "B", 3, colors, False),
        (274, "H", 1, orientation, False),
        (50829, "I", 4, active or (2, 1, h - 2, w - 1), False),
        (50713, "H", 2, (2, 2), False),
        (50714, "2I", 4, (66, 1, 67, 1, 68, 1, 69, 1), False),
        (50717, "I", 1, 4095, False),
        (33434, "2I", 1, (1, exposure), False),
        (34855, "H", 1, iso, False),
        (50721, "2i", 9, tuple(t for v in np.eye(3, dtype=int).flat for t in (int(v), 1)), False),
    ]
    if default_crop:
        tags.append((50719, "I", 2, default_crop[:2], False))
        tags.append((50720, "I", 2, default_crop[2:], False))
    if profile:
        values = (.002, .0001, .003, .0002, .004, .0003) if profile is True else profile
        tags.append((51041, "d", len(values), values, False))
    if wb:
        tags.append((50728, "2I", 3, (1, 2, 1, 1, 2, 3), False))
    if opcode:
        payload = bytes(4) if opcode is True else opcode
        tags.append((51009, "B", len(payload), payload, False))
    path = root / (label or f"payload_N{index}.dng")
    kw = dict(photometric=32803, metadata=None, extratags=tags)
    if lossless:
        import imagecodecs
        encoded = imagecodecs.ljpeg_encode(data, bitspersample=16)
        tifffile.imwrite(path, iter([encoded]), shape=data.shape, dtype=data.dtype,
                         compression=7, bitspersample=16, rowsperstrip=h, **kw)
    else:
        tifffile.imwrite(path, data, **kw)
    return data


def _map(root, index, gains=(1., 1.3, 1.7, 2.)):
    m = np.tile(np.float32(gains), (4, 6, 1))
    tifffile.imwrite(root / f"lens_shading_map_N{index}.tiff", m,
                     photometric="rgb", planarconfig="contig", metadata=None)


def test_numeric_order_reference_phase_and_render(tmp_path):
    _dng(tmp_path, 10)
    ref = _dng(tmp_path, 2)
    _dng(tmp_path, 1)
    _dng(tmp_path, 15, exposure=5)
    _dng(tmp_path, 12, iso=1600)
    _dng(tmp_path, 14, cfa="RGGB")
    _dng(tmp_path, 11, shape=(40, 50))
    _dng(tmp_path, 0, label="merged.dng")
    np.savetxt(tmp_path / "rgb2rgb.txt", np.eye(3))
    c = load_burst(tmp_path, roi=(5, 3, 32, 30))
    assert c.metadata["files"] == ["payload_N1.dng", "payload_N2.dng", "payload_N10.dng"]
    reasons = {x["file"]: x["reason"] for x in c.metadata["excluded"]}
    assert "long exposure" in reasons["payload_N15.dng"]
    assert reasons["payload_N12.dng"] == "ISO"
    assert reasons["payload_N14.dng"] == "cfa"
    assert "shape" in reasons["payload_N11.dng"]
    assert c.ref == 1 and c.metadata["reference_file"] == "payload_N2.dng"
    assert c.origin == (3, 5) and c.cfa == "GRBG"
    assert np.array_equal(c.dn[c.ref], ref[5:35, 6:38])
    np.testing.assert_array_equal(c.black[1], [67, 66, 69, 68])
    np.testing.assert_allclose(c.a[1], [.002, .003, .003, .004])
    np.testing.assert_allclose(c.b[1], [.0001, .0002, .0002, .0003])
    assert c.wb == (2., 1., 1.5)
    np.testing.assert_allclose(c.ccm, np.eye(3))
    assert json.loads(json.dumps(c.metadata))["noise_source"] == "NoiseProfile"
    values = calibrate(c)[0]
    expected = (pack(c.dn[1], "GRBG", (3, 5)) - c.black[1]) / (4095 - c.black[1])
    np.testing.assert_allclose(values[1], expected)
    assert c.render(values[c.ref]).shape == (30, 32, 3)
    assert np.isfinite(Pipeline(c).result("E7")["image"]).all()


def test_gain_maps_are_applied_once_and_variances_scale_quadratically(tmp_path):
    for i in (1, 2):
        _dng(tmp_path, i, opcode=True)
        _map(tmp_path, i)
    c = load_burst(tmp_path, shading="required")
    assert c.metadata["gain_files"] == ["lens_shading_map_N1.tiff", "lens_shading_map_N2.tiff"]
    off = load_burst(tmp_path, shading="off")
    assert off.gains is None
    x, v, _ = calibrate(c)
    x0, v0, _ = calibrate(off)
    gains = np.float32([1., 1.3, 1.7, 2.])
    np.testing.assert_allclose(x, x0 * gains, rtol=1e-6)
    np.testing.assert_allclose(v, v0 * gains**2, rtol=1e-6)


def test_unverified_noise_and_incomplete_shading_are_explicit(tmp_path):
    _dng(tmp_path, 1, profile=False, wb=False)
    _dng(tmp_path, 3)
    _map(tmp_path, 3)
    with pytest.raises(ValueError, match="NoiseProfile"):
        load_burst(tmp_path)
    with pytest.raises(ValueError, match="required"):
        load_burst(tmp_path, noise=(.003, .00002), shading="required")
    c = load_burst(tmp_path, noise=(.003, .00002))
    assert c.gains is None and c.ccm is None and c.wb == (1., 1., 1.)
    assert c.metadata["noise_source"] == "manual"
    assert len(c.metadata["warnings"]) >= 4
    np.testing.assert_allclose(c.a, .003)
    assert c.ref == 0


def test_default_roi_and_rejections(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_burst(tmp_path)
    _dng(tmp_path, 0, shape=(550, 820))
    c = load_burst(tmp_path)
    assert c.dn.shape == (1, 512, 768) and c.origin == (17, 25)
    for roi in ((0, 0, 43, 30), (-1, 0, 12, 12), (500, 500, 400, 100)):
        with pytest.raises(ValueError, match="ROI"):
            load_burst(tmp_path, roi=roi)
    with pytest.raises(ValueError, match="noise"):
        load_burst(tmp_path, noise=(.002, -1.))
    with pytest.raises(ValueError, match="shading"):
        load_burst(tmp_path, shading="on")
    _dng(tmp_path, 0, label="payload_N000.dng")
    with pytest.raises(ValueError, match="Duplicate"):
        load_burst(tmp_path)


def test_invalid_map_and_non_payload_are_never_silently_accepted(tmp_path):
    _dng(tmp_path, 0, label="merged.dng")
    with pytest.raises(FileNotFoundError):
        load_burst(tmp_path)
    _dng(tmp_path, 9)
    _map(tmp_path, 9, gains=(1., -1., 1., 1.))
    with pytest.raises(ValueError, match="positive"):
        load_burst(tmp_path)



def test_libraw_fallback_will_not_stack_an_uncertain_gain_map(tmp_path, monkeypatch):
    from nightburst import dng

    data = _dng(tmp_path, 2, opcode=True)
    _map(tmp_path, 2)

    def fake_libraw(path, info, roi):
        x, y, w, h = roi
        return data[y + 2:y + 2 + h, x + 1:x + 1 + w], "rawpy"

    monkeypatch.setattr(dng, "_decode", fake_libraw)
    cap = load_burst(tmp_path)
    assert cap.gains is None
    assert any("double correction" in w for w in cap.metadata["warnings"])
    with pytest.raises(ValueError, match="double shading"):
        load_burst(tmp_path, shading="required")


def test_map_uses_full_sensor_coordinates_for_an_odd_crop(tmp_path):
    _dng(tmp_path, 1, cfa="RGGB")
    table = np.ones((5, 7, 4), np.float32)
    table += np.arange(7)[None, :, None] / 6
    tifffile.imwrite(tmp_path / "lens_shading_map_N1.tiff", table,
                     photometric="rgb", planarconfig="contig", metadata=None)
    cap = load_burst(tmp_path, roi=(29, 5, 16, 16))
    # RGGB at odd origin places red one source column to the right of Gr.
    first = cap.gains[0, 0, 0]
    np.testing.assert_allclose(first, 1. + np.array([30, 29, 30, 29]) / 45, atol=.003)


def test_dng_command_preserves_previous_observations(tmp_path, monkeypatch):
    import sys
    from nightburst import __main__ as cli
    source = tmp_path / "inputs"
    source.mkdir()
    for number in (0, 1, 2):
        _dng(source, number, shape=(96, 128))
        _map(source, number)
    _dng(source, 3, exposure=4, shape=(96, 128))
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["nightburst", "dng", str(source), "--roi", "3", "5", "80", "68"])
    cli.main()
    cli.main()
    outputs = sorted((tmp_path / "results").iterdir())
    assert len(outputs) == 2
    for folder in outputs:
        meta = json.loads((folder / "metadata.json").read_text(encoding="utf8"))
        assert meta["shape"] == [3, 68, 80]
        assert meta["input"]["excluded"][0]["file"] == "payload_N3.dng"
        assert len(meta["input"]["gain_files"]) == 3
        assert (folder / "E7.png").is_file() and (folder / "blind" / "scores.csv").is_file()
        assert not (folder / "truth.npz").exists()


def test_audit_no_pixel_decode_and_unavailable_profiles(tmp_path, monkeypatch):
    from nightburst import dng
    _dng(tmp_path, 1, profile=False)
    _dng(tmp_path, 2, wb=False)
    _dng(tmp_path, 3, exposure=2)
    _dng(tmp_path, 4, iso=0)
    _map(tmp_path, 1)
    monkeypatch.setattr(dng, "_decode", lambda *args: pytest.fail("Audit decoded pixels"))
    info = audit_burst(tmp_path)
    assert info["ref"] == 0 and info["reference_file"] == "payload_N1.dng"
    assert info["missing_noise"] == ["payload_N1.dng"]
    assert info["missing_gain"] == ["payload_N2.dng"]
    assert info["missing_wb"] == ["payload_N2.dng"]
    assert not info["has_matrix"]
    reasons = {x["file"]: x["reason"] for x in info["excluded"]}
    assert "long exposure" in reasons["payload_N3.dng"]
    assert "Invalid EXIF" in reasons["payload_N4.dng"]
    assert json.loads(json.dumps(info))["frames"][0]["tag_sources"]["ExposureTime"] == "IFD"


def test_audit_keeps_all_invalid_burst_exclusions(tmp_path):
    _dng(tmp_path, 7, iso=0)
    info = audit_burst(tmp_path)
    assert info["files"] == [] and info["reference_file"] is None and info["ref"] is None
    assert "ISOSpeedRatings" in info["excluded"][0]["reason"]
    with pytest.raises(ValueError, match="No usable RAW"):
        load_burst(tmp_path)


def test_preferred_crop_recorded_but_sensor_roi_preserved(tmp_path):
    a = _dng(tmp_path, 0, default_crop=(3, 4, 40, 26), orientation=6)
    _dng(tmp_path, 1, default_crop=(3, 4, 40, 26), orientation=6)
    _dng(tmp_path, 2, default_crop=(1, 4, 40, 26), orientation=6)
    c = load_burst(tmp_path, roi=(1, 1, 16, 12))
    assert c.metadata["orientation"] == 6 and c.metadata["frame_numbers"] == [0, 1]
    assert c.metadata["frames"][0]["default_crop_xywh"] == (3, 4, 40, 26)
    assert "default_crop_xywh" in c.metadata["excluded"][0]["reason"]
    np.testing.assert_array_equal(c.dn[0], a[3:15, 2:18])


def test_nonstandard_colour_plane_order_does_not_permute_sensor_pattern(tmp_path):
    _dng(tmp_path, 0, cfa="BGGR", colors=(2, 0, 1))
    c = load_burst(tmp_path)
    assert c.cfa == "BGGR"
    assert c.wb == (1., 1.5, 2.)
    np.testing.assert_allclose(c.a[0], [.003, .004, .004, .002])
    np.testing.assert_allclose(c.b[0], [.0002, .0003, .0003, .0001])


def test_shared_noise_and_lossless_jpeg_preserve_integer_dn(tmp_path):
    a = _dng(tmp_path, 4, lossless=True, shape=(96, 128), profile=(.001, .00002))
    c = load_burst(tmp_path, roi=(1, 1, 100, 68))
    assert c.metadata["decoders"] == ["tifffile"]
    assert c.metadata["frames"][0]["compression"] == 7
    assert c.metadata["frames"][0]["bits_per_sample"] == 16
    np.testing.assert_array_equal(c.dn[0], a[3:71, 2:102])
    np.testing.assert_allclose(c.a, .001)
    np.testing.assert_allclose(c.b, .00002)


def _embedded_gain_maps():
    payload = struct.pack(">I", 4)
    # Deliberately shuffled entries. Physical phase identifies the channel.
    for y, x, gain in [(0, 0, 2.), (1, 0, 1.3), (0, 1, 1.7), (1, 1, 1.)]:
        head = struct.pack(">10I4dI", y, x, 39, 47, 0, 1, 2, 2, 4, 6, .25, 1/6, 0, 0, 1)
        values = np.full((4, 6), gain, dtype=">f4").tobytes()
        payload += struct.pack(">4I", 9, 0x01030000, 0, len(head)+len(values)) + head + values
    return payload


def test_lossless_dng_and_sidecars_validate_gain_order_and_apply_once(tmp_path):
    _dng(tmp_path, 4, lossless=True, cfa="BGGR", opcode=_embedded_gain_maps(), active=(0, 0, 40, 48))
    _map(tmp_path, 4)
    c = load_burst(tmp_path, shading="required")
    assert c.metadata["gain_checks"][0]["embedded_max_abs_by_channel"] == [0.0]*4
    plain = load_burst(tmp_path, shading="off")
    np.testing.assert_array_equal(c.dn, plain.dn)
    np.testing.assert_allclose(calibrate(c)[0], calibrate(plain)[0] * np.float32([1, 1.3, 1.7, 2]), rtol=1e-6)
    _map(tmp_path, 4, gains=(1., 1.7, 1.3, 2.))
    with pytest.raises(ValueError, match="gains disagree"):
        load_burst(tmp_path, shading="required")
