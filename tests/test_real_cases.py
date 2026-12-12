"""Real-data contracts using small deterministic arrays. No photos or network required."""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from nightburst.pipeline import Capture, METHODS, calibrate
from nightburst.real import CONFIG, frozen_config, native_roi, orient
from nightburst.sensor import unpack
from tools.real_cases import neighbour_stats, original_review, sha
from tools.real_review import patch


@pytest.mark.parametrize("orientation,k", [(1,0),(3,2),(6,-1),(8,1)])
@pytest.mark.parametrize("origin", [(0,0),(1,0),(0,1),(1,1)])
def test_orient_cfa_noise_and_bad_samples(orientation, k, origin):
    raw = np.arange(3*16*28, dtype=np.uint16).reshape(3,16,28) + 99
    gains = np.random.default_rng(71).uniform(1,1.2,(3,8,14,4)).astype(np.float32)
    bad = np.zeros_like(raw, dtype=bool)
    bad[0,1,4] = True
    c = Capture(raw, 1, cfa="GBRG", origin=origin, black=[70,71,72,73],
                white=[2000,2100,2200,2300], a=[.0001,.0003,.0002,.0004],
                b=np.array([.1,.2,.3,.4])*1.e-6, gains=gains, bad=bad, wb=(2.,1.,1.1,1.5))
    rotated = orient(c, orientation, 1.)
    assert np.array_equal(rotated.dn, np.rot90(raw, k, (1,2)))
    for before, after in zip(calibrate(c), calibrate(rotated), strict=True):
        expected = np.rot90(unpack(before, c.cfa, origin), k, (1,2))
        assert np.array_equal(expected, unpack(after, rotated.cfa, rotated.origin))
    old_value, new_value = calibrate(c)[0][1], calibrate(rotated)[0][1]
    np.testing.assert_allclose(rotated.render(new_value), np.rot90(c.render(old_value), k), atol=1)
    bright = orient(c, orientation, 2.)
    assert np.array_equal(calibrate(bright)[0], calibrate(rotated)[0])
    assert np.array_equal(bright.wb, 2*np.array(rotated.wb))


@pytest.mark.parametrize("orientation,k", [(1,0),(3,2),(6,-1),(8,1)])
def test_native_roi_exact_nonzero_offset(orientation,k):
    data = np.arange(16*22).reshape(16,22)
    roi = (3,5,10,8)
    x,y,w,h = native_roi(roi, [2,6,18,28], orientation)
    assert np.array_equal(np.rot90(data,k)[5:13,3:13], np.rot90(data[y:y+h,x:x+w],k))


def test_config_matches_frozen_sources():
    cfg = frozen_config()
    sources = json.loads((CONFIG.parent/"hdrplus_sources.json").read_text(encoding="utf8"))["scenes"]
    assert list(sources) == [s["id"] for s in cfg["scenes"]]
    assert sum(len(s["files"]) for s in cfg["scenes"]) == 74
    for s in cfg["scenes"]:
        assert sorted(n for n in sources[s["id"]] if n.endswith(".dng")) == s["files"]
        assert s["files"][(len(s["files"])-1)//2] == s["reference_file"]


@pytest.mark.parametrize("field,value", [("id", "../outside"), ("roi",[0,0,100,33]),
    ("flat",[0,0,80,700]), ("points",{"detail":[1000,5]}), ("display_gain",0)])
def test_config_rejects_bad_geometry(tmp_path, field, value):
    cfg = frozen_config()
    cfg["scenes"][0][field] = value
    local = tmp_path / "bad.json"
    local.write_text(json.dumps(cfg),encoding="utf8")
    with pytest.raises(ValueError):
        frozen_config(local)


def test_signed_differences_ignore_bad_and_flat_channels():
    source = np.random.default_rng(2).normal(size=(20,18,4))
    source[..., 1] = 0
    valid = np.ones_like(source, dtype=bool)
    valid[4:9,:] = False
    fused = source/2
    fused[~valid] = 1.e5
    ratio, rows = neighbour_stats(source,fused,valid,[0,0,36,40])
    assert ratio == .5 and [r["channel"] for r in rows] == ["R","Gb","B"]
    assert neighbour_stats(source,fused,valid,None) == (None,[])
    assert neighbour_stats(source,fused,~np.ones_like(valid),[0,0,36,40]) == (None,[])


def test_original_key_binds_images_even_when_a_new_export_is_shuffled(tmp_path):
    mapping = {f"P{i+1:02}":method for i,method in enumerate(reversed(METHODS))}
    for method in METHODS:
        (tmp_path / f"{method}.png").write_bytes(method.encode())
    records = dict(note="Test", images={k:dict(sha256=sha(tmp_path/f"{method}.png"), scores=[3,2,2,1])
                                       for k,method in mapping.items()})
    assert original_review(tmp_path, records, mapping)["rows"][0] == ["P01","E7",3,2,2,1]
    with pytest.raises(ValueError, match="permutation"):
        original_review(tmp_path, records, dict(mapping, P01="E0"))
    (tmp_path / "E7.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="PNG changed"):
        original_review(tmp_path, records, mapping)


def test_patch_preserves_pixels_on_border():
    image = Image.fromarray(np.arange(80,dtype=np.uint8).reshape(8,10))
    assert np.array_equal(patch(image,(9,7),6,4), np.asarray(image)[4:,4:])
    with pytest.raises(ValueError):
        patch(image,(0,0),11,1)
