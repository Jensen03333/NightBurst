"""Small simulated Bayer exports exercise paired real-data runs without downloaded files."""
import csv
import json

import cv2
import numpy as np
import pytest

from nightburst.experiment import write_json
from nightburst.export import export_burst
from refine.fusion import fuse
from nightburst.pipeline import Capture, source_hash
from nightburst.sensor import pack, unpack
from refine import real
from tools.real_cases import neighbour_stats, summarize


@pytest.fixture
def paired(tmp_path, monkeypatch):
    sid = "mock_20000101_000000_001"
    source = tmp_path / "stage_two"
    folder = source / sid
    out = tmp_path / "separate"
    w, h, ref = 72, 48, 1
    files = [f"payload_N{i:03d}.dng" for i in range(3)]
    spec = dict(id=sid, title="Unit test", category="fixture", display_gain=2., roi=[0,0,w,h],
                points={"detail":[9,10],"shadow":[62,43]}, flat=[20,18,32,26], files=files,
                reference_file=files[ref], excluded=[])
    monkeypatch.setattr(real, "REAL", source)
    monkeypatch.setattr(real, "PROBES", {sid:{"point":[8,14]}})
    monkeypatch.setattr(real, "frozen_config", lambda: dict(tau=1., scenes=[spec]))
    monkeypatch.setattr(real, "fingerprint", lambda: "test-fingerprint")
    rng = np.random.default_rng(12)
    dn = rng.integers(130, 165, (3,h,w), dtype=np.uint16)
    dn[ref,14,8] = 4095
    for i in (0, 2):
        dn[i, 6:18, 15:28] = 4095
    frames = [dict(file=f, active=[0,0,h,w], orientation=1, model="test", iso=400,
                   exposure_s=.01, wb=[1.,1.,1.], profile=[[.00045,.000004]]*4,
                   black=[64]*4, white=4095) for f in files]
    meta = dict(source="dng", burst_folder=sid, ref=ref, reference_file=files[ref], files=files,
                excluded=[], frames=frames, decoders=["fixture"]*3, warnings=[], ccm=np.eye(3).tolist(),
                roi=spec["roi"], noise_source="NoiseProfile", noise_override=None,
                matrix_source="rgb2rgb.txt", gain_files=files, display_gain=spec["display_gain"],
                display_roi=spec["roi"], orientation_applied=1, points=spec["points"])
    c = Capture(dn, ref, cfa="BGGR", gains=np.ones((3,h//2,w//2,4), np.float32),
                black=np.full((3,4),64), white=np.full((3,4),4095),
                a=np.full((3,4),.00045,dtype=np.float32), b=np.full((3,4),.000004,dtype=np.float32), wb=(2.,2.,2.),
                ccm=np.eye(3), metadata=meta)
    export_burst(c, folder, decode_s=.05)
    summary = summarize(c, spec, folder)
    summary["config_sha256"] = real.fingerprint()
    write_json(folder / "summary.json", summary)
    write_json(source / "manifest.json", dict(config_sha256=real.fingerprint(),
               source_sha256=source_hash(), tau=1., scenes=[summary]))
    return out, folder


def test_paired_export_reconstructs_without_modifying_sources(paired):
    out, folder = paired
    before = {f:real._sha(f) for f in folder.rglob("*") if f.is_file()}
    result = real.run(out)
    assert result == real.verify(out) == json.loads((out/"summary.json").read_text(encoding="utf8"))
    assert before == {f:real._sha(f) for f in folder.rglob("*") if f.is_file()}
    assert result["frames"] == 3 and result["trace_rows"] == 27
    assert result["max_reconstruction_error"] < 1.e-6
    item = result["scenes"][0]
    probe = item["probes"]["posthoc"]
    assert probe["invalid"] and probe["channel"] == "B"
    for method in real.METHODS:
        assert probe["methods"][method]["weights"] == [0.,0.,0.]
        assert probe["methods"][method]["neff"] == 0
        assert item["metrics"][method]["invalid_rate"] == pytest.approx(1/(72*48))
    dest = out / folder.name
    for method in ("E0","E7"):
        assert (dest/f"{method}.png").read_bytes() == (folder/f"{method}.png").read_bytes()
    for method in ("CTR","R1","delta","blend","neff","fallback"):
        assert cv2.imread(str(dest/f"{method}.png")).shape == (48,72,3)
    rows = list(csv.DictReader((dest/"points.csv").open(encoding="utf-8-sig")))
    assert len(rows)==27 and {r["method"] for r in rows} == set(real.METHODS)
    assert item["regions"]["flat"]["chroma_r1_over_e7"] > 0
    assert 0 <= item["metrics"]["R1"]["blend_mean"] <= 1
    assert item["metrics"]["CTR"]["blend_mean"] == 1
    assert item["metrics"]["E7"]["blend_mean"] == 0
    assert len(probe["centre_z"]) == 3 and np.isfinite(probe["centre"])
    assert item["regions"]["flat"]["mad_ratio"]["E7"] == pytest.approx(
        real._read(folder/"flat.json")["ratio"])
    assert not any("psnr" in k.lower() for k in item["metrics"]["R1"])


def test_preserve_original_export_and_fingerprint(paired):
    out, folder = paired
    for path in (folder, folder.parent, folder.parent.parent):
        with pytest.raises(ValueError, match="separate"):
            real.run(path)
    data = real._read(folder.parent/"manifest.json")
    data["source_sha256"] = "old"
    write_json(folder.parent/"manifest.json", data)
    with pytest.raises(ValueError, match="fingerprint"):
        real.run(out)
    assert not out.exists()


@pytest.mark.parametrize("where", ["R1.npz", "CTR.npz", "summary.json", "points.csv", "blend.png",
                                    "R1.png", "original", "archive"])
def test_reject_corrupted_results(paired, where):
    out, folder = paired
    real.run(out)
    file = out / folder.name / where
    if where.endswith(".npz"):
        with np.load(file) as f:
            arrays = dict(f)
        arrays["weights"][0,0,0,0] = -9
        np.savez(file, **arrays)
    elif where == "summary.json":
        write_json(out / where, dict(scenes=[]))
    elif where == "original":
        (folder/"E7.png").write_bytes(b"wrong")
    elif where == "archive":
        data = real._read(folder/"metadata.json")
        data["dn_sha256"] = "broken"
        write_json(folder/"metadata.json",data)
    else:
        file.write_bytes(b"broken")
    with pytest.raises(ValueError):
        real.verify(out)


@pytest.mark.parametrize("key", ["weights", "blend", "invalid", "neff", "fallback", "image"])
def test_direct_reconstruction_guard(key):
    shape = (3,8,10,4)
    geom = dict(values=np.ones(shape, np.float32), variance=np.ones(shape,np.float32),
                valid=np.ones(shape,bool), saturated=np.zeros(shape,bool))
    result = fuse(geom,1,"R1",1.)
    result.pop("z")
    result.pop("centre_z")
    assert real._reconstruct(result,geom,1) < 1e-6
    result[key].flat[0] = True if result[key].dtype==bool else -8
    with pytest.raises(ValueError):
        real._reconstruct(result,geom,1)


@pytest.mark.parametrize("cfa", ["BGGR","RGGB","GRBG","GBRG"])
def test_odd_origin_neighbour_and_colour_support(cfa):
    # Compute independent differences directly on a 19-by-20 original mosaic crop.
    raw = np.random.default_rng(314).uniform(0,1,(32,38)).astype("f4")
    packed = pack(raw, cfa)
    meta = dict(cfa=cfa, ref=0, origin_row_col=(0,0), wb=[1.,1.,1.], shape=(3,32,38))
    invalid = np.zeros_like(packed,bool)
    geom = dict(values=np.stack([packed]*3))
    result = {name:dict(image=packed*factor,invalid=invalid,fallback=invalid,
              neff=np.ones_like(packed)*3,weights=np.ones_like(geom["values"])/3,
              blend=np.ones_like(packed)*.5) for name,factor in zip(real.METHODS,[1.,.75,.5])}
    stats = real._region([3,7,20,19],meta,geom,result)
    assert stats["samples"] == 380 and stats["complete_cells"] == 81
    assert stats["r1_over_e7"] == pytest.approx(.5)
    assert stats["chroma_r1_over_e7"] == pytest.approx(.5)
    expected = pack(raw[7:25,3:23],cfa,(7,3))
    verify = real._region([3,7,20,18],meta,geom,result)
    mad = [real._mad(expected[...,j],np.ones((9,10),bool)) for j in range(4)]
    assert verify["mad_by_channel"]["E7"] == pytest.approx(mad)
    assert np.array_equal(unpack(packed,cfa),raw)
    exact = neighbour_stats(packed,packed*.5,~invalid,[0,0,32,32])[0]
    assert exact == pytest.approx(.5)


@pytest.mark.parametrize("frames", [3, 7, 8, 9, 10])
def test_tiny_multiframe_projection_and_two_way_consistency(tmp_path, frames):
    rng = np.random.default_rng(450+frames)
    ref = (frames-1)//2
    shape = (frames,19,32,4)
    u = rng.uniform(-.01, 1.7, shape).astype(np.float32)
    valid = rng.random(shape) > .1
    valid[ref] = True
    valid[:,0,0,0] = False
    valid[:,1,2,0] = False
    valid[ref,1,2,0] = True
    valid[ref,1,4,0] = False
    c = rng.random(shape[:3], dtype=np.float32)
    c[ref] = 1.
    c[0,4,1] = .25
    geo = dict(values=u, variance=(.001*np.maximum(u,0)+1.e-7).astype("f4"),
               valid=valid, saturated=~valid, consistency=c)
    base = fuse(geo,ref,method="E7")
    for v in geo.values():
        v.flags.writeable = False
    real._results(tmp_path,geo,base,ref,1.,False)
    rows, error, z = real._results(tmp_path,geo,base,ref,1.,True)
    assert error < 2.e-6
    assert all(item["fallback"][1,2,0] for item in rows.values())
    assert all(not item["weights"][:,1,4,0].any() for item in rows.values())
    assert rows["R1"]["centre"][0,0,0] == 0.
    z[0,0,0,0] += 1
    with pytest.raises(ValueError,match="centre residual"):
        real._check_centre(geo,ref,rows["R1"]["centre"],z)


def test_uniform_mad_rejects_zero_denominator():
    shape = (12,18,4)
    u = np.ones(shape,dtype="f4")
    geom = dict(values=np.stack([u]*3))
    meta = dict(cfa="BGGR",ref=1,origin_row_col=(0,0),wb=[1.,1.,1.],shape=(3,24,36))
    results = {k:dict(image=u, invalid=np.zeros_like(u,bool), fallback=np.zeros_like(u,bool),
                      neff=u*3, weights=geom["values"]/3, blend=u) for k in real.METHODS}
    row = real._region([0,0,36,24],meta,geom,results)
    assert row["r1_over_e7"] is None and row["chroma_r1_over_e7"] is None
    assert not any(row["mad_ratio"].values())
