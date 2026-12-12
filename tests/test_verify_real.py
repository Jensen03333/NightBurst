"""Small local DNGs cover orientation, saturation, diagnostics and evidence tampering."""
import json

import numpy as np
from PIL import Image
import pytest
import tifffile

from nightburst.experiment import write_json
from nightburst.export import export_burst
from nightburst.pipeline import source_hash
from nightburst.real import LICENSE, fingerprint, load_scene
from tools.real_cases import summarize
from tools.real_report import build_report
from tools.verify_real import verify


@pytest.fixture
def evidence(tmp_path):
    sid = "test_20160101_120000_001"
    source = tmp_path / "raw" / sid
    source.mkdir(parents=True)
    files = [f"payload_N{i:03d}.dng" for i in range(3)]
    spec = dict(id=sid, title="Fixture", category="test", display_gain=1.5,
                roi=[3, 5, 32, 24], flat=[2, 2, 24, 16], files=files,
                reference_file=files[1], excluded=[], points={"shadow": [6, 4], "detail": [7, 9]})
    config = tmp_path / "spec.json"
    write_json(config, dict(tau=1.25, scenes=[spec]))
    # Keep green guides flat so invalid and fallback cases have known support.
    tags = [(50706, "B", 4, (1, 4, 0, 0), False),
            (50708, "s", 0, "Test camera", False),
            (33421, "H", 2, (2, 2), False),
            (33422, "B", 4, (0, 1, 1, 2), False),
            (274, "H", 1, 6, False),
            (50713, "H", 2, (2, 2), False),
            (50714, "H", 4, (64, 65, 66, 67), False),
            (50717, "I", 1, 1023, False),
            (33434, "2I", 1, (1, 60), False),
            (34855, "H", 1, 200, False),
            (51041, "d", 6, (.002, .0001, .003, .0002, .004, .0003), False),
            (50728, "2I", 3, (1, 2, 1, 1, 2, 3), False)]
    for i, name in enumerate(files):
        dn = np.full((48, 64), 160, np.uint16)
        dn[::2, ::2] = np.random.default_rng(i).integers(50, 500, (24, 32))
        dn[16, 10] = 1023 if i == 1 else 160
        dn[18, 12] = 1023 if i != 1 else 160
        tifffile.imwrite(source / name, dn, photometric=32803, metadata=None, extratags=tags)
        gains = np.tile(np.float32([1., 1.2, 1.5, 1.9]), (3, 5, 1))
        tifffile.imwrite(source / f"lens_shading_map_N{i:03d}.tiff", gains,
                         photometric="rgb", planarconfig="contig", metadata=None)
    np.savetxt(source / "rgb2rgb.txt", np.eye(3))
    cap = load_scene(spec, data=source.parent)
    folder = tmp_path / "results"
    dest = folder / sid
    export_burst(cap, dest, tau=1.25, decode_s=.1)
    Image.new("RGB", (18, 24), (30, 40, 50)).save(dest / "context.jpg")
    summary = summarize(cap, spec, dest)
    summary["config_sha256"] = fingerprint(config)
    write_json(dest / "summary.json", summary)
    summary.update(observation="Review added later", limitation="Test only")
    write_json(folder / "manifest.json", dict(tau=1.25, scenes=[summary],
               source_sha256=source_hash(), license_url=LICENSE))
    build_report(folder)
    return dest, config


def test_all_exports_and_reviewed_annotations(evidence):
    dest, config = evidence
    with np.load(dest / "fusion.npz") as result:
        assert result["invalid"].sum() == 1
        assert result["fallback"].sum() == 1
    err, rows = verify(dest.parent, config)
    assert err < 1e-6 and rows == 6


@pytest.mark.parametrize("archive,key", [
    ("fusion", "weights"), ("fusion", "image"), ("fusion", "neff"),
    ("fusion", "invalid"), ("fusion", "fallback"), ("fusion", "z"),
    ("acquisition", "dn"), ("acquisition", "gains"), ("acquisition", "variance"),
    ("projection", "valid"), ("projection", "saturated"),
])
def test_corrupt_arrays(evidence, archive, key):
    dest, config = evidence
    path = dest / (archive + ".npz")
    with np.load(path) as data:
        fields = dict(data)
    a = fields[key]
    if a.dtype == bool:
        a.flat[:] = ~a.flat[:]
    else:
        a.flat[0] += 1
    np.savez_compressed(path, **fields)
    with pytest.raises(ValueError, match=dest.name):
        verify(dest.parent, config)


@pytest.mark.parametrize("damage,reason", [
    ("blind", "blind image"), ("key", "blind key"), ("csv", "points.csv"),
    ("truth", "ground truth"), ("report", "report asset"), ("manifest", "scene order"),
    ("code", "fingerprint"), ("flat", "flat patch"), ("config", "fingerprint"),
])
def test_corrupt_evidence(evidence, damage, reason):
    dest, config = evidence
    if damage == "blind":
        (dest / "blind/P01.png").write_bytes(b"tampered")
    elif damage == "key":
        key = dest / "reveal_after_scoring.json"
        mapping = json.loads(key.read_text(encoding="utf8"))
        mapping["P01"] = mapping["P02"]
        write_json(key, mapping)
    elif damage == "csv":
        traces = dest / "points.csv"
        lines = traces.read_bytes().splitlines()
        parts = lines[1].split(b",")
        parts[lines[0].split(b",").index(b"weight")] = b"-0.1"
        lines[1] = b",".join(parts)
        traces.write_bytes(b"\n".join(lines))
    elif damage == "truth":
        np.savez(dest / "truth.npz", truth=np.zeros(1))
    elif damage == "report":
        path = dest.parent / "report.html"
        path.write_bytes(path.read_bytes().replace(b"photo-0-E7", b"photo-0-XX"))
    elif damage == "manifest":
        path = dest.parent / "manifest.json"
        doc = json.loads(path.read_text(encoding="utf8"))
        doc["scenes"].clear()
        write_json(path, doc)
    elif damage == "code":
        path = dest / "metadata.json"
        doc = json.loads(path.read_text(encoding="utf8"))
        doc["source_sha256"] = "0"*64
        write_json(path, doc)
    elif damage == "flat":
        write_json(dest / "flat.json", {})
    else:
        config.write_bytes(config.read_bytes() + b" ")
    with pytest.raises(ValueError, match=reason):
        verify(dest.parent, config)
