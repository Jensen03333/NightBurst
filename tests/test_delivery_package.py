"""Small fixtures for the offline archive, independent of the private RAW repository."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest

from delivery import package as p


def sha(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def sample(tmp_path):
    root = tmp_path / "work"
    archive = tmp_path / "NightBurst.zip"
    contents = {name: b"example" for name in p.REQUIRED}
    contents["NightBurst.html"] = (
        b'<a href="./results/pilot/report.html#scene">A</a><script src="results/delivery/data.js"></script>'
        b'<a href="https://example.com/">B</a>')
    imgs = ["results/sample_0_42/" + k + ".png" for k in ("E0","E2","E7")]
    scene = dict(single=imgs[0], settings=[dict(average=imgs[1], fused=imgs[2])])
    contents["results/delivery/captures.json"] = json.dumps(dict(
        schema=1, street=scene, mobile=scene, source_sha256="sample",
        images={k:sha(contents[k]) for k in imgs})).encode()
    scenes = [dict(split="test",seeds=[12],rows=[{"value":4}])]
    contents["results/delivery/replay.json"] = json.dumps(dict(
        runner_sha256=sha(contents["delivery/replay.py"]), source_sha256="sample",
        pilot_config_sha256=sha(contents["configs/pilot.json"]), scenes=scenes)).encode()
    display = dict(schema=1, captures=json.loads(contents["results/delivery/captures.json"]),
                   scenes=scenes, links=[["Documentation","README.md"]],
                   catalog=[dict(file=f"results/{s}/report.html") for s in p.REPORTS])
    contents[p.DATA] = ("window.NIGHTBURST="+json.dumps(display)+";").encode()
    for stage in p.ARCHIVED:
        base = f"results/{stage}/"
        contents[base + "tile.png"] = b"preview"
        rows = {k: sha(contents[base + k]) for k in ("report.html", "tile.png")}
        if stage == "refine":
            rows["real/report.html"] = sha(contents[base + "real/report.html"])
        else:
            rows["raw.npz"] = "0" * 64
        key = "public_files" if stage == "refine" else "evidence"
        contents[base + "manifest.json"] = json.dumps({key: rows}).encode()
    stages = [dict(stage=k, report_sha256=sha(contents[f"results/{k}/report.html"]))
              for k in ("pilot", "real", *p.ARCHIVED)]
    phase = {}
    for rel in ("measurements.csv", "profiles.csv", "report.html", "summary.json"):
        contents["results/phase_sweep/" + rel] = b"phase"
        phase[rel] = sha(b"phase")
    contents["results/delivery/checks.json"] = json.dumps(dict(
        schema=1, stages=stages, phase_sweep=phase,
        runner_sha256=sha(contents["delivery/checks.py"]))).encode()
    for name, data in contents.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return root, archive, set(contents)


def write(sample):
    root, archive, names = sample
    p._write(root, archive, "1" * 40, names)
    return archive


def resign(path):
    p._sidecar(path).write_bytes(f"{sha(path.read_bytes())}  {path.name}\n".encode())


def test_reproducible_and_standalone(sample, monkeypatch):
    root, archive, names = sample
    first = write(sample)
    other = archive.with_name("other.zip")
    p._write(root, other, "1" * 40, list(reversed(sorted(names))))
    assert first.read_bytes() == other.read_bytes()
    result = p.verify(first)
    assert result["files"] == len(names) and result["historical_assets"] == 15
    assert result["sha256"] == sha(first.read_bytes())
    with zipfile.ZipFile(first) as z:
        assert z.namelist() == [p.PREFIX + k for k in sorted(names)] + [p.PREFIX + p.MANIFEST]
    monkeypatch.setenv("PATH", "")
    output = subprocess.check_output([sys.executable, "-ISB", str(Path(p.__file__).resolve()),
                                      "--verify", "--archive", str(first)], cwd=archive.parent)
    assert result["sha256"].encode() in output


@pytest.mark.parametrize("name", ["../x.md", "a/../x.py", "./x.py", "x//demo.js", "x/..",
                                   "/README.md", "A:/file.json", "a\\x.py", "con.py",
                                   "c/x.py:secret", "d/a./b.csv", "a/nuL.bat", "a/\0"])
def test_unsafe_paths(name):
    with pytest.raises(ValueError):
        p._safe(name)


@pytest.mark.parametrize("name", [".local/temp.json", "data/a.json", ".git/config", ".venv/demo.py",
                                   "results/release/preview.html", "results/pilot/test/measurements.npz",
                                   "results/real/id/fused_linear.npy", "results/real/id/payload_N1.dng",
                                   "results/real/id/blind/P01.png", "results/delivery/other.js",
                                   "results/delivery/.pending.csv", "results/delivery/logs/trace.json"])
def test_exclude_private_and_redundant(name):
    assert not p._selected(name)


@pytest.mark.parametrize("name", [p.RAW, p.DATA, "results/real/id/blind/grid.png", "docs/SOURCES.md",
                                   "results/real/id/context.jpg", "results/learn/analysis/study/tile.png"])
def test_allow_selected_sources_and_results(name):
    assert p._selected(name)


@pytest.mark.parametrize("bad", ["../README.md", "nightburst/other.md", "NightBurst/README.MD",
                                  "NightBurst/MANIFEST.json", "NightBurst/README.md"])
def test_appended_archive_entry_rejected(sample, bad):
    import warnings
    path = write(sample)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Duplicate name", UserWarning)
        with zipfile.ZipFile(path, "a") as z:
            info = p._info("extra.md")
            info.filename = bad
            z.writestr(info, b"fake")
    resign(path)
    with pytest.raises(ValueError):
        p.verify(path)


def test_sidecar_must_match(sample):
    path = write(sample)
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="external"):
        p.verify(path)


def test_rehashing_the_zip_cannot_mask_changed_member(sample):
    path = write(sample)
    edited = path.with_name("changed.zip")
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(edited, "w") as dst:
        for info in src.infolist():
            data = src.read(info) if info.filename != "NightBurst/README.md" else b"changed"
            dst.writestr(info, data)
    resign(edited)
    with pytest.raises(ValueError, match="Content mismatch"):
        p.verify(edited)


@pytest.mark.parametrize("name", ["NightBurst.html", p.DATA, p.RAW, "docs/SOURCES.md",
                                   "results/subpixel/report.html", "results/pilot/metrics.csv"])
def test_required_files(sample, name):
    sample[2].remove(name)
    with pytest.raises(ValueError, match="Missing required"):
        write(sample)


@pytest.mark.parametrize("name", ["results/boundary/tile.png", "results/real/report.html",
                                   "results/phase_sweep/measurements.csv", "delivery/checks.py",
                                   "results/sample_0_42/E7.png"])
def test_altered_historical_evidence_fails_even_when_packed_with_new_hash(sample, name):
    (sample[0]/name).write_bytes(b"changed")
    with pytest.raises(ValueError):
        p.verify(write(sample))


def test_missing_dynamic_tile(sample):
    sample[2].remove("results/compact/tile.png")
    with pytest.raises(ValueError, match="missing report asset"):
        p.verify(write(sample))


def test_local_links_checked(sample):
    (sample[0]/"NightBurst.html").write_bytes(b'<img src="results/delivery/wrong.png">')
    with pytest.raises(ValueError, match="portal asset"):
        p.verify(write(sample))


def test_local_absolute_paths_rejected_across_chunk_boundary(sample):
    (sample[0]/p.DATA).write_bytes(b"x"*(1024*1024-3) + b"C:\\\\Users\\\\example\\\\log.txt")
    with pytest.raises(ValueError, match="Local path"):
        write(sample)


def test_failed_build_preserves_previous_release(sample, monkeypatch):
    root, path, names = sample
    path.write_bytes(b"previous")
    names.remove("results/refine/tile.png")
    monkeypatch.setattr(p, "_revision", lambda _: "f"*40)
    monkeypatch.setattr(p, "_paths", lambda _: names)
    with pytest.raises(ValueError, match="missing report asset"):
        p.build(path, root)
    assert path.read_bytes() == b"previous"


def test_incomplete_dynamic_capture_inventory(sample):
    path = sample[0]/"results/delivery/captures.json"
    data = json.loads(path.read_text("utf8"))
    data["images"].pop(data["street"]["single"])
    path.write_text(json.dumps(data), encoding="utf8")
    with pytest.raises(ValueError, match="Incomplete offline image list"):
        p.verify(write(sample))

@pytest.mark.parametrize("key", ["links", "catalog", "captures", "scenes"])
def test_portal_tamper_cannot_be_hidden_by_new_manifest(sample, key):
    file = sample[0]/p.DATA
    data = json.loads(file.read_text("utf8").split("=",1)[1][:-1])
    if key == "links":
        data[key] = [["Lost", "docs/lost.md"]]
    elif key == "scenes":
        data[key][0]["rows"][0]["value"] = 7
    elif key == "catalog":
        data[key].pop()
    else:
        data[key]["source_sha256"] = "changed"
    file.write_text("window.NIGHTBURST="+json.dumps(data)+";",encoding="utf8")
    with pytest.raises(ValueError):
        p.verify(write(sample))
