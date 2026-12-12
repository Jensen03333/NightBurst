"""No network access or user data is required for these source-integrity checks."""
import base64
import hashlib
import io
import json

import pytest

from tools import fetch_hdrplus as src

SCENE = "0127_20161107_171749_524"
RAW = "payload_N000.dng"
PAYLOAD = b"test pixels"


def record(blob):
    return [len(blob), base64.b64encode(hashlib.md5(blob, usedforsecurity=False).digest()).decode()]


def no_network(*args, **kwargs):
    pytest.fail("Unexpected network request")


@pytest.fixture
def fixture_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(src, "ROOT", tmp_path)
    monkeypatch.setattr(src, "_read_manifest", lambda: {SCENE: {RAW: record(PAYLOAD),
                                                                "timing.txt": record(b"1")}})
    monkeypatch.setattr(src, "_open", no_network)
    scene = tmp_path / "data/hdrplus" / SCENE
    scene.mkdir(parents=True)
    (scene / "timing.txt").write_bytes(b"1")
    return scene


def test_pinned_catalog_does_not_require_local_images():
    entries = src._read_manifest()
    assert len(entries) == 10
    assert sum(len(files) for files in entries.values()) == 168
    assert sum(size for files in entries.values() for size, _ in files.values()) == 1_249_414_681
    for files in entries.values():
        frames = {name[9:12] for name in files if name.startswith("payload_N")}
        assert set(files) == ({"rgb2rgb.txt", "timing.txt"} |
                              {f"payload_N{i}.dng" for i in frames} |
                              {f"lens_shading_map_N{i}.tiff" for i in frames})


def test_offline_check_does_not_create_files(fixture_dir):
    with pytest.raises(FileNotFoundError, match="1 missing"):
        src.verify_sources()
    assert not (fixture_dir / RAW).exists()
    (fixture_dir / RAW).write_bytes(PAYLOAD)
    for should_download in (False, True):
        counts = src.verify_sources(download=should_download)
        assert counts["downloaded"] == 0 and counts["files"] == 2 and counts["dng"] == 1
        assert counts["bytes"] == len(PAYLOAD) + 1


@pytest.mark.parametrize("contents,reason", [(b"xx", "size"), (b"0", "MD5")])
def test_bad_existing_file_stops_all_downloads(fixture_dir, contents, reason):
    path = fixture_dir / "timing.txt"
    path.write_bytes(contents)
    with pytest.raises(ValueError, match=reason):
        src.verify_sources(download=True)
    assert path.read_bytes() == contents
    assert not (fixture_dir / RAW).exists()


def test_case_alias_or_unexpected_name_is_left_alone(fixture_dir):
    foreign = fixture_dir / "payload_N000.DNG"
    foreign.write_bytes(PAYLOAD)
    with pytest.raises(ValueError, match="Unexpected"):
        src.verify_sources(download=True)
    assert foreign.read_bytes() == PAYLOAD


def test_download_publishes_only_verified_missing_input(fixture_dir, monkeypatch):
    requests = []

    def fake(url):
        requests.append(url)
        return io.BytesIO(PAYLOAD)

    monkeypatch.setattr(src, "_open", fake)
    monkeypatch.setattr(src, "CHUNK", 3)
    assert src.verify_sources(download=True)["downloaded"] == 1
    assert requests == [src.SOURCE + SCENE + "/" + RAW]
    assert (fixture_dir / RAW).read_bytes() == PAYLOAD
    assert not list(fixture_dir.glob("*.part"))
    assert src.verify_sources()["downloaded"] == 0


@pytest.mark.parametrize("corrupt", [b"x", PAYLOAD + b"y", b"x" * len(PAYLOAD)])
def test_wrong_response_is_never_published(fixture_dir, monkeypatch, corrupt):
    monkeypatch.setattr(src, "_open", lambda url: io.BytesIO(corrupt))
    with pytest.raises(ValueError):
        src.verify_sources(download=True)
    assert not (fixture_dir / RAW).exists()
    assert not list(fixture_dir.glob("*.part"))


def test_destination_created_during_transfer_is_preserved(fixture_dir, monkeypatch):
    def fake(url):
        (fixture_dir / RAW).write_bytes(b"new local copy")
        return io.BytesIO(PAYLOAD)
    monkeypatch.setattr(src, "_open", fake)
    with pytest.raises(FileExistsError):
        src.verify_sources(download=True)
    assert (fixture_dir / RAW).read_bytes() == b"new local copy"
    assert not list(fixture_dir.glob("*.part"))


def test_modified_or_ambiguous_catalog_is_rejected(tmp_path, monkeypatch):
    local = tmp_path / "changed.json"
    doc = json.loads(src.MANIFEST.read_text(encoding="utf-8"))
    doc["scenes"][SCENE]["../outside.dng"] = record(PAYLOAD)
    local.write_text(json.dumps(doc))
    monkeypatch.setattr(src, "MANIFEST", local)
    monkeypatch.setattr(src, "_open", no_network)
    with pytest.raises(ValueError, match="Frozen"):
        src.verify_sources(download=True)
    local.write_text('{"schema": 1, "schema": 1}')
    with pytest.raises(ValueError, match="Repeated"):
        src.verify_sources(download=True)
