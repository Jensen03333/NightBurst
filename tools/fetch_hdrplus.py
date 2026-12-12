"""Verify the frozen Google HDR+ inputs offline. --download fills only missing files."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs/hdrplus_sources.json"
SOURCE = "https://storage.googleapis.com/hdrplusdata/20171106_subset/bursts/"
MANIFEST_SHA256 = "541787bd74b27c1addc2f292c49faa00765af583d20682df6fa974b14edeb452"
CHUNK = 1024 * 1024
SCENE = re.compile(r"[0-9A-Za-z]{4}_[0-9]{8}_[0-9]{6}_[0-9]{3}")
FILE = re.compile(r"(?:payload_N[0-9]{3}\.dng|lens_shading_map_N[0-9]{3}\.tiff|rgb2rgb\.txt|timing\.txt)")


def _unique(pairs):
    if len(pairs) != len(dict(pairs)):
        raise ValueError("Repeated key in HDR+ manifest")
    return dict(pairs)


def _read_manifest():
    doc = json.loads(MANIFEST.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    canonical = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(canonical).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Frozen HDR+ source list has changed. Check configs/hdrplus_sources.json")
    if doc["schema"] != 1 or doc["source"] != SOURCE:
        raise ValueError("Unknown HDR+ source")
    for name, files in doc["scenes"].items():
        if not SCENE.fullmatch(name):
            raise ValueError(f"Invalid scene ID {name!r}")
        for filename, (size, encoded) in files.items():
            if not FILE.fullmatch(filename) or type(size) is not int or size < 1:
                raise ValueError(f"Invalid entry {filename!r}")
            if len(base64.b64decode(encoded, validate=True)) != 16:
                raise ValueError(f"Invalid MD5 {filename!r}")
    return doc["scenes"]


def _check_stream(stream, size, expected, label, *, output=None):
    digest = hashlib.md5(usedforsecurity=False)
    total = 0
    while True:
        block = stream.read(CHUNK)
        if not block:
            break
        total += len(block)
        if total > size:
            raise ValueError(f"{label} exceeds the expected size of {size} bytes")
        digest.update(block)
        if output is not None:
            output.write(block)
    if total != size:
        raise ValueError(f"{label} is {total} bytes, expected {size}")
    if base64.b64encode(digest.digest()).decode("ascii") != expected:
        raise ValueError(f"{label} MD5 does not match the frozen source")


def _safe(path):
    if path.is_symlink() or path.is_junction():
        raise ValueError(f"Refusing a link or junction at {path}")


def _verify_file(path, size, md5):
    _safe(path)
    if not path.is_file():
        raise ValueError(f"Expected a regular file at {path}")
    if path.stat().st_size != size:
        raise ValueError(f"{path} has the wrong size. Existing files are never replaced.")
    with path.open("rb") as stream:
        _check_stream(stream, size, md5, str(path))


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _open(url):
    return urllib.request.build_opener(_NoRedirect()).open(url, timeout=45)


def _fetch(path, size, md5):
    # The path components were checked against the pinned manifest before any I/O.
    url = SOURCE + path.parent.name + "/" + path.name
    path.parent.mkdir(parents=True, exist_ok=True)
    _safe(path.parent)
    for attempt in range(3):
        try:
            stream = _open(url)
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)
    with stream, tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=".hdrplus-", suffix=".part", delete_on_close=False
    ) as temporary:
        _check_stream(stream, size, md5, url, output=temporary)
        temporary.close()
        # Windows rename has no-replace semantics. Hard-link publication gives
        # the same exclusive guarantee on POSIX. The context removes the temp.
        if os.name == "nt":
            os.rename(temporary.name, path)
        else:
            os.link(temporary.name, path)


def verify_sources(*, download=False):
    """Return verified counts or raise on missing, mismatched or unexpected inputs.

    The default performs no network or filesystem writes. Only selected folders
    are checked, so exploratory folders outside the frozen list stay untouched.
    """
    scenes = _read_manifest()
    base = ROOT / "data/hdrplus"
    _safe(base.parent)
    _safe(base)
    known = {entry.name.casefold(): entry.name for entry in base.iterdir()} if base.exists() else {}
    missing = []
    counts = dict(scenes=len(scenes), files=0, dng=0, bytes=0, downloaded=0,
                  manifest_sha256=MANIFEST_SHA256)
    # Preflight all existing files first. No transfer can start if a conflict
    # was found in a later burst, even when --download was requested.
    for name, files in scenes.items():
        if known.get(name.casefold(), name) != name:
            raise ValueError(f"Scene name case mismatch at {name}")
        folder = base / name
        _safe(folder)
        if folder.exists():
            extra = sorted(p.name for p in folder.iterdir() if p.name not in files)
            if extra:
                raise ValueError(f"Unexpected file(s) in {folder}: {extra}")
        for filename, (size, md5) in files.items():
            path = folder / filename
            counts["files"] += 1
            counts["bytes"] += size
            counts["dng"] += int(filename.endswith(".dng"))
            _safe(path)
            if not path.exists():
                missing.append((path, size, md5))
            else:
                _verify_file(path, size, md5)
    if missing and not download:
        raise FileNotFoundError(f"{len(missing)} missing HDR+ files. First: {missing[0][0]}. "
                                "Use --download to retrieve only missing inputs.")
    for path, size, md5 in missing:
        _fetch(path, size, md5)
        _verify_file(path, size, md5)
        counts["downloaded"] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--download", action="store_true",
                        help="Retrieve missing inputs from the frozen Google Cloud list")
    args = parser.parse_args()
    try:
        result = verify_sources(download=args.download)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"HDR+ check failed: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
