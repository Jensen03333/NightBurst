"""Build a deterministic offline NightBurst archive or check it using only Python."""
from __future__ import annotations

import argparse
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "results/release/NightBurst.zip"
PREFIX = "NightBurst/"
MANIFEST = "MANIFEST.json"
SCHEMA = "nightburst-offline-v1"
ARCHIVED = ("refine", "contour", "learn", "compact", "steady", "subpixel", "boundary")
REPORTS = ("pilot", "real", "phase_sweep", "refine/real", *ARCHIVED)
FOLDERS = ("sample_0_42", "delivery", "pilot", "real", "phase_sweep", *ARCHIVED)
DISPLAY = {".png", ".jpg", ".jpeg", ".svg", ".html", ".csv", ".json"}
SOURCE = {".py", ".js", ".css", ".html", ".json", ".md", ".lock", ".bat"}
RAW = "results/sample_0_42/fused_linear.npy"
DATA = "results/delivery/data.js"
REQUIRED = {
    "NightBurst.html", "delivery/portal.js", "delivery/style.css", DATA, RAW,
    "README.md", "PROJECT_STATE.md", "docs/SOURCES.md", "docs/FINAL_PACKAGE.md",
    "docs/FINAL_DEMO.md", "docs/FINAL_CHECKLIST.md", "docs/FINAL_REPLAY.md",
    "configs/hdrplus_sources.json", "configs/pilot.json", "models/e8f.json",
    "delivery/package.py", "NightBurst.bat", "requirements.lock", "run.bat",
    "results/delivery/replay.json", "results/delivery/captures.json", "results/delivery/checks.json",
    "delivery/checks.py", "delivery/replay.py", "delivery/snapshot.py", "delivery/portal.py",
    "results/real/scene_metrics.csv", "results/pilot/metrics.csv",
    *(f"results/sample_0_42/{n}" for n in
      ("metadata.json", "points.csv", "E0.png", "E2.png", "E7.png", "comparison.png")),
    *(f"results/{s}/report.html" for s in REPORTS),
    *(f"results/{s}/manifest.json" for s in ARCHIVED),
}


def _check(ok, problem):
    if not ok:
        raise ValueError(problem)


def _safe(name):
    """Use portable paths even when checking a Windows download on another OS."""
    _check(isinstance(name, str) and name and "\\" not in name and ":" not in name
           and not any(ord(c) < 32 or c in '<>"|?*' for c in name), "Invalid filename")
    for part in name.split("/"):
        _check(part and part[-1] not in ". " and not PurePosixPath(part).is_absolute()
               and not re.fullmatch(r"(?i)(con|prn|aux|nul|com\d|lpt\d)", part.split(".")[0]),
               f"Unsafe path {name}")
    return name


def _selected(name):
    parts = _safe(name).split("/")
    if name in {".gitattributes", ".gitignore"}:
        return True
    if any(p.startswith(".") or p.lower() in {"__pycache__", "node_modules", "logs", "tmp"} for p in parts):
        return False
    ext = PurePosixPath(name).suffix.lower()
    if parts[0] != "results":
        return parts[0].lower() not in {"data", "results"} and ext in SOURCE
    if name in {RAW, DATA}:
        return True
    if len(parts) < 3 or parts[1] not in FOLDERS or ext not in DISPLAY:
        return False
    if parts[1] == "real" and "blind" in parts:
        return parts[-1] == "grid.png"
    return True


def _git(root, *args):
    return subprocess.check_output(("git", *args), cwd=root)


def _revision(root):
    _check(not _git(root, "status", "--porcelain=v1", "--untracked-files=no"),
           "Commit tracked changes before creating the archive")
    return _git(root, "rev-parse", "HEAD").decode("ascii").strip()


def _paths(root):
    tracked = _git(root, "ls-files", "-z").decode("utf8").split("\0")
    paths = {p for p in tracked if p and not p.startswith("results/") and _selected(p)}
    for folder in FOLDERS:
        for entry in (root / "results" / folder).rglob("*"):
            name = entry.relative_to(root).as_posix()
            if entry.is_file() and _selected(name):
                paths.add(name)
    return paths


def _keys(paths):
    missing = REQUIRED - set(paths)
    _check(not missing, f"Missing required files {sorted(missing)}")
    seen = {MANIFEST.casefold()}
    for name in paths:
        _check(_selected(name), f"Unsupported member {name}")
        _check(name.casefold() not in seen, f"Duplicate file {name}")
        seen.add(name.casefold())


class _Links(HTMLParser):
    """Check local static links. Runtime galleries have separate saved file lists."""
    def __init__(self, names):
        super().__init__()
        self.names = names

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key not in ("src", "href") or not value:
                continue
            link = urlsplit(value)
            if link.scheme in {"http", "https", "data", "mailto"}:
                continue
            _check(not link.scheme and not link.netloc, "Unexpected portal URI")
            name = unquote(link.path).removeprefix("./")
            if name:
                _check(name in self.names, f"Missing portal asset {name}")


def _portal_data(z, files, captures):
    # Parse the static assignment as data. Do not execute code from the archive.
    text = z.read(PREFIX + DATA).decode("utf8").strip()
    start = "window.NIGHTBURST="
    _check(text.startswith(start) and text.endswith(";"), "Invalid portal data")
    data = json.loads(text[len(start):-1])
    _check(data["schema"] == 1 and "inline" not in data and data["captures"] == captures,
           "Different capture data in portal")
    expected = {f"results/{s}/report.html" for s in REPORTS}
    entries = [e["file"] for e in data["catalog"]]
    _check(len(entries) == len(expected) and set(entries) == expected, "Incomplete report catalog")
    for _, link in data["links"]:
        _check(_safe(link) in files, "Missing portal link")
    replay = json.loads(z.read(PREFIX + "results/delivery/replay.json"))
    _check(replay["runner_sha256"] == files["delivery/replay.py"]["sha256"] and
           replay["pilot_config_sha256"] == files["configs/pilot.json"]["sha256"] and
           replay["source_sha256"] == captures["source_sha256"], "Inconsistent default replay")
    _check(len(data["scenes"]) == len(replay["scenes"]) and
           all(all(s[k] == r[k] for k in ("split", "seeds", "rows"))
               for s, r in zip(data["scenes"], replay["scenes"])), "Different portal measurements")


def _reports(z, files):
    portal = _Links(files)
    portal.feed(z.read(PREFIX + "NightBurst.html").decode("utf8"))
    portal.close()
    captures = json.loads(z.read(PREFIX + "results/delivery/captures.json"))
    pictures = set()
    for scene in (captures["street"], captures["mobile"]):
        pictures.add(scene["single"])
        for setting in scene["settings"]:
            pictures.update((setting["average"], setting["fused"]))
    _check(captures["schema"] == 1 and pictures == set(captures["images"]),
           "Incomplete offline image list")
    for name, digest in captures["images"].items():
        _check(name.startswith("results/") and name.endswith(".png") and name in files
               and files[name]["sha256"] == digest, f"Changed or missing capture {name}")
    _portal_data(z, files, captures)
    receipt = json.loads(z.read(PREFIX + "results/delivery/checks.json"))
    expected = [s for s in REPORTS if s not in ("phase_sweep", "refine/real")]
    _check(receipt["schema"] == 1 and [r["stage"] for r in receipt["stages"]] == expected
           and receipt["runner_sha256"] == files["delivery/checks.py"]["sha256"],
           "Invalid final stage receipt")
    for row in receipt["stages"]:
        name = f"results/{row['stage']}/report.html"
        _check(files[name]["sha256"] == row["report_sha256"], f"Changed report {name}")
    for rel in ("measurements.csv", "profiles.csv", "report.html", "summary.json"):
        name = "results/phase_sweep/" + rel
        _check(name in files and receipt["phase_sweep"][rel] == files[name]["sha256"],
               f"Changed phase sweep {rel}")
    count = 0
    for stage in ARCHIVED:
        base = f"results/{stage}/"
        saved = json.loads(z.read(PREFIX + base + "manifest.json"))
        table = saved["public_files" if stage == "refine" else "evidence"]
        _check("report.html" in table and any(k.endswith(".png") for k in table),
               f"Incomplete historical manifest for {stage}")
        for rel, digest in table.items():
            name = base + _safe(rel)
            if _selected(name):
                _check(name in files and files[name]["sha256"] == digest,
                       f"Changed or missing report asset {name}")
                count += 1
    return count


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _info(name):
    item = zipfile.ZipInfo(PREFIX + name, date_time=(1980, 1, 1, 0, 0, 0))
    item.create_system = 3
    item.external_attr = (stat.S_IFREG | 0o644) << 16
    item.compress_type = (zipfile.ZIP_STORED if name.endswith((".png", ".jpg", ".jpeg"))
                          else zipfile.ZIP_DEFLATED)
    return item


def _private(chunk):
    data = chunk.lower().replace(b"\\", b"/").replace(b"//", b"/")
    return any(mark in data for mark in (b":/users/", b"/home/", b"/users/", b"file:/",
                                         b":/nightburst/", b"/.local/tmp/"))


def _write(root, path, git_commit, names):
    _keys(names)
    root = root.resolve()
    files = {}
    with zipfile.ZipFile(path, "x") as z:
        for name in sorted(names):
            source = root / name
            _check(source.resolve() == source and source.is_file(), f"Not a regular file {name}")
            digest = hashlib.sha256()
            length = 0
            scan = name.startswith("results/") and name.endswith((".js", ".json", ".csv", ".html", ".svg"))
            tail = b""
            with source.open("rb") as src, z.open(_info(name), "w") as dst:
                while chunk := src.read(1024 * 1024):
                    if scan:
                        _check(not _private(tail + chunk), f"Local path in presentation {name}")
                        tail = chunk[-32:]
                    digest.update(chunk)
                    length += len(chunk)
                    dst.write(chunk)
            files[name] = dict(bytes=length, sha256=digest.hexdigest())
        doc = dict(schema=SCHEMA, git_commit=git_commit, files=files)
        raw = json.dumps(doc, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        z.writestr(_info(MANIFEST), raw.encode("utf8"))
    _sidecar(path).write_bytes(f"{_digest(path)}  {path.name}\n".encode("utf8"))


def _sidecar(path):
    return path.with_suffix(path.suffix + ".sha256")


def verify(path=DEFAULT):
    path = Path(path)
    digest = _digest(path)
    _check(_sidecar(path).read_text(encoding="utf8").strip() == f"{digest}  {path.name}",
           "The external SHA-256 record does not match")
    with zipfile.ZipFile(path) as z:
        names = []
        for item in z.infolist():
            _check(item.filename.startswith(PREFIX) and item.orig_filename == item.filename
                   and stat.S_ISREG(item.external_attr >> 16), f"Unexpected member {item.filename}")
            names.append(_safe(item.filename[len(PREFIX):]))
        _check(names.count(MANIFEST) == 1, "Expected one root manifest")
        names.remove(MANIFEST)
        _keys(names)
        doc = json.loads(z.read(PREFIX + MANIFEST))
        _check(doc["schema"] == SCHEMA and re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", doc["git_commit"]),
               "Invalid schema or Git revision")
        files = doc["files"]
        _check(set(names) == set(files), "Manifest membership mismatch")
        total = 0
        for name in names:
            item = z.getinfo(PREFIX + name)
            with z.open(item) as src:
                actual = hashlib.file_digest(src, "sha256").hexdigest()
            _check(files[name] == dict(bytes=item.file_size, sha256=actual), f"Content mismatch {name}")
            total += item.file_size
        assets = _reports(z, files)
    return dict(files=len(names), historical_assets=assets, uncompressed_bytes=total,
                archive_bytes=path.stat().st_size, sha256=digest, git_commit=doc["git_commit"])


def build(path=DEFAULT, root=ROOT):
    path, root = Path(path).resolve(), Path(root).resolve()
    _check(path.suffix.lower() == ".zip", "Expected a ZIP filename")
    revision = _revision(root)
    names = _paths(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".nightburst-") as stage:
        pending = Path(stage) / path.name
        _write(root, pending, revision, names)
        result = verify(pending)
        _check(revision == _revision(root), "Source changed during build")
        pending.replace(path)
        _sidecar(pending).replace(_sidecar(path))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT)
    parser.add_argument("--verify", action="store_true", help="Check the ZIP and .sha256 without Git")
    args = parser.parse_args()
    result = (verify if args.verify else build)(args.archive)
    print(args.archive)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
