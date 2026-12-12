"""Replay E8.1 on the ten archived phone projections, checking E7, R2 and E8 in place."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
from pathlib import Path

import cv2
import numpy as np

from contour import phone as export
from learn import phone as prior
from nightburst.experiment import write_json
from nightburst.export import heat
from nightburst.pipeline import source_hash
from nightburst.real import LICENSE, ROOT
from nightburst.sensor import develop, pack, unpack
from nightburst.web import png
from refine import real as raw
from refine.real import _check, _num, _ratio, _read, _sha

DEFAULT = ROOT / "results/compact/phone"
PREVIOUS = prior.DEFAULT
MODEL = ROOT / "models/e8f.json"
CONFIG = ROOT / "configs/compact.json"
METHODS = (*prior.METHODS, "E8F")


def _candidate(geom, ref, tau):
    from compact.fusion import fuse
    return fuse(geom, ref, tau=tau, model=MODEL)


def _replay(geom, ref, tau, e7, old):
    # The fifth-stage replay includes independent reconstruction of all three old methods.
    results, digests, worst = prior._replay(geom, ref, tau, e7, old)
    _check(digests == old["result_sha256"], "archived array digests")
    calc = _candidate(geom, ref, tau)
    _check(calc["z"].dtype == np.float32 and np.array_equal(calc["z"], e7["z"]),
           "E8F reference residual")
    result = {k: calc[k] for k in export.FIELDS}
    worst = max(worst, raw._reconstruct(result, geom, ref))
    for i, w in enumerate(result["weights"]):
        if i != ref:
            _check(not w[geom["consistency"][i] <= 0].any(), "zero-confidence contribution")
    digests["E8F"] = {k: hashlib.sha256(np.ascontiguousarray(v)).hexdigest()
                      for k, v in result.items()}
    results["E8F"] = result
    return results, digests, worst


def _pool(groups):
    """Pool site counts and reference sums, never an unweighted average of scene rates."""
    if not groups:
        return {}
    return {m: prior._support({k: sum(g[m][k] for g in groups) for k in prior.COUNTERS})
            for m in METHODS}


def _region(box, meta, geom, results, eligible):
    region = prior._region(box, meta, geom, results)
    raw_mad, chroma = region["mad_by_channel"], region["chroma_mad"]
    for baseline in ("E0", *prior.METHODS):
        same = _num([_ratio(a, b) for a, b in zip(raw_mad["E8F"], raw_mad[baseline], strict=True)])
        if baseline == "E0":
            region["mad_ratio"]["E8F"] = same
        else:
            key = "e8f_over_" + baseline.lower()
            region[key] = same
            region["chroma_" + key] = _ratio(chroma["E8F"], chroma[baseline])

    # Select physical sensor sites before flattening. Preserve partial Bayer cells at odd edges.
    x, y, w, h = box
    inside = np.zeros(meta["shape"][1:], bool)
    inside[y:y+h, x:x+w] = True
    loc = pack(inside, meta["cfa"], meta["origin_row_col"])
    support = {}
    for name, result in results.items():
        subset = {k: result[k][loc] for k in ("invalid", "fallback", "neff")}
        subset["weights"] = result["weights"][:, loc]
        support[name] = prior._stats(subset, meta["ref"], eligible[loc])
        _check(support[name]["valid_sites"] == region["samples"], "region support")
    region["support"] = support
    region["eligible_ref_ge_95_rate"] = {m: support[m]["eligible_ref_ge_95_rate"] for m in METHODS}
    return region


def _match(actual, expected, path):
    """All published fifth-stage values must survive adding the fourth method."""
    if isinstance(expected, dict):
        _check(isinstance(actual, dict) and expected.keys() <= actual.keys(), f"missing {path}")
        for key, value in expected.items():
            _match(actual[key], value, path + "/" + key)
    else:
        _check(actual == expected, f"changed {path}")


def _artifacts(folder, previous, meta, results, rows, verify):
    cfa, origin = meta["cfa"], meta["origin_row_col"]
    images = {k: develop(r["image"], cfa, origin, meta["wb"], meta["ccm"])
              for k, r in results.items()}
    delta = cv2.absdiff(images["E8F"], images["E8"]).astype(np.uint16)
    images["delta"] = np.minimum(8 * delta, 255).astype(np.uint8)
    candidate = results["E8F"]
    images["neff"] = heat(unpack(candidate["neff"], cfa, origin), meta["shape"][0])
    fallback = unpack(candidate["fallback"], cfa, origin).astype(np.uint8) * 255
    images["fallback"] = np.repeat(fallback[..., None], 3, axis=2)

    def emit(name, encoded):
        path = export._target(folder, name)
        if verify:
            _check(path.read_bytes() == encoded, f"changed {name}")
        else:
            path.write_bytes(encoded)

    for key, image in images.items():
        name, encoded = key + ".png", png(image)
        if key in prior.METHODS:
            _check((previous / name).read_bytes() == encoded, f"archived {name}")
        emit(name, encoded)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    emit("points.csv", stream.getvalue().encode("utf-8-sig"))


def _scene(out, spec, old, tau, verify):
    sid = spec["id"]
    src, previous, folder = raw.REAL / sid, PREVIOUS / sid, out / sid
    _check(folder.resolve().parent == out and not folder.is_symlink() and not folder.is_junction(),
           "unsafe scene output")
    files = {k: _sha(src / k) for k in ("metadata.json", "projection.npz", "fusion.npz",
                                       "acquisition.npz", "summary.json", "E7.png")}
    files["R2.png"] = _sha(prior.PREVIOUS / sid / "R2.png")
    _check(files == old["source_files"], f"{sid} source checksum")
    files["E8.png"] = _sha(previous / "E8.png")
    meta, geom, e7 = raw._inputs(src, spec, tau)
    ref = meta["ref"]
    results, digests, error = _replay(geom, ref, tau, e7, old)
    eligible = prior._eligible(geom, ref)
    metrics = {m: prior._stats(r, ref, eligible) for m, r in results.items()}
    points = dict(spec["points"])
    if sid in raw.PROBES:
        points["posthoc"] = raw.PROBES[sid]["point"]
    probes, rows = export._traces(points, meta, geom, results, e7["z"])
    boxes = {"flat": spec["flat"]} if spec["flat"] is not None else {}
    if sid == raw.PERSON_ID:
        boxes.update(shoe=raw.PROBES[sid]["box"], pants=[424, 310, 42, 60])
    regions = {k: _region(box, meta, geom, results, eligible) for k, box in boxes.items()}
    scene = dict(id=sid, title=spec["title"], category=spec["category"], frames=len(spec["files"]),
                 ref=ref, roi=spec["roi"], points=points, display_gain=spec["display_gain"],
                 metrics=metrics, regions=regions, probes=probes, source_files=files,
                 result_sha256=digests, trace_rows=len(rows), max_reconstruction_error=error)
    for key in ("id", "title", "category", "frames", "ref", "roi", "points", "display_gain",
                "metrics", "regions", "probes"):
        _match(scene[key], old[key], sid + "/" + key)
    _check(len(rows)*len(prior.METHODS) == old["trace_rows"]*len(METHODS), "trace coverage")
    if not verify:
        folder.mkdir(exist_ok=True)
    _artifacts(folder, previous, meta, results, rows, verify)
    return scene


def _sources():
    return dict(model_sha256=_sha(MODEL), e8_model_sha256=_sha(prior.MODEL),
                compact_config_sha256=_sha(CONFIG), learn_config_sha256=_sha(prior.CONFIG),
                learn_summary_sha256=_sha(PREVIOUS / "summary.json"),
                contour_summary_sha256=_sha(prior.PREVIOUS / "summary.json"),
                manifest_sha256=_sha(raw.REAL / "manifest.json"),
                source_sha256=source_hash(), config_sha256=raw.fingerprint())


def _process(out, *, verify):
    out = Path(out).resolve()
    sources = (raw.REAL, export.PREVIOUS, prior.PREVIOUS, PREVIOUS,
               prior.MODEL.parent, prior.CONFIG.parent, MODEL.parent, CONFIG.parent)
    _check(out.is_relative_to(ROOT) and out != ROOT and all(
        not out.is_relative_to(src.resolve()) and not src.resolve().is_relative_to(out)
        for src in sources), "select a separate output directory")
    cfg, experiment = raw.frozen_config(), _read(CONFIG)
    old, hashes = _read(PREVIOUS / "summary.json"), _sources()
    _check(experiment["tau"] == old["tau"] == cfg["tau"] == 1.
           and set(METHODS) <= set(experiment["methods"])
           and [s["id"] for s in cfg["scenes"]] == [s["id"] for s in old["scenes"]],
           "scene order or compact protocol")
    _check(old["model_sha256"] == hashes["e8_model_sha256"] and all(
        old[k] == hashes[k] for k in ("source_sha256", "config_sha256", "manifest_sha256",
                                      "learn_config_sha256", "contour_summary_sha256")),
        "archived inputs or E8 model")
    if not verify:
        out.mkdir(parents=True, exist_ok=True)
    target = export._target(out, "summary.json")
    saved = _read(target) if verify else None
    if verify:
        _match(saved, hashes, "sources")
    scenes = []
    for spec, scene in zip(cfg["scenes"], old["scenes"], strict=True):
        scenes.append(_scene(out, spec, scene, cfg["tau"], verify))
        print(f"{'verified' if verify else 'exported'} {spec['id']}", flush=True)
    flat = [s for s in scenes if "flat" in s["regions"]]
    short = [s for s in scenes if s["frames"] == 3]
    summary = dict(scenes=scenes, frames=sum(s["frames"] for s in scenes), tau=cfg["tau"],
                   trace_rows=sum(s["trace_rows"] for s in scenes),
                   support=_pool([s["metrics"] for s in scenes]),
                   flat_support=_pool([s["regions"]["flat"]["support"] for s in flat]),
                   short_support=_pool([s["metrics"] for s in short]),
                   other_support=_pool([s["metrics"] for s in scenes if s["frames"] != 3]),
                   flat_scene_ids=[s["id"] for s in flat], short_scene_ids=[s["id"] for s in short],
                   max_reconstruction_error=max(s["max_reconstruction_error"] for s in scenes),
                   license_url=LICENSE, **hashes)
    _match(summary["support"], old["support"], "pooled support")
    _check(summary["frames"] == old["frames"]
           and summary["trace_rows"]*len(prior.METHODS) == old["trace_rows"]*len(METHODS),
           "archive totals")
    _check(_sources() == hashes, "inputs changed during inference")
    if verify:
        _check(summary == saved, "phone summary or result digest")
    else:
        write_json(target, summary)
    return summary


def run(out: Path = DEFAULT):
    """Write renderings, traces and compact digests, preserving all earlier stages."""
    return _process(out, verify=False)


def verify(out: Path = DEFAULT):
    """Rerun inference and compare full-field checksums, support, PNGs and CSV read-only."""
    return _process(out, verify=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", default=DEFAULT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    (verify if args.verify else run)(args.out)
