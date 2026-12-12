"""Replay E8.2 and four frozen baselines, measuring isolated Bayer colour excursions."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
from pathlib import Path

import cv2
import numpy as np

from compact import phone as compact
from contour import phone as export
from learn import phone as learned
from nightburst.experiment import write_json
from nightburst.export import heat
from nightburst.real import LICENSE, ROOT
from nightburst.sensor import develop, unpack
from nightburst.web import png
from refine import real as raw
from refine.real import _check, _num, _ratio, _read, _sha

DEFAULT = ROOT / "results/steady/phone"
PREVIOUS = compact.DEFAULT
ALGORITHM = ROOT / "steady/fusion.py"
CONFIG = ROOT / "configs/steady.json"
METHODS = (*compact.METHODS, "E8G")
SPOT_RULE = dict(channels=["R-G", "B-G"], space="white_balanced_linear",
                 neighbors=8, require_complete_window=True, include_fallback=True,
                 strict_extremum=True, min_abs=.01, sigma_cut=3.5, mad_scale=1.4826)


def _candidate(geom, ref, tau):
    from steady.fusion import fuse
    return fuse(geom, ref, tau=tau)


def _component_spots(channel, eligible):
    """Use only the eight neighbours, including neither the centre nor any padded sites."""
    windows = np.lib.stride_tricks.sliding_window_view(channel, (3, 3))
    cells = windows[eligible].reshape(-1, 9)
    center = cells[:, 4]
    ring = np.concatenate((cells[:, :4], cells[:, 5:]), axis=1)
    outside = (center > ring.max(1)) | (center < ring.min(1))
    median = np.median(ring, axis=1)
    mad = np.median(np.abs(ring - median[:, None]), axis=1)
    threshold = np.maximum(SPOT_RULE["min_abs"], SPOT_RULE["sigma_cut"] * SPOT_RULE["mad_scale"] * mad)
    return outside & (np.abs(center - median) > threshold)


def _spot_counts(valid, eligible, rg, bg, both):
    count = rg + bg - both
    _check(0 <= both <= min(rg, bg) and count <= eligible <= valid, "colour spot counts")
    return dict(valid_cells=valid, eligible_cells=eligible, rg_count=rg, bg_count=bg,
                both_count=both, spot_count=count, spot_rate=_ratio(count, eligible))


def _spots(image, invalid, wb):
    """One vote per complete 2x2 cell, across both colour differences."""
    full = ~invalid.any(axis=-1)
    valid = int(full.sum())
    if min(full.shape) < 3:
        return _spot_counts(valid, 0, 0, 0, 0)
    eligible = np.lib.stride_tricks.sliding_window_view(full, (3, 3)).all(axis=(-2, -1))
    n = int(eligible.sum())
    if not n:
        return _spot_counts(valid, 0, 0, 0, 0)
    gains = np.asarray(wb, dtype=np.float64)
    if gains.size == 3:
        gains = gains[[0, 1, 1, 2]]
    r, gr, gb, b = np.moveaxis(image * gains, -1, 0)
    green = (gr + gb) / 2
    rg = _component_spots(r - green, eligible)
    bg = _component_spots(b - green, eligible)
    return _spot_counts(valid, n, int(rg.sum()), int(bg.sum()), int((rg & bg).sum()))


def _pool_spots(scenes, method):
    fields = ("valid_cells", "eligible_cells", "rg_count", "bg_count", "both_count")
    return _spot_counts(*(sum(s["spots"][method][k] for s in scenes) for k in fields))


def _pool(groups):
    pooled = compact._pool(groups)
    if groups:
        pooled["E8G"] = learned._support({k: sum(g["E8G"][k] for g in groups)
                                         for k in learned.COUNTERS})
    return pooled


def _region(box, meta, geom, results, eligible):
    region = compact._region(box, meta, geom, results, eligible)
    mad, chroma = region["mad_by_channel"], region["chroma_mad"]
    for baseline in ("E0", *compact.METHODS):
        relative = _num([_ratio(a, b) for a, b in zip(mad["E8G"], mad[baseline], strict=True)])
        if baseline == "E0":
            region["mad_ratio"]["E8G"] = relative
        else:
            key = "e8g_over_" + baseline.lower()
            region[key] = relative
            region["chroma_" + key] = _ratio(chroma["E8G"], chroma[baseline])
    return region


def _replay(geom, ref, tau, e7, old):
    # The previous replay consumes the three original baselines' digests before adding E8F.
    base = {k: old["result_sha256"][k] for k in learned.METHODS}
    results, hashes, worst = compact._replay(geom, ref, tau, e7, {"result_sha256": base})
    _check(hashes == old["result_sha256"], "archived E8F digest")
    calc = _candidate(geom, ref, tau)
    _check(calc["z"].dtype == np.float32 and np.array_equal(calc["z"], e7["z"]),
           "E8G reference residual")
    result = {k: calc[k] for k in export.FIELDS}
    worst = max(worst, raw._reconstruct(result, geom, ref))
    for i, w in enumerate(result["weights"]):
        if i != ref:
            _check(not w[geom["consistency"][i] <= 0].any(), "zero-confidence contribution")
    hashes["E8G"] = {k: hashlib.sha256(np.ascontiguousarray(v)).hexdigest()
                     for k, v in result.items()}
    results["E8G"] = result
    return results, hashes, worst


def _artifacts(folder, previous, meta, results, rows, verify):
    def emit(name, data):
        path = export._target(folder, name)
        if verify:
            _check(path.read_bytes() == data, f"changed {name}")
        else:
            path.write_bytes(data)

    cfa, origin = meta["cfa"], meta["origin_row_col"]
    rgb = {m: develop(r["image"], cfa, origin, meta["wb"], meta["ccm"])
           for m, r in results.items()}
    for name, image in rgb.items():
        data = png(image)
        if name in compact.METHODS:
            _check(data == (previous / (name + ".png")).read_bytes(), f"archived {name}.png")
        emit(name + ".png", data)
    emit("delta.png", png(cv2.convertScaleAbs(cv2.absdiff(rgb["E8G"], rgb["E8F"]), alpha=8)))
    neff = unpack(results["E8G"]["neff"], cfa, origin)
    emit("neff.png", png(heat(neff, meta["shape"][0])))
    mask = unpack(results["E8G"]["fallback"], cfa, origin).astype(np.uint8)*255
    emit("fallback.png", png(np.repeat(mask[..., None], 3, axis=2)))
    trace = io.StringIO(newline="")
    writer = csv.DictWriter(trace, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    emit("points.csv", trace.getvalue().encode("utf-8-sig"))


def _scene(out, spec, old, tau, verify):
    sid = spec["id"]
    src, previous, folder = raw.REAL / sid, PREVIOUS / sid, out / sid
    _check(folder.resolve().parent == out and not folder.is_symlink() and not folder.is_junction(),
           "unsafe scene output")
    files = {k: _sha(src / k) for k in ("metadata.json", "projection.npz", "fusion.npz",
                                       "acquisition.npz", "summary.json", "E7.png")}
    files["R2.png"] = _sha(learned.PREVIOUS / sid / "R2.png")
    files["E8.png"] = _sha(compact.PREVIOUS / sid / "E8.png")
    _check(files == old["source_files"], f"{sid} source checksum")
    files["E8F.png"] = _sha(previous / "E8F.png")
    meta, geom, e7 = raw._inputs(src, spec, tau)
    ref = meta["ref"]
    results, digests, error = _replay(geom, ref, tau, e7, old)
    eligible = learned._eligible(geom, ref)
    metrics, spots = {}, {}
    for name, result in results.items():
        spot = _spots(result["image"], e7["invalid"], meta["wb"])
        spots[name] = spot
        metrics[name] = dict(learned._stats(result, ref, eligible),
                             spot_rate=spot["spot_rate"], spot_count=spot["spot_count"])
    points = dict(spec["points"])
    if sid in raw.PROBES:
        points["posthoc"] = raw.PROBES[sid]["point"]
    probes, rows = export._traces(points, meta, geom, results, e7["z"])
    boxes = {"flat": spec["flat"]} if spec["flat"] is not None else {}
    if sid == raw.PERSON_ID:
        boxes.update(shoe=raw.PROBES[sid]["box"], pants=[424, 310, 42, 60])
    regions = {k: _region(b, meta, geom, results, eligible) for k, b in boxes.items()}
    scene = dict(id=sid, title=spec["title"], category=spec["category"], frames=len(spec["files"]),
                 ref=ref, roi=spec["roi"], points=points, display_gain=spec["display_gain"],
                 metrics=metrics, spots=spots, regions=regions, probes=probes, source_files=files,
                 result_sha256=digests, trace_rows=len(rows), max_reconstruction_error=error)
    for key in ("id", "title", "category", "frames", "ref", "roi", "points", "display_gain",
                "metrics", "regions", "probes"):
        compact._match(scene[key], old[key], sid + "/" + key)
    _check(len(rows)*len(compact.METHODS) == old["trace_rows"]*len(METHODS), "trace coverage")
    if not verify:
        folder.mkdir(exist_ok=True)
    _artifacts(folder, previous, meta, results, rows, verify)
    return scene


def _sources():
    return dict(compact._sources(), compact_summary_sha256=_sha(PREVIOUS / "summary.json"),
                steady_fusion_sha256=_sha(ALGORITHM), steady_config_sha256=_sha(CONFIG))


def _process(out, *, verify):
    out = Path(out).resolve()
    sources = (raw.REAL, export.PREVIOUS, learned.PREVIOUS, compact.PREVIOUS, PREVIOUS,
               learned.MODEL.parent, learned.CONFIG.parent, compact.MODEL.parent,
               compact.CONFIG.parent, CONFIG.parent, ALGORITHM.parent)
    _check(out.is_relative_to(ROOT) and out != ROOT and all(
        not out.is_relative_to(src.resolve()) and not src.resolve().is_relative_to(out)
        for src in sources), "select a separate output directory")
    cfg, experiment = raw.frozen_config(), _read(CONFIG)
    old, hashes = _read(PREVIOUS / "summary.json"), _sources()
    compact._match(old, compact._sources(), "archived inputs")
    _check(experiment["tau"] == old["tau"] == cfg["tau"] == 1.
           and set(METHODS) <= set(experiment["methods"])
           and [s["id"] for s in cfg["scenes"]] == [s["id"] for s in old["scenes"]],
           "scene order or steady protocol")
    if not verify:
        out.mkdir(parents=True, exist_ok=True)
    target = export._target(out, "summary.json")
    saved = _read(target) if verify else None
    if verify:
        compact._match(saved, hashes, "sources")
        _check(saved["spot_rule"] == SPOT_RULE, "colour spot protocol")
    scenes = []
    for spec, record in zip(cfg["scenes"], old["scenes"], strict=True):
        scenes.append(_scene(out, spec, record, cfg["tau"], verify))
        print(f"{'verified' if verify else 'exported'} {spec['id']}", flush=True)
    flat = [s for s in scenes if "flat" in s["regions"]]
    short = [s for s in scenes if s["frames"] == 3]
    summary = dict(scenes=scenes, frames=sum(s["frames"] for s in scenes), tau=cfg["tau"],
                   trace_rows=sum(s["trace_rows"] for s in scenes),
                   spot_rule=dict(SPOT_RULE, channels=list(SPOT_RULE["channels"])),
                   spots={m: _pool_spots(scenes, m) for m in METHODS},
                   support=_pool([s["metrics"] for s in scenes]),
                   flat_support=_pool([s["regions"]["flat"]["support"] for s in flat]),
                   short_support=_pool([s["metrics"] for s in short]),
                   other_support=_pool([s["metrics"] for s in scenes if s["frames"] != 3]),
                   flat_scene_ids=[s["id"] for s in flat], short_scene_ids=[s["id"] for s in short],
                   max_reconstruction_error=max(s["max_reconstruction_error"] for s in scenes),
                   license_url=LICENSE, **hashes)
    for key in ("frames", "support", "flat_support", "short_support", "other_support",
                "flat_scene_ids", "short_scene_ids"):
        compact._match(summary[key], old[key], key)
    _check(summary["trace_rows"]*len(compact.METHODS) == old["trace_rows"]*len(METHODS),
           "archive totals")
    _check(_sources() == hashes, "inputs changed during inference")
    if verify:
        _check(summary == saved, "phone summary or result digest")
    else:
        write_json(target, summary)
    return summary


def run(out: Path = DEFAULT):
    """Write the five-method evidence without altering any archived stage."""
    return _process(out, verify=False)


def verify(out: Path = DEFAULT):
    """Independently reconstruct all sites and compare the saved evidence read-only."""
    return _process(out, verify=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", default=DEFAULT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    (verify if args.verify else run)(args.out)
