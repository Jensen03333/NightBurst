"""Replay E7, R2 and frozen E8 on the known HDR+ projections, with temporal support checks."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
from pathlib import Path

import cv2
import numpy as np

from contour import phone as archive
from nightburst.experiment import write_json
from nightburst.export import heat
from nightburst.pipeline import source_hash
from nightburst.real import LICENSE, ROOT
from nightburst.sensor import develop, pack, unpack
from nightburst.web import png
from refine import real as raw
from refine.real import _check, _mad, _num, _ratio, _read, _sha

DEFAULT = ROOT / "results/learn/phone"
PREVIOUS = archive.DEFAULT
MODEL = ROOT / "models/e8.json"
CONFIG = ROOT / "configs/learn.json"
METHODS = ("E7", "R2", "E8")
COUNTERS = ("total_sites", "valid_sites", "eligible_sites", "multi_sites", "ref_ge_95_sites",
            "eligible_ref_ge_95_sites", "ref_weight_sum")


def _candidate(geom, ref, tau):
    from learn.fusion import fuse
    return fuse(geom, ref, tau=tau, model=MODEL)


def _replay(geom, ref, tau, e7, old):
    results, digests, worst = {}, {}, 0.
    for method in METHODS:
        if method == "E7":
            calc = raw._fuse(geom, ref, method, tau)
        elif method == "R2":
            calc = archive._candidate(geom, ref, tau)
        else:
            calc = _candidate(geom, ref, tau)
        _check(calc["z"].dtype == np.float32 and np.array_equal(calc["z"], e7["z"]),
               f"{method} reference residual")
        if method == "E7":
            _check(all(np.array_equal(calc[k], e7[k]) for k in archive.FIELDS), "E7 archive")
            calc = e7
        result = {k: calc[k] for k in archive.FIELDS}
        del calc
        # An independent float64 reconstruction checks every weight and sensor site.
        worst = max(worst, raw._reconstruct(result, geom, ref))
        for i, w in enumerate(result["weights"]):
            if i != ref:
                _check(not np.any(w[geom["consistency"][i] <= 0]), "zero-confidence contribution")
        digests[method] = {k: hashlib.sha256(np.ascontiguousarray(v)).hexdigest()
                           for k, v in result.items()}
        if method != "E8":
            _check(digests[method] == old["result_sha256"][method], f"{method} array digest")
        results[method] = result
    return results, digests, worst


def _eligible(geom, ref):
    """Eligibility is fixed before applying any method's gate."""
    available = np.zeros_like(geom["valid"][ref])
    for i, ok in enumerate(geom["valid"]):
        if i != ref:
            available |= ok & (geom["consistency"][i, ..., None] > 0)
    return available & geom["valid"][ref] & ~geom["saturated"][ref]


def _support(counts):
    n, eligible, multi = (counts[k] for k in ("valid_sites", "eligible_sites", "multi_sites"))
    _check(0 <= multi <= eligible <= n and n > 0, "temporal support")
    return dict(**counts, ref_weight=counts["ref_weight_sum"]/n, multi_rate=multi/n,
                fallback_rate=(n-multi)/n, invalid_rate=(counts["total_sites"]-n)/counts["total_sites"],
                ref_ge_95_rate=counts["ref_ge_95_sites"]/n,
                eligible_multi_rate=_ratio(multi, eligible),
                eligible_ref_ge_95_rate=_ratio(counts["eligible_ref_ge_95_sites"], eligible))


def _stats(result, ref, eligible):
    valid = ~result["invalid"]
    multi = valid & ~result["fallback"]
    _check(not (multi & ~eligible).any(), "ineligible auxiliary contribution")
    w = result["weights"][ref]
    high = valid & (w >= np.float32(.95))
    counts = dict(total_sites=valid.size, valid_sites=int(valid.sum()), eligible_sites=int(eligible.sum()),
                  multi_sites=int(multi.sum()), ref_ge_95_sites=int(high.sum()),
                  eligible_ref_ge_95_sites=int((eligible & high).sum()),
                  ref_weight_sum=float(w[valid].sum(dtype=np.float64)))
    # Keep the old float32 scene means for exact comparisons. Pool in float64.
    return {**_support(counts), **archive._stats(result, ref, valid),
            "ref_weight_percentiles": np.percentile(w[valid], [10, 50, 90]).tolist()}


def _region(box, meta, geom, results):
    """Retain the archived physical support, including the odd left edge of the shoe box."""
    x, y, width, height = box
    _, h, w = meta["shape"]
    ref = meta["ref"]
    _check(min(x, y) >= 0 and min(width, height) > 0
           and x+width <= w and y+height <= h, "region")
    mask = np.zeros((h, w), bool)
    mask[y:y+height, x:x+width] = True
    good = pack(mask, meta["cfa"], meta["origin_row_col"]) & ~results["E7"]["invalid"]
    crop = np.s_[y//2:(y+height+1)//2, x//2:(x+width+1)//2]
    ok = good[crop]
    complete = ok.all(axis=-1)
    wb = np.asarray(meta["wb"], np.float32)
    if wb.size == 3:
        wb = wb[[0, 1, 1, 2]]
    by_channel, chroma = {}, {}
    images = {"E0": geom["values"][ref], **{k: v["image"] for k, v in results.items()}}
    for name, image in images.items():
        v = image[crop]
        by_channel[name] = [_mad(v[..., j], ok[..., j]) for j in range(4)]
        r, gr, gb, b = np.moveaxis(v * wb, -1, 0)
        green = .5 * (gr + gb)
        chroma[name] = _num([_mad(r-green, complete), _mad(b-green, complete)])

    def relative(name, other):
        return _num([_ratio(a, b) for a, b in zip(by_channel[name], by_channel[other], strict=True)])

    stats = {k: archive._stats(v, ref, good) for k, v in results.items()}
    return dict(box=box, samples=int(good.sum()), complete_cells=int(complete.sum()),
                mad_by_channel=by_channel, chroma_mad=chroma,
                mad_ratio={name: relative(name, "E0") for name in METHODS},
                e8_over_r2=relative("E8", "R2"), e8_over_e7=relative("E8", "E7"),
                chroma_e8_over_r2=_ratio(chroma["E8"], chroma["R2"]),
                chroma_e8_over_e7=_ratio(chroma["E8"], chroma["E7"]),
                neff={k: v["neff"][1] for k, v in stats.items()},
                ref_weight={k: v["ref_weight"] for k, v in stats.items()},
                fallback_rate={k: v["fallback_rate"] for k, v in stats.items()})


def _artifacts(folder, prior, original, meta, results, rows, verify):
    cfa, origin = meta["cfa"], meta["origin_row_col"]

    def emit(name, data):
        path = archive._target(folder, name)
        if name in ("E7.png", "R2.png"):
            _check(data == (prior / name).read_bytes(), f"archived {name}")
        if name == "E7.png":
            _check(data == (original / name).read_bytes(), "original E7.png")
        if verify:
            _check(data == path.read_bytes(), f"changed {name}")
        else:
            path.write_bytes(data)

    rgb = {k: develop(v["image"], cfa, origin, meta["wb"], meta["ccm"])
           for k, v in results.items()}
    for name, image in rgb.items():
        emit(name + ".png", png(image))
    delta = cv2.absdiff(rgb["E8"], rgb["R2"]).astype(np.uint16)
    emit("delta.png", png(np.minimum(8 * delta, 255).astype(np.uint8)))
    e8 = results["E8"]
    emit("neff.png", png(heat(unpack(e8["neff"], cfa, origin), meta["shape"][0])))
    mask = unpack(e8["fallback"], cfa, origin).astype(np.uint8) * 255
    emit("fallback.png", png(np.repeat(mask[..., None], 3, axis=2)))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    emit("points.csv", stream.getvalue().encode("utf-8-sig"))


def _match(scene, old):
    for key in ("id", "frames", "ref", "roi", "display_gain", "points", "trace_rows"):
        _check(scene[key] == old[key], f"archived {key}")
    _check(scene["regions"].keys() == old["regions"].keys(), "region selection")
    for method in ("E7", "R2"):
        for key in ("neff", "ref_weight", "fallback_rate", "invalid_rate"):
            _check(scene["metrics"][method][key] == old["metrics"][method][key],
                   f"archived {method} {key}")
    for name, probe in scene["probes"].items():
        expected = old["probes"][name]
        for key, value in probe.items():
            if key != "methods":
                _check(value == expected[key], f"{name} {key}")
        for method in ("E7", "R2"):
            _check(probe["methods"][method] == expected["methods"][method],
                   f"archived {method} probe")
    for name, region in scene["regions"].items():
        expected = old["regions"][name]
        for key in ("box", "samples", "complete_cells"):
            _check(region[key] == expected[key], f"{name} support")
        for key in ("mad_by_channel", "chroma_mad", "mad_ratio", "neff", "ref_weight", "fallback_rate"):
            for method in region[key].keys() - {"E8"}:
                _check(region[key][method] == expected[key][method], f"{name} {method} {key}")


def _scene(out, spec, old, tau, verify):
    sid = spec["id"]
    source, prior, folder = raw.REAL / sid, PREVIOUS / sid, out / sid
    _check(folder.resolve().parent == out and not folder.is_symlink() and not folder.is_junction(),
           "unsafe scene output")
    files = {k: _sha(source / k) for k in ("metadata.json", "acquisition.npz", "projection.npz",
                                           "fusion.npz", "summary.json", "E7.png")}
    _check(all(old["source_files"][k] == v for k, v in files.items()), f"{sid} source checksum")
    files["R2.png"] = _sha(prior / "R2.png")
    meta, geom, e7 = raw._inputs(source, spec, tau)
    ref = meta["ref"]
    results, digests, worst = _replay(geom, ref, tau, e7, old)
    available = _eligible(geom, ref)
    metrics = {m: _stats(v, ref, available) for m, v in results.items()}
    points = dict(spec["points"])
    if sid in raw.PROBES:
        points["posthoc"] = raw.PROBES[sid]["point"]
    probes, rows = archive._traces(points, meta, geom, results, e7["z"])
    boxes = {"flat": spec["flat"]} if spec["flat"] is not None else {}
    if sid == raw.PERSON_ID:
        boxes.update(shoe=raw.PROBES[sid]["box"], pants=[424, 310, 42, 60])
    regions = {name: _region(box, meta, geom, results) for name, box in boxes.items()}
    scene = dict(id=sid, title=spec["title"], category=spec["category"], frames=len(spec["files"]),
                 ref=ref, roi=spec["roi"], points=points, display_gain=spec["display_gain"],
                 metrics=metrics, regions=regions, probes=probes, source_files=files,
                 result_sha256=digests, trace_rows=len(rows), max_reconstruction_error=worst)
    _match(scene, old)
    if not verify:
        folder.mkdir(exist_ok=True)
    _artifacts(folder, prior, source, meta, results, rows, verify)
    return scene


def _process(out, *, verify):
    out = Path(out).resolve()
    _check(out.is_relative_to(ROOT) and out != ROOT and all(
        not out.is_relative_to(src.resolve()) and not src.resolve().is_relative_to(out)
        for src in (raw.REAL, archive.PREVIOUS, PREVIOUS, MODEL.parent, CONFIG.parent)),
        "select a separate output directory")
    cfg = raw.frozen_config()
    experiment = _read(CONFIG)
    _check(experiment["tau"] == cfg["tau"] == 1. and set(METHODS) <= set(experiment["methods"]),
           "unexpected learning protocol")
    manifest, prior_path = raw.REAL / "manifest.json", PREVIOUS / "summary.json"
    prior = _read(prior_path)
    source, config = source_hash(), raw.fingerprint()
    for record in (_read(manifest), prior):
        _check(record["source_sha256"] == source and record["config_sha256"] == config
               and record["tau"] == cfg["tau"]
               and [s["id"] for s in record["scenes"]] == [s["id"] for s in cfg["scenes"]],
               "archive fingerprint or order")
    _check(_sha(manifest) == prior["manifest_sha256"], "archive manifest")
    hashes = dict(model_sha256=_sha(MODEL), learn_config_sha256=_sha(CONFIG),
                  contour_summary_sha256=_sha(prior_path), manifest_sha256=_sha(manifest))
    if not verify:
        out.mkdir(parents=True, exist_ok=True)
    target = archive._target(out, "summary.json")
    saved = _read(target) if verify else None
    if verify:
        _check(all(saved.get(k) == v for k, v in hashes.items()), "changed model, config or archive")
    scenes = []
    for spec, old in zip(cfg["scenes"], prior["scenes"], strict=True):
        scenes.append(_scene(out, spec, old, cfg["tau"], verify))
        print(f"{'verified' if verify else 'exported'} {spec['id']}", flush=True)
    pooled = {m: _support({k: sum(s["metrics"][m][k] for s in scenes) for k in COUNTERS})
              for m in METHODS}
    summary = dict(scenes=scenes, frames=sum(s["frames"] for s in scenes), tau=cfg["tau"],
                   trace_rows=sum(s["trace_rows"] for s in scenes), support=pooled,
                   max_reconstruction_error=max(s["max_reconstruction_error"] for s in scenes),
                   source_sha256=source, config_sha256=config, license_url=LICENSE, **hashes)
    _check(summary["frames"] == prior["frames"] and summary["trace_rows"] == prior["trace_rows"],
           "archive totals")
    _check(_sha(MODEL) == hashes["model_sha256"] and _sha(CONFIG) == hashes["learn_config_sha256"],
           "model or config changed during inference")
    if verify:
        _check(summary == saved, "phone summary or result digest")
    else:
        write_json(target, summary)
    return summary


def run(out: Path = DEFAULT):
    """Export known-scene images and traces without copying weight volumes."""
    return _process(out, verify=False)


def verify(out: Path = DEFAULT):
    """Rerun inference and compare arrays, use of auxiliary frames, images and CSV."""
    return _process(out, verify=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", default=DEFAULT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    (verify if args.verify else run)(args.out)
