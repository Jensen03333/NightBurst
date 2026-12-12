"""Replay the ten known phone bursts against archived E7 and R1 on identical projections."""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np

from nightburst.experiment import write_csv, write_json
from nightburst.export import heat
from nightburst.pipeline import source_hash
from nightburst.real import LICENSE, ROOT
from nightburst.sensor import develop, offsets, pack, unpack
from nightburst.web import png
from refine import real as previous
from refine.real import _check, _mad, _num, _ratio, _read, _sha

PREVIOUS = ROOT / "results/refine/real"
DEFAULT = ROOT / "results/contour/phone"
METHODS = ("E7", "R1", "R2")
FIELDS = ("image", "weights", "invalid", "fallback", "neff")


def _candidate(geom, ref, tau):
    from contour.fusion import fuse
    return fuse(geom, ref, tau=tau)


def _replay(geom, e7, ref, tau, archive):
    """Verify old solutions and reconstruct each new solution independently in float64."""
    results, errors, hashes = {}, {}, {}
    for method in METHODS:
        if method == "R2":
            calc = _candidate(geom, ref, tau)
        else:
            calc = previous._fuse(geom, ref, method, tau)
        _check(calc["z"].dtype == np.float32 and np.array_equal(calc["z"], e7["z"]),
               f"{method} reference residual")
        if method == "E7":
            _check(all(np.array_equal(calc[k], e7[k]) for k in FIELDS), "E7 numeric archive")
            calc = e7
        if method == "R1":
            with np.load(archive, allow_pickle=False) as saved:
                expected = (*FIELDS, "blend", "centre")
                _check(sorted(saved.files) == sorted(expected), "R1 fields")
                for key in expected:
                    actual = saved[key]
                    _check(actual.dtype == calc[key].dtype and np.array_equal(actual, calc[key]),
                           f"R1 archive {key}")
                del actual
        result = {key: calc[key] for key in FIELDS}
        del calc
        errors[method] = previous._reconstruct(result, geom, ref)
        # The digest covers every site, including those outside reported regions and probes.
        hashes[method] = {k: hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
                          for k, a in result.items()}
        results[method] = result
    return results, hashes, max(errors.values())


def _stats(result, ref, good):
    _check(good.any(), "no usable samples")
    return dict(neff=np.percentile(result["neff"][good], [10, 50, 90]).tolist(),
                ref_weight=float(result["weights"][ref][good].mean()),
                fallback_rate=float(result["fallback"][good].mean()),
                invalid_rate=float(result["invalid"].mean()))


def _region(box, meta, geom, results):
    """Use original sensor coordinates, even when the leftmost site is on an odd column."""
    x, y, w, h = box
    _, height, width = meta["shape"]
    ref = meta["ref"]
    _check(min(x, y) >= 0 and min(w, h) > 0 and x+w <= width and y+h <= height, "region")
    inside = np.zeros((height, width), bool)
    inside[y:y+h, x:x+w] = True
    common = pack(inside, meta["cfa"], meta["origin_row_col"]) & ~results["E7"]["invalid"]
    crop = np.s_[y//2:(y+h+1)//2, x//2:(x+w+1)//2]
    usable = common[crop]
    full = usable.all(axis=-1)
    wb = np.asarray(meta["wb"], np.float32)
    if wb.size == 3:
        wb = wb[[0, 1, 1, 2]]
    raw, chroma = {}, {}
    images = {"E0": geom["values"][ref], **{k: v["image"] for k, v in results.items()}}
    for name, image in images.items():
        a = image[crop]
        raw[name] = [_mad(a[..., k], usable[..., k]) for k in range(4)]
        r, gr, gb, b = np.moveaxis(a * wb, -1, 0)
        g = (gr + gb) * .5
        chroma[name] = _num([_mad(r - g, full), _mad(b - g, full)])

    def relative(name, baseline):
        return _num([_ratio(v, d) for v, d in zip(raw[name], raw[baseline], strict=True)])

    stats = {k: _stats(v, ref, common) for k, v in results.items()}
    return dict(box=box, samples=int(common.sum()), complete_cells=int(full.sum()),
                mad_by_channel=raw, chroma_mad=chroma,
                mad_ratio={k: relative(k, "E0") for k in METHODS},
                r2_over_r1=relative("R2", "R1"), r2_over_e7=relative("R2", "E7"),
                chroma_r2_over_r1=_ratio(chroma["R2"], chroma["R1"]),
                chroma_r2_over_e7=_ratio(chroma["R2"], chroma["E7"]),
                neff={k: v["neff"][1] for k, v in stats.items()},
                ref_weight={k: v["ref_weight"] for k, v in stats.items()},
                fallback_rate={k: v["fallback_rate"] for k, v in stats.items()})


def _traces(points, meta, geom, results, z):
    phases = offsets(meta["cfa"], meta["origin_row_col"])
    ref = meta["ref"]
    probes, rows = {}, []
    for name, (x, y) in points.items():
        k = phases.index((y % 2, x % 2))
        ix = (y//2, x//2, k)
        loc = (slice(None), *ix)
        aux = loc[:-1]
        point = dict(point=[x, y], channel=previous.CHANNELS[k],
                     invalid=bool(results["E7"]["invalid"][ix]),
                     values=geom["values"][loc].tolist(), variance=geom["variance"][loc].tolist(),
                     valid=geom["valid"][loc].tolist(), z=z[loc].tolist(),
                     fb=geom["fb"][aux].tolist(), consistency=geom["consistency"][aux].tolist(),
                     flow=geom["flow"][aux].tolist(), methods={})
        for method, result in results.items():
            weights = result["weights"][loc].tolist()
            rec = dict(neff=float(result["neff"][ix]), ref_weight=weights[ref],
                       output=float(result["image"][ix]), fallback=bool(result["fallback"][ix]),
                       weights=weights)
            point["methods"][method] = rec
            for i, weight in enumerate(weights):
                dx, dy = point["flow"][i]
                rows.append(dict(point=name, x=x, y=y, channel=point["channel"], method=method,
                                 frame=i, reference=i == ref, valid=point["valid"][i],
                                 value=point["values"][i], variance=point["variance"][i],
                                 dx=dx, dy=dy, fb=point["fb"][i], consistency=point["consistency"][i],
                                 z=point["z"][i], weight=weight, output=rec["output"],
                                 neff=rec["neff"], fallback=rec["fallback"], invalid=point["invalid"]))
        probes[name] = point
    return probes, rows


def _target(folder, name):
    path = folder / name
    _check(not path.is_symlink() and (not path.exists() or
           (path.is_file() and path.stat().st_nlink == 1)), "unsafe file target")
    return path


def _images(folder, source, archived, meta, results, verify):
    cfa, origin = meta["cfa"], meta["origin_row_col"]

    def export(name, rgb):
        path = _target(folder, name + ".png")
        data = png(rgb)
        if name == "E7":
            _check(data == (source / path.name).read_bytes(), "stage two E7 PNG")
        if name in ("E7", "R1"):
            _check(data == (archived / path.name).read_bytes(), f"stage three {name} PNG")
        if verify:
            _check(data == path.read_bytes(), f"{name} PNG")
        else:
            path.write_bytes(data)

    rgb = {k: develop(v["image"], cfa, origin, meta["wb"], meta["ccm"])
           for k, v in results.items()}
    for name, image in rgb.items():
        export(name, image)
    delta = cv2.absdiff(rgb["R2"], rgb["R1"])
    export("delta", np.minimum(delta.astype(np.uint16)*8, 255).astype(np.uint8))
    r2 = results["R2"]
    export("neff", heat(unpack(r2["neff"], cfa, origin), meta["shape"][0]))
    gray = unpack(r2["fallback"], cfa, origin).astype(np.uint8) * 255
    export("fallback", np.repeat(gray[..., None], 3, axis=2))


def _match_previous(scene, prior):
    """Cross-check old metrics and physical probes against the published stage-three report."""
    for key in ("id", "frames", "ref", "roi", "display_gain", "points", "trace_rows"):
        _check(scene[key] == prior[key], f"stage three {key}")
    _check(scene["regions"].keys() == prior["regions"].keys(), "stage three region selection")
    for method in ("E7", "R1"):
        for key, value in scene["metrics"][method].items():
            _check(value == prior["metrics"][method][key], f"stage three {method} {key}")
    for name, region in scene["regions"].items():
        old = prior["regions"][name]
        for key in ("box", "samples", "complete_cells"):
            _check(region[key] == old[key], f"{name} region support")
        for key in ("mad_by_channel", "chroma_mad", "mad_ratio", "neff", "ref_weight"):
            for method in region[key].keys() - {"R2"}:
                _check(method in old[key] and region[key][method] == old[key][method],
                       f"{name} {method} {key}")
    for name, probe in scene["probes"].items():
        old = prior["probes"][name]
        for key in ("point", "channel", "invalid", "values", "variance", "valid", "z",
                    "fb", "consistency"):
            _check(probe[key] == old[key], f"{name} probe {key}")
        for method in ("E7", "R1"):
            for key, value in probe["methods"][method].items():
                _check(value == old["methods"][method][key], f"{name} {method} {key}")


def _scene(out, spec, prior, tau, verify):
    sid = spec["id"]
    source, archived, folder = previous.REAL / sid, PREVIOUS / sid, out / sid
    _check(folder.resolve().parent == out and not folder.is_symlink() and not folder.is_junction(),
           "unsafe scene output")
    files = {k: _sha(source / k) for k in ("metadata.json", "projection.npz", "fusion.npz")}
    _check(files == prior["source_files"], f"{sid} source checksum")
    files.update({k: _sha(source / k) for k in ("acquisition.npz", "summary.json", "E7.png")})
    files.update({k: _sha(archived / k) for k in ("R1.npz", "R1.png")})
    meta, geom, e7 = previous._inputs(source, spec, tau)
    ref = meta["ref"]
    results, hashes, error = _replay(geom, e7, ref, tau, archived / "R1.npz")
    valid = ~e7["invalid"]
    metrics = {k: _stats(v, ref, valid) for k, v in results.items()}
    points = dict(spec["points"])
    if sid in previous.PROBES:
        points["posthoc"] = previous.PROBES[sid]["point"]
    boxes = {}
    if spec["flat"] is not None:
        boxes["flat"] = spec["flat"]
    if sid == previous.PERSON_ID:
        boxes.update(shoe=previous.PROBES[sid]["box"], pants=[424, 310, 42, 60])
    regions = {k: _region(box, meta, geom, results) for k, box in boxes.items()}
    probes, rows = _traces(points, meta, geom, results, e7["z"])
    scene = dict(id=sid, title=spec["title"], category=spec["category"], frames=len(spec["files"]),
                 ref=ref, roi=spec["roi"], points=points, display_gain=spec["display_gain"],
                 metrics=metrics, regions=regions, probes=probes, source_files=files,
                 result_sha256=hashes, trace_rows=len(rows), max_reconstruction_error=error)
    _match_previous(scene, prior)
    if not verify:
        folder.mkdir(exist_ok=True)
    _images(folder, source, archived, meta, results, verify)
    path = _target(folder, "points.csv")
    if verify:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            _check(reader.fieldnames == list(rows[0]), "point columns")
            actual = list(reader)
        _check(actual == [{k: str(v) for k, v in r.items()} for r in rows], "point rows")
    else:
        write_csv(path, rows)
    return scene


def _process(out, *, verify):
    out = Path(out).resolve()
    _check(out.is_relative_to(ROOT) and out != ROOT and all(
        not out.is_relative_to(src.resolve()) and not src.resolve().is_relative_to(out)
        for src in (previous.REAL, PREVIOUS)), "select a separate output directory")
    cfg = previous.frozen_config()
    manifest = previous.REAL / "manifest.json"
    prior_path = PREVIOUS / "summary.json"
    prior = _read(prior_path)
    source, config = source_hash(), previous.fingerprint()
    for report in (_read(manifest), prior):
        _check(report["source_sha256"] == source and report["config_sha256"] == config
               and report["tau"] == cfg["tau"]
               and [s["id"] for s in report["scenes"]] == [s["id"] for s in cfg["scenes"]],
               "archive fingerprint or scene list")
    if not verify:
        out.mkdir(parents=True, exist_ok=True)
    scenes = []
    for spec, old in zip(cfg["scenes"], prior["scenes"], strict=True):
        scenes.append(_scene(out, spec, old, cfg["tau"], verify))
        print(f"{'verified' if verify else 'exported'} {spec['id']}", flush=True)
    summary = dict(scenes=scenes, frames=sum(s["frames"] for s in scenes), tau=cfg["tau"],
                   trace_rows=sum(s["trace_rows"] for s in scenes),
                   max_reconstruction_error=max(s["max_reconstruction_error"] for s in scenes),
                   source_sha256=source, config_sha256=config, license_url=LICENSE,
                   manifest_sha256=_sha(manifest), refine_summary_sha256=_sha(prior_path))
    _check(summary["frames"] == prior["frames"] and summary["trace_rows"] == prior["trace_rows"],
           "archive totals")
    path = _target(out, "summary.json")
    if verify:
        _check(summary == _read(path), "phone summary or result digest")
    else:
        write_json(path, summary)
    return summary


def run(out: Path = DEFAULT):
    """Write compact image and probe evidence, with hashes in place of full weight archives."""
    return _process(out, verify=False)


def verify(out: Path = DEFAULT):
    """Recompute all solutions, check every site and compare without writing to the export."""
    return _process(out, verify=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", default=DEFAULT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    (verify if args.verify else run)(args.out)
