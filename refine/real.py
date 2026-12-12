"""Re-use the frozen phone projections. No tuning, re-alignment or reference metrics."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from nightburst.experiment import write_csv, write_json
from nightburst.export import heat
from nightburst.pipeline import source_hash
from nightburst.real import LICENSE, REAL, ROOT, fingerprint, frozen_config
from nightburst.sensor import develop, offsets, pack, unpack
from nightburst.web import png
from tools.real_diagnostics import PROBES
from tools.verify_real import _acquisition, _archive, _fusion, _provenance

METHODS = ("E7", "CTR", "R1")
CHANNELS = ("R", "Gr", "Gb", "B")
PERSON_ID = "0127_20161107_171749_524"


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _fuse(geom, ref, method, tau):
    from refine.fusion import fuse
    return fuse(geom, ref, method=method, tau=tau)


def _inputs(source, spec, tau):
    """Validate stage-two provenance and diagnostics independently of both new methods."""
    meta = _read(source / "metadata.json")
    shape = _provenance(meta, _read(source / "summary.json"), spec, tau, source_hash(), fingerprint())
    single, variance, saturated = _acquisition(source, meta, shape)
    ref = meta["ref"]
    geom = _archive(source / "projection.npz", dict(
        values=shape, valid=shape, variance=shape, saturated=shape, flow=(*shape[:-1], 2),
        fb=shape[:-1], consistency=shape[:-1]))
    _check(np.array_equal(single, geom["values"][ref])
           and np.array_equal(variance, geom["variance"][ref])
           and np.array_equal(geom["saturated"], saturated)
           and np.array_equal(geom["valid"][ref], ~saturated[ref]), "reference projection")
    old = _archive(source / "fusion.npz", dict(image=shape[1:], invalid=shape[1:],
                   fallback=shape[1:], neff=shape[1:], weights=shape, z=shape))
    _fusion(geom, old, ref, tau)
    for array in geom.values():
        array.flags.writeable = False
    return meta, geom, old


def _reconstruct(result, geom, ref):
    """Check the saved weights directly in float64, independent of the gate calculation."""
    v = geom["values"]
    invalid = geom["saturated"][ref]
    image, w = result["image"], result["weights"]
    for key, array in result.items():
        dtype = np.bool_ if key in ("fallback", "invalid") else np.float32
        expected = v.shape if key == "weights" else v.shape[1:]
        _check(array.shape == expected and array.dtype == dtype and np.isfinite(array).all(),
               f"bad field {key}")
    _check(np.array_equal(result["invalid"], invalid), "invalid mask")
    _check(np.array_equal(image[invalid], v[ref][invalid]), "reference clipping")
    if "blend" in result:
        b = result["blend"]
        _check(b.min() >= 0 and b.max() <= 1, "blend range")
    worst = 0.
    for i in range(0, v.shape[1], 16):
        rows = slice(i, i+16)
        clipped = invalid[rows]
        weights = w[:, rows].astype(float)
        valid = geom["valid"][:, rows] & ~clipped
        _check(weights.min() >= 0 and not np.any(weights[~valid]), "invalid contribution")
        _check(np.allclose(weights.sum(0), ~clipped, atol=6.e-7, rtol=0), "weight sum")
        fallback = (~clipped & ~np.any(weights[:ref] > 0, axis=0)
                    & ~np.any(weights[ref+1:] > 0, axis=0))
        _check(np.array_equal(result["fallback"][rows], fallback)
               and np.array_equal(image[rows][fallback], v[ref, rows][fallback]), "fallback")
        sq = (weights**2).sum(axis=0)
        neff = np.divide(1., sq, out=np.zeros_like(sq), where=sq>0)
        _check(np.allclose(neff, result["neff"][rows], rtol=2.e-6, atol=0), "effective frames")
        predicted = np.where(clipped, v[ref, rows], np.sum(v[:, rows]*weights, axis=0))
        error = float(np.max(np.abs(predicted-image[rows])))
        _check(error <= 2.e-6, "weighted RAW reconstruction")
        worst = max(worst, error)
    return worst


def _results(folder, geom, baseline, ref, tau, verify):
    results, errors = {}, {}
    centre_z = None
    common = ("image", "weights", "invalid", "fallback", "neff")
    for method in METHODS:
        calc = _fuse(geom, ref, method, tau)
        _check(np.array_equal(calc["z"], baseline["z"]), "reference residual changed")
        if method == "E7":
            _check(all(np.array_equal(calc[k], arr) for k, arr in baseline.items()),
                   "E7 differs from original numeric export")
        keys = (*common, "blend", "centre") if method == "R1" else common
        result = {k: calc[k] for k in keys}
        if method == "R1":
            centre_z = calc["centre_z"]
        del calc
        path = folder / f"{method}.npz"
        if method != "E7" and verify:
            # One archive member at a time. Compare with a fresh inference, then
            # reconstruct the archived samples from their own aligned weights.
            with np.load(path, allow_pickle=False) as recorded:
                _check(sorted(recorded.files) == sorted(keys), "unexpected archive fields")
                for key in keys:
                    saved = recorded[key]
                    _check(np.array_equal(saved, result[key]), f"{method} archive {key}")
                    result[key] = saved
        errors[method] = _reconstruct(result, geom, ref)
        if method != "E7" and not verify:
            np.savez(path, **result)
        results[method] = result
    _check_centre(geom, ref, results["R1"]["centre"], centre_z)
    return results, max(errors.values()), centre_z


def _check_centre(geom, ref, centre, centre_z):
    """The shared centre is an unweighted median of eligible samples, before spatial guards."""
    data, valid, variance = (geom[k] for k in ("values", "valid", "variance"))
    _check(centre_z.shape == data.shape and np.isfinite(centre_z).all(), "centre z")
    for first in range(0, data.shape[1], 16):
        rows = slice(first, first+16)
        mask = valid[:,rows] & (geom["consistency"][:,rows,:,None] >= .25)
        values = data[:,rows]
        any_valid = mask.any(axis=0)
        if any_valid.any():
            eligible = np.where(mask, values, np.nan)[:, any_valid]
            _check(np.allclose(np.nanmedian(eligible, axis=0), centre[rows][any_valid],
                               rtol=1e-6, atol=1e-8), "temporal centre")
        _check(not centre[rows][~any_valid].any(), "empty centre")
        v = np.where(valid[:,rows], variance[:,rows], 0)
        expected = np.where(valid[:,rows], abs(values-centre[rows])/np.sqrt(v+v[ref]+1e-12), 0)
        _check(np.allclose(expected, centre_z[:,rows], rtol=1e-6, atol=1e-8), "centre residual")


def _mad(channel, ok):
    d = np.concatenate((np.diff(channel, axis=0)[ok[1:] & ok[:-1]],
                        np.diff(channel, axis=1)[ok[:, 1:] & ok[:, :-1]]))
    if d.size < 32:
        return None
    return float(np.median(np.abs(d - np.median(d))))


def _num(values):
    finite = [x for x in values if x is not None]
    return float(np.median(finite)) if finite else None


def _ratio(n, d):
    return n/d if d and n is not None else None


def _region(box, meta, geom, results):
    """Mask *physical* sensor sites, including the odd x origin of the shoe crop."""
    x, y, w, h = box
    _, height, width = meta["shape"]
    ref = meta["ref"]
    _check(min(x,y) >= 0 and min(w,h) > 0 and x+w <= width and y+h <= height, "region")
    inside = np.zeros((height, width), bool)
    inside[y:y+h, x:x+w] = True
    common = pack(inside, meta["cfa"], meta["origin_row_col"]) & ~results["E7"]["invalid"]
    rect = np.s_[y//2:(y+h+1)//2, x//2:(x+w+1)//2]
    ok = common[rect]
    full = ok.all(axis=-1)
    wb = np.asarray(meta["wb"], dtype=np.float32)
    if wb.size == 3:
        wb = wb[[0,1,1,2]]
    raw, chroma = {}, {}
    images = {"E0": geom["values"][ref], **{k:v["image"] for k,v in results.items()}}
    for name, image in images.items():
        a = image[rect]
        raw[name] = [_mad(a[..., k], ok[..., k]) for k in range(4)]
        r, gr, gb, b = np.moveaxis(a * wb, -1, 0)
        g = .5 * (gr + gb)
        chroma[name] = _num([_mad(r-g, full), _mad(b-g, full)])
    def paired(name, reference):
        return _num([_ratio(v, old) for v, old in zip(raw[name], raw[reference], strict=True)])
    stats = {k: _stats(k, v, ref, common) for k,v in results.items()}
    return dict(box=box, samples=int(common.sum()), complete_cells=int(full.sum()), mad_by_channel=raw,
                mad_ratio={k: paired(k, "E0") for k in METHODS}, r1_over_e7=paired("R1", "E7"),
                chroma_mad=chroma, chroma_r1_over_e7=_ratio(chroma["R1"], chroma["E7"]),
                neff={k: v["neff"][1] for k,v in stats.items()},
                ref_weight={k: v["ref_weight"] for k,v in stats.items()},
                blend_mean={k: v["blend_mean"] for k,v in stats.items()})


def _stats(name, result, ref, good):
    _check(good.any(), "no usable samples")
    return dict(neff=np.percentile(result["neff"][good], [10,50,90]).tolist(),
                fallback_rate=float(result["fallback"][good].mean()),
                invalid_rate=float(result["invalid"].mean()),
                ref_weight=float(result["weights"][ref][good].mean()),
                blend_mean=float(result["blend"][good].mean()) if name == "R1" else float(name == "CTR"))


def _traces(points, meta, geom, results, z, centre_z):
    phases = offsets(meta["cfa"], meta["origin_row_col"])
    ref = meta["ref"]
    probes, rows = {}, []
    for name, (x,y) in points.items():
        k = phases.index((y%2, x%2))
        ix = (y//2, x//2, k)
        loc = (slice(None), *ix)
        aux = loc[:-1]
        point = dict(point=[x,y], channel=CHANNELS[k], invalid=bool(results["E7"]["invalid"][ix]),
                     values=geom["values"][loc].tolist(), variance=geom["variance"][loc].tolist(),
                     valid=geom["valid"][loc].tolist(), z=z[loc].tolist(), fb=geom["fb"][aux].tolist(),
                     consistency=geom["consistency"][aux].tolist(), methods={},
                     centre=float(results["R1"]["centre"][ix]), centre_z=centre_z[loc].tolist())
        for method, result in results.items():
            weights = result["weights"][loc].tolist()
            blend = (float(result["blend"][ix]) if method == "R1" else
                     float(method == "CTR" and not point["invalid"]))
            record = dict(neff=float(result["neff"][ix]), ref_weight=weights[ref],
                          output=float(result["image"][ix]), fallback=bool(result["fallback"][ix]),
                          blend=blend, weights=weights)
            point["methods"][method] = record
            for i, weight in enumerate(weights):
                rows.append(dict(point=name, x=x, y=y, channel=CHANNELS[k], method=method,
                                 frame=i, reference=i==ref, valid=point["valid"][i],
                                 value=point["values"][i], variance=point["variance"][i],
                                 fb=point["fb"][i], consistency=point["consistency"][i],
                                 z=point["z"][i], centre=point["centre"], centre_z=point["centre_z"][i],
                                 weight=weight, output=record["output"],
                                 neff=record["neff"], fallback=record["fallback"],
                                 invalid=point["invalid"], blend=record["blend"]))
        probes[name] = point
    return probes, rows


def _images(folder, source, meta, geom, results, verify):
    cfa, origin = meta["cfa"], meta["origin_row_col"]
    def save(name, rgb):
        target = folder / f"{name}.png"
        encoded = png(rgb)
        if name in ("E0", "E7"):
            _check(encoded == (source / target.name).read_bytes(), f"original {name} PNG")
        if verify:
            _check(encoded == target.read_bytes(), f"{name} PNG")
        else:
            target.write_bytes(encoded)
    inputs = {"E0": geom["values"][meta["ref"]], **{k:v["image"] for k,v in results.items()}}
    rgb = {k: develop(image, cfa, origin, meta["wb"], meta["ccm"]) for k,image in inputs.items()}
    for name, image in rgb.items():
        save(name, image)
    delta = cv2.absdiff(rgb["R1"], rgb["E7"])
    save("delta", np.minimum(delta.astype(np.uint16)*8, 255).astype(np.uint8))
    r1 = results["R1"]
    save("neff", heat(unpack(r1["neff"], cfa, origin), len(geom["values"])))
    for key in ("blend", "fallback"):
        gray = np.rint(unpack(r1[key], cfa, origin)*255).astype(np.uint8)
        save(key, np.repeat(gray[..., None], 3, axis=2))


def _scene(out, spec, tau, verify):
    sid = spec["id"]
    source, folder = REAL / sid, out / sid
    _check(folder.resolve().parent == out and not folder.is_symlink() and not folder.is_junction(),
           "unsafe scene output")
    meta, geom, old = _inputs(source, spec, tau)
    if not verify:
        folder.mkdir(exist_ok=True)
    ref = meta["ref"]
    results, error, centre_z = _results(folder, geom, old, ref, tau, verify)
    _images(folder, source, meta, geom, results, verify)
    valid = ~old["invalid"]
    points = dict(spec["points"])
    if sid in PROBES:
        points["posthoc"] = PROBES[sid]["point"]
    boxes = {}
    if spec["flat"] is not None:
        boxes["flat"] = spec["flat"]
    if sid == PERSON_ID:
        boxes.update(shoe=PROBES[sid]["box"], pants=[424,310,42,60])
    regions = {key: _region(box, meta, geom, results) for key, box in boxes.items()}
    metrics = {k: _stats(k,v,ref,valid) for k,v in results.items()}
    probes, rows = _traces(points, meta, geom, results, old["z"], centre_z)
    path = folder / "points.csv"
    if verify:
        with path.open(encoding="utf-8-sig", newline="") as f:
            actual = list(csv.DictReader(f))
        expected = [{k: "" if v is None else str(v) for k,v in r.items()} for r in rows]
        _check(actual == expected, "point evidence")
    else:
        write_csv(path, rows)
    hashes = {key: _sha(source / key) for key in ("metadata.json", "projection.npz", "fusion.npz")}
    return dict(id=sid, title=spec["title"], category=spec["category"], frames=len(spec["files"]),
                ref=ref, roi=spec["roi"], points=points, display_gain=spec["display_gain"],
                metrics=metrics, regions=regions, probes=probes, source_files=hashes,
                trace_rows=len(rows), max_reconstruction_error=error)


def _process(out, *, verify):
    out = Path(out).resolve()
    _check(out.is_relative_to(ROOT) and out != ROOT and not out.is_relative_to(REAL.resolve())
           and not REAL.resolve().is_relative_to(out), "select a separate output directory")
    cfg = frozen_config()
    source = _read(REAL / "manifest.json")
    _check(source["config_sha256"] == fingerprint() and source["source_sha256"] == source_hash()
           and source["tau"] == cfg["tau"]
           and [s["id"] for s in cfg["scenes"]] == [s["id"] for s in source["scenes"]],
           "original manifest or fingerprint")
    if not verify:
        out.mkdir(parents=True, exist_ok=True)
    scenes = []
    for spec in cfg["scenes"]:
        scenes.append(_scene(out, spec, cfg["tau"], verify))
        print(f"{'verified' if verify else 'exported'} {spec['id']}", flush=True)
    summary = dict(scenes=scenes, frames=sum(s["frames"] for s in scenes), tau=cfg["tau"],
                   trace_rows=sum(s["trace_rows"] for s in scenes),
                   max_reconstruction_error=max(s["max_reconstruction_error"] for s in scenes),
                   source_sha256=source_hash(), config_sha256=fingerprint(), license_url=LICENSE)
    path = out / "summary.json"
    if verify:
        _check(summary == _read(path), "mismatched paired summary")
    else:
        write_json(path, summary)
    return summary


def run(out: Path):
    """Generate an independent export. Leave the previous stage untouched."""
    return _process(out, verify=False)


def verify(out: Path):
    """Recompute all outputs and check every archived weight, image and trace."""
    return _process(out, verify=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    (verify if args.verify else run)(args.out)
