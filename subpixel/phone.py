"""Re-decode known phone bursts. Compare two projections under the same frozen E8.2 gate."""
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
from contour.speed import _projection_hash
from learn import phone as support
from nightburst.experiment import write_json
from nightburst.export import heat
from nightburst.pipeline import Pipeline, source_hash
from nightburst.real import DATA, LICENSE, ROOT, load_scene
from nightburst.sensor import offsets, pack, unpack
from nightburst.web import png
from refine import real as raw
from refine.real import _check, _mad, _num, _ratio, _read, _sha
from steady import phone as prior
from tools.verify_real import _provenance

DEFAULT = ROOT / "results/subpixel/phone"
PREVIOUS = prior.DEFAULT
CONFIG = ROOT / "configs/subpixel.json"
GEOMETRY = ROOT / "subpixel/geometry.py"
METHODS = ("E8G", "E8H")
FLOW_LIMIT = 1.0  # RAW pixels


def _project(pipe):
    from subpixel.geometry import project
    return project(pipe)


def _archive_matches(path, fields):
    """Read each lossless member once, without retaining another projection volume."""
    with np.load(path, allow_pickle=False) as saved:
        _check(sorted(saved.files) == sorted(fields), f"{path.name} members")
        for key, actual in fields.items():
            expected = saved[key]
            _check(expected.dtype == actual.dtype and np.array_equal(expected, actual),
                   f"{path.name} {key}")


def _inputs(spec, old, tau):
    sid = spec["id"]
    src = raw.REAL / sid
    files = {k: _sha(src / k) for k in ("metadata.json", "summary.json", "acquisition.npz",
                                        "projection.npz", "fusion.npz", "E7.png")}
    _check(all(old["source_files"][k] == digest for k, digest in files.items()), "source checksum")
    files["E8G.png"] = _sha(PREVIOUS / sid / "E8G.png")
    meta = _read(src / "metadata.json")
    _provenance(meta, _read(src / "summary.json"), spec, tau, source_hash(), raw.fingerprint())
    cap = load_scene(spec)
    _check(cap.ref == meta["ref"] and cap.cfa == meta["cfa"]
           and list(cap.origin) == meta["origin_row_col"] and list(cap.dn.shape) == meta["shape"]
           and all(np.array_equal(getattr(cap, k), meta[k]) for k in ("black", "white", "a", "b", "wb", "ccm")),
           "DNG reference or calibration")
    _check(hashlib.sha256(cap.dn.tobytes()).hexdigest() == meta["dn_sha256"], "decoded DN checksum")
    pipe = Pipeline(cap)
    values, variance, valid = pipe.inputs
    _archive_matches(src / "acquisition.npz", dict(dn=cap.dn, values=values, variance=variance,
                     valid=valid, saturated=pipe.saturated, gains=cap.gains))
    original = pipe.geometry("E7")
    _archive_matches(src / "projection.npz", original)
    for a in (*pipe.inputs, pipe.saturated, *original.values()):
        a.flags.writeable = False
    return meta, pipe, original, files


def _validate_projection(geom, pipe):
    ref = pipe.ref
    shape = pipe.inputs[0].shape
    for key in ("values", "variance", "valid", "saturated", "flow", "fb", "consistency"):
        a = geom[key]
        target = {"flow": (*shape[:-1], 2), "fb": shape[:-1],
                  "consistency": shape[:-1]}.get(key, shape)
        dtype = bool if key in ("valid", "saturated") else np.float32
        _check(a.shape == target and a.dtype == dtype and np.isfinite(a).all(), f"projection {key}")
    for key, data in zip(("values", "variance", "valid"), pipe.inputs, strict=True):
        _check(np.array_equal(geom[key][ref], data[ref]), f"reference {key}")
    _check(np.array_equal(geom["saturated"], pipe.saturated)
           and (geom["variance"][geom["valid"]] > 0).all()
           and (geom["fb"] >= 0).all() and not geom["flow"][ref].any() and not geom["fb"][ref].any()
           and (geom["consistency"][ref] == 1).all()
           and 0 <= geom["consistency"].min() <= geom["consistency"].max() <= 1,
           "projection validity or reference geometry")


def _solve(geom, pipe, tau):
    """Validate residuals and reconstruct from this method's own samples, not its peer's."""
    ref = pipe.ref
    _validate_projection(geom, pipe)
    digest = _projection_hash(geom)
    calc = prior._candidate(geom, ref, tau)
    _check(_projection_hash(geom) == digest, "fusion changed projection")
    z = calc["z"]
    v, var = geom["values"], geom["variance"]
    _check(z.shape == v.shape and z.dtype == np.float32 and np.isfinite(z).all(), "residual shape")
    for i, w in enumerate(calc["weights"]):
        active = geom["valid"][i] & ~geom["saturated"][ref]
        expected = np.abs(v[i].astype(float) - v[ref])/np.sqrt(var[i].astype(float) + var[ref] + 1e-12)
        _check(np.allclose(z[i], np.where(active, expected, 0.), rtol=1.e-6, atol=1.e-8),
               "projection-specific residual")
        _check(not w[geom["consistency"][i] <= 0].any(), "zero-confidence contribution")
    result = {k: calc[k] for k in export.FIELDS}
    error = raw._reconstruct(result, geom, ref)
    hashes = {k: hashlib.sha256(np.ascontiguousarray(a)).hexdigest() for k, a in result.items()}
    return result, z, digest, hashes, error


def _traces(method, points, meta, geom, result, z):
    phases = offsets(meta["cfa"], meta["origin_row_col"])
    ref = meta["ref"]
    probes, rows = {}, []
    for name, (x, y) in points.items():
        k = phases.index((y % 2, x % 2))
        ix = (y//2, x//2, k)
        site = (slice(None), *ix)
        cell = site[:-1]
        weights = result["weights"][site].tolist()
        p = dict(point=[x, y], channel=raw.CHANNELS[k], invalid=bool(result["invalid"][ix]),
                 values=geom["values"][site].tolist(), variance=geom["variance"][site].tolist(),
                 valid=geom["valid"][site].tolist(), z=z[site].tolist(), flow=geom["flow"][cell].tolist(),
                 fb=geom["fb"][cell].tolist(), consistency=geom["consistency"][cell].tolist(),
                 weights=weights, ref_weight=weights[ref], neff=float(result["neff"][ix]),
                 output=float(result["image"][ix]), fallback=bool(result["fallback"][ix]))
        probes[name] = p
        for i, weight in enumerate(weights):
            dx, dy = p["flow"][i]
            rows.append(dict(point=name, x=x, y=y, channel=p["channel"], method=method, frame=i,
                             reference=i == ref, valid=p["valid"][i], value=p["values"][i],
                             variance=p["variance"][i], dx=dx, dy=dy, fb=p["fb"][i],
                             consistency=p["consistency"][i], z=p["z"][i], weight=weight,
                             output=p["output"], neff=p["neff"], fallback=p["fallback"], invalid=p["invalid"]))
    return probes, rows


def _region(box, meta, reference, results, eligible):
    x, y, w, h = box
    mask = np.zeros(meta["shape"][1:], bool)
    mask[y:y+h, x:x+w] = True
    sites = pack(mask, meta["cfa"], meta["origin_row_col"])
    good = sites & ~results["E8G"]["invalid"]
    crop = np.s_[y//2:(y+h+1)//2, x//2:(x+w+1)//2]
    ok = good[crop]
    cells = ok.all(-1)
    wb = np.asarray(meta["wb"], np.float32)
    if wb.size == 3:
        wb = wb[[0, 1, 1, 2]]
    mad, chroma, stats = {}, {}, {}
    for m, image in {"E0": reference, **{k: r["image"] for k, r in results.items()}}.items():
        a = image[crop]
        mad[m] = [_mad(a[..., k], ok[..., k]) for k in range(4)]
        r, gr, gb, b = np.moveaxis(a * wb, -1, 0)
        green = (gr + gb)*.5
        chroma[m] = _num([_mad(r-green, cells), _mad(b-green, cells)])
    for name, result in results.items():
        subset = {k: result[k][sites] for k in ("invalid", "fallback", "neff")}
        subset["weights"] = result["weights"][:, sites]
        stats[name] = support._stats(subset, meta["ref"], eligible[name][sites])

    def relative(m, other):
        return _num([_ratio(a, b) for a, b in zip(mad[m], mad[other], strict=True)])

    return dict(box=box, samples=int(good.sum()), complete_cells=int(cells.sum()),
                mad_by_channel=mad, chroma_mad=chroma, mad_ratio={m: relative(m, "E0") for m in METHODS},
                e8h_over_e8g=relative("E8H", "E8G"),
                chroma_e8h_over_e8g=_ratio(chroma["E8H"], chroma["E8G"]), support=stats,
                ref_weight={m: q["ref_weight"] for m, q in stats.items()},
                fallback_rate={m: q["fallback_rate"] for m, q in stats.items()},
                eligible_ref_ge_95_rate={m: q["eligible_ref_ge_95_rate"] for m, q in stats.items()},
                neff={m: q["neff"][1] for m, q in stats.items()})


def _coverage(geom, result, ref):
    valid = ~result["invalid"]
    total = (len(geom["values"])-1)*int(valid.sum())
    projected = confident = 0
    for i, mask in enumerate(geom["valid"]):
        if i != ref:
            usable = mask & valid
            projected += int(usable.sum())
            confident += int((usable & (geom["consistency"][i, ..., None] > 0)).sum())
    return dict(aux_total=total, aux_valid=projected, aux_confident=confident)


def _rates(q):
    q["eligible_rate"] = _ratio(q["eligible_sites"], q["valid_sites"])
    q["aux_valid_rate"] = _ratio(q["aux_valid"], q["aux_total"])
    q["aux_confident_rate"] = _ratio(q["aux_confident"], q["aux_total"])
    q["clipped_sites"] = q["total_sites"] - q["valid_sites"]
    return q


def _pool(groups, *, coverage=True):
    if not groups:
        return {}
    pooled = {}
    for m in METHODS:
        q = support._support({k: sum(g[m][k] for g in groups) for k in support.COUNTERS})
        if coverage:
            q.update({k: sum(g[m][k] for g in groups) for k in ("aux_total", "aux_valid", "aux_confident")})
            _rates(q)
        pooled[m] = q
    return pooled


def _flow_change(geometries, ref):
    a, b = (geometries[m]["flow"] for m in METHODS)
    delta = np.linalg.norm(b-a, axis=-1)
    auxiliary = delta[np.arange(len(delta)) != ref]
    median, p90, p99 = np.percentile(auxiliary, [50, 90, 99]).tolist()
    stats = dict(median=median, p90=p90, p99=p99, max=float(auxiliary.max()),
                 samples=auxiliary.size, unit="RAW px")
    return stats, heat(auxiliary.max(axis=0), FLOW_LIMIT).repeat(2, axis=0).repeat(2, axis=1)


def _evidence(folder, previous, pipe, results, traces, flow, verify):
    def emit(name, data):
        path = export._target(folder, name)
        if verify:
            _check(path.read_bytes() == data, f"changed {name}")
        else:
            path.write_bytes(data)

    cap = pipe.capture
    rgb = {k: cap.render(r["image"]) for k, r in results.items()}
    for method in METHODS:
        name, data = method + ".png", png(rgb[method])
        if method == "E8G":
            _check(data == (previous / name).read_bytes(), "original E8G rendering")
        emit(name, data)
        rows = traces[method]
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        emit(method + ".csv", stream.getvalue().encode("utf-8-sig"))
    emit("delta.png", png(cv2.convertScaleAbs(cv2.absdiff(rgb["E8H"], rgb["E8G"]), alpha=8)))
    emit("flow.png", png(flow))
    emit("neff.png", png(heat(unpack(results["E8H"]["neff"], cap.cfa, cap.origin), pipe.n)))
    mask = unpack(results["E8H"]["fallback"], cap.cfa, cap.origin).astype(np.uint8)*255
    emit("fallback.png", png(np.repeat(mask[..., None], 3, axis=2)))


def _match_old(scene, old):
    for k in ("id", "ref", "roi", "frames", "points", "display_gain"):
        _check(scene[k] == old[k], f"archived {k}")
    for k in ("result_sha256", "spots"):
        _check(scene[k]["E8G"] == old[k]["E8G"], f"archived E8G {k}")
    compact._match(scene["metrics"]["E8G"], old["metrics"]["E8G"], "E8G metrics")
    for name, p in old["probes"].items():
        expected = {k: v for k, v in p.items() if k != "methods"}
        expected.update(p["methods"]["E8G"])
        _check(scene["probes"]["E8G"][name] == expected, f"archived E8G probe {name}")
    _check(scene["regions"].keys() == old["regions"].keys(), "region selection")
    for name, region in scene["regions"].items():
        previous = old["regions"][name]
        for k in ("box", "samples", "complete_cells"):
            _check(region[k] == previous[k], f"{name} {k}")
        for k in ("mad_by_channel", "chroma_mad", "mad_ratio", "support", "neff", "ref_weight",
                  "fallback_rate"):
            _check(region[k]["E8G"] == previous[k]["E8G"], f"{name} E8G {k}")
        # The archived shortcut ends at E8F. Its per-method support contains the E8G rate.
        _check(region["eligible_ref_ge_95_rate"]["E8G"] ==
               previous["support"]["E8G"]["eligible_ref_ge_95_rate"], f"{name} E8G reference rate")


def _pair(spec, old, tau):
    meta, pipe, original, files = _inputs(spec, old, tau)
    baseline_hash = _projection_hash(original)
    geometries = {"E8G": original, "E8H": _project(pipe)}
    _check(_projection_hash(original) == baseline_hash, "baseline geometry changed")
    layered = geometries["E8H"]["layered"]
    _check(layered.shape == (pipe.n,) and layered.dtype == bool and not layered[pipe.ref],
           "two-motion frame mask")
    results, projections, digests, errors, residuals = {}, {}, {}, {}, {}
    for method, geom in geometries.items():
        r, z, projections[method], digests[method], errors[method] = _solve(geom, pipe, tau)
        results[method] = dict(r, z=z)
        residuals[method] = hashlib.sha256(np.ascontiguousarray(z)).hexdigest()
    proof = dict(source_files=files, dn_sha256=meta["dn_sha256"], result_sha256=digests,
                 projection_sha256=projections, z_sha256=residuals, layered_frames=int(layered.sum()),
                 same_projection=all(np.array_equal(a, geometries["E8H"][k]) for k, a in original.items()),
                 max_reconstruction_error=max(errors.values()))
    return meta, pipe, geometries, results, proof


def solution(scene, spec):
    """Return (metadata, geometries, results) for a checked, interactive paired probe."""
    _check(scene["id"] == spec["id"], "scene selection")
    meta, _, geometries, results, proof = _pair(spec, scene, 1.)
    for key, value in proof.items():
        _check(value == scene[key], f"solution {key}")
    return meta, geometries, results


def _scene(out, spec, old, tau, verify):
    sid = spec["id"]
    folder = out / sid
    _check(folder.resolve().parent == out and not folder.is_symlink() and not folder.is_junction(),
           "unsafe scene output")
    meta, pipe, geometries, results, proof = _pair(spec, old, tau)
    ref = pipe.ref
    points = dict(spec["points"])
    if sid in raw.PROBES:
        points["posthoc"] = raw.PROBES[sid]["point"]
    boxes = {"flat": spec["flat"]} if spec["flat"] is not None else {}
    if sid == raw.PERSON_ID:
        boxes.update(shoe=raw.PROBES[sid]["box"], pants=[424, 310, 42, 60])
    eligible, metrics, spots, probes, traces = {}, {}, {}, {}, {}
    for method, geom in geometries.items():
        r = results[method]
        eligible[method] = support._eligible(geom, ref)
        p = prior._spots(r["image"], r["invalid"], meta["wb"])
        spots[method] = p
        metrics[method] = _rates(dict(support._stats(r, ref, eligible[method]),
                                      spot_rate=p["spot_rate"], spot_count=p["spot_count"],
                                      **_coverage(geom, r, ref)))
        probes[method], traces[method] = _traces(method, points, meta, geom, r, r["z"])
    regions = {k: _region(box, meta, pipe.inputs[0][ref], results, eligible) for k, box in boxes.items()}
    g, h = (eligible[m] for m in METHODS)
    change = dict(shared=int((g & h).sum()), gained=int((h & ~g).sum()), lost=int((g & ~h).sum()))
    flow_delta, flow_image = _flow_change(geometries, ref)
    scene = dict(id=sid, title=spec["title"], category=spec["category"], frames=pipe.n,
                 ref=ref, roi=spec["roi"], display_gain=spec["display_gain"], points=points,
                 metrics=metrics, spots=spots, regions=regions, probes=probes, flow_delta=flow_delta,
                 eligibility_change=change, trace_rows=sum(map(len, traces.values())), **proof)
    _match_old(scene, old)
    if not verify:
        folder.mkdir(exist_ok=True)
    _evidence(folder, PREVIOUS / sid, pipe, results, traces, flow_image, verify)
    return scene


def _sources():
    return dict(prior._sources(), steady_summary_sha256=_sha(PREVIOUS / "summary.json"),
                geometry_sha256=_sha(GEOMETRY), subpixel_config_sha256=_sha(CONFIG))


def _process(out, *, verify):
    out = Path(out).resolve()
    sources = (DATA, raw.REAL, export.PREVIOUS, support.PREVIOUS, compact.PREVIOUS,
               prior.PREVIOUS, PREVIOUS, compact.MODEL.parent, CONFIG.parent, GEOMETRY.parent)
    _check(out.is_relative_to(ROOT) and out != ROOT and all(
        not out.is_relative_to(path.resolve()) and not path.resolve().is_relative_to(out)
        for path in sources), "select a separate output directory")
    cfg, experiment = raw.frozen_config(), _read(CONFIG)
    old, hashes = _read(PREVIOUS / "summary.json"), _sources()
    compact._match(old, prior._sources(), "frozen E8G sources")
    _check(experiment["tau"] == old["tau"] == cfg["tau"] == 1.
           and set(METHODS) <= set(experiment["methods"]) and old["spot_rule"] == prior.SPOT_RULE
           and [s["id"] for s in cfg["scenes"]] == [s["id"] for s in old["scenes"]],
           "archive order or evaluation protocol")
    if not verify:
        out.mkdir(parents=True, exist_ok=True)
    path = export._target(out, "summary.json")
    saved = _read(path) if verify else None
    if verify:
        compact._match(saved, hashes, "source digests")
    scenes = []
    for spec, record in zip(cfg["scenes"], old["scenes"], strict=True):
        scenes.append(_scene(out, spec, record, cfg["tau"], verify))
        print(f"{'verified' if verify else 'exported'} {spec['id']}", flush=True)
    flat = [s for s in scenes if "flat" in s["regions"]]
    short = [s for s in scenes if s["frames"] == 3]
    summary = dict(scenes=scenes, frames=sum(s["frames"] for s in scenes), tau=cfg["tau"],
                   trace_rows=sum(s["trace_rows"] for s in scenes), spot_rule=old["spot_rule"],
                   spots={m: prior._pool_spots(scenes, m) for m in METHODS},
                   support=_pool([s["metrics"] for s in scenes]),
                   flat_support=_pool([s["regions"]["flat"]["support"] for s in flat], coverage=False),
                   short_support=_pool([s["metrics"] for s in short]),
                   other_support=_pool([s["metrics"] for s in scenes if s["frames"] != 3]),
                   flat_scene_ids=[s["id"] for s in flat], short_scene_ids=[s["id"] for s in short],
                   eligibility_change={k: sum(s["eligibility_change"][k] for s in scenes)
                                       for k in ("shared", "gained", "lost")},
                   layered_frames=sum(s["layered_frames"] for s in scenes),
                   flow_limit_px=FLOW_LIMIT, license_url=LICENSE,
                   max_reconstruction_error=max(s["max_reconstruction_error"] for s in scenes), **hashes)
    for key in ("support", "flat_support", "short_support", "other_support", "spots"):
        if old[key]:
            compact._match(summary[key]["E8G"], old[key]["E8G"], key)
    _check(summary["frames"] == old["frames"]
           and summary["trace_rows"] * len(prior.METHODS) == old["trace_rows"] * len(METHODS),
           "archive totals")
    _check(_sources() == hashes, "sources changed during replay")
    if verify:
        _check(summary == saved, "phone summary or digest")
    else:
        write_json(path, summary)
    return summary


def run(out: Path = DEFAULT):
    """Read DNGs and generate the paired evidence without changing older stages."""
    return _process(out, verify=False)


def verify(out: Path = DEFAULT):
    """Read DNGs again and compare projections, linear results, renderings, and traces."""
    return _process(out, verify=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", default=DEFAULT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    (verify if args.verify else run)(args.out)
