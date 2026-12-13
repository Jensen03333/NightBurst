"""Re-decode phone DNGs, preserve E8H evidence and isolate local motion changes."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
from pathlib import Path

import cv2
import numpy as np

from compact import phone as compact
from contour.phone import _target
from contour.speed import _projection_hash
from learn import phone as support
from nightburst.experiment import write_json
from nightburst.export import heat
from nightburst.real import DATA, LICENSE, ROOT
from nightburst.sensor import offsets, unpack
from nightburst.web import png
from refine import real as raw
from refine.real import _check, _ratio, _read, _sha
from steady import phone as steady
from subpixel import phone as prior
from subpixel.phone import _traces

PREVIOUS = prior.DEFAULT
DEFAULT = ROOT/"results/boundary/phone"
CONFIG = ROOT/"configs/boundary.json"
GEOMETRY = ROOT/"boundary/geometry.py"
METHODS = ("E8H", "E9")
FLOW_LIMIT = prior.FLOW_LIMIT
CHANGE_THRESHOLD = .5  # displacement difference in full-resolution RAW pixels


def _project(pipe):
    from .geometry import project
    return project(pipe)


def _sources():
    hashes = prior._sources()
    hashes["subpixel_geometry_sha256"] = hashes.pop("geometry_sha256")
    return dict(hashes, geometry_sha256=_sha(GEOMETRY), boundary_config_sha256=_sha(CONFIG),
                subpixel_summary_sha256=_sha(PREVIOUS/"summary.json"),
                subpixel_phone_sha256=_sha(Path(prior.__file__)), phone_module_sha256=_sha(Path(__file__)))


def _pair(spec, old, tau):
    """The frozen stage-eight decoder validates provenance and the original E7 projection."""
    meta, pipe, base, files = prior._inputs(spec, old, tau)
    compact._match(old["source_files"], files, "previous input files")
    before = _projection_hash(base)
    original = prior._project(pipe)
    for a in original.values():
        a.flags.writeable = False
    geometries = {"E8H": original, "E9": _project(pipe)}
    _check(_projection_hash(base) == before, "modified E7 projection")
    results, projections, digests, residuals, errors = {}, {}, {}, {}, {}
    for m, geom in geometries.items():
        flags = geom["layered"]
        _check(flags.shape == (pipe.n,) and flags.dtype == bool and not flags[pipe.ref],
               f"{m} layered flags")
        r, z, projections[m], digests[m], errors[m] = prior._solve(geom, pipe, tau)
        results[m] = dict(r, z=z)
        residuals[m] = hashlib.sha256(np.ascontiguousarray(z)).hexdigest()
    local, layered = (geometries["E9"][k] for k in ("local", "layered"))
    _check(local.shape == (pipe.n,) and local.dtype == bool and not local[pipe.ref]
           and not (local & ~layered).any(), "invalid local flags")
    discrete = geometries["E9"]["discrete"]
    _check(discrete.shape == original["flow"].shape[:-1] and discrete.dtype == bool
           and not discrete[pipe.ref].any(), "invalid discrete mask")
    for i in np.flatnonzero(local):
        keep = ~discrete[i]
        for key in ("values", "variance", "valid", "flow", "fb", "consistency"):
            _check(np.array_equal(original[key][i][keep], geometries["E9"][key][i][keep]),
                   "unselected local cells changed "+key)
    for name, values in (("projection_sha256", projections), ("result_sha256", digests),
                         ("z_sha256", residuals)):
        _check(values["E8H"] == old[name]["E8H"], "archived E8H "+name)
    old_png = png(pipe.capture.render(results["E8H"]["image"]))
    _check(old_png == (PREVIOUS/spec["id"]/"E8H.png").read_bytes(), "archived E8H PNG")
    files["E8H.png"] = hashlib.sha256(old_png).hexdigest()
    proof = dict(source_files=files, dn_sha256=meta["dn_sha256"], result_sha256=digests,
                 projection_sha256=projections, z_sha256=residuals,
                 local_frames=int(local.sum()), layered_frames=int(layered.sum()),
                 e8h_layered_frames=int(original["layered"].sum()),
                 same_projection=all(np.array_equal(a, geometries["E9"][k])
                                     for k, a in original.items() if k != "layered"),
                 max_reconstruction_error=max(errors.values()))
    return meta, pipe, geometries, results, proof


def solution(scene, spec):
    """Replay the two checked paths before exposing their individual arrays to the viewer."""
    _check(scene["id"] == spec["id"], "scene selection")
    meta, _, gs, results, proof = _pair(spec, scene, 1.)
    for key, value in proof.items():
        _check(value == scene[key], "solution "+key)
    return meta, gs, results


def _positions(values):
    """Adapt the two roles expected by the archived stage-eight region and pooling code."""
    return {role: values[m] for role, m in zip(prior.METHODS, METHODS, strict=True)}


def _region(box, meta, reference, results, eligible):
    a = prior._region(box, meta, reference, _positions(results), _positions(eligible))
    roles = dict(zip(prior.METHODS, METHODS, strict=True))
    row = {}
    for key, value in a.items():
        if isinstance(value, dict):
            value = {roles.get(k, k): v for k, v in value.items()}
        row[key.replace("e8h_over_e8g", "e9_over_e8h")] = value
    return row


def _pool(groups, *, coverage=True):
    values = prior._pool([_positions(g) for g in groups], coverage=coverage)
    return {m: values[role] for role, m in zip(prior.METHODS, METHODS, strict=True)} if values else {}


def _distribution(delta):
    median, p90, p99 = np.percentile(delta, [50, 90, 99]).tolist()
    count = int(np.count_nonzero(delta >= CHANGE_THRESHOLD))
    return dict(median=median, p90=p90, p99=p99, max=float(delta.max()),
                changed_cells=count, changed_rate=_ratio(count, delta.size))


def _changes(gs, meta, files):
    """Measure all auxiliary guide cells, with no validity- or weight-based selection."""
    old, new = (gs[m] for m in METHODS)
    ref = meta["ref"]
    sy, sx = offsets(meta["cfa"], meta["origin_row_col"])[1]
    delta = np.linalg.norm(new["flow"]-old["flow"], axis=-1)
    _check(0 <= ref < len(files) == len(delta) and len(files) > 1
           and np.isfinite(delta).all() and not delta[ref].any(), "motion change domain")
    rows = []
    for i, d in enumerate(delta):
        if i == ref:
            continue
        y, x = np.unravel_index(d.argmax(), d.shape)
        stats = _distribution(d)
        rows.append(dict(frame=i, file=files[i], e8h_layered=bool(old["layered"][i]),
                         layered=bool(new["layered"][i]), local=bool(new["local"][i]),
                         cells=d.size, discrete_cells=int(new["discrete"][i].sum()),
                         **stats, peak_x=2*int(x)+sx if stats["max"] else None,
                         peak_y=2*int(y)+sy if stats["max"] else None))
    peak = max(rows, key=lambda r: r["max"])
    aux = delta[np.arange(len(delta)) != ref]
    movement = dict(_distribution(aux), samples=aux.size, unit="RAW px",
                    peak_frame=peak["frame"] if peak["max"] else None,
                    peak_point=[peak["peak_x"], peak["peak_y"]] if peak["max"] else None)
    _check(movement["changed_cells"] == sum(r["changed_cells"] for r in rows), "flow sum")
    image = heat(aux.max(axis=0), FLOW_LIMIT).repeat(2, axis=0).repeat(2, axis=1)
    return movement, rows, image


def _csv(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


def _evidence(folder, pipe, results, traces, flow, changes, verify):
    def emit(name, data):
        path = _target(folder, name)
        if verify:
            _check(path.read_bytes() == data, "changed "+name)
        else:
            path.write_bytes(data)

    cap = pipe.capture
    rgb = {m: cap.render(r["image"]) for m, r in results.items()}
    for m in METHODS:
        emit(m+".png", png(rgb[m]))
        emit(m+".csv", _csv(traces[m]))
    emit("frames.csv", _csv(changes))
    emit("flow.png", png(flow))
    emit("delta.png", png(cv2.convertScaleAbs(cv2.absdiff(rgb["E9"], rgb["E8H"]), alpha=8)))
    emit("neff.png", png(heat(unpack(results["E9"]["neff"], cap.cfa, cap.origin), pipe.n)))
    mask = unpack(results["E9"]["fallback"], cap.cfa, cap.origin).astype(np.uint8)*255
    emit("fallback.png", png(np.repeat(mask[..., None], 3, axis=2)))


def _match_old(scene, old):
    """Preserve the old observation set, including previously identified problem areas."""
    for key in ("id", "title", "category", "frames", "ref", "roi", "display_gain", "dn_sha256"):
        _check(scene[key] == old[key], "archived "+key)
    _check(scene["e8h_layered_frames"] == old["layered_frames"], "archived layer count")
    compact._match(scene["points"], old["points"], "saved points")
    compact._match(scene["probes"]["E8H"], old["probes"]["E8H"], "saved E8H probes")
    for key in ("spots", "metrics"):
        _check(scene[key]["E8H"] == old[key]["E8H"], "archived E8H "+key)
    _check(scene["regions"].keys() == old["regions"].keys(), "region selection")
    for name, region in scene["regions"].items():
        saved = old["regions"][name]
        for k in ("box", "samples", "complete_cells"):
            _check(region[k] == saved[k], f"{name} {k}")
        for k, v in region.items():
            if isinstance(v, dict):
                for m in ("E0", "E8H"):
                    if m in v:
                        _check(v[m] == saved[k][m], f"{name} {m} {k}")


def _scene(out, spec, old, tau, verify):
    sid = spec["id"]
    folder = out/sid
    _check(folder.resolve().parent == out and not folder.is_symlink() and not folder.is_junction(),
           "unsafe scene output")
    meta, pipe, gs, results, proof = _pair(spec, old, tau)
    ref = pipe.ref
    movement, changes, image = _changes(gs, meta, spec["files"])
    points = dict(spec["points"])
    if sid in raw.PROBES:
        points["posthoc"] = raw.PROBES[sid]["point"]
    _check(points == old["points"], "archived point selection")
    if movement["peak_point"] is not None:
        points["flow_peak"] = movement["peak_point"]
    boxes = {"flat": spec["flat"]} if spec["flat"] is not None else {}
    if sid == raw.PERSON_ID:
        boxes.update(shoe=raw.PROBES[sid]["box"], pants=[424, 310, 42, 60])
    eligible, metrics, spots, probes, traces = {}, {}, {}, {}, {}
    for m, geom in gs.items():
        r = results[m]
        eligible[m] = support._eligible(geom, ref)
        p = steady._spots(r["image"], r["invalid"], meta["wb"])
        spots[m] = p
        metrics[m] = prior._rates(dict(support._stats(r, ref, eligible[m]),
                                       spot_rate=p["spot_rate"], spot_count=p["spot_count"],
                                       **prior._coverage(geom, r, ref)))
        probes[m], traces[m] = _traces(m, points, meta, geom, r, r["z"])
    regions = {k: _region(box, meta, pipe.inputs[0][ref], results, eligible) for k, box in boxes.items()}
    g, h = (eligible[m] for m in METHODS)
    change = dict(shared=int((g & h).sum()), gained=int((h & ~g).sum()), lost=int((g & ~h).sum()))
    scene = dict(id=sid, title=spec["title"], category=spec["category"], frames=pipe.n,
                 ref=ref, roi=spec["roi"], display_gain=spec["display_gain"], points=points,
                 metrics=metrics, spots=spots, regions=regions, probes=probes, flow_delta=movement,
                 frame_changes=changes, eligibility_change=change,
                 trace_rows=sum(map(len, traces.values())), **proof)
    _match_old(scene, old)
    if not verify:
        folder.mkdir(exist_ok=True)
    _evidence(folder, pipe, results, traces, image, changes, verify)
    return scene


def _summary(scenes, old, hashes):
    flat = [s for s in scenes if "flat" in s["regions"]]
    short = [s for s in scenes if s["frames"] == 3]
    changed = sum(s["flow_delta"]["changed_cells"] for s in scenes)
    samples = sum(s["flow_delta"]["samples"] for s in scenes)
    summary = dict(scenes=scenes, frames=sum(s["frames"] for s in scenes), tau=old["tau"],
                   trace_rows=sum(s["trace_rows"] for s in scenes), spot_rule=old["spot_rule"],
                   spots={m: steady._pool_spots(scenes, m) for m in METHODS},
                   support=_pool([s["metrics"] for s in scenes]),
                   flat_support=_pool([s["regions"]["flat"]["support"] for s in flat], coverage=False),
                   short_support=_pool([s["metrics"] for s in short]),
                   other_support=_pool([s["metrics"] for s in scenes if s["frames"] != 3]),
                   flat_scene_ids=[s["id"] for s in flat], short_scene_ids=[s["id"] for s in short],
                   eligibility_change={k: sum(s["eligibility_change"][k] for s in scenes)
                                       for k in ("shared", "gained", "lost")},
                   layered_frames=sum(s["layered_frames"] for s in scenes),
                   e8h_layered_frames=sum(s["e8h_layered_frames"] for s in scenes),
                   local_frames=sum(s["local_frames"] for s in scenes),
                   auxiliary_frames=sum(len(s["frame_changes"]) for s in scenes),
                   changed_cells=changed, changed_rate=_ratio(changed, samples), flow_samples=samples,
                   flow_limit_px=FLOW_LIMIT, change_threshold_px=CHANGE_THRESHOLD, license_url=LICENSE,
                   max_reconstruction_error=max(s["max_reconstruction_error"] for s in scenes), **hashes)
    for key in ("support", "flat_support", "short_support", "other_support", "spots"):
        _check(summary[key].get("E8H") == old[key].get("E8H"), "archived E8H "+key)
    extra = sum(s["frames"]*len(METHODS) for s in scenes if "flow_peak" in s["points"])
    _check(summary["frames"] == old["frames"]
           and summary["auxiliary_frames"] == old["frames"]-len(scenes)
           and summary["trace_rows"] == old["trace_rows"]+extra
           and summary["e8h_layered_frames"] == old["layered_frames"], "archive totals")
    return summary


def _process(out, *, verify):
    out = Path(out).resolve()
    sources = (DATA, raw.REAL, prior.export.PREVIOUS, support.PREVIOUS, compact.PREVIOUS,
               steady.PREVIOUS, prior.PREVIOUS, PREVIOUS, compact.MODEL.parent, CONFIG.parent,
               prior.GEOMETRY.parent, GEOMETRY.parent)
    _check(out.is_relative_to(ROOT) and out != ROOT and all(
        not out.is_relative_to(p.resolve()) and not p.resolve().is_relative_to(out)
        for p in sources), "select a separate output directory")
    cfg, experiment = raw.frozen_config(), _read(CONFIG)
    old, hashes = _read(PREVIOUS/"summary.json"), _sources()
    compact._match(old, prior._sources(), "frozen E8H sources")
    _check(experiment["tau"] == old["tau"] == cfg["tau"] == 1.
           and set(METHODS) <= set(experiment["methods"]) and old["spot_rule"] == steady.SPOT_RULE
           and [s["id"] for s in cfg["scenes"]] == [s["id"] for s in old["scenes"]],
           "archive order or evaluation protocol")
    if not verify:
        out.mkdir(parents=True, exist_ok=True)
    path = _target(out, "summary.json")
    saved = _read(path) if verify else None
    if verify:
        compact._match(saved, hashes, "source digests")
    scenes = []
    for spec, record in zip(cfg["scenes"], old["scenes"], strict=True):
        scenes.append(_scene(out, spec, record, cfg["tau"], verify))
        print(f"{'verified' if verify else 'exported'} {spec['id']}", flush=True)
    summary = _summary(scenes, old, hashes)
    _check(_sources() == hashes, "sources changed during replay")
    if verify:
        _check(summary == saved, "phone summary or digest")
    else:
        write_json(path, summary)
    return summary


def run(out: Path = DEFAULT):
    return _process(out, verify=False)


def verify(out: Path = DEFAULT):
    return _process(out, verify=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", default=DEFAULT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    (verify if args.verify else run)(args.out)
