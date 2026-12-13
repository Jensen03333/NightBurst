"""Single-process timing from nine source DNG files through PNG encoding for E8H/E9."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from contour import speed as timing
from contour.phone import _target
from contour.speed import _check
from nightburst.experiment import write_csv, write_json
from nightburst.pipeline import Pipeline
from nightburst.real import ROOT, frozen_config, load_scene
from nightburst.web import png
from refine.real import PERSON_ID, _read, _sha
from steady import fusion
from subpixel import geometry as baseline
from subpixel.speed import FIELDS, STAGES, _digest, _schedule
from . import geometry, phone

DEFAULT = ROOT / "results/boundary/speed"
PHONE = ROOT / "results/boundary/phone"
CONFIG = ROOT / "configs/boundary.json"
METHODS = ("E8H", "E9")
IDENTITIES = ("model_sha256", "geometry_sha256", "subpixel_geometry_sha256", "steady_fusion_sha256")


def _sources():
    files = ("compact/fusion.py", "contour/fusion.py", "contour/speed.py",
             "subpixel/phone.py", "subpixel/speed.py", "boundary/phone.py", "boundary/speed.py")
    return {**phone._sources(), **{k:_sha(ROOT/k) for k in files},
            "phone/summary.json":_sha(PHONE/"summary.json")}


def _reference():
    """Read the checked replay, without decoding a DNG or dispatching either algorithm."""
    cfg, original = _read(CONFIG), frozen_config()
    protocol, spec = cfg["timing"], original["scenes"][0]
    archive = _read(PHONE/"summary.json")
    scene = archive["scenes"][0]
    _check(protocol == dict(warmup=1, full_rounds=3, methods=list(METHODS))
           and cfg["tau"] == original["tau"] == archive["tau"] == 1., "timing protocol")
    _check(spec["id"] == scene["id"] == PERSON_ID and scene["roi"] == spec["roi"]
           and scene["roi"][2:] == [768,512] and len(spec["files"]) == scene["frames"] == 9
           and spec["files"].index(spec["reference_file"]) == scene["ref"] == 4
           and spec["display_gain"] == scene["display_gain"], "frozen burst or crop")
    sources = _sources()
    for key, value in sources.items():
        if key.endswith("_sha256"):
            _check(archive.get(key) == value, f"phone archive {key}")
    identity = {key:sources[key] for key in IDENTITIES}
    description = dict(name=spec["id"], title=spec["title"], roi=spec["roi"], width=768, height=512,
                       frames=scene["frames"], ref=scene["ref"], dn_sha256=scene["dn_sha256"],
                       tau=cfg["tau"], local_frames=scene["local_frames"],
                       layered_frames=scene["layered_frames"], **identity)
    pngs, proofs = {}, {}
    for method in METHODS:
        pngs[method] = (PHONE/spec["id"]/(method+".png")).read_bytes()
        proofs[method] = dict(projection_sha256=scene["projection_sha256"][method],
                              z_sha256=scene["z_sha256"][method],
                              png_sha256=hashlib.sha256(pngs[method]).hexdigest(),
                              **{k+"_sha256":scene["result_sha256"][method][k] for k in FIELDS})
    return protocol, spec, description, sources, pngs, proofs


def _trial(reference, r, position, method):
    _, spec, desc, sources, pngs, proofs = reference
    t0 = perf_counter_ns()
    cap = load_scene(spec)
    t1 = perf_counter_ns()
    pipe = Pipeline(cap)
    _ = pipe.inputs, pipe.saturated
    t2 = perf_counter_ns()
    geom = (baseline if method == "E8H" else geometry).project(pipe)
    t3 = perf_counter_ns()
    result = fusion.fuse(geom, cap.ref, tau=1.)
    t4 = perf_counter_ns()
    rgb = cap.render(result["image"])
    t5 = perf_counter_ns()
    encoded = png(rgb)
    t6 = perf_counter_ns()

    # Every rehearsal and recorded pass must reproduce the phone evidence independently.
    n,h,w = desc["frames"],desc["height"],desc["width"]
    _check(cap.ref == desc["ref"] and cap.dn.shape == (n,h,w)
           and cap.metadata["display_roi"] == spec["roi"] and cap.metadata["burst_folder"] == spec["id"]
           and _digest(cap.dn) == desc["dn_sha256"], "decoded DN or crop")
    if method == "E9":
        _check(int(geom["local"].sum()) == desc["local_frames"]
               and int(geom["layered"].sum()) == desc["layered_frames"], "motion counters")
    timing._validate(result, (n,h//2,w//2,4))
    _check(rgb.shape == (h,w,3) and rgb.dtype == np.uint8 and encoded == pngs[method],
           f"{method}.png byte comparison")
    actual = dict(projection_sha256=timing._projection_hash(geom), z_sha256=_digest(result["z"]),
                  png_sha256=hashlib.sha256(encoded).hexdigest(),
                  **{k+"_sha256":_digest(result[k]) for k in FIELDS})
    for key, value in actual.items():
        _check(value == proofs[method][key], f"{method} {key}")
    return dict(name=spec["id"], round=r, position=position, method=method,
                decode_ns=t1-t0, calibration_ns=t2-t1, local_ns=t3-t2, fusion_ns=t4-t3,
                isp_ns=t5-t4, png_ns=t6-t5, total_ns=t6-t0, dn_sha256=desc["dn_sha256"],
                **actual, **{key:sources[key] for key in IDENTITIES})


def _summary(out, hardware, reference):
    protocol, _, desc, sources, _, proofs = reference
    _check(hardware["threads"] == hardware["processes"] == 1 and hardware["opencl"] is False
           and hardware["peak_wset_mib"] > 0
           and all(hardware[k] for k in ("cpu","python","numpy","opencv")), "timing environment")
    path = out/"full.csv"
    rows = timing._read(path)
    plan = [trial for trial in _schedule(protocol) if trial[0] > 0]
    _check(len(rows) == len(plan), "trial count")
    samples = {m:{k:[] for k in STAGES} for m in METHODS}
    for row,(r,pos,method) in zip(rows,plan,strict=True):
        _check((row["name"],row["round"],row["position"],row["method"]) ==
               (desc["name"],str(r),str(pos),method), "burst or rotation")
        _check(all(row[k] == desc[k] for k in (*IDENTITIES,"dn_sha256"))
               and all(row[k] == v for k,v in proofs[method].items()), "trial digest")
        times = samples[method]
        for stage in STAGES:
            times[stage].append(timing._duration(row,stage+"_ns"))
        _check(sum(times[k][-1] for k in STAGES[:-1]) == times["total"][-1], "stage sum")
    methods = {}
    for method, times in samples.items():
        stats = {k:timing._stats(ns) for k,ns in times.items()}
        methods[method] = dict(proofs[method], median_ms={k:v["median_ms"] for k,v in stats.items()},
                               p90_ms={k:v["p90_ms"] for k,v in stats.items()})
    ratio = methods["E9"]["median_ms"]["total"]/methods["E8H"]["median_ms"]["total"]
    return dict(desc, schema=1, hardware=hardware, warmup=protocol["warmup"],
                rounds=protocol["full_rounds"], methods=methods, e9_over_e8h=ratio,
                sources_sha256=sources, csv_sha256={path.name:_sha(path)})


def run(out: Path = DEFAULT) -> dict:
    """Measure both paths in alternating order. Never reuse a capture or a Pipeline."""
    out = Path(out).resolve()
    _check(out.is_relative_to(ROOT) and out != ROOT and all(
        not out.is_relative_to(p.resolve()) and not p.resolve().is_relative_to(out)
        for p in (PHONE, phone.PREVIOUS, CONFIG.parent, phone.GEOMETRY.parent, phone.DATA)),
        "select a separate timing directory")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    reference = _reference()
    rows = []
    for r,pos,method in _schedule(reference[0]):
        record = _trial(reference,r,pos,method)
        if r > 0:
            rows.append(record)
    _check(_sources() == reference[3], "sources changed during measurement")
    for method, expected in reference[4].items():
        _check((PHONE/reference[2]["name"]/(method+".png")).read_bytes() == expected,
               "archived PNG changed during measurement")
    out.mkdir(parents=True,exist_ok=True)
    write_csv(_target(out, "full.csv"),rows)
    summary = _summary(out,timing._environment(),reference)
    write_json(_target(out, "summary.json"),summary)
    return summary


def verify(out: Path = DEFAULT) -> dict:
    """Validate current inputs, digests and every integer sample without rerunning timing."""
    out = Path(out)
    saved = _read(out/"summary.json")
    expected = _summary(out,saved["hardware"],_reference())
    _check(saved == expected, "summary, source or CSV digest")
    return expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=DEFAULT)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    summary = (verify if args.verify else run)(args.out)
    for method, stats in summary["methods"].items():
        print(f"{method} DNG to PNG median {stats['median_ms']['total']:.3f} ms")
    print(f"E9/E8H {summary['e9_over_e8h']:.3f}x")
