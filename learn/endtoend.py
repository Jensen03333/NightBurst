"""Measure three complete first-burst DNG-to-RGB passes with the frozen E8 model."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from contour import speed as timing
from nightburst.experiment import write_csv, write_json
from nightburst.pipeline import Pipeline
from nightburst.real import ROOT, fingerprint, frozen_config, load_scene
from nightburst.web import png
from refine.real import PERSON_ID, _sha
from . import fusion, speed

DEFAULT = ROOT / "results/learn/endtoend"
PHONE = ROOT / "results/learn/phone"
STAGES = ("decode", "calibration", "local", "fusion_E8", "isp", "total")
DIGESTS = ("model_sha256", "projection_sha256", "image_sha256", "png_sha256")
ROUNDS = 3


def _reference():
    """Pin the same ROI, model, registered input and E8 artifacts as the independent replay."""
    cfg = frozen_config()
    spec = cfg["scenes"][0]
    bench = speed.verify()
    real = bench["scenes"][-1]
    report = json.loads((PHONE / "summary.json").read_text(encoding="utf8"))
    scene = report["scenes"][0]
    model_hash = _sha(fusion.MODEL)
    timing._check(model_hash == bench["model_sha256"] == report["model_sha256"]
                  and cfg["tau"] == bench["tau"] == report["tau"] == 1., "model or tau")
    timing._check(spec["id"] == PERSON_ID == real["name"] == scene["id"]
                  and real["kind"] == "real" and scene["roi"] == spec["roi"]
                  and [real["width"],real["height"]] == spec["roi"][2:] == [768,512]
                  and len(spec["files"]) == real["frames"] == scene["frames"] == 9
                  and spec["files"].index(spec["reference_file"]) == real["ref"] == scene["ref"] == 4,
                  "E8 burst, crop or reference")
    sources = bench["sources_sha256"]
    timing._check(report["config_sha256"] == fingerprint()
                  and report["source_sha256"] == sources["nightburst"]
                  and report["learn_config_sha256"] == sources["configs/learn.json"]
                  and scene["source_files"]["projection.npz"] == sources["real_projection"],
                  "phone archive and speed benchmark disagree")
    expected = (PHONE / spec["id"] / "E8.png").read_bytes()
    record = dict(name=spec["id"], title=spec["title"], width=real["width"], height=real["height"],
                  frames=real["frames"], ref=real["ref"], roi=spec["roi"], tau=cfg["tau"],
                  model_sha256=model_hash, projection_sha256=real["projection_sha256"],
                  image_sha256=scene["result_sha256"]["E8"]["image"],
                  png_sha256=hashlib.sha256(expected).hexdigest(),
                  sources_sha256={"learn/endtoend.py": _sha(Path(__file__)),
                                  "speed/summary.json": _sha(speed.DEFAULT / "summary.json"),
                                  "phone/summary.json": _sha(PHONE / "summary.json"),
                                  "projection.npz": sources["real_projection"]})
    return spec, record, expected


def _trial(spec, record, expected, r):
    # Contiguous wall-clock intervals. No array hashing, PNG encoding or logging inside.
    start = perf_counter_ns()
    cap = load_scene(spec)
    decoded = perf_counter_ns()
    pipe = Pipeline(cap)
    _ = pipe.inputs, pipe.saturated
    calibrated = perf_counter_ns()
    geom = pipe.geometry("E7")
    registered = perf_counter_ns()
    result = fusion.fuse(geom, cap.ref, tau=1.)
    fused = perf_counter_ns()
    rgb = cap.render(result["image"])
    rendered = perf_counter_ns()

    h,w = record["height"],record["width"]
    timing._check(cap.ref == record["ref"] and cap.dn.shape == (record["frames"],h,w)
                  and cap.metadata["display_roi"] == record["roi"]
                  and cap.metadata["burst_folder"] == record["name"], "decoded burst or ROI")
    timing._validate(result, (record["frames"],h//2,w//2,4))
    timing._check(rgb.shape == (h,w,3) and rgb.dtype == np.uint8, "RGB shape or type")
    projection = timing._projection_hash(geom)
    linear = hashlib.sha256(np.ascontiguousarray(result["image"])).hexdigest()
    timing._check(projection == record["projection_sha256"], "DNG projection hash")
    timing._check(linear == record["image_sha256"], "linear E8 image hash")
    encoded = png(rgb)
    timing._check(encoded == expected, "E8.png byte comparison")
    model = _sha(fusion.MODEL)
    timing._check(model == record["model_sha256"], "model changed during measurement")
    return dict(name=record["name"], round=r, decode_ns=decoded-start,
                calibration_ns=calibrated-decoded, local_ns=registered-calibrated,
                fusion_E8_ns=fused-registered, isp_ns=rendered-fused, total_ns=rendered-start,
                model_sha256=model, projection_sha256=projection, image_sha256=linear,
                png_sha256=hashlib.sha256(encoded).hexdigest())


def _summary(out, record, hardware):
    timing._check(hardware["threads"] == hardware["processes"] == 1 and hardware["opencl"] is False
                  and hardware["peak_wset_mib"] > 0
                  and all(hardware[k] for k in ("cpu","python","numpy","opencv")), "hardware")
    path = out / "full.csv"
    rows = timing._read(path)
    timing._check(len(rows) == ROUNDS, "DNG trial count")
    times = {key: [] for key in STAGES}
    for r, row in enumerate(rows, 1):
        timing._check(row["name"] == record["name"] and row["round"] == str(r), "burst or order")
        timing._check(all(row[key] == record[key] for key in DIGESTS), "trial digest")
        for key in STAGES:
            times[key].append(timing._duration(row,key + "_ns"))
        timing._check(sum(times[k][-1] for k in STAGES[:-1]) == times["total"][-1], "stage sum")
    stats = {stage:timing._stats(ns) for stage,ns in times.items()}
    return dict(record, schema=1, rounds=ROUNDS, hardware=hardware, csv_sha256={path.name:_sha(path)},
                median_ms={k:v["median_ms"] for k,v in stats.items()},
                p90_ms={k:v["p90_ms"] for k,v in stats.items()})


def run(out: Path = DEFAULT):
    """Reread the source DNG files for every pass and export only after all three match."""
    out = Path(out)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    spec, record, expected = _reference()
    rows = [_trial(spec,record,expected,r) for r in range(1,ROUNDS+1)]
    hardware = timing._environment()
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "full.csv", rows)
    summary = _summary(out,record,hardware)
    write_json(out / "summary.json", summary)
    return summary


def verify(out: Path = DEFAULT):
    """Recheck reference fingerprints and timing records without decoding or inference."""
    out = Path(out)
    _, record, _ = _reference()
    saved = json.loads((out / "summary.json").read_text(encoding="utf8"))
    expected = _summary(out,record,saved["hardware"])
    timing._check(saved == expected, "summary, dependency or CSV digest")
    return expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", default=DEFAULT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    report = (verify if args.verify else run)(args.out)
    print(f"E8 DNG-to-RGB median {report['median_ms']['total']:.3f} ms, "
          f"P90 {report['p90_ms']['total']:.3f} ms")
