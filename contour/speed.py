"""Time complete E7/R1/R2 calls on frozen projections and the real R2 DNG-to-RGB path."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from nightburst.experiment import hardware, write_csv, write_json
from nightburst.pipeline import Pipeline, source_hash
from nightburst.real import ROOT, fingerprint, frozen_config, load_scene
from nightburst.synthetic import simulate

CONFIG = ROOT / "configs/contour.json"
DEFAULT = ROOT / "results/contour/speed"
METHODS = ("E7", "R1", "R2")
STAGES = ("decode", "calibration", "local", "fusion_R2", "isp", "total")
FULL_ROUNDS = 3


def _check(ok, message):
    if not ok:
        raise ValueError(f"Speed measurement: {message}")


def _settings():
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    phone = frozen_config()
    spec = phone["scenes"][0]
    _check(cfg["timing"] == dict(warmup=2, rounds=15, methods=list(METHODS))
           and cfg["tau"] == phone["tau"] == 1., "timing protocol")
    _check([s["name"] for s in cfg["scenes"]] == ["tram", "rain", "ferry", "market"]
           and (cfg["size"], cfg["frames"], cfg["ref"]) == ([320, 192], 8, 3)
           and spec["roi"][2:] == [768, 512], "scene selection")
    return cfg, spec


def _descriptions(cfg, spec):
    w, h = cfg["size"]
    for s in cfg["scenes"]:
        yield dict(name=s["name"], title=s["title"], kind="synthetic", role=s["role"],
                   seed=s["seed"], width=w, height=h, frames=cfg["frames"], ref=cfg["ref"])
    yield dict(name=spec["id"], title=spec["title"], kind="real", role="regression",
               seed=None, width=spec["roi"][2], height=spec["roi"][3], frames=len(spec["files"]),
               ref=spec["files"].index(spec["reference_file"]))


def _environment():
    info = hardware()
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            info["cpu"] = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except (ImportError, OSError):
        pass
    return dict(info, opencl=cv2.ocl.useOpenCL(), processes=1)


def _sources():
    files = ("refine/fusion.py", "refine/scenes.py", "contour/fusion.py",
             "contour/scenes.py", "contour/speed.py")
    return dict(nightburst=source_hash(), config=fingerprint(CONFIG), real=fingerprint(),
                **{name: fingerprint(ROOT / name) for name in files})


def _projection_hash(geom):
    digest = hashlib.sha256()
    for key, a in sorted(geom.items()):
        digest.update(f"{key}:{a.dtype.str}:{a.shape}\n".encode())
        digest.update(np.ascontiguousarray(a))
    return digest.hexdigest()


def _synthetic(setting):
    if setting["role"] == "development":
        from refine.scenes import make_holdout
    else:
        from contour.scenes import make_holdout
    return simulate(make_holdout(setting["name"]), setting["seed"], setting["a"], setting["b"])


def _methods():
    # Import before warming up. Each timed call includes the method's own preparation.
    from nightburst.fusion import fuse as e7
    from refine.fusion import fuse as r1
    from contour.fusion import fuse as r2
    return {"E7": lambda g, ref: e7(g, ref, "E7", 1.),
            "R1": lambda g, ref: r1(g, ref, "R1", 1.),
            "R2": lambda g, ref: r2(g, ref, tau=1.)}


def _schedule(rounds):
    for r in range(rounds):
        offset = r % len(METHODS)
        for pos, method in enumerate(METHODS[offset:] + METHODS[:offset], 1):
            yield r + 1, pos, method


def _validate(result, shape):
    for key in ("image", "neff", "invalid", "fallback", "weights", "z"):
        expected = shape if key in ("weights", "z") else shape[1:]
        _check(key in result and result[key].shape == expected, f"missing or incomplete {key}")


def _measure(desc, capture, methods, timing):
    geom = Pipeline(capture).geometry("E7")
    ref, shape = capture.ref, geom["values"].shape
    _check(shape == (desc["frames"], desc["height"]//2, desc["width"]//2, 4)
           and ref == desc["ref"], f"{desc['name']} geometry or reference")
    for a in geom.values():
        a.flags.writeable = False
    digest = _projection_hash(geom)
    for _, _, method in _schedule(timing["warmup"]):
        _validate(methods[method](geom, ref), shape)
    rows = []
    for r, pos, method in _schedule(timing["rounds"]):
        fuse = methods[method]
        t0 = perf_counter_ns()
        result = fuse(geom, ref)
        elapsed = perf_counter_ns() - t0
        _validate(result, shape)
        del result
        rows.append(dict(name=desc["name"], round=r, position=pos, method=method,
                         elapsed_ns=elapsed, projection_sha256=digest))
    _check(_projection_hash(geom) == digest, "projection changed during timing")
    return rows


def _full(spec, fuse, r):
    # New DNG reads, calibration and registration in every round; no reused Pipeline.
    start = perf_counter_ns()
    cap = load_scene(spec)
    decoded = perf_counter_ns()
    pipeline = Pipeline(cap)
    _ = pipeline.inputs, pipeline.saturated
    calibrated = perf_counter_ns()
    geom = pipeline.geometry("E7")
    aligned = perf_counter_ns()
    result = fuse(geom, cap.ref)
    fused = perf_counter_ns()
    rgb = cap.render(result["image"])
    end = perf_counter_ns()
    _validate(result, geom["values"].shape)
    _check(rgb.shape == (*cap.dn.shape[1:], 3) and rgb.dtype == np.uint8, "render shape or type")
    return dict(name=spec["id"], round=r, decode_ns=decoded-start,
                calibration_ns=calibrated-decoded, local_ns=aligned-calibrated,
                fusion_R2_ns=fused-aligned, isp_ns=end-fused, total_ns=end-start,
                projection_sha256=_projection_hash(geom))


def _read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _duration(row, field):
    raw = row[field]
    _check(raw and re.fullmatch(r"[1-9]\d*", raw), f"invalid {field}")
    return int(raw)


def _stats(ns):
    return dict(median_ms=float(np.median(ns))/1e6, p90_ms=float(np.percentile(ns, 90))/1e6)


def _summary(out, info, cfg, spec):
    """Rebuild all statistics from the integer nanosecond logs, never from rounded values."""
    _check(info["threads"] == info["processes"] == 1 and info["opencl"] is False
           and info["peak_wset_mib"] > 0 and all(info[k] for k in ("cpu", "python", "numpy", "opencv")),
           "hardware record")
    timing = cfg["timing"]
    raw, full = out / "timings.csv", out / "full.csv"
    rows = _read(raw)
    descs = list(_descriptions(cfg, spec))
    count = timing["rounds"] * len(METHODS)
    _check(len(rows) == count * len(descs), "fusion sample count")
    scenes = []
    for i, desc in enumerate(descs):
        block = rows[i*count:(i+1)*count]
        digest = block[0]["projection_sha256"]
        _check(re.fullmatch("[0-9a-f]{64}", digest), "projection digest")
        times = {method: [] for method in METHODS}
        schedule = _schedule(timing["rounds"])
        for row, (r, pos, method) in zip(block, schedule, strict=True):
            _check((row["name"], row["round"], row["position"], row["method"],
                    row["projection_sha256"]) == (desc["name"], str(r), str(pos), method, digest),
                   "scene, rotation, or projection mismatch")
            times[method].append(_duration(row, "elapsed_ns"))
        methods = {method: _stats(ns) for method, ns in times.items()}
        ratio = methods["R1"]["median_ms"] / methods["R2"]["median_ms"]
        scenes.append(dict(desc, projection_sha256=digest, methods=methods, r1_over_r2=ratio))

    ns = {key: [] for key in STAGES}
    rounds = _read(full)
    _check(len(rounds) == FULL_ROUNDS, "DNG sample count")
    for r, row in enumerate(rounds, 1):
        _check((row["name"], row["round"], row["projection_sha256"]) ==
               (spec["id"], str(r), scenes[-1]["projection_sha256"]), "DNG burst or projection")
        for stage in STAGES:
            ns[stage].append(_duration(row, stage + "_ns"))
        _check(sum(ns[k][-1] for k in STAGES[:-1]) == ns["total"][-1], "stage sum")
    stages = {key: _stats(values) for key, values in ns.items()}
    total = dict(name=spec["id"], rounds=FULL_ROUNDS,
                 median_ms={k: v["median_ms"] for k, v in stages.items()},
                 p90_ms={k: v["p90_ms"] for k, v in stages.items()})
    return dict(schema=1, hardware=info, warmup=timing["warmup"], rounds=timing["rounds"],
                tau=cfg["tau"], scenes=scenes, full=total, sources_sha256=_sources(),
                csv_sha256={p.name: fingerprint(p) for p in (raw, full)})


def run(out: Path = DEFAULT):
    """Measure once in a serial process, retaining every timed trial including outliers."""
    out = Path(out)
    cfg, spec = _settings()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    methods = _methods()
    rows = []
    for desc, setting in zip(_descriptions(cfg, spec), [*cfg["scenes"], None], strict=True):
        capture = load_scene(spec) if setting is None else _synthetic(setting)
        rows.extend(_measure(desc, capture, methods, cfg["timing"]))
        del capture
    full = [_full(spec, methods["R2"], r) for r in range(1, FULL_ROUNDS+1)]
    info = _environment()
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "timings.csv", rows)
    write_csv(out / "full.csv", full)
    summary = _summary(out, info, cfg, spec)
    write_json(out / "summary.json", summary)
    return summary


def verify(out: Path = DEFAULT):
    """Recompute the schedule, hashes and statistics without dispatching a fusion call."""
    out = Path(out)
    summary = json.loads((out / "summary.json").read_text(encoding="utf8"))
    expected = _summary(out, summary["hardware"], *_settings())
    _check(summary == expected, "summary, sources or raw log digest")
    return expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", type=Path, default=DEFAULT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    report = (verify if args.verify else run)(args.out)
    for scene in report["scenes"]:
        print(f"{scene['name']} R1/R2 {scene['r1_over_r2']:.3f}x")
    print(f"DNG-to-RGB median {report['full']['median_ms']['total']:.3f} ms")
