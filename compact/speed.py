"""Time complete fusion calls and three fresh DNG-to-RGB passes on the frozen E8F release."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from contour import speed as timing
from contour.speed import _check
from nightburst.experiment import write_csv, write_json
from nightburst.pipeline import Pipeline, source_hash
from nightburst.real import ROOT, fingerprint, frozen_config, load_scene
from nightburst.sensor import pack
from nightburst.synthetic import simulate
from nightburst.web import png
from refine import real
from refine.real import _read, _sha

DEFAULT = ROOT / "results/compact/speed"
PHONE = ROOT / "results/compact/phone"
BENCHMARK = ROOT / "results/compact/benchmark"
CONFIG = ROOT / "configs/compact.json"
METHODS = ("R2", "E8", "E8F")
STAGES = ("decode", "calibration", "local", "fusion_E8F", "isp", "total")
SOURCES = ("configs/real_scenes.json", "configs/compact.json", "refine/scenes.py", "refine/real.py",
           "contour/scenes.py", "contour/fusion.py", "contour/speed.py", "learn/fusion.py",
           "compact/fusion.py", "compact/scenes.py", "compact/benchmark.py", "compact/speed.py")


def _settings():
    cfg, phone = _read(CONFIG), frozen_config()
    spec = phone["scenes"][0]
    _check(cfg["timing"] == dict(rounds=9, warmup=2, methods=list(METHODS), full_rounds=3)
           and cfg["tau"] == phone["tau"] == 1., "timing protocol")
    _check([s["name"] for s in cfg["eval_scenes"]] == ["market", "express", "lantern"]
           and (cfg["size"], cfg["frames"], cfg["ref"]) == ([320,192], 8, 3)
           and spec["id"] == real.PERSON_ID and spec["roi"][2:] == [768,512]
           and len(spec["files"]) == 9 and spec["files"].index(spec["reference_file"]) == 4,
           "selected bursts or crop")
    return cfg, spec


def _models():
    return dict(model_sha256=_sha(ROOT / "models/e8f.json"), e8_model_sha256=_sha(ROOT / "models/e8.json"))


def _sources(spec):
    return dict(nightburst=source_hash(), **{key: _sha(ROOT/key) for key in SOURCES},
                benchmark=_sha(BENCHMARK / "summary.json"), phone=_sha(PHONE / "summary.json"),
                real_projection=_sha(real.REAL / spec["id"] / "projection.npz"))


def _digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def _reference():
    """Pin first-draw inputs and outputs before measuring, using existing archives only."""
    cfg, spec = _settings()
    models, sources = _models(), _sources(spec)
    bench, phone = _read(BENCHMARK / "summary.json"), _read(PHONE / "summary.json")
    _check(bench["config"] == cfg and phone["tau"] == cfg["tau"]
           and phone["compact_config_sha256"] == _sha(CONFIG) and phone["config_sha256"] == fingerprint()
           and phone["source_sha256"] == sources["nightburst"] == bench["sources"]["nightburst"],
           "archive configuration or sensor code")
    _check(all(phone[k] == value for k, value in models.items())
           and bench["sources"]["models/e8.json"] == models["e8_model_sha256"]
           and bench["sources"]["models/e8f.json"] == models["model_sha256"], "archive models")
    descs = list(timing._descriptions(dict(cfg, scenes=cfg["eval_scenes"]), spec))
    for desc, saved in zip(descs[:-1], bench["scenes"], strict=True):
        first = saved["inputs"][0]
        path = BENCHMARK / desc["name"] / "evidence.npz"
        _check(saved["name"] == desc["name"] and first["seed"] == desc["seed"]
               and _sha(path) == saved["archives"]["evidence.npz"], "synthetic first draw")
        with np.load(path, allow_pickle=False) as z:
            samples = z["outputs"][[6, 9, 12], 0]
        desc.update(projection_sha256=first["projection_sha256"],
                    image_sha256={m: _digest(pack(x)) for m, x in zip(METHODS, samples, strict=True)})
    saved = phone["scenes"][0]
    desc = descs[-1]
    _check(saved["id"] == desc["name"] and saved["roi"] == spec["roi"]
           and saved["frames"] == desc["frames"] and saved["ref"] == desc["ref"]
           and saved["source_files"]["projection.npz"] == sources["real_projection"], "phone input")
    with np.load(real.REAL / spec["id"] / "projection.npz", allow_pickle=False) as z:
        projection = timing._projection_hash({k: z[k] for k in z.files})
    desc.update(projection_sha256=projection,
                image_sha256={m: saved["result_sha256"][m]["image"] for m in METHODS})
    expected = (PHONE / spec["id"] / "E8F.png").read_bytes()
    return cfg, spec, descs, models, sources, expected


def _methods():
    # Bind public functions before warmup. Every call reloads its own model if applicable.
    from contour.fusion import fuse as r2
    from learn.fusion import fuse as e8
    from .fusion import fuse as e8f
    return {"R2": r2, "E8": e8, "E8F": e8f}


def _projection(setting):
    if "id" in setting:
        meta, geom, _ = real._inputs(real.REAL / setting["id"], setting, 1.)
        return geom, meta["ref"]
    from .benchmark import source
    cap = simulate(source(setting), setting["seed"], setting["a"], setting["b"])
    return Pipeline(cap).geometry("E7"), cap.ref


def _schedule(rounds):
    for r in range(rounds):
        k = r % len(METHODS)
        for position, method in enumerate(METHODS[k:] + METHODS[:k], 1):
            yield r+1, position, method


def _measure(desc, setting, schedule, methods, models):
    geom, ref = _projection(setting)
    shape = (desc["frames"], desc["height"]//2, desc["width"]//2, 4)
    digest = desc["projection_sha256"]
    _check(geom["values"].shape == shape and ref == desc["ref"]
           and timing._projection_hash(geom) == digest, "timed projection")
    for a in geom.values():
        a.flags.writeable = False
    for _, _, method in _schedule(schedule["warmup"]):
        timing._validate(methods[method](geom, ref, tau=1.), shape)
    rows = []
    for r, position, method in _schedule(schedule["rounds"]):
        call = methods[method]
        start = perf_counter_ns()
        result = call(geom, ref, tau=1.)
        elapsed = perf_counter_ns() - start
        timing._validate(result, shape)
        image = _digest(result["image"])
        del result
        _check(image == desc["image_sha256"][method], f"{method} timed image")
        rows.append(dict(name=desc["name"], round=r, position=position, method=method,
                         elapsed_ns=elapsed, projection_sha256=digest, image_sha256=image, **models))
    _check(timing._projection_hash(geom) == digest and _models() == models, "projection or model changed")
    return rows


def _trial(spec, desc, models, expected, fuse, r):
    """One uninterrupted wall-clock interval. No digesting or encoding between timestamps."""
    start = perf_counter_ns()
    cap = load_scene(spec)
    decoded = perf_counter_ns()
    pipe = Pipeline(cap)
    _ = pipe.inputs, pipe.saturated
    calibrated = perf_counter_ns()
    geom = pipe.geometry("E7")
    aligned = perf_counter_ns()
    result = fuse(geom, cap.ref, tau=1.)
    fused = perf_counter_ns()
    rgb = cap.render(result["image"])
    end = perf_counter_ns()

    h, w, n = desc["height"], desc["width"], desc["frames"]
    _check(cap.dn.shape == (n, h, w) and cap.ref == desc["ref"] and cap.metadata["display_roi"] == spec["roi"]
           and cap.metadata["burst_folder"] == spec["id"], "DNG identity")
    timing._validate(result, (n, h//2, w//2, 4))
    projection, image = timing._projection_hash(geom), _digest(result["image"])
    _check(projection == desc["projection_sha256"] and image == desc["image_sha256"]["E8F"],
           "DNG projection or linear E8F image")
    _check(rgb.shape == (h, w, 3) and rgb.dtype == np.uint8 and png(rgb) == expected, "E8F.png bytes")
    _check(models == _models(), "models changed during DNG pass")
    return dict(name=spec["id"], round=r, decode_ns=decoded-start, calibration_ns=calibrated-decoded,
                local_ns=aligned-calibrated, fusion_E8F_ns=fused-aligned, isp_ns=end-fused, total_ns=end-start,
                projection_sha256=projection, image_sha256=image, png_sha256=hashlib.sha256(expected).hexdigest(),
                **models)


def _summary(out, hardware, reference):
    cfg, spec, descs, models, sources, expected = reference
    schedule = cfg["timing"]
    _check(hardware["threads"] == hardware["processes"] == 1 and hardware["opencl"] is False
           and hardware["peak_wset_mib"] > 0 and all(hardware[k] for k in ("cpu", "python", "opencv", "numpy")),
           "timing environment")
    paths = out / "timings.csv", out / "full.csv"
    rows, trials = map(timing._read, paths)
    count = schedule["rounds"] * len(METHODS)
    _check(len(rows) == count*len(descs) and len(trials) == schedule["full_rounds"], "trial count")
    scenes = []
    for i, desc in enumerate(descs):
        times = {k: [] for k in METHODS}
        block = rows[i*count:(i+1)*count]
        for row, (r, pos, method) in zip(block, _schedule(schedule["rounds"]), strict=True):
            _check((row["name"], row["round"], row["position"], row["method"]) ==
                   (desc["name"], str(r), str(pos), method), "method rotation")
            _check(row["projection_sha256"] == desc["projection_sha256"]
                   and row["image_sha256"] == desc["image_sha256"][method]
                   and all(row[k] == v for k, v in models.items()), "fusion digest")
            times[method].append(timing._duration(row, "elapsed_ns"))
        results = {key: timing._stats(values) for key, values in times.items()}
        r2, e8, e8f = (results[m]["median_ms"] for m in METHODS)
        scenes.append(dict(desc, methods=results, speedup_vs_e8=e8/e8f, e8_over_r2=e8/r2, e8f_over_r2=e8f/r2))
    desc = descs[-1]
    digests = dict(**models, projection_sha256=desc["projection_sha256"],
                   image_sha256=desc["image_sha256"]["E8F"], png_sha256=hashlib.sha256(expected).hexdigest())
    durations = {s: [] for s in STAGES}
    for r, row in enumerate(trials, 1):
        _check(row["name"] == spec["id"] and row["round"] == str(r)
               and all(row[k] == v for k, v in digests.items()), "DNG order or digest")
        for k in STAGES:
            durations[k].append(timing._duration(row, k+"_ns"))
        _check(sum(durations[k][-1] for k in STAGES[:-1]) == durations["total"][-1], "stage sum")
    stats = {k: timing._stats(ns) for k, ns in durations.items()}
    full = dict(desc, roi=spec["roi"], rounds=len(trials), tau=cfg["tau"],
                median_ms={k: v["median_ms"] for k, v in stats.items()},
                p90_ms={k: v["p90_ms"] for k, v in stats.items()})
    full.update(digests)
    return dict(schema=1, hardware=hardware, warmup=schedule["warmup"], rounds=schedule["rounds"],
                tau=cfg["tau"], scenes=scenes, full=full, sources_sha256=sources, **models,
                csv_sha256={p.name: _sha(p) for p in paths})


def run(out: Path = DEFAULT):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    reference = _reference()
    cfg, spec, descs, models, sources, expected = reference
    calls, rows = _methods(), []
    for desc, setting in zip(descs, [*cfg["eval_scenes"], spec], strict=True):
        rows.extend(_measure(desc, setting, cfg["timing"], calls, models))
    full = [_trial(spec, descs[-1], models, expected, calls["E8F"], r+1)
            for r in range(cfg["timing"]["full_rounds"])]
    _check(_sources(spec) == sources, "source changes during timing")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "timings.csv", rows)
    write_csv(out / "full.csv", full)
    summary = _summary(out, timing._environment(), reference)
    write_json(out / "summary.json", summary)
    return summary


def verify(out: Path = DEFAULT):
    """Recompute summaries and cross-check the stored hashes without timing or running a model."""
    out = Path(out)
    saved = _read(out / "summary.json")
    expected = _summary(out, saved["hardware"], _reference())
    _check(saved == expected, "summary, inputs or CSV digest")
    return expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    summary = (verify if args.verify else run)(args.out)
    for scene in summary["scenes"]:
        print(f"{scene['name']} E8/E8F {scene['speedup_vs_e8']:.3f}x")
    print(f"DNG to RGB {summary['full']['median_ms']['total']:.3f} ms")
