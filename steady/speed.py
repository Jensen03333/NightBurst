"""Serial, complete R2/E8/E8F/E8G fusion measurements and fresh E8G DNG-to-RGB passes."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from compact import speed as previous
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

DEFAULT = ROOT / "results/steady/speed"
BENCHMARK = ROOT / "results/steady/benchmark"
PHONE = ROOT / "results/steady/phone"
CONFIG = ROOT / "configs/steady.json"
METHODS = (*previous.METHODS, "E8G")
STAGES = ("decode", "calibration", "local", "fusion_E8G", "isp", "total")
SOURCES = tuple(k for k in previous.SOURCES if k != "configs/compact.json") + (
    "configs/steady.json", "steady/fusion.py", "steady/scenes.py", "steady/benchmark.py", "steady/speed.py")


def _settings():
    cfg, original = _read(CONFIG), frozen_config()
    spec = original["scenes"][0]
    _check(cfg["timing"] == dict(rounds=12, warmup=2, methods=list(METHODS), full_rounds=3)
           and cfg["tau"] == original["tau"] == 1., "timing protocol")
    _check([s["name"] for s in cfg["eval_scenes"]] == ["lantern", "umbrella", "skater"]
           and (cfg["size"], cfg["frames"], cfg["ref"]) == ([320, 192], 8, 3)
           and spec["id"] == real.PERSON_ID and spec["roi"][2:] == [768, 512]
           and len(spec["files"]) == 9 and spec["files"].index(spec["reference_file"]) == 4,
           "fixed timing inputs")
    return cfg, spec


def _sources(spec):
    return dict(nightburst=source_hash(), **{k: _sha(ROOT/k) for k in SOURCES},
                benchmark=_sha(BENCHMARK / "summary.json"), phone=_sha(PHONE / "summary.json"),
                real_projection=_sha(real.REAL / spec["id"] / "projection.npz"))


def _identities():
    return dict(previous._models(), steady_fusion_sha256=_sha(ROOT/"steady/fusion.py"))


def _reference():
    """Read reference digests without model inference, decoding or geometry estimation."""
    cfg, spec = _settings()
    identities, files = _identities(), _sources(spec)
    bench, phone = _read(BENCHMARK/"summary.json"), _read(PHONE/"summary.json")
    _check(bench["config"] == cfg and phone["tau"] == cfg["tau"]
           and phone["steady_config_sha256"] == _sha(CONFIG) and phone["config_sha256"] == fingerprint()
           and phone["source_sha256"] == files["nightburst"] == bench["sources"]["nightburst"],
           "archive configuration")
    for k, file in (("model_sha256", "models/e8f.json"), ("e8_model_sha256", "models/e8.json"),
                    ("steady_fusion_sha256", "steady/fusion.py")):
        _check(identities[k] == phone[k] == bench["sources"][file], f"archive {file}")
    descs = list(timing._descriptions(dict(cfg, scenes=cfg["eval_scenes"]), spec))
    for desc, scene in zip(descs[:-1], bench["scenes"], strict=True):
        first = scene["inputs"][0]
        path = BENCHMARK / desc["name"] / "evidence.npz"
        _check((scene["name"], first["seed"]) == (desc["name"], desc["seed"])
               and _sha(path) == scene["archives"][path.name], "synthetic input or archive")
        with np.load(path, allow_pickle=False) as z:
            samples = z["outputs"][[6, 9, 12, 15], 0]
        images = {m: previous._digest(pack(a)) for m, a in zip(METHODS, samples, strict=True)}
        desc.update(projection_sha256=first["projection_sha256"], image_sha256=images)
    desc, scene = descs[-1], phone["scenes"][0]
    _check(scene["id"] == desc["name"] and scene["roi"] == spec["roi"]
           and (scene["ref"], scene["frames"]) == (desc["ref"], desc["frames"])
           and scene["source_files"]["projection.npz"] == files["real_projection"], "phone input")
    with np.load(real.REAL / spec["id"] / "projection.npz", allow_pickle=False) as z:
        desc["projection_sha256"] = timing._projection_hash({k: z[k] for k in z.files})
    desc["image_sha256"] = {m: scene["result_sha256"][m]["image"] for m in METHODS}
    return cfg, spec, descs, identities, files, (PHONE/spec["id"]/"E8G.png").read_bytes()


def _methods():
    from .fusion import fuse
    return dict(previous._methods(), E8G=fuse)


def _projection(setting):
    if "id" in setting:
        return previous._projection(setting)
    from .benchmark import source
    cap = simulate(source(setting), setting["seed"], setting["a"], setting["b"])
    return Pipeline(cap).geometry("E7"), cap.ref


def _schedule(rounds):
    for r in range(rounds):
        for pos in range(len(METHODS)):
            yield r+1, pos+1, METHODS[(pos+r) % len(METHODS)]


def _measure(desc, setting, protocol, calls, identities):
    g, ref = _projection(setting)
    shape = (desc["frames"], desc["height"]//2, desc["width"]//2, 4)
    digest = desc["projection_sha256"]
    _check(g["values"].shape == shape and ref == desc["ref"]
           and timing._projection_hash(g) == digest, "measured projection")
    for a in g.values():
        a.flags.writeable = False
    for _, _, m in _schedule(protocol["warmup"]):
        timing._validate(calls[m](g, ref, tau=1.), shape)
    rows = []
    for r, pos, m in _schedule(protocol["rounds"]):
        fuse = calls[m]
        start = perf_counter_ns()
        result = fuse(g, ref, tau=1.)
        elapsed = perf_counter_ns() - start
        timing._validate(result, shape)
        image = previous._digest(result["image"])
        del result
        _check(image == desc["image_sha256"][m], f"timed output {m}")
        rows.append(dict(name=desc["name"], round=r, position=pos, method=m, elapsed_ns=elapsed,
                         projection_sha256=digest, image_sha256=image, **identities))
    _check(timing._projection_hash(g) == digest and _identities() == identities,
           "projection, algorithm or model changed")
    return rows


def _trial(spec, desc, identities, expected, fuse, r):
    # Adjacent stages share one timestamp. Exclude all validation and PNG encoding.
    t0 = perf_counter_ns()
    cap = load_scene(spec)
    t1 = perf_counter_ns()
    pipe = Pipeline(cap)
    _ = pipe.inputs, pipe.saturated
    t2 = perf_counter_ns()
    geom = pipe.geometry("E7")
    t3 = perf_counter_ns()
    result = fuse(geom, cap.ref, tau=1.)
    t4 = perf_counter_ns()
    rgb = cap.render(result["image"])
    t5 = perf_counter_ns()
    n, h, w = desc["frames"], desc["height"], desc["width"]
    _check(cap.dn.shape == (n, h, w) and cap.ref == desc["ref"] and cap.metadata["display_roi"] == spec["roi"]
           and cap.metadata["burst_folder"] == spec["id"], "DNG inputs")
    timing._validate(result, (n, h//2, w//2, 4))
    projection = timing._projection_hash(geom)
    image = previous._digest(result["image"])
    _check(projection == desc["projection_sha256"] and image == desc["image_sha256"]["E8G"],
           "DNG projection or linear output")
    _check(rgb.shape == (h, w, 3) and rgb.dtype == np.uint8 and png(rgb) == expected, "E8G.png bytes")
    _check(_identities() == identities, "DNG algorithm or model changed")
    return dict(name=spec["id"], round=r, decode_ns=t1-t0, calibration_ns=t2-t1, local_ns=t3-t2,
                fusion_E8G_ns=t4-t3, isp_ns=t5-t4, total_ns=t5-t0, projection_sha256=projection,
                image_sha256=image, png_sha256=hashlib.sha256(expected).hexdigest(), **identities)


def _fusion_stats(desc, rows, rounds, identities):
    samples = {m: [] for m in METHODS}
    for row, (r, pos, method) in zip(rows, _schedule(rounds), strict=True):
        _check((row["name"], row["round"], row["position"], row["method"]) ==
               (desc["name"], str(r), str(pos), method), "method rotation")
        _check(all(row[k] == v for k, v in identities.items())
               and row["projection_sha256"] == desc["projection_sha256"]
               and row["image_sha256"] == desc["image_sha256"][method], "fusion digest")
        samples[method].append(timing._duration(row, "elapsed_ns"))
    methods = {m: timing._stats(ns) for m, ns in samples.items()}
    r2, e8, f, g = (methods[m]["median_ms"] for m in METHODS)
    return dict(desc, methods=methods, speedup_vs_e8=e8/g, speedup_vs_e8f=f/g,
                e8_over_r2=e8/r2, e8f_over_r2=f/r2, e8g_over_r2=g/r2)


def _summary(out, hardware, reference):
    cfg, spec, descs, identities, files, expected = reference
    protocol = cfg["timing"]
    _check(hardware["threads"] == hardware["processes"] == 1 and hardware["opencl"] is False
           and hardware["peak_wset_mib"] > 0 and all(hardware[k] for k in ("cpu", "python", "opencv", "numpy")),
           "timing environment")
    paths = out/"timings.csv", out/"full.csv"
    rows, trials = map(timing._read, paths)
    block = len(METHODS)*protocol["rounds"]
    _check(len(rows) == len(descs)*block and len(trials) == protocol["full_rounds"], "trial count")
    scenes = [_fusion_stats(desc, rows[i*block:(i+1)*block], protocol["rounds"], identities)
              for i, desc in enumerate(descs)]
    desc = descs[-1]
    digests = dict(identities, projection_sha256=desc["projection_sha256"],
                   image_sha256=desc["image_sha256"]["E8G"], png_sha256=hashlib.sha256(expected).hexdigest())
    durations = {k: [] for k in STAGES}
    for r, row in enumerate(trials, 1):
        _check(row["name"] == spec["id"] and row["round"] == str(r)
               and all(row[k] == v for k, v in digests.items()), "DNG order or digest")
        for k in STAGES:
            durations[k].append(timing._duration(row, k+"_ns"))
        _check(sum(durations[k][-1] for k in STAGES[:-1]) == durations["total"][-1], "stage sum")
    stats = {k: timing._stats(ns) for k, ns in durations.items()}
    full = dict(desc, **digests, roi=spec["roi"], rounds=len(trials), tau=cfg["tau"],
                median_ms={k: v["median_ms"] for k, v in stats.items()},
                p90_ms={k: v["p90_ms"] for k, v in stats.items()})
    return dict(schema=1, hardware=hardware, warmup=protocol["warmup"], rounds=protocol["rounds"],
                tau=cfg["tau"], scenes=scenes, full=full, sources_sha256=files, **identities,
                csv_sha256={p.name: _sha(p) for p in paths})


def run(out: Path = DEFAULT) -> dict:
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    reference = _reference()
    cfg, spec, descs, identities, files, expected = reference
    methods = _methods()
    rows = []
    for desc, setting in zip(descs, [*cfg["eval_scenes"], spec], strict=True):
        rows.extend(_measure(desc, setting, cfg["timing"], methods, identities))
    full = [_trial(spec, descs[-1], identities, expected, methods["E8G"], r+1)
            for r in range(cfg["timing"]["full_rounds"])]
    _check(files == _sources(spec), "sources changed during measurement")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/"timings.csv", rows)
    write_csv(out/"full.csv", full)
    report = _summary(out, timing._environment(), reference)
    write_json(out/"summary.json", report)
    return report


def verify(out: Path = DEFAULT) -> dict:
    """Validate files and replay all integer timing records without running the methods."""
    out = Path(out)
    saved = _read(out/"summary.json")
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
        print(f"{scene['name']} E8/E8G {scene['speedup_vs_e8']:.3f}x E8F/E8G {scene['speedup_vs_e8f']:.3f}x")
    print(f"DNG to RGB {summary['full']['median_ms']['total']:.3f} ms")
