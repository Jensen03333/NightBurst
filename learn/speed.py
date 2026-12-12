"""Serial E7/R2/E8 timing, including feature construction and fresh E8 predictions."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from time import perf_counter_ns

import cv2

from contour import fusion as r2
from contour import scenes as old_scenes
from contour import speed as timing
from nightburst import fusion as baseline
from nightburst.experiment import write_csv, write_json
from nightburst.pipeline import Pipeline, source_hash
from nightburst.real import ROOT, frozen_config
from nightburst.synthetic import simulate
from refine import real
from refine.real import _sha
from . import fusion as e8
from . import scenes

DEFAULT = ROOT / "results/learn/speed"
CONFIG = ROOT / "configs/learn.json"
METHODS = ("E7", "R2", "E8")
WARMUP, ROUNDS = 2, 9


def _settings():
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    phone = frozen_config()
    spec = phone["scenes"][0]
    timing._check(cfg["tau"] == phone["tau"] == 1. and cfg["methods"][1:] == list(METHODS)
                  and (cfg["size"], cfg["frames"], cfg["ref"]) == ([320,192], 8, 3)
                  and [s["name"] for s in cfg["eval_scenes"]] == ["market","gondola","parade"]
                  and spec["roi"][2:] == [768,512], "E8 protocol")
    # The common description helper expects a 'scenes' list and never sees training bursts.
    descs = list(timing._descriptions(dict(cfg, scenes=cfg["eval_scenes"]), spec))
    return descs, [*cfg["eval_scenes"], spec]


def _sources(spec):
    files = ("configs/learn.json", "configs/real_scenes.json", "refine/scenes.py",
             "refine/real.py", "tools/verify_real.py", "contour/scenes.py", "contour/speed.py",
             "contour/fusion.py", "learn/fusion.py", "learn/scenes.py", "learn/speed.py")
    return dict(nightburst=source_hash(), **{name: _sha(ROOT / name) for name in files},
                real_projection=_sha(real.REAL / spec["id"] / "projection.npz"))


def _projection(setting):
    if "id" in setting:
        meta, geom, _ = real._inputs(real.REAL / setting["id"], setting, 1.)
        return geom, meta["ref"]
    name = setting["name"]
    source = (old_scenes if name == "market" else scenes).make_holdout(name)
    cap = simulate(source, setting["seed"], setting["a"], setting["b"])
    return Pipeline(cap).geometry("E7"), cap.ref


def _schedule(rounds):
    for r in range(rounds):
        k = r % len(METHODS)
        for pos, method in enumerate(METHODS[k:]+METHODS[:k], 1):
            yield r+1, pos, method


def _measure(desc, setting, model_hash):
    geom, ref = _projection(setting)
    shape = geom["values"].shape
    timing._check(shape == (desc["frames"],desc["height"]//2,desc["width"]//2,4)
                  and ref == desc["ref"], "projection dimensions or reference")
    for a in geom.values():
        a.flags.writeable = False
    digest = timing._projection_hash(geom)
    # Call public entry points only. In particular, do not cache E8 Prepared or logits.
    calls = {"E7": lambda: baseline.fuse(geom, ref, "E7", 1.),
             "R2": lambda: r2.fuse(geom, ref, tau=1.),
             "E8": lambda: e8.fuse(geom, ref, tau=1.)}
    for _, _, method in _schedule(WARMUP):
        timing._validate(calls[method](), shape)
    rows = []
    for r, pos, method in _schedule(ROUNDS):
        call = calls[method]
        start = perf_counter_ns()
        result = call()
        elapsed = perf_counter_ns() - start
        timing._validate(result, shape)
        del result
        rows.append(dict(name=desc["name"], round=r, position=pos, method=method,
                         elapsed_ns=elapsed, projection_sha256=digest, model_sha256=model_hash))
    timing._check(timing._projection_hash(geom) == digest, "changed projection")
    timing._check(_sha(e8.MODEL) == model_hash, "changed model")
    return rows


def _summary(out, hardware, descs, settings):
    timing._check(hardware["opencl"] is False and hardware["threads"] == hardware["processes"] == 1
                  and hardware["peak_wset_mib"] > 0
                  and all(hardware[k] for k in ("cpu", "python", "opencv", "numpy")), "hardware")
    model_hash = _sha(e8.MODEL)
    path = out / "timings.csv"
    rows = timing._read(path)
    count = ROUNDS*len(METHODS)
    timing._check(len(rows) == count*len(descs), "sample count")
    reports = []
    for j, desc in enumerate(descs):
        block = rows[j*count:(j+1)*count]
        digest = block[0]["projection_sha256"]
        timing._check(re.fullmatch("[0-9a-f]{64}", digest), "projection digest")
        observations = {m: [] for m in METHODS}
        for row, (r, pos, method) in zip(block, _schedule(ROUNDS), strict=True):
            timing._check((row["name"], row["round"], row["position"], row["method"]) ==
                          (desc["name"], str(r), str(pos), method), "rotation")
            timing._check(row["model_sha256"] == model_hash, "model digest")
            timing._check(row["projection_sha256"] == digest, "projection changed")
            observations[method].append(timing._duration(row, "elapsed_ns"))
        methods = {m: timing._stats(times) for m, times in observations.items()}
        duration = methods["E8"]["median_ms"]
        reports.append(dict(desc, projection_sha256=digest, methods=methods,
                            e8_over_r2=duration/methods["R2"]["median_ms"],
                            e8_over_e7=duration/methods["E7"]["median_ms"]))
    return dict(schema=1, hardware=hardware, warmup=WARMUP, rounds=ROUNDS, tau=1.,
                model_sha256=model_hash, scenes=reports, sources_sha256=_sources(settings[-1]),
                csv_sha256={path.name: _sha(path)})


def run(out: Path = DEFAULT):
    """Time each burst in turn. Raw logs retain all nine rotating trials per method."""
    out = Path(out)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    descs, settings = _settings()
    model_hash = _sha(e8.MODEL)
    rows = []
    for desc, setting in zip(descs, settings, strict=True):
        rows.extend(_measure(desc, setting, model_hash))
    hardware = timing._environment()
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "timings.csv", rows)
    summary = _summary(out, hardware, descs, settings)
    write_json(out / "summary.json", summary)
    return summary


def verify(out: Path = DEFAULT):
    """Validate fingerprints and recompute every statistic without re-running inference."""
    out = Path(out)
    saved = json.loads((out / "summary.json").read_text(encoding="utf8"))
    expected = _summary(out, saved["hardware"], *_settings())
    timing._check(expected == saved, "summary, sources or CSV digest")
    return expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", type=Path, default=DEFAULT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    summary = (verify if args.verify else run)(args.out)
    for scene in summary["scenes"]:
        print(f"{scene['name']} E8/R2 {scene['e8_over_r2']:.3f}x  E8/E7 {scene['e8_over_e7']:.3f}x")
