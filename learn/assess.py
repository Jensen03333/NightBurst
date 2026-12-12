"""Join the frozen model to the evidence, rerun E8, and compare to epoch zero."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from contour.fusion import fuse as r2
from contour.phone import _traces
from contour.speed import _projection_hash
from nightburst.experiment import write_json
from nightburst.fusion import fuse as e7
from nightburst.pipeline import Pipeline, frame_ids
from nightburst.sensor import develop, pack, unpack
from nightburst.synthetic import simulate
from nightburst.web import png
from . import benchmark as bench
from . import fusion, train

ROOT = fusion.ROOT
OUT = ROOT/"results/learn"
RECORD = ROOT/"models/training.json"
INITIAL = ROOT/"models/e8-initial.json"
METHODS = ("E7", "R2", "E8")
VIEWS = ("sample", "mean", "bias", "sigma")


def read(path):
    return json.loads(Path(path).read_bytes())


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def training_record():
    record = read(RECORD)
    cfg = bench.config()
    check(record["config"] == cfg and record["sources"] == train.sources(), "Stale training inputs")
    for name, path in (("initial_sha256", INITIAL), ("model_sha256", fusion.MODEL)):
        check(record[name] == train.sha(path), "Wrong weights")
    log = record["history"]
    check([x["epoch"] for x in log] == list(range(cfg["training"]["epochs"]+1)), "Training history")
    check(record["selected"] == min(log[1:], key=lambda r:r["validation"])["epoch"], "Selection")
    check(record["parameters"] == sum(v.size for v in fusion.load_model().values()), "Parameter count")
    groups = {"train": set(), "validation": set()}
    for row, spec in zip(record["draws"], train.plan(cfg), strict=True):
        check(all(row[k] == v for k,v in spec.items()), "Training draw")
        groups[row["split"]].add(row["clean_sha256"])
    check(len(groups["train"]) == 4 and len(groups["validation"]) == 1
          and groups["train"].isdisjoint(groups["validation"]), "Shared clean content")
    return record


def replay_training(out):
    """Optional bit-exact CPU replay. Never replace the deployed model."""
    saved = training_record()
    fresh = train.train(out)
    for field in ("model_sha256", "initial_sha256", "sources", "draws", "parameters",
                  "selected", "history", "patches", "config"):
        check(saved[field] == fresh[field], f"Training replay mismatch: {field}")
    return fresh["model_sha256"]


def criteria(scene, limits):
    rows = {r["method"]:r for r in scene["rows"]}
    base, candidate = rows["R2"], rows["E8"]
    def ratio(k):
        return candidate[k]/base[k] if base[k] > 0. else None
    actual = dict(
        matched_edge_bias_ratio_max=(scene["matched"] or {}).get("ratio"),
        edge_sigma_ratio_max=ratio("edge_sigma"), motion_bias_ratio_max=ratio("motion_mae"),
        edge_bias_ratio_max=ratio("edge_mae"), wall_sigma_ratio_max=ratio("wall_sigma"),
        dark_sigma_ratio_max=ratio("dark_sigma"), edge_growth_max_px=candidate["edge_px"]-base["edge_px"],
        contrast_ratio_min=ratio("sign_contrast"), motion_neff_min=candidate["motion_neff"],
        motion_ref_ge_95_rate_max=scene["collapse"]["motion_ref_ge_95_rate"])
    check(set(actual) == set(limits), "Incomplete acceptance criteria")
    tests = {}
    for k, value in actual.items():
        passes = value is not None and np.isfinite(value) and (
            value >= limits[k] if k.endswith("_min") else value <= limits[k])
        tests[k] = dict(value=value, limit=limits[k], passed=bool(passes))
    return dict(name=scene["name"], role=scene["role"], tests=tests,
                passed=all(x["passed"] for x in tests.values()))


def verdict(summary):
    checks = [criteria(s, summary["config"]["acceptance"]) for s in summary["scenes"]]
    held = [s for s in checks if s["role"] == "holdout"]
    check([s["name"] for s in held] == ["gondola","parade"], "Unexpected test groups")
    return dict(scenes=checks, successful=sum(s["passed"] for s in held),
                holdouts=len(held), passed=all(s["passed"] for s in held))


def _png(path, rgb, verify):
    data = png(rgb)
    if verify:
        check(path.read_bytes() == data, f"Different preview {path.name}")
    else:
        path.write_bytes(data)


def _previews(folder, idx, stack, data, verify):
    """Display uses one fixed linear scale per diagnostic, across all conditions."""
    mean = stack.mean(0, dtype=np.float64)
    sigma = stack.std(0, dtype=np.float64, ddof=1)
    for k, raw in (("sample", stack[0]), ("mean", mean)):
        _png(folder/f"{idx}-{k}.png", develop(pack(raw.astype(np.float32))), verify)
    for k, raw, top in (("bias", abs(mean-data["truth"]), .025), ("sigma", sigma, .015)):
        gray = np.uint8(np.clip(raw*255./top, 0., 255.))
        color = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)[...,::-1].copy()
        color[~data["valid"]] = (36, 45, 55)
        _png(folder/f"{idx}-{k}.png", color, verify)


def _archive(path, expected, outputs_only=False):
    with path.open("rb") as f:
        check(hashlib.file_digest(f, "sha256").hexdigest() == expected, "Corrupt evidence")
    with np.load(path, allow_pickle=False) as d:
        if outputs_only:
            return d["outputs"]
        return {k:d[k] for k in d.files}


def first_input(s):
    cap = simulate(bench.source(s), s["seed"], s["a"], s["b"])
    geom = Pipeline(cap).geometry("E7")
    check(_projection_hash(geom) == s["inputs"][0]["projection_sha256"], "First projection")
    return dict(ref=cap.ref, cfa=cap.cfa, origin_row_col=cap.origin), geom


def solve(geom, ref, count, tau, prepared=None):
    indices = frame_ids(len(geom["values"]), ref, count)
    net = prepared if prepared is not None else fusion.Prepared(geom, ref, indices)
    return {"E7":e7(geom, ref, "E7", tau, indices), "R2":r2(geom, ref, tau, indices),
            "E8":net.result(tau)}


def _scene(out, s, cfg, verify, reserved):
    folder, archive = (out/k/s["name"] for k in ("analysis", "benchmark"))
    if not verify:
        folder.mkdir(parents=True, exist_ok=True)
    data = _archive(archive/"evidence.npz", s["archives"]["evidence.npz"])
    sweep = _archive(archive/"sweep.npz", s["archives"]["sweep.npz"], True)
    _png(folder/"truth.png", develop(pack(data["truth"])), verify)
    keys = list(bench.conditions(cfg))
    stacks = {}
    primary = extra = 0
    for i,key in enumerate(keys):
        if bench._is_main(key, cfg):
            stack = data["outputs"][primary]
            primary += 1
        else:
            stack = sweep[extra]
            extra += 1
        stacks[key] = stack
        _previews(folder, i, stack, data, verify)

    ref = cfg["ref"]
    scene = bench.source(s)
    clean_hash = hashlib.sha256(np.ascontiguousarray(scene["clean"])).hexdigest()
    check((clean_hash in reserved) == (s["role"] == "validation"), "Scene split mismatch")
    initial = bench._allocate(1, len(s["seeds"]), data["truth"].shape)
    probes = []
    for j, seed in enumerate(s["seeds"]):
        cap = simulate(scene, seed, s["a"], s["b"])
        geom = Pipeline(cap).geometry("E7")
        check(_projection_hash(geom) == s["inputs"][j]["projection_sha256"], "Projection mismatch")
        zero = fusion.fuse(geom, ref, model=INITIAL)
        bench._check(zero, geom, ref, range(cfg["frames"]))
        bench._store(initial, 0, j, zero, ref)
        for count in cfg["counts"]:
            ids = frame_ids(cfg["frames"], ref, count)
            net = fusion.Prepared(geom, ref, ids)
            for tau in (cfg["grid"] if count == cfg["frames"] else [cfg["tau"]]):
                if j == 0:
                    results = solve(geom, ref, count, tau, net)
                    meta = dict(ref=ref, cfa=cap.cfa, origin_row_col=cap.origin)
                    traces, _ = _traces(s["points"], meta, geom, results, results["E7"]["z"])
                    probes.append(dict(count=count, tau=tau, probes=traces))
                else:
                    results = {"E8":net.result(tau)}
                for method, result in results.items():
                    expected = stacks[method, count, tau][j]
                    check(np.array_equal(unpack(result["image"]), expected), "RAW replay mismatch")
                    if method == "E8" and count == cfg["frames"] and tau == cfg["tau"]:
                        for k, field in (("neff","neff"), ("fallback","fallback"), ("ref_weight","weights")):
                            values = result[field][ref] if k == "ref_weight" else result[field]
                            check(np.array_equal(unpack(values), data[k][-1,j]), f"Diagnostic {k}")
    target = bench.luma(develop(pack(data["truth"])))
    row, _ = bench._summarize(data, initial, 0, s["name"], ("epoch0", 8, 1.), target, s["seeds"])
    _png(folder/"initial.png", develop(pack(initial["outputs"][0,0])), verify)
    return dict(name=s["name"], clean_sha256=clean_hash, initial=row, inspections=probes)


def run(out=OUT, verify=False):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    out = Path(out)
    record = training_record()
    summary = read(out/"benchmark/summary.json")
    check(summary["sources"] == bench._sources() and summary["config"] == bench.config(), "Stale study")
    reserved = {d["clean_sha256"] for d in record["draws"]}
    result = dict(model_sha256=record["model_sha256"], scenes=[], verdict=verdict(summary))
    for s in summary["scenes"]:
        item = _scene(out, s, summary["config"], verify, reserved)
        result["scenes"].append(item)
        reserved.add(item["clean_sha256"])
        print("Replayed", s["name"], "including initial checkpoint", flush=True)
    path = out/"analysis/summary.json"
    if verify:
        check(read(path) == result, "Analysis mismatch")
    else:
        write_json(path, result)
    return result


if __name__ == "__main__":
    print(run()["verdict"])
