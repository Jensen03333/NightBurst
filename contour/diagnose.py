"""Post-hoc factorial diagnosis on the two previous moving contours only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from copy import copy
from pathlib import Path

import cv2
import numpy as np

from nightburst.experiment import write_csv, write_json
from nightburst.pipeline import Pipeline
from nightburst.real import ROOT
from nightburst.sensor import unpack
from nightburst.synthetic import simulate
from refine.fusion import Prepared, fuse
from refine.scenes import make_holdout

CONFIG = ROOT / "configs/refine.json"
BENCHMARK = ROOT / "results/refine/benchmark"
DEFAULT = ROOT / "results/contour/diagnose"
NAMES = ("tram", "rain")
METHODS = ("E7", "GUARD", "MIX", "R1")
REGIONS = ("edge", "inner", "outer", "mixed", "pure")
PAIRS = (("R1", "E7"), ("GUARD", "E7"), ("MIX", "E7"), ("R1", "MIX"), ("R1", "GUARD"))
REF = 3


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


def _settings():
    config = _read(CONFIG)
    if (config["size"], config["ref"], config["repeats"], config["tau"]) != ([320, 192], REF, 12, 1.):
        raise ValueError("Unexpected stage-three settings")
    return [next(s for s in config["scenes"] if s["name"] == name) for name in NAMES]


def _regions(masks, valid):
    edge = valid & masks["moving_edge"]
    mixed = edge & masks["mixed"]
    pure = edge & ~mixed
    return dict(edge=edge, mixed=mixed, pure=pure, inner=pure & masks["person"],
                outer=pure & ~masks["person"])


def _ablate(prepared):
    """Reuse the exact alpha and residuals; remove only the multiplicative guard."""
    mixed = copy(prepared)
    mixed.guard = np.ones_like(prepared.guard)
    return mixed.result("R1", 1.)


def _record(setting, scene, baseline):
    seeds = np.arange(setting["seed"], setting["seed"] + 12)
    regions = _regions(scene["masks"], baseline["valid"])
    edge = regions["edge"]
    truth = scene["clean"][REF]
    shape = (len(seeds), int(edge.sum()))
    data = dict(truth=truth, seeds=seeds, **regions)
    for key in ("response", "neff"):
        data[key] = np.empty((len(METHODS), *shape), np.float32)
    frames = (shape[0], 8, shape[1])
    data["weights"] = np.empty((len(METHODS), *frames), np.float32)
    data["alpha"] = np.empty(shape, np.float32)
    for key in ("projection", "guard", "precision", "direct", "centred"):
        data[key] = np.empty(frames, np.float32)
    shared = truth < 1.
    for j, seed in enumerate(seeds):
        capture = simulate(scene, int(seed), setting["a"], setting["b"])
        shared &= capture.dn[REF] < capture.white
        geom = Pipeline(capture).geometry("E7")
        prep = Prepared(geom, REF)
        data["alpha"][j] = unpack(prep.alpha)[edge]
        for key, field in (("projection", prep.u), ("guard", prep.guard),
                           ("precision", prep.precision), ("direct", 1./(1.+prep.z**2)),
                           ("centred", 1./(1.+prep.zm**2))):
            data[key][j] = unpack(field)[:, edge]
        for m, method in enumerate(METHODS):
            if method == "E7":
                result = fuse(geom, REF, "E7", 1.)
            elif method == "MIX":
                result = _ablate(prep)
            else:
                result = prep.result(method, 1.)
            if unpack(result["invalid"])[baseline["valid"]].any():
                raise ValueError("Invalid estimate on the common benchmark support")
            image, neff = unpack(result["image"]), unpack(result["neff"])
            if method in ("E7", "R1"):
                if (not np.array_equal(image, baseline[method][j])
                        or not np.array_equal(neff, baseline[method + "_neff"][j])):
                    raise ValueError(f"{method} deviated from the archived full-frame estimate")
            data["response"][m, j] = image[edge]
            data["neff"][m, j] = neff[edge]
            data["weights"][m, j] = unpack(result["weights"])[:, edge]
    if not np.array_equal(shared, baseline["valid"]):
        raise ValueError("Benchmark validity changed")
    return data


def _statistics(values, truth):
    """Spatial means of pointwise sample SD and absolute bias, plus paired deletions."""
    x = values.astype(float)
    n = len(x)
    mu = x.mean(axis=0)
    ss = np.square(x - mu).sum(axis=0)
    leave_mu = (n * mu - x) / (n - 1)
    leave_ss = np.maximum(0., ss - (x - mu) * (x - leave_mu))
    return (float(np.sqrt(ss / (n - 1)).mean()), float(abs(mu - truth).mean()),
            np.sqrt(leave_ss / (n - 2)).mean(axis=1), abs(leave_mu - truth).mean(axis=1))


def _se(leave):
    return float(np.sqrt(len(leave) - 1) * np.std(leave))


def _measure(name, data):
    rows, paired = [], []
    for region in REGIONS:
        select = data[region][data["edge"]]
        truth = data["truth"][data[region]]
        if not select.any():
            raise ValueError(f"Empty {region} in {name}")
        def average(a):
            return float(a[:, select].mean(dtype=float))
        by_method, leave = {}, {}
        for m, method in enumerate(METHODS):
            sigma, bias, ls, lb = _statistics(data["response"][m][:, select], truth)
            leave[method] = ls, lb
            row = dict(name=name, region=region, method=method, pixels=int(select.sum()),
                       sigma=sigma, bias_mae=bias, ref_weight=average(data["weights"][m, :, REF]),
                       neff=average(data["neff"][m]),
                       blend=average(data["alpha"]) if method in ("MIX", "R1") else 0.)
            rows.append(row)
            by_method[method] = row
        for method, baseline in PAIRS:
            a, b = by_method[baseline], by_method[method]
            sa, ba = leave[baseline]
            sb, bb = leave[method]
            paired.append(dict(name=name, region=region, method=method, baseline=baseline,
                               sigma_ratio=b["sigma"]/a["sigma"], sigma_delta=b["sigma"]-a["sigma"],
                               sigma_se=_se(sb-sa), sigma_ratio_se=_se(sb/sa),
                               bias_delta=b["bias_mae"]-a["bias_mae"], bias_se=_se(bb-ba),
                               ref_weight_delta=b["ref_weight"]-a["ref_weight"],
                               neff_delta=b["neff"]-a["neff"]))
    return rows, paired


def _check_trajectories(data):
    """Rebuild all four normalized weights and signals from the common temporal factors."""
    shape = (len(data["seeds"]), 8, int(data["edge"].sum()))
    if any(not np.isfinite(a).all() for a in data.values()):
        raise ValueError("Non-finite contour trace")
    expected = dict.fromkeys(("guard", "precision", "projection", "direct", "centred"), shape)
    expected["weights"] = (len(METHODS), *shape)
    expected["alpha"] = (shape[0], shape[2])
    expected["response"] = expected["neff"] = (len(METHODS), shape[0], shape[2])
    if any(data[k].shape != target for k, target in expected.items()):
        raise ValueError("Invalid contour trace dimensions")
    if (any(data[k].min() < 0 or data[k].max() > 1.000001
            for k in ("alpha", "direct", "centred", "guard", "weights"))
            or not (data["guard"][:, REF] == 1).all() or data["precision"].min() < 0
            or not (data["precision"][:, REF] > 0).all()):
        raise ValueError("Invalid contour weight factors")
    for m, method in enumerate(METHODS):
        alpha = data["alpha"][:, None] if method in ("MIX", "R1") else 0.
        penalty = (1. - alpha) * data["direct"] + alpha * data["centred"]
        raw = penalty * data["precision"]
        if method in ("GUARD", "R1"):
            raw *= data["guard"]
        weights = raw / raw.sum(axis=1, keepdims=True)
        values = (weights * data["projection"]).sum(axis=1)
        neff = 1. / (weights**2).sum(axis=1)
        for k, target in (("weights", weights), ("neff", neff), ("response", values)):
            if not np.allclose(data[k][m], target, rtol=2e-6, atol=3e-7):
                raise ValueError(f"Cannot reconstruct {method} {k} from saved factors")


def _audit(setting, scene, baseline, data, rows):
    name = setting["name"]
    summary = _read(BENCHMARK / name / "summary.json")
    seeds = list(range(setting["seed"], setting["seed"] + 12))
    if (seeds != summary["seeds"] or seeds != data["seeds"].tolist()
            or any(setting[k] != summary[k] for k in ("name", "a", "b"))):
        raise ValueError("Benchmark noise schedule changed")
    regions = _regions(scene["masks"], baseline["valid"])
    if (not np.array_equal(baseline["truth"], data["truth"])
            or not np.array_equal(scene["clean"][REF], data["truth"])
            or not np.array_equal(scene["masks"]["moving_edge"], baseline["moving_edge"])
            or any(not np.array_equal(data[k], regions[k]) for k in REGIONS)):
        raise ValueError("Benchmark target or contour masks changed")
    for m, method in enumerate(METHODS):
        if method in ("E7", "R1"):
            for key, saved in (("response", method), ("neff", method + "_neff")):
                if not np.array_equal(data[key][m], baseline[saved][:, regions["edge"]]):
                    raise ValueError(f"Archived {method} contour trace changed")
        if method != "MIX":
            old, = (r for r in summary["rows"] if r["method"] == method
                    and r["count"] == 8 and r["tau"] == 1.)
            new, = (r for r in rows if r["region"] == "edge" and r["method"] == method)
            if any(not np.isclose(old[a], new[b], rtol=1e-6, atol=1e-12)
                   for a, b in (("edge_sigma", "sigma"), ("edge_mae", "bias_mae"))):
                raise ValueError(f"Archived {method} contour metric changed")


def _report(out, generate):
    rows, paired, scenes = [], [], []
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    for setting in _settings():
        name = setting["name"]
        scene = make_holdout(name)
        if scene["ref"] != REF or scene["cfa"] != "RGGB" or scene["clean"].shape != (8, 192, 320):
            raise ValueError("Unexpected previous scene layout")
        path = out / (name + ".npz")
        with np.load(BENCHMARK / name / "evidence.npz", allow_pickle=False) as z:
            baseline = {k: z[k] for k in ("valid", "truth", "moving_edge", "E7", "R1", "E7_neff", "R1_neff")}
        if generate:
            data = _record(setting, scene, baseline)
        else:
            with np.load(path, allow_pickle=False) as z:
                data = {k: z[k] for k in z.files}
        _check_trajectories(data)
        stats, changes = _measure(name, data)
        _audit(setting, scene, baseline, data, stats)
        if generate:
            np.savez_compressed(path, **data)
        rows.extend(stats)
        paired.extend(changes)
        scenes.append(dict(name=name, seeds=data["seeds"].tolist(), a=setting["a"], b=setting["b"],
                           sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return dict(posthoc=True, frames=8, ref=REF, repeats=12, tau=1., methods=list(METHODS),
                scenes=scenes, rows=rows, paired=paired)


def run(out: Path = DEFAULT) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    summary = _report(out, True)
    write_json(out / "summary.json", summary)
    write_csv(out / "metrics.csv", summary["rows"])
    write_csv(out / "paired.csv", summary["paired"])
    return summary


def verify(out: Path = DEFAULT) -> dict:
    out = Path(out)
    summary = _report(out, False)
    if _read(out / "summary.json") != summary:
        raise ValueError("Contour summary mismatch")
    for file, key in (("metrics.csv", "rows"), ("paired.csv", "paired")):
        with (out / file).open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if rows != [{k: str(v) for k, v in row.items()} for row in summary[key]]:
            raise ValueError(f"Contour {file} mismatch")
    return {key: len(summary[key]) for key in ("scenes", "rows", "paired")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify:
        run(args.out)
    print(verify(args.out))
