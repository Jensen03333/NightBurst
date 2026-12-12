"""Post-hoc offline geometry ablation. Never part of the held-out acceptance decision."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from nightburst.align import prepare
from nightburst.experiment import write_csv, write_json
from nightburst.pipeline import Pipeline
from nightburst.real import ROOT
from nightburst.sensor import pack, unpack
from nightburst.synthetic import oracle_geometry, simulate
from .fusion import fuse
from .scenes import make_holdout

CONFIG = ROOT / "configs/refine.json"
BENCHMARK = ROOT / "results/refine/benchmark"
DEFAULT = ROOT / "results/refine/attribution"
GEOMETRIES = ("estimated", "flow", "oracle")
METHODS = ("E7", "R1")
NAMES = ("tram", "rain")
MASKS = ("moving_dark", "moving_edge", "motion")
CHECKS = ("dark_sigma", "dark_mae", "motion_mae", "edge_mae", "dark_neff",
          "dark_ref_weight", "motion_neff", "ref_weight", "blend")


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


def _settings():
    cfg = _read(CONFIG)
    if (cfg["size"], cfg["ref"], cfg["repeats"], cfg["tau"]) != ([320, 192], 3, 12, 1.):
        raise ValueError("Ablation requires the frozen eight-frame operating point")
    settings = {s["name"]: s for s in cfg["scenes"] if s["role"] == "holdout"}
    if set(settings) != set(NAMES):
        raise ValueError("Unexpected holdout list")
    return [settings[name] for name in NAMES]


def _projections(p, scene):
    """Only the final projection consumes a true visibility mask."""
    estimated = p.geometry("E7")
    flow = np.stack([pack(scene["flow"][..., k], scene["cfa"]) for k in range(2)], axis=-1)
    all_visible = np.ones(flow.shape[:-1], dtype=bool)
    unmasked = prepare(*p.inputs, ref=p.ref, mode="oracle", flow=flow, visible=all_visible,
                       cfa=scene["cfa"])
    unmasked["saturated"] = p.saturated
    oracle = oracle_geometry(p, scene)
    if (not np.array_equal(oracle["valid"], unmasked["valid"] & pack(scene["visible"]))
            or any(not np.array_equal(oracle[k], unmasked[k]) for k in ("values", "variance", "consistency"))
            or not (unmasked["consistency"] == 1.).all()):
        raise ValueError("Expected a visibility-only change between true-flow controls")
    return estimated, unmasked, oracle


def _record(setting):
    name = setting["name"]
    scene = make_holdout(name)
    ref = scene["ref"]
    if ref != 3 or scene["cfa"] != "RGGB" or scene["clean"].shape != (8, 192, 320):
        raise ValueError("Unexpected holdout layout")
    seeds = np.arange(setting["seed"], setting["seed"] + 12)
    folder = BENCHMARK / name
    with np.load(folder / "evidence.npz", allow_pickle=False) as z:
        baseline = {k: z[k] for k in z.files}
    truth = scene["clean"][ref]
    if (not np.array_equal(truth, baseline["truth"])
            or any(not np.array_equal(scene["masks"][k], baseline[k]) for k in MASKS)):
        raise ValueError("Holdout assets changed")
    valid = baseline["valid"]
    masks = {k: valid & baseline[k] for k in MASKS}
    support = np.logical_or.reduce(list(masks.values()))
    shared = truth < 1.
    shape = (3, 2, len(seeds), int(support.sum()))
    evidence = {k: np.empty(shape, np.float32) for k in ("response", "neff", "weight")}
    evidence.update(truth=truth, valid=valid, seeds=seeds, **masks)
    evidence["blend"] = np.empty((3, *shape[2:]), np.float32)
    # All four CFA phases in these cells are on the same dark moving surface.
    cells = pack(masks["moving_dark"]).all(axis=-1)
    aux = np.arange(8) != ref
    evidence["dark_epe"] = np.empty((len(seeds), 7, int(cells.sum())), np.float32)
    for j, seed in enumerate(seeds):
        cap = simulate(scene, int(seed), setting["a"], setting["b"])
        shared &= cap.dn[ref] < cap.white
        p = Pipeline(cap)
        projections = _projections(p, scene)
        error = projections[0]["flow"] - projections[1]["flow"]
        evidence["dark_epe"][j] = np.linalg.norm(error[aux][:, cells], axis=-1)
        for g, geom in enumerate(projections):
            for m, method in enumerate(METHODS):
                result = fuse(geom, ref, method, tau=1.)
                if unpack(result["invalid"])[valid].any():
                    raise ValueError("Invalid result on the common benchmark support")
                image, neff = unpack(result["image"]), unpack(result["neff"])
                if g == 0 and (not np.array_equal(image, baseline[method][j])
                               or not np.array_equal(neff, baseline[method+"_neff"][j])):
                    raise ValueError(f"{name}/{seed}/{method} differs from the frozen benchmark")
                evidence["response"][g, m, j] = image[support]
                evidence["neff"][g, m, j] = neff[support]
                evidence["weight"][g, m, j] = unpack(result["weights"][ref])[support]
                if method == "R1":
                    evidence["blend"][g, j] = unpack(result["blend"])[support]
    if not np.array_equal(shared, valid):
        raise ValueError("Reference clipping support changed")
    return evidence


def _statistics(x, truth):
    """Mean pixel sample SD, bias MAE, and their paired leave-one-seed-out estimates."""
    n = len(x)
    mean = x.mean(axis=0)
    total = np.square(x-mean).sum(axis=0)
    reduced = (x.sum(axis=0) - x)/(n-1)
    m2 = np.maximum(0., total - (x-mean)*(x-reduced))
    return (float(np.sqrt(total/(n-1)).mean()), float(abs(mean-truth).mean()),
            np.sqrt(m2/(n-2)).mean(axis=1), abs(reduced-truth).mean(axis=1))


def _se(leave_one):
    return float(np.sqrt(len(leave_one)-1) * np.std(leave_one, ddof=0))


def _measure(name, data):
    support = np.logical_or.reduce([data[k] for k in MASKS])
    idx = {k: data[k][support] for k in MASKS}
    target = data["truth"][support]
    rows, paired = [], []
    for g, geometry in enumerate(GEOMETRIES):
        leave = []
        for m, method in enumerate(METHODS):
            response = data["response"][g, m].astype(float)
            def stats(region):
                mask = idx[region]
                return _statistics(response[:, mask], target[mask])
            def average(a, region):
                return float(a[:, idx[region]].mean(dtype=float))
            dark, motion, edge = (stats(k) for k in ("moving_dark", "motion", "moving_edge"))
            n, w = data["neff"][g, m], data["weight"][g, m]
            rows.append(dict(name=name, geometry=geometry, method=method, dark_sigma=dark[0],
                             dark_mae=dark[1], motion_mae=motion[1], edge_mae=edge[1],
                             dark_neff=average(n, "moving_dark"), dark_ref_weight=average(w, "moving_dark"),
                             motion_neff=average(n, "motion"), ref_weight=average(w, "motion"),
                             blend=average(data["blend"][g], "moving_dark") if method == "R1" else 0.))
            leave.append((dark[2], motion[3]))
        a, b = rows[-2:]
        paired.append(dict(name=name, geometry=geometry,
                           dark_sigma_ratio=b["dark_sigma"]/a["dark_sigma"],
                           dark_sigma_delta=b["dark_sigma"]-a["dark_sigma"],
                           dark_sigma_se=_se(leave[1][0]-leave[0][0]),
                           dark_sigma_ratio_se=_se(leave[1][0]/leave[0][0]),
                           motion_mae_delta=b["motion_mae"]-a["motion_mae"],
                           motion_mae_se=_se(leave[1][1]-leave[0][1])))
    return rows, paired


def _audit(setting, data, rows):
    name = setting["name"]
    summary = _read(BENCHMARK / name / "summary.json")
    seeds = list(range(setting["seed"], setting["seed"] + 12))
    if (seeds != summary["seeds"] or seeds != data["seeds"].tolist()
            or any(setting[k] != summary[k] for k in ("name", "a", "b"))):
        raise ValueError("Benchmark noise or seed mismatch")
    support = np.logical_or.reduce([data[k] for k in MASKS])
    shape = (3, 2, len(seeds), int(support.sum()))
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("Non-finite diagnostic array")
    for k in ("neff", "response", "weight"):
        if data[k].shape != shape:
            raise ValueError("Unexpected diagnostic shape")
    cells = int(pack(data["moving_dark"]).all(axis=-1).sum())
    if (data["dark_epe"].shape != (len(seeds), 7, cells) or cells == 0
            or data["blend"].shape != (3, *shape[2:]) or data["neff"].min() < .99999
            or data["neff"].max() > 8.00001 or np.min(data["dark_epe"]) < 0
            or any(data[k].min() < 0 or data[k].max() > 1.00001 for k in ("weight", "blend"))):
        raise ValueError("Invalid weight, blend, flow or effective frame count")
    with np.load(BENCHMARK / name / "evidence.npz", allow_pickle=False) as z:
        if (not np.array_equal(z["truth"], data["truth"]) or not np.array_equal(z["valid"], data["valid"])
                or any(not np.array_equal(data[k], z[k] & z["valid"]) for k in MASKS)):
            raise ValueError("Benchmark masks or target mismatch")
        for m, method in enumerate(METHODS):
            if (not np.array_equal(data["response"][0,m], z[method][:,support])
                    or not np.array_equal(data["neff"][0,m], z[method+"_neff"][:,support])):
                raise ValueError("Estimated trace changed")
            expected, = (r for r in summary["rows"] if r["method"] == method and r["count"] == 8
                         and r["tau"] == 1.)
            if any(not np.isclose(rows[m][k], expected[k], rtol=1e-6, atol=1e-12) for k in CHECKS):
                raise ValueError("Estimated summary disagrees with benchmark")


def _report(out, generate):
    rows, paired, diagnoses = [], [], []
    for setting in _settings():
        name = setting["name"]
        path = out / (name + ".npz")
        if generate:
            data = _record(setting)
        else:
            with np.load(path, allow_pickle=False) as z:
                data = {k: z[k] for k in z.files}
        stats, changes = _measure(name, data)
        _audit(setting, data, stats)
        if generate:
            np.savez_compressed(path, **data)
        rows.extend(stats)
        paired.extend(changes)
        diagnoses.append(dict(name=name, seeds=data["seeds"].tolist(), a=setting["a"], b=setting["b"],
                              dark_pixels=int(data["moving_dark"].sum()),
                              motion_pixels=int(data["motion"].sum()),
                              dark_flow_cells=int(data["dark_epe"].shape[-1]),
                              dark_epe_mean=float(data["dark_epe"].mean(dtype=float)),
                              dark_epe_median=float(np.median(data["dark_epe"])),
                              sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return dict(posthoc=True, frames=8, repeats=12, tau=1., ref=3, scenes=diagnoses, rows=rows, paired=paired)


def run(out: Path = DEFAULT):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    summary = _report(out, True)
    write_json(out/"summary.json", summary)
    write_csv(out/"metrics.csv", summary["rows"])
    return summary


def verify(out: Path = DEFAULT):
    out = Path(out)
    summary = _report(out, False)
    if _read(out/"summary.json") != summary:
        raise ValueError("Post-hoc geometry ablation mismatch")
    with (out/"metrics.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if rows != [{k: str(v) for k, v in row.items()} for row in summary["rows"]]:
        raise ValueError("Geometry metrics CSV mismatch")
    return dict(scenes=len(summary["scenes"]), rows=len(summary["rows"]), paired=len(summary["paired"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify:
        run(args.out)
    print(verify(args.out))
