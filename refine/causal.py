"""Intervene on reference noise with all projected auxiliary readings held fixed."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from nightburst.experiment import write_csv, write_json
from nightburst.pipeline import Pipeline
from nightburst.scene import make_scene
from nightburst.sensor import pack, unpack
from nightburst.synthetic import oracle_geometry, simulate

PILOT = 37000
SEEDS = tuple(range(PILOT + 1, PILOT + 25))
A, B, TAU = .00045, .000004, 1.
GEOMETRIES = ("frozen", "oracle")
METHODS = ("E7", "CTR", "R1")
REGIONS = ("wall", "moving_dark", "moving_edge", "revealed", "occluded")


def _digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def _regions(scene, common):
    """Truth-based labels are a scoring data product, never an inference argument."""
    masks = scene["masks"]
    person = masks["person"].astype(np.uint8)
    kernel = np.ones((5, 5), np.uint8)
    inside = cv2.erode(person, kernel).astype(bool)
    border = cv2.dilate(person, kernel).astype(bool) & ~inside
    truth = scene["clean"][scene["ref"]]
    level = pack(truth).mean(axis=-1).repeat(2, 0).repeat(2, 1)
    regions = {key: masks[key] for key in ("wall", "revealed", "occluded")}
    regions["moving_dark"] = inside & ~masks["mixed"] & (level < .05)
    regions["moving_edge"] = border
    result = {k: common & regions[k] for k in REGIONS}
    if not all(m.any() for m in result.values()):
        raise ValueError("The common support left an empty diagnostic region")
    return result


def _intervene(base, ref, value, saturated):
    """Replace only the observation and its clipping flags. Never refit variance or motion."""
    data = {k: a.view() for k, a in base.items()}
    for field, sample in (("values", value), ("saturated", saturated), ("valid", ~saturated)):
        data[field] = base[field].copy()
        data[field][ref] = sample
    for a in data.values():
        a.setflags(write=False)
    return data


def _fuse(data, ref, method):
    from .fusion import fuse
    return fuse(data, ref, method=method, tau=TAU)


def _collect():
    scene = make_scene(320, 192, variant=0)
    cap = simulate(scene, PILOT, A, B)
    ref = cap.ref
    if ref != 3 or cap.cfa != "RGGB" or cap.gains is not None or cap.bad is not None:
        raise ValueError("Expected the fixed eight-frame development layout")
    pipeline = Pipeline(cap)
    bases = {"frozen": pipeline.geometry("E7"), "oracle": oracle_geometry(pipeline, scene)}
    fingerprints = {"pilot_dn": _digest(cap.dn)}
    for label, geom in bases.items():
        fingerprints[label] = {k: _digest(a) for k, a in geom.items()}
    # Use complete synthetic captures so seed k refers to exactly the same reference
    # that the normal simulator would generate. Discard all newly drawn auxiliaries.
    dn = np.stack([simulate(scene, seed, A, B).dn[ref] for seed in SEEDS])
    samples = (dn.astype(np.float32) - cap.black) / (cap.white - cap.black)
    truth = scene["clean"][ref]
    common = (truth < 1) & unpack(pipeline.inputs[2][ref]) & np.all(dn < cap.white, axis=0)
    regions = _regions(scene, common)
    support = np.logical_or.reduce(list(regions.values()))
    evidence = dict(truth=truth, common=common, support=support, **regions,
                    ref_dn=dn, ref_mean=samples.mean(axis=0, dtype=np.float64),
                    ref_std=samples.std(axis=0, ddof=1, dtype=np.float64))
    for geometry, base in bases.items():
        for method in METHODS:
            prefix = f"{geometry}_{method}_"
            images = np.empty_like(samples)
            traces = {key: np.empty((len(SEEDS), int(support.sum())), dtype=dtype)
                      for key, dtype in (("weight", "f4"), ("neff", "f4"), ("fallback", bool))}
            for j, sample in enumerate(samples):
                aligned = _intervene(base, ref, pack(sample), pack(dn[j] >= cap.white))
                out = _fuse(aligned, ref, method)
                if unpack(out["invalid"])[common].any():
                    raise ValueError("A method removed samples from the shared support")
                images[j] = unpack(out["image"])
                traces["weight"][j] = unpack(out["weights"][ref])[support]
                for key in ("neff", "fallback"):
                    traces[key][j] = unpack(out[key])[support]
            evidence[prefix+"mean"] = images.mean(axis=0, dtype=np.float64)
            evidence[prefix+"std"] = images.std(axis=0, ddof=1, dtype=np.float64)
            evidence[prefix+"response"] = images[:, support]
            evidence.update({prefix + key: data for key, data in traces.items()})
    meta = dict(seed=PILOT, seeds=list(SEEDS), repeats=len(SEEDS), ref=ref, tau=TAU, a=A, b=B,
                width=truth.shape[1], height=truth.shape[0], variant=0, frames=len(cap.dn),
                black=cap.black, white=cap.white, common_pixels=int(common.sum()),
                covered_pixels=int(support.sum()), frozen_sha256=fingerprints)
    return evidence, meta


def _jackknife_sigma(x):
    """Mean pixel standard deviation after leaving each replicate out once."""
    n = len(x)
    if n < 3:
        raise ValueError("Need at least three reference draws")
    centered = np.square(x.astype(np.float64) - x.mean(axis=0, dtype=np.float64))
    remaining = centered.sum(axis=0) - (n / (n - 1)) * centered
    return np.sqrt(np.maximum(remaining, 0) / (n - 2)).mean(axis=1)


def _summaries(evidence, meta):
    support = evidence["support"]
    r = (evidence["ref_dn"].astype(np.float32) - meta["black"]) / (meta["white"] - meta["black"])
    n = len(meta["seeds"])
    if not np.array_equal(r.std(axis=0, ddof=1, dtype=np.float64), evidence["ref_std"]):
        raise ValueError("Input perturbation statistics disagree")
    if not np.array_equal(r.mean(axis=0, dtype=np.float64), evidence["ref_mean"]):
        raise ValueError("Input perturbation mean disagrees")
    rows, draws, paired = [], [], []
    for geometry in GEOMETRIES:
        for region in REGIONS:
            mask = evidence[region]
            idx = mask[support]
            truth = evidence["truth"][mask]
            centered = r[:, mask].astype(np.float64) - evidence["ref_mean"][mask]
            denom = np.square(centered).sum()
            if denom <= 0 or idx.sum() != mask.sum() or (mask & ~evidence["common"]).any():
                raise ValueError("Invalid support or degenerate reference perturbation")
            input_sigma = float(evidence["ref_std"][mask].mean())
            for method in METHODS:
                prefix = f"{geometry}_{method}_"
                y = evidence[prefix+"response"][:, idx].astype(np.float64)
                mu, sd = y.mean(axis=0), y.std(axis=0, ddof=1)
                if not (np.allclose(mu, evidence[prefix+"mean"][mask], rtol=0, atol=1e-12)
                        and np.allclose(sd, evidence[prefix+"std"][mask], rtol=0, atol=1e-12)):
                    raise ValueError("Reference intervention moments disagree")
                slope = float((centered * (y - mu)).sum() / denom)
                sigma = float(sd.mean())
                err = y - truth
                mae, mse = abs(err).mean(axis=1), np.square(err).mean(axis=1)
                leave_one = _jackknife_sigma(y)
                series = {key: evidence[prefix+field][:, idx].mean(axis=1, dtype=np.float64)
                          for key, field in (("ref_weight","weight"), ("neff","neff"),
                                             ("fallback_rate","fallback"))}
                info = dict(geometry=geometry, method=method, region=region, pixels=int(mask.sum()))
                rows.append(dict(info, ref_sigma=sigma, input_sigma=input_sigma, slope=slope,
                                 transmission=sigma/input_sigma, bias_mae=float(abs(mu-truth).mean()),
                                 mae=float(mae.mean()), rmse=float(np.sqrt(mse.mean())),
                                 **{k: float(v.mean()) for k, v in series.items()}))
                for j, seed in enumerate(meta["seeds"]):
                    draws.append(dict(info, seed=seed, mae=float(mae[j]), mse=float(mse[j]),
                                      leave_one_sigma=float(leave_one[j]),
                                      **{k: float(v[j]) for k, v in series.items()}))
                if method == "E7":
                    base_mae, base_sigma, base_jack = mae, sigma, leave_one
                else:
                    delta = mae-base_mae
                    jack = leave_one-base_jack
                    paired.append(dict(info, delta_mae=float(delta.mean()),
                                       delta_mae_se=float(delta.std(ddof=1)/np.sqrt(n)),
                                       delta_ref_sigma=sigma-base_sigma,
                                       delta_ref_sigma_se=float(np.sqrt(n-1)*jack.std(ddof=0))))
    return rows, draws, paired


def run(out: Path):
    """Export a single development-scene mechanism test. No fitting or holdout access."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    evidence, meta = _collect()
    rows, draws, paired = _summaries(evidence, meta)
    np.savez_compressed(out/"moments.npz", **evidence)
    write_csv(out/"draws.csv", draws)
    summary = dict(meta, rows=rows, paired=paired)
    write_json(out/"summary.json", summary)
    return summary


def verify(out: Path):
    """Recompute regional statistics from the saved traces without running any estimator."""
    out = Path(out)
    summary = json.loads((out/"summary.json").read_text(encoding="utf8"))
    if (summary["seeds"] != list(SEEDS) or summary["seed"] != PILOT or summary["ref"] != 3
            or summary["repeats"] != len(SEEDS) or summary["tau"] != TAU
            or summary["a"] != A or summary["b"] != B):
        raise ValueError("Reference intervention protocol changed")
    with np.load(out/"moments.npz", allow_pickle=False) as data:
        evidence = {key: data[key] for key in data.files}
    rows, draws, paired = _summaries(evidence, summary)
    if rows != summary["rows"] or paired != summary["paired"]:
        raise ValueError("Mismatch in reference intervention summary")
    with (out/"draws.csv").open(encoding="utf-8-sig", newline="") as stream:
        saved = list(csv.DictReader(stream))
    if saved != [{k: str(v) for k, v in row.items()} for row in draws]:
        raise ValueError("Mismatch in reference intervention draws")
    return dict(rows=len(rows), draws=len(draws), paired=len(paired))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if not args.verify:
        run(args.out)
    print(verify(args.out))
