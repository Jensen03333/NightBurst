"""Deterministic CPU training. The two test renders are never imported here."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from contour.scenes import make_holdout as river_scene
from nightburst.experiment import hardware, write_csv, write_json
from nightburst.pipeline import Pipeline, source_hash
from nightburst.scene import make_scene
from nightburst.sensor import pack
from nightburst.synthetic import simulate
from refine.scenes import make_holdout as city_scene
from .fusion import Observations, ROOT

CONFIG = ROOT / "configs/learn.json"
DEFAULT = ROOT / "results/learn/training"
TRAIN = ("street", "tram", "rain", "ferry")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_weights(path, net):
    # Fixed UTF-8/LF bytes on every platform, independent of Git checkout policy.
    payload = json.dumps(net.export(), allow_nan=False, separators=(",", ":"))
    path.write_bytes((payload+"\n").encode("utf8"))


def sources():
    files = ("learn/fusion.py", "learn/train.py", "learn/network.py", "configs/learn.json",
             "contour/scenes.py", "contour/fusion.py", "refine/scenes.py", "requirements-e8.lock")
    def source_digest(k):
        return hashlib.sha256((ROOT/k).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return dict(nightburst=source_hash(), **{k: source_digest(k) for k in files})


def plan(cfg):
    opts = cfg["training"]
    validation, = [s for s in cfg["eval_scenes"] if s["role"] == "validation"]
    if tuple(opts["scenes"]) != TRAIN or validation["name"] != "market":
        raise ValueError("Only approved training and validation groups are allowed")
    seen = set(TRAIN) | {"market"}
    for spec in cfg["eval_scenes"]:
        if spec["role"] == "holdout":
            if spec["name"] in seen or [spec["a"], spec["b"]] in opts["noise"]:
                raise ValueError("Holdout overlaps training/validation")
            seen.add(spec["name"])
    rows = []
    for name in TRAIN:
        for a, b in opts["noise"]:
            for _ in range(opts["copies"]):
                rows.append(dict(split="train", name=name, seed=opts["seed"]+len(rows), a=a, b=b))
    for i in range(opts["validation_copies"]):
        rows.append(dict(split="validation", name="market", seed=opts["validation_seed"]+i,
                         a=validation["a"], b=validation["b"]))
    seeds = [r["seed"] for r in rows]
    for s in cfg["eval_scenes"]:
        seeds.extend(range(s["seed"], s["seed"]+cfg["repeats"]))
    if len(set(seeds)) != len(seeds):
        raise ValueError("Overlapping noise draws")
    return rows


def _scene(name, size):
    if name == "street":
        return make_scene(*size, 0)
    if name in ("tram", "rain"):
        return city_scene(name)
    if name in ("ferry", "market"):
        return river_scene(name)
    raise ValueError("This scene is not available to training")


def _patches(scene, row, opts):
    ref = scene["ref"]
    cap = simulate(scene, row["seed"], row["a"], row["b"])
    obs = Observations(Pipeline(cap).geometry("E7"), ref)
    truth = pack(scene["clean"][ref])
    good = obs.good & (truth < 1.)
    rng = np.random.default_rng(row["seed"]+10**6)
    # Half uniform, half centred on strong noisy same-phase gradients. No oracle masks.
    side, count = opts["side"]+2, opts["patches"]
    h, w, phases = obs.r.shape
    grad = sum(abs(d) for d in np.gradient(obs.r, axis=(0, 1)))
    grad[~obs.good] = 0.
    margins = side//2
    candidates = grad[margins:h-margins, margins:w-margins]
    strong = np.argwhere(candidates >= np.quantile(candidates, .92))
    coords = [(rng.integers(h-side+1), rng.integers(w-side+1), rng.integers(phases))
              for _ in range(count//2)]
    coords.extend(strong[rng.integers(len(strong), size=count-len(coords))])
    locations = [(slice(y,y+side), slice(x,x+side), p) for y,x,p in coords]
    def crop(a):
        return np.stack([a[k] for k in locations])
    xs, prec, vals = [], [], []
    for i in obs.indices:
        u, precision, _, x = obs.frame(i)
        xs.append(crop(x).transpose(0, 3, 1, 2))
        prec.append(crop(precision))
        vals.append(crop(u))
    data = [np.stack(col, axis=1) for col in (xs, prec, vals)]
    data.extend([crop(truth), crop(obs.vr), crop(good)])
    row.update(clean_sha256=hashlib.sha256(np.ascontiguousarray(scene["clean"])).hexdigest(),
               dn_sha256=hashlib.sha256(np.ascontiguousarray(cap.dn)).hexdigest(),
               crop_sha256=hashlib.sha256(np.asarray(coords, dtype="<i4")).hexdigest())
    return data


def dataset(cfg, rows):
    from .network import torch
    name = None
    samples = {"train": [], "validation": []}
    for row in rows:
        if row["name"] != name:
            name = row["name"]
            scene = _scene(name, cfg["size"])
            if scene["ref"] != cfg["ref"] or scene["cfa"] != "RGGB":
                raise ValueError("Incompatible training scene")
        samples[row["split"]].append(_patches(scene, row, cfg["training"]))
    return {split: tuple(torch.from_numpy(np.ascontiguousarray(np.concatenate(col)))
                         for col in zip(*items, strict=True)) for split, items in samples.items()}


def train(out=DEFAULT):
    from .network import Gate, torch, objective
    start = perf_counter()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    opts = cfg["training"]
    hashes = sources()
    torch.manual_seed(opts["init_seed"])
    rows = plan(cfg)
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    data = dataset(cfg, rows)
    net = Gate()
    save_weights(out/"initial.json", net)
    optim = torch.optim.Adam(net.parameters(), lr=opts["lr"])
    print("Parameters", sum(p.numel() for p in net.parameters()), "groups", len(rows), flush=True)

    def epoch(split, update=False):
        net.train(update)
        tensors = data[split]
        n = len(tensors[0])
        order = torch.randperm(n) if update else torch.arange(n)
        total = 0.
        with torch.set_grad_enabled(update):
            for ids in order.split(opts["batch"]):
                x, p, v, target, var, mask = (t[ids] for t in tensors)
                pred, _ = net.fuse(x, p, v, cfg["ref"])
                loss = objective(pred, target, var, mask)
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite training objective")
                if update:
                    optim.zero_grad(set_to_none=True)
                    loss.backward()
                    optim.step()
                total += loss.item()*len(ids)
        return total/n

    history, best = [], float("inf")
    for k in range(opts["epochs"]+1):
        fit = epoch("train", update=k>0)
        val = epoch("validation")
        history.append(dict(epoch=k, train=fit, validation=val))
        if k and val < best:
            best, selected = val, k
            save_weights(out/"best.json", net)
        print(f"epoch {k:02d} train {fit:.7f} val {val:.7f}", flush=True)
    if hashes != sources():
        raise RuntimeError("Training inputs changed during the run")
    result = dict(history=history, selected=selected, draws=rows, config=cfg, sources=hashes,
                  patches={k: len(t[0]) for k,t in data.items()}, torch=torch.__version__,
                  parameters=sum(p.numel() for p in net.parameters()), elapsed_s=perf_counter()-start,
                  hardware=hardware(), initial_sha256=sha(out/"initial.json"),
                  model_sha256=sha(out/"best.json"))
    write_json(out/"summary.json", result)
    write_csv(out/"loss.csv", history)
    print("Selected", selected, result["model_sha256"], result["hardware"], flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    train(parser.parse_args().out)
