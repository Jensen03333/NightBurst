"""Fit six constrained coefficients using a clean reference only as the target."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from learn import train as prior
from nightburst.experiment import hardware, write_csv, write_json
from nightburst.pipeline import Pipeline, source_hash
from nightburst.sensor import pack
from nightburst.synthetic import simulate
from .fusion import CONFIG, MODEL, ROOT, Observations, features, pack_model, texture

DEFAULT = ROOT/"results/compact/training"
RECORD = ROOT/"models/e8f-training.json"
STABILITY = .12  # selected on market, before either independent scene was measured


def config():
    return json.loads(CONFIG.read_bytes())


def sources():
    names = ("compact/fusion.py", "compact/train.py", "compact/network.py", "configs/compact.json",
             "learn/fusion.py", "learn/network.py", "learn/train.py", "contour/fusion.py",
             "contour/scenes.py", "refine/scenes.py", "requirements-e8.lock")
    return dict(nightburst=source_hash(),**{n:hashlib.sha256((ROOT/n).read_bytes().replace(
        b"\r\n",b"\n")).hexdigest() for n in names})


def initial():
    return pack_model([[1.,1.,1.],[1.,1.,1.]])


def design(obs):
    """Observations are already registered. Sample individual sites after context."""
    activity = texture(obs.r, obs.vr, obs.good)
    for i in obs.indices:
        value, precision, energy, q, _ = features(obs,i)
        t = activity if i != obs.ref else np.zeros_like(activity)
        # The fourth (flat and consistent) coefficient is always one.
        yield np.stack((value,precision,energy,t*(1.-q),(1.-t)*q,t*q),axis=-1)


def samples(cfg, rows):
    from .network import torch
    datasets = {"train":[], "validation":[]}
    scene, name = None, None
    for first,second in zip(rows[::2],rows[1::2],strict=True):
        if any(first[k] != second[k] for k in ("name","split","a","b")):
            raise ValueError("Incompatible repeat pair")
        if name != first["name"]:
            name = first["name"]
            scene = prior._scene(name,cfg["size"])
        pair = []
        target = pack(scene["clean"][cfg["ref"]])
        for row in (first,second):
            cap = simulate(scene,row["seed"],row["a"],row["b"])
            if cap.ref != cfg["ref"] or cap.cfa != "RGGB" or len(cap.dn) != cfg["frames"]:
                raise ValueError("Unregistered training geometry")
            pair.append(Observations(Pipeline(cap).geometry("E7"),cap.ref))
            row.update(clean_sha256=hashlib.sha256(np.ascontiguousarray(scene["clean"])).hexdigest(),
                       dn_sha256=hashlib.sha256(np.ascontiguousarray(cap.dn)).hexdigest())
        valid = np.flatnonzero(pair[0].good & pair[1].good & (target < 1.))
        rng = np.random.default_rng(first["seed"]+cfg["training"]["init_seed"])
        chosen = rng.choice(valid,cfg["training"]["samples_per_draw"],replace=False)
        values, variances = [], []
        for row, obs in zip((first,second),pair,strict=True):
            values.append(np.stack([a.reshape(-1,6)[chosen] for a in design(obs)],axis=1))
            variances.append(obs.vr.ravel()[chosen])
            row["selection_sha256"] = hashlib.sha256(chosen.astype("<i8")).hexdigest()
        datasets[first["split"]].append((np.stack(values,axis=1),target.ravel()[chosen],
                                         np.stack(variances,axis=1)))
    return {k:tuple(torch.from_numpy(np.concatenate(v)) for v in zip(*rows,strict=True))
            for k,rows in datasets.items()}


def train(out=DEFAULT,stability=STABILITY):
    from .network import Gate, objective, torch
    t0 = perf_counter()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cfg = config()
    opts = cfg["training"]
    hashes = sources()
    torch.manual_seed(opts["init_seed"])
    rows = prior.plan(cfg)
    data = samples(cfg, rows)
    model = Gate()
    optim = torch.optim.Adam(model.parameters(),lr=opts["lr"])
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)

    def loss(split, update=False):
        inputs, truth, var = data[split]
        n = len(truth)
        order = torch.randperm(n) if update else torch.arange(n)
        running = 0.
        with torch.set_grad_enabled(update):
            for ix in order.split(opts["batch"]//2):
                pred, _ = model(inputs[ix].flatten(0,1))
                cost = objective(pred.view(-1,2),truth[ix],var[ix],stability)
                if not torch.isfinite(cost):
                    raise ValueError("Non-finite loss")
                if update:
                    optim.zero_grad(set_to_none=True)
                    cost.backward()
                    optim.step()
                running += cost.item()*len(ix)
        return running/n

    history, minimum = [], float("inf")
    for k in range(opts["epochs"]+1):
        fit, validation = loss("train",k>0), loss("validation")
        history.append(dict(epoch=k,train=fit,validation=validation))
        if k and validation < minimum:
            selected, minimum = k,validation
            prior.save_weights(out/"best.json", model)
        print(f"{k:2} training {fit:.8f} validation {validation:.8f}",flush=True)
    if hashes != sources():
        raise ValueError("Training sources changed")
    record = dict(history=history,selected=selected,draws=rows,config=cfg,sources=hashes,
                  samples={k:2*len(v[0]) for k,v in data.items()},parameters=6,stability=stability,
                  torch=torch.__version__,elapsed_s=perf_counter()-t0,hardware=hardware(),
                  model_sha256=prior.sha(out/"best.json"))
    write_json(out/"summary.json",record)
    write_csv(out/"loss.csv",history)
    print("Selected",selected,record["model_sha256"],record["hardware"],flush=True)
    return record


def record():
    saved = json.loads(RECORD.read_bytes())
    cfg = config()
    if (saved["config"] != cfg or saved["sources"] != sources() or saved["stability"] != STABILITY
            or saved["model_sha256"] != prior.sha(MODEL)):
        raise ValueError("Changed training inputs or weights")
    history = saved["history"]
    if ([r["epoch"] for r in history] != list(range(cfg["training"]["epochs"]+1))
            or saved["selected"] != min(history[1:],key=lambda r:r["validation"])["epoch"]):
        raise ValueError("Unexpected model selection")
    groups = {"train":set(),"validation":set()}
    for spec,row in zip(prior.plan(cfg),saved["draws"],strict=True):
        if any(row[k]!=v for k,v in spec.items()):
            raise ValueError("Unexpected training sequence")
        groups[row["split"]].add(row["clean_sha256"])
    if (not groups["train"].isdisjoint(groups["validation"])
            or len(groups["train"]) != 4 or len(groups["validation"]) != 1):
        raise ValueError("Scene leakage")
    return saved


def replay(out=DEFAULT):
    saved = record()
    current = train(out)
    for k in ("model_sha256","history","selected","draws","samples","parameters","config","sources","stability"):
        if current[k] != saved[k]:
            raise ValueError("Training replay mismatch: "+k)
    return current["model_sha256"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=DEFAULT)
    args = parser.parse_args()
    train(args.out)
