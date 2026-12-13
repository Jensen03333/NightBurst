"""Development controls. A scaled-down old rider, with and without independent motion."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from compact.scenes import _labels
from contour.scenes import _integrate, _translate
from learn.assess import check, read
from nightburst.experiment import write_json
from nightburst.pipeline import Pipeline
from nightburst.real import ROOT
from nightburst.sensor import offsets
from nightburst.synthetic import simulate
from refine.scenes import _H, _W, _S, _REF, _linear, _targets
from subpixel.scenes import _courier, _SHAKE
from . import geometry, motion

DEFAULT = ROOT/"results/boundary/controls"
SEEDS = tuple(range(92000, 92006))


def develop(moving=True):
    background, fg, layout = _courier()
    small = fg.img.crop(fg.img.getbbox()).resize((169, 148), Image.Resampling.LANCZOS)
    fg.img = Image.new("RGBA", fg.img.size)
    fg.img.paste(small, (530, 324))
    bg = _linear(background)
    masks = {k: np.zeros((_H, _W), bool) for k in ("wall", "edge", "sign", "flat")}
    _targets(bg, layout, masks)
    opacity = np.asarray(fg.img)[..., 3].astype(np.float32)/255.
    actor = _linear(fg)*opacity[..., None]
    jitter = np.array(_SHAKE["courier"], np.int32)
    step = np.array((37, -17) if moving else (0, 0), np.int32)
    motion = (np.arange(8)-_REF)[:, None]*step
    pad = int(abs(jitter).max())
    padded = cv2.copyMakeBorder(bg, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    signal = np.empty((8, _H, _W), np.float32)
    coverage = np.empty_like(signal)
    for i, (shake, delta) in enumerate(zip(jitter, motion, strict=True)):
        x, y = pad-shake
        frame = padded[y:y+_H*_S, x:x+_W*_S]
        alpha = _translate(opacity, delta+shake)
        rgb = _integrate(frame*(1.-alpha[..., None]) + _translate(actor, delta+shake))
        for (cy, cx), k in zip(offsets(), (0, 1, 1, 2), strict=True):
            signal[i, cy::2, cx::2] = rgb[cy::2, cx::2, k]
        coverage[i] = _integrate(_translate(opacity, delta))
        if i == _REF:
            dark = rgb.max(axis=-1) < .065
    masks, flow, visible = _labels(coverage, jitter.astype(np.float32)/_S,
                                   motion.astype(np.float32)/_S, dark)
    return dict(ref=_REF, cfa="RGGB", signal=signal, clean=np.minimum(signal, 1.),
                masks=masks, flow=flow, visible=visible)


def run(out=DEFAULT, verify=False):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    reports = {}
    for name, moved in (("mini", True), ("still", False)):
        scene = develop(moved)
        rows = []
        for seed in SEEDS:
            cap = simulate(scene, seed, .00115, .000016)
            gs = geometry.variants(Pipeline(cap))
            old, new = gs["E8H"], gs["E9"]
            rows.append(dict(seed=seed, epe=motion.measure(scene, gs, cap),
                             global_count=int(old["layered"].sum()), local_count=int(new["local"].sum()),
                             changed_cells=int(np.any(old["flow"] != new["flow"], axis=-1).sum())))
        summary = {k: float(np.mean([s["epe"][k]["subject"] for s in rows])) for k in gs}
        reports[name] = dict(subject_fraction=float(scene["masks"]["person"].mean()),
                             subject_epe=summary, global_count=sum(r["global_count"] for r in rows),
                             local_count=sum(r["local_count"] for r in rows), pairs=7*len(rows), rows=rows)
        print(name, summary, reports[name]["local_count"], flush=True)
    target = Path(out)/"summary.json"
    if verify:
        check(read(target) == reports, "Development control mismatch")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        write_json(target, reports)
    return reports


if __name__ == "__main__":
    run()
