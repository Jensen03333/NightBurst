"""Export one burst as human-viewable images plus auditable numerical arrays."""
from __future__ import annotations

from pathlib import Path
import hashlib
import secrets
import shutil
import time

import cv2
import numpy as np

from .experiment import hardware, write_csv, write_json
from .pipeline import METHODS, Pipeline, source_hash
from .sensor import unpack, pack, offsets
from .web import png


def heat(value, limit):
    ramp = (np.clip(value / limit, 0, 1) * 255).astype(np.uint8)
    return cv2.applyColorMap(ramp, cv2.COLORMAP_VIRIDIS)[..., ::-1]


def blind_set(out):
    """Export shuffled anonymous PNGs after timings, keeping the key outside the scoring folder."""
    folder = out / "blind"
    folder.mkdir(exist_ok=True)
    rng = secrets.SystemRandom()
    names = list(METHODS)
    rng.shuffle(names)
    mapping, scores = {}, []
    for j, method in enumerate(names):
        label = f"P{j+1:02d}"
        shutil.copyfile(out / f"{method}.png", folder / f"{label}.png")
        mapping[label] = method
        scores.append(dict(image=label, reviewer="", ghosting="", noise="", detail="", chroma="", note=""))
    write_csv(folder / "scores.csv", scores)
    write_json(out / "reveal_after_scoring.json", mapping)


def pixel_traces(c, points, geom, result):
    rows = []
    phases = offsets(c.cfa, c.origin)
    for label, (x, y) in points.items():
        k = (y//2, x//2, phases.index((y % 2, x % 2)))
        for i in range(len(c.dn)):
            pos = (i,) + k
            rows.append(dict(point=label, x=x, y=y, channel=("R","Gr","Gb","B")[k[2]],
                         frame=i, reference=i == c.ref, value=float(geom["values"][pos]),
                         variance=float(geom["variance"][pos]), valid=bool(geom["valid"][pos]),
                         fb=float(geom["fb"][pos[:-1]]), consistency=float(geom["consistency"][pos[:-1]]),
                         z=float(result["z"][pos]), weight=float(result["weights"][pos]),
                         output=float(result["image"][k]), neff=float(result["neff"][k]),
                         invalid=bool(result["invalid"][k]), fallback=bool(result["fallback"][k])))
    return rows


def export_burst(c, out, scene=None, tau=1., decode_s=None):
    """Profile the first E7 pass separately from writing files and other baselines."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    p = Pipeline(c)
    result = p.result("E7", tau=tau)
    t_isp = time.perf_counter()
    rgb = c.render(result["image"])
    end = time.perf_counter()
    times = dict(p.times, isp_s=end-t_isp, decode_or_simulation_s=decode_s,
                 first_pass_s=end-t, total_with_input_s=None if decode_s is None else decode_s+end-t)
    def save(name, image):
        (out / f"{name}.png").write_bytes(png(image))
    def mosaic(data):
        return unpack(data, c.cfa, c.origin)
    save("E7", rgb)
    np.save(out / "fused_linear.npy", mosaic(result["image"]))
    for key in ("invalid", "fallback"):
        save(key, np.repeat((mosaic(result[key]) * np.uint8(255))[..., None], 3, axis=2))
    neff = mosaic(result["neff"])
    save("neff", heat(neff, p.n))
    geom = p.geometry("E7")
    values, variances, valid = p.inputs
    i = 0 if p.ref else p.n-1
    for name, data in (("before", values), ("after", geom["values"])):
        save("absdiff_" + name, heat(mosaic(abs(data[i]-values[p.ref])), 0.08))
    save("fb", heat(geom["fb"][i], 4))
    save("aligned", c.render(geom["values"][i]))
    save("rejected", heat(1.0-mosaic(geom["valid"][i]), 1.0))
    # Float32 fields stay lossless in the archive. Memory does not grow with
    # the number of exported methods because each compressed array is streamed.
    np.savez_compressed(out / "acquisition.npz", dn=c.dn, values=values, variance=variances,
                        valid=valid, saturated=p.saturated, **({"gains": c.gains} if c.gains is not None else {}))
    np.savez_compressed(out / "projection.npz", **geom)
    np.savez_compressed(out / "fusion.npz", **result)
    if scene is not None:
        write_csv(out / "points.csv", pixel_traces(c, scene["points"], geom, result))
        save("clean", c.render(pack(scene["clean"][c.ref], c.cfa)))
        np.savez_compressed(out / "truth.npz", clean=scene["clean"], signal=scene["signal"],
                            flow=scene["flow"], visible=scene["visible"], **scene["masks"])
    compare = []
    for method in METHODS:
        if method != "E7":
            im = c.render(p.result(method, tau=tau)["image"])
            save(method, im)
        else:
            im = rgb
        if method in ("E0", "E2", "E7"):
            compare.append(im)
    save("comparison", np.concatenate(compare, axis=1))
    if c.metadata.get("source") == "dng":
        blind_set(out)
    usable = ~result["invalid"]
    summary = dict(neff_p10_p50_p90=np.percentile(result["neff"][usable], [10, 50, 90]).tolist()
                   if usable.any() else None,
                   fallback_fraction=float(result["fallback"][usable].mean()) if usable.any() else None,
                   invalid_fraction=float(1 - usable.mean()))
    write_json(out / "metadata.json", dict(input=c.metadata, shape=c.dn.shape, ref=c.ref,
                points=scene["points"] if scene is not None else None,
                source_sha256=source_hash(), dn_sha256=hashlib.sha256(c.dn.tobytes()).hexdigest(),
                tau=tau, method="E7", cfa=c.cfa,
                origin_row_col=c.origin, wb=c.wb, ccm=c.ccm, black=c.black, white=c.white, a=c.a, b=c.b,
                diagnostics_frame=i, timings=times, summary=summary, hardware=hardware()))
    return times
