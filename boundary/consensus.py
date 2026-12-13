"""Post-hoc consistency on changed phone cells. No real motion labels are available."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from learn.assess import check, read
from nightburst.experiment import write_json
from nightburst.real import frozen_config
from . import phone
from .match import OUT


def assess(meta, gs, results, record):
    """Compare each altered RAW sample to other frames, excluding it and the reference."""
    i, ref = record["frame"], meta["ref"]
    old, new = gs["E8H"], gs["E9"]
    diff = np.linalg.norm(old["flow"][i]-new["flow"][i], axis=-1)
    mask = diff >= phone.CHANGE_THRESHOLD
    check(int(mask.sum()) == record["changed_cells"] and i != ref, "Wrong changed cells")
    # The target is always the old unmodified registration of the other frames.
    # It is an agreement statistic, not an independent ground-truth exposure.
    voters = [j for j in range(len(old["flow"])) if j not in (i, ref)]
    common = old["valid"][ref] & old["valid"][i] & new["valid"][i] & mask[..., None]
    eligible = old["valid"][voters] & (old["consistency"][voters, ..., None] > 0)
    common &= eligible.sum(axis=0) >= 3
    count = int(common.sum())
    row = dict(frame=i, changed_cells=record["changed_cells"], sites=count,
               point=[record["peak_x"], record["peak_y"]], methods={})
    if count == 0:
        return row
    observed = np.where(eligible[:, common], old["values"][voters][:, common], np.nan)
    target = np.nanmedian(observed, axis=0)
    for k, g in gs.items():
        err = abs(g["values"][i][common] - target)
        row["methods"][k] = dict(median=float(np.median(err)), mean=float(err.mean(dtype=float)),
            weight=float(results[k]["weights"][i][common].mean(dtype=float)),
            mean_z=float(results[k]["z"][i][common].mean(dtype=float)))
    return row


def run(out=OUT, verify=False):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    out = Path(out)
    capture = read(out/"phone/summary.json")
    rows = []
    for spec, scene in zip(frozen_config()["scenes"], capture["scenes"], strict=True):
        if not scene["local_frames"]:
            continue
        meta, gs, results = phone.solution(scene, spec)
        for entry in scene["frame_changes"]:
            if entry["local"]:
                row = assess(meta, gs, results, entry)
                rows.append(dict(id=scene["id"], title=scene["title"], **row))
        del meta, gs, results
    check(len(rows) == capture["local_frames"], "Missing auxiliary frame")
    evidence = dict(rows=rows, posthoc=True, used_for_decision=False)
    file = out/"phone/consensus.json"
    if verify:
        check(read(file) == evidence, "Phone agreement data changed")
    else:
        write_json(file, evidence)
    return evidence


if __name__ == "__main__":
    print(run())
