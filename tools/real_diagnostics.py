"""Exploratory points chosen *after* review, kept separate from the fixed landmarks."""
from __future__ import annotations

from pathlib import Path
import json

import numpy as np

from nightburst.experiment import write_csv
from nightburst.sensor import offsets, unpack

PROBES = {
    "0127_20161107_171749_524": {"point": [444, 417], "name": "鞋面彩点", "box": [395, 382, 90, 42]},
    "33TJ_20150817_213745_517": {"point": [586, 358], "name": "饱和高光", "box": [574, 346, 24, 24]},
}


def diagnose(folder: Path, spec: dict):
    probe = PROBES.get(spec["id"])
    if not probe:
        return None
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf8"))
    cfa, origin, ref = meta["cfa"], meta["origin_row_col"], meta["ref"]
    x, y = probe["point"]
    k = offsets(cfa, origin).index((y % 2, x % 2))
    ix = (y//2, x//2, k)
    def series(archive, key):
        return archive[key][(slice(None), *ix)].copy()
    with np.load(folder / "acquisition.npz") as ac, np.load(folder / "projection.npz") as geo, \
            np.load(folder / "fusion.npz") as result:
        saturated = ac["saturated"]
        values, valid = series(geo, "values"), series(geo, "valid")
        z, weights = series(result, "z"), series(result, "weights")
        fb = geo["fb"][:, y//2, x//2].copy()
        flow = geo["flow"][:, y//2, x//2, :].copy()
        neff = unpack(result["neff"], cfa, origin)
        usable = ~unpack(result["invalid"], cfa, origin)
        output = float(result["image"][ix])
    rows = []
    for i in range(len(weights)):
        rows.append(dict(x=x, y=y, channel=("R","Gr","Gb","B")[k], frame=i, reference=i == ref,
                         raw_saturated_same_xy=bool(saturated[(i, *ix)]), aligned_valid=bool(valid[i]),
                         dx=float(flow[i, 0]), dy=float(flow[i, 1]), fb=float(fb[i]),
                         aligned=float(values[i]), z=float(z[i]), weight=float(weights[i]),
                         neff=float(neff[y,x]), output=output, invalid=not bool(usable[y,x])))
    write_csv(folder / "posthoc.csv", rows)
    def median(box):
        l, t, w, h = box
        region = np.s_[t:t+h, l:l+w]
        n = neff[region][usable[region]]
        return float(np.median(n)) if n.size else None
    return dict(**probe, reference_weight=rows[ref]["weight"], neff=rows[ref]["neff"],
                invalid=rows[ref]["invalid"], box_median=median(probe["box"]),
                flat_median=median(spec["flat"]) if spec["flat"] else None,
                reference_saturated=int(saturated[ref].sum()),
                saturated_at_same_xy=int(saturated[(slice(None), *ix)].sum()),
                frames=len(rows))
