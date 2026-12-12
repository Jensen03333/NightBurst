"""Paired, per-scene estimates in linear sensor units. No inference dependencies."""
from __future__ import annotations

import numpy as np

from nightburst.metrics import edge_width, sign_contrast

METRICS = {"edge_sigma": "moving_edge", "edge_mae": "moving_edge",
           "motion_mae": "motion", "dark_sigma": "moving_dark", "wall_sigma": "wall"}


def _mean_metric(values, truth, sigma):
    if sigma:
        return float(values.std(axis=0, ddof=1).mean())
    return float(np.abs(values.mean(axis=0)-truth).mean())


def _select(data, key):
    return data["valid"] & data[key]


def summarize(data, name, method, i):
    y = data["outputs"][i].astype(np.float64)
    truth, valid = data["truth"], data["valid"]
    mean = y.mean(axis=0)
    edge = _select(data,"moving_edge")
    err = y[:,valid] - truth[valid]
    row = dict(name=name, method=method)
    for k, region in METRICS.items():
        use = _select(data,region)
        row[k] = _mean_metric(y[:,use],truth[use],k.endswith("_sigma"))
    row.update(edge_px=edge_width(mean,data["edge"]),
               sign_contrast=sign_contrast(mean, _select(data,"sign")),
               motion_neff=float(data["neff"][i][:,_select(data,"motion")].mean(dtype=np.float64)),
               edge_neff=float(data["neff"][i][:,edge].mean(dtype=np.float64)),
               edge_ref_weight=float(data["ref_weight"][i][:,edge].mean(dtype=np.float64)),
               fallback_rate=float(data["fallback"][i][:,valid].mean()),
               psnr_db=float((-10*np.log10(np.maximum(1.e-20,(err*err).mean(axis=1)))).mean()))
    return row


def paired(data, methods):
    """Jointly omit the same draw from both arms. The effect direction is R2 minus R1."""
    y = data["outputs"]
    n = y.shape[1]
    if n < 3:
        raise ValueError("At least three paired draws are needed")
    pairs = {}
    for key, region in METRICS.items():
        use = _select(data,region)
        truth = data["truth"][use]
        a,b = (y[methods.index(m)][:,use].astype(np.float64) for m in ("R1","R2"))
        def calc(x):
            return _mean_metric(x,truth,key.endswith("_sigma"))
        def contrast(keep):
            baseline, estimate = calc(a[keep]), calc(b[keep])
            if baseline <= 0:
                raise ValueError(f"Undefined relative contrast for {key}")
            return estimate / baseline, estimate - baseline
        ratio, delta = contrast(slice(None))
        leave = np.array([contrast(np.arange(n)!=i) for i in range(n)])
        se = np.sqrt((n-1)/n * np.square(leave-leave.mean(axis=0)).sum(axis=0))
        pairs[key] = dict(ratio=ratio, delta=delta, ratio_se=float(se[0]), delta_se=float(se[1]))
    return pairs


def checks(rows, speed, rules):
    """All quality and cost limits apply to each holdout separately."""
    methods = {r["method"]:r for r in rows}
    base, r, e7 = (methods[m] for m in ("R1","R2","E7"))
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError("Missing benchmark speed")
    return {k: bool(v) for k,v in dict(
        edge_sigma=r["edge_sigma"]<=base["edge_sigma"]*rules["edge_sigma_ratio_max"],
        edge_mae=r["edge_mae"]<=base["edge_mae"]*rules["edge_bias_ratio_max"],
        motion_mae=r["motion_mae"]<=base["motion_mae"]*rules["motion_bias_ratio_max"],
        motion_vs_e7=r["motion_mae"]<=e7["motion_mae"]*rules["motion_vs_e7_max"],
        dark_sigma=r["dark_sigma"]<=base["dark_sigma"]*rules["dark_sigma_ratio_max"],
        wall_sigma=r["wall_sigma"]<=base["wall_sigma"]*rules["wall_sigma_ratio_max"],
        edge_px=r["edge_px"]<=base["edge_px"]+rules["edge_growth_max_px"],
        sign_contrast=r["sign_contrast"]>=base["sign_contrast"]*rules["contrast_ratio_min"],
        motion_neff=r["motion_neff"]>=rules["neff_min"],
        fusion_speed=speed>=rules["fusion_speed_min"]).items()}
