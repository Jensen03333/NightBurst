"""Repetition-based estimates. No evaluation mask is ever passed into normal inference."""
from __future__ import annotations

import cv2
import numpy as np

from .sensor import pack


def luma(rgb):
    return cv2.transform(rgb.astype(np.float32), np.array([[0.2126, 0.7152, 0.0722]], np.float32))


def ssim_y(a, b):
    """Gaussian-window SSIM on 8-bit display luma, excluding a five-pixel border."""
    def blur(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)
    u, v = blur(a), blur(b)
    vu, vv = blur(a * a) - u * u, blur(b * b) - v * v
    cov = blur(a * b) - u * v
    c1, c2 = 2.55**2, 7.65**2
    score = ((2*u*v+c1)*(2*cov+c2)) / ((u*u+v*v+c1)*(vu+vv+c2))
    return float(score[5:-5, 5:-5].mean())


def edge_width(raw, roi):
    """Median horizontal 10–90% transition of the calibrated neutral slanted edge."""
    ys, xs = np.nonzero(roi)
    if len(ys) == 0:
        raise ValueError("Empty edge ROI")
    crop = raw[ys.min():ys.max()+1, xs.min():xs.max()+1]
    widths = []
    for row in crop:
        base = np.median(row[:max(2, len(row)//5)])
        peak = np.median(row[-max(2, len(row)//5):])
        if peak - base < 0.05:
            continue
        z = (row - base) / (peak - base)
        # Locate the dominant crossing, then bracket it on its own slope.
        mid = np.flatnonzero((z[:-1] < 0.5) & (z[1:] >= 0.5))
        if not len(mid):
            continue
        pivot = int(mid[np.argmin(abs(mid - (len(row)-1)/2))])
        lo = np.flatnonzero(z[:pivot+1] <= 0.1)
        hi = np.flatnonzero(z[pivot+1:] >= 0.9)
        if not len(lo) or not len(hi):
            continue
        i, j = lo[-1], hi[0] + pivot + 1
        left = i + (0.1 - z[i]) / (z[i+1] - z[i])
        right = j - (z[j] - 0.9) / (z[j] - z[j-1])
        widths.append(right - left)
    if not widths:
        raise ValueError("No measurable slanted edge")
    return float(np.median(widths))


def sign_contrast(raw, roi):
    low, high = np.percentile(raw[roi], [10, 90])
    return float((high - low) / max(high + low, 1e-9))


class Repeated:
    """Welford accumulation in linear units, one statistic per sensor site."""
    def __init__(self, shape):
        self.mean = np.zeros(shape, np.float64)
        self.m2 = np.zeros_like(self.mean)
        self.n = 0
        self.ssim = []
        self.psnr = []
        self.neff = []
        self.fallback = []
        self.motion_neff = []
        self.invalid = []

    def add_raw(self, raw):
        self.n += 1
        delta = raw - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (raw - self.mean)

    def std(self):
        if self.n < 2:
            raise ValueError("At least two independent noise draws are required")
        return np.sqrt(np.maximum(self.m2 / (self.n-1), 0))

    def add(self, raw, result, truth, valid, motion, displayed, reference):
        self.add_raw(raw)
        err = raw[valid].astype(float) - truth[valid]
        self.psnr.append(-10*np.log10(max(1e-20, np.mean(err**2))))
        self.ssim.append(ssim_y(displayed, reference))
        good = ~result["invalid"]
        self.neff.append(float(result["neff"][good].mean()))
        self.fallback.append(float(result["fallback"][good].mean()))
        self.motion_neff.append(float(result["neff"][good & motion].mean()))
        self.invalid.append(1.0 - float(good.mean()))

    def summarize(self, truth, masks, valid):
        bias = self.mean - truth
        absbias = abs(bias)
        flat = pack(masks["flat"] & valid)
        shifts = [float(ch[sel].mean()) for ch, sel in
                  zip(np.moveaxis(pack(bias), -1, 0), np.moveaxis(flat, -1, 0))]
        out = dict(repeats=self.n,
                   wall_sigma=float(self.std()[masks["wall"] & valid].mean()),
                   motion_mae=float(absbias[masks["motion"] & valid].mean()),
                   occluded_mae=float(absbias[masks["occluded"] & valid].mean()),
                   revealed_mae=float(absbias[masks["revealed"] & valid].mean()),
                   edge_px=edge_width(self.mean, masks["edge"]),
                   sign_contrast=sign_contrast(self.mean, masks["sign"] & valid),
                   psnr_db=float(np.mean(self.psnr)), psnr_sd=float(np.std(self.psnr, ddof=1)),
                   ssim_y=float(np.mean(self.ssim)), neff=float(np.mean(self.neff)),
                   motion_neff=float(np.mean(self.motion_neff)),
                   fallback_rate=float(np.mean(self.fallback)), invalid_rate=float(np.mean(self.invalid)))
        out.update(dict(zip(("shift_r", "shift_gr", "shift_gb", "shift_b"), shifts)))
        return out


def fit_noise(raw_stat, masks):
    """Static grey patches. Average per-site temporal variances before fitting."""
    mu, var = pack(raw_stat.mean), pack(raw_stat.std() ** 2)
    rois = [pack(masks[f"gray_{j}"]) for j in range(5)]
    fits = {}
    for k, name in enumerate(("R", "Gr", "Gb", "B")):
        x = np.array([mu[..., k][m[..., k]].mean() for m in rois])
        y = np.array([var[..., k][m[..., k]].mean() for m in rois])
        a, b = np.polyfit(x, y, 1)
        fits[name] = dict(x=x.tolist(), var=y.tolist(), a=float(a), b=float(b),
                          rmse=float(np.mean((a*x+b-y)**2)**0.5))
    return fits


def matched_curves(rows, methods=("E1", "E5", "E6", "E7")):
    """Interpolate only inside measured common noise support. No extrapolation."""
    curves = {}
    for m in methods:
        pts = [(r["wall_sigma"], r["motion_mae"], r["sign_contrast"], r["edge_px"])
               for r in rows if r["method"] == m and r["count"] == (1 if m == "E1" else 8)]
        if not pts:
            return None
        curves[m] = np.array(sorted(pts))
    low = max(points[0, 0] for points in curves.values())
    high = min(points[-1, 0] for points in curves.values())
    if low > high:
        return None
    target = (low + high) / 2
    result = {}
    for m, p in curves.items():
        result[m] = dict(zip(("motion_mae", "sign_contrast", "edge_px"),
                             [float(np.interp(target, p[:, 0], v)) for v in p[:, 1:].T]))
    return dict(low=float(low), high=float(high), sigma=float(target), interpolated=result)
