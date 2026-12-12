"""Alignment and noise propagation for packed, linear Bayer bursts.

Public flow is reference -> source in *full sensor pixels*. All optical-flow
calculations use the half-resolution guide grid internally.
"""

from __future__ import annotations

import cv2
import numpy as np

from .sensor import offsets as cfa_offsets


def _guide(v, valid):
    a, b = valid[..., 1], valid[..., 2]
    g = np.where(a, v[..., 1], 0) + np.where(b, v[..., 2], 0)
    g *= np.where(a & b, np.float32(0.5), np.float32(1.0))
    missing = ~(a | b)
    if missing.any():
        # Interpolate holes only for motion estimation. Fusion still sees
        # the original per-colour validity masks.
        weights = (~missing).astype(np.float32)
        mean = cv2.blur(g, (5, 5)) / np.maximum(cv2.blur(weights, (5, 5)), 1e-6)
        g[missing] = mean[missing]
    np.clip(g, 0, 1, out=g)
    g = cv2.GaussianBlur(g, (5, 5), 0.78)
    return np.sqrt(g + np.float32(0.001)) * np.float32(254.0)


def _shift(src, dx, dy):
    matrix = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
    return cv2.warpAffine(
        src, matrix, src.shape[1::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _translation(reference, source):
    """Robust, coarse-to-fine translational registration on green guides."""
    if min(reference.shape) < 8 or min(reference.std(), source.std()) < 0.01:
        return np.zeros(2, np.float32)
    pyramid = [(reference, source)]
    while min(pyramid[-1][0].shape) >= 96 and len(pyramid) < 5:
        a, b = pyramid[-1]
        pyramid.append((cv2.pyrDown(a), cv2.pyrDown(b)))
    delta = np.zeros(2, np.float32)
    for a, b in reversed(pyramid):
        h, w = a.shape
        delta *= 2
        if max(h, w) <= 512:
            # High-pass phase correlation proposes larger shifts. Truncate
            # appearance errors so a bright moving foreground cannot dominate.
            high_a = a - cv2.GaussianBlur(a, (0, 0), 2)
            high_b = b - cv2.GaussianBlur(b, (0, 0), 2)
            guess, response = cv2.phaseCorrelate(
                high_a, high_b, cv2.createHanningWindow((w, h), cv2.CV_32F)
            )
            if (response > 0.02 and abs(guess[0]) < w / 3 and abs(guess[1]) < h / 3
                    and np.isfinite(guess).all()):
                candidate = np.array(guess, np.float32)
                if np.minimum(abs(_shift(b, *candidate) - a), 8).mean() < np.minimum(
                    abs(_shift(b, *delta) - a), 8
                ).mean():
                    delta = candidate
        # A robust translational Lucas-Kanade update using symmetric gradients.
        # Symmetry reduces bias towards an integer grid when both frames are noisy.
        ax = cv2.Sobel(a, cv2.CV_32F, 1, 0, scale=0.125)
        ay = cv2.Sobel(a, cv2.CV_32F, 0, 1, scale=0.125)
        for _ in range(5):
            warped = _shift(b, *delta)
            ix = 0.5 * (ax + cv2.Sobel(warped, cv2.CV_32F, 1, 0, scale=0.125))
            iy = 0.5 * (ay + cv2.Sobel(warped, cv2.CV_32F, 0, 1, scale=0.125))
            error = a - warped
            weight = 1 / (1 + (error / 5) ** 2)
            mx, my = int(abs(delta[0])) + 2, int(abs(delta[1])) + 2
            weight[:my] = weight[-my:] = 0
            weight[:, :mx] = weight[:, -mx:] = 0
            wx, wy = weight * ix, weight * iy
            xx, xy, yy = (wx * ix).sum(), (wx * iy).sum(), (wy * iy).sum()
            ridge = (xx + yy) * 1e-4 + 1e-5
            step = np.linalg.solve(
                np.array([[xx + ridge, xy], [xy, yy + ridge]], np.float64),
                np.array([(wx * error).sum(), (wy * error).sum()], np.float64)
            )
            if not np.isfinite(step).all():
                break
            delta += np.clip(step, -1.0, 1.0).astype(np.float32)
            if abs(step).max() < 0.018:
                break
    return delta


def _dense(a, b, shift, x, y):
    """Initialize a pyramidal field globally and keep supported refinements."""
    flow = np.empty((*a.shape, 2), np.float32)
    flow[...] = shift
    if min(a.shape) < 12 or min(a.std(), b.std()) < 0.01:
        return flow
    cv2.calcOpticalFlowFarneback(
        a, b, flow, 0.5, 5, 15, 4, 5, 1.2, cv2.OPTFLOW_USE_INITIAL_FLOW
    )
    flow[~np.isfinite(flow).all(axis=2)] = shift
    # In textureless areas an unconstrained dense solver can drift towards zero.
    # Keep the global model when local registration does not reduce error.
    local = cv2.remap(b, x + flow[..., 0], y + flow[..., 1], cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE)
    global_ = _shift(b, *shift)
    reduction = cv2.blur(abs(a - global_) - abs(a - local), (9, 9))
    support = cv2.GaussianBlur(np.clip((reduction - 0.18) / 1.4, 0, 1), (5, 5), 1)
    flow -= shift
    flow *= support[..., None]
    flow += shift
    return flow


def _resample_plane(value, var, valid, dx, dy, out, out_var, out_valid):
    """Bilinear interpolation, exact squared-coefficient variance, bounded scratch."""
    h, w = value.shape
    x = np.arange(w, dtype=np.float32)[None, :]
    for start in range(0, h, 128):
        s = slice(start, min(start + 128, h))
        y = np.arange(s.start, s.stop, dtype=np.float32)[:, None]
        sx, sy = x + dx[s], y + dy[s]
        ok = (sx >= 0) & (sy >= 0) & (sx <= w - 1) & (sy <= h - 1)
        # Clamping protects indexing only. A clamped, out-of-range source
        # never participates in fusion, even when the edge pixel is valid.
        np.clip(np.nan_to_num(sx, copy=False), 0, w - 1, out=sx)
        np.clip(np.nan_to_num(sy, copy=False), 0, h - 1, out=sy)
        x0, y0 = sx.astype(np.int32), sy.astype(np.int32)
        tx, ty = sx - x0.astype(np.float32), sy - y0.astype(np.float32)
        total = np.zeros_like(sx)
        propagated = np.zeros_like(sx)
        for j, wy in ((y0, 1 - ty), (np.minimum(y0 + 1, h - 1), ty)):
            for i, wx in ((x0, 1 - tx), (np.minimum(x0 + 1, w - 1), tx)):
                coeff = wx * wy
                total += coeff * value[j, i]
                propagated += (coeff * coeff) * var[j, i]
                ok &= (coeff == 0) | valid[j, i]
        out[s], out_var[s], out_valid[s] = total, propagated, ok


def prepare(values, variance, valid, ref=3, mode="local", flow=None, visible=None,
            *, cfa="RGGB", origin=(0, 0)):
    """Project packed frames onto the reference lattice.

    Input geometry for mode='oracle' is sampled at every individual colour,
    with shape (N,h,w,4,2) and visibility (N,h,w,4). The returned diagnostic
    flow for oracle is the cell average, not the geometry used for resampling.
    No estimated mode consumes visibility or ground-truth motion.
    """
    if mode not in ("none", "global", "local", "oracle"):
        raise ValueError("mode must be none, global, local or oracle")
    v, var = np.asarray(values, np.float32), np.asarray(variance, np.float32)
    good = np.asarray(valid, bool)
    if (v.ndim != 4 or v.shape[-1] != 4 or v.shape != var.shape
            or v.shape != good.shape or min(v.shape) < 1):
        raise ValueError("expected matching (N,h,w,4) arrays")
    n, h, w, _ = v.shape
    if not 0 <= ref < n:
        raise ValueError("reference index outside burst")
    offsets = cfa_offsets(cfa, origin)  # local CFA phases in (row, column) order
    if mode == "oracle":
        if np.shape(flow) != v.shape + (2,) or np.shape(visible) != v.shape:
            raise ValueError("oracle needs per-colour motion and visibility")
        flow, visible = np.asarray(flow, np.float32), np.asarray(visible, bool)
    elif flow is not None or visible is not None:
        raise ValueError("ground truth may only be supplied in oracle mode")
    if not (np.isfinite(v).all() and np.isfinite(var).all() and (var >= 0).all()):
        good = good & np.isfinite(v) & np.isfinite(var) & (var >= 0)
        v = np.nan_to_num(v, nan=0, posinf=0, neginf=0)
        var = np.maximum(np.nan_to_num(var, nan=0, posinf=0, neginf=0), 0)
    fields = np.zeros((n, h, w, 2), np.float32)
    fb = np.zeros((n, h, w), np.float32)
    confidence = np.ones((n, h, w), np.float32)
    result = dict(values=v, variance=var, valid=good, flow=fields, fb=fb,
                  consistency=confidence)
    if mode == "none":
        return result
    out, out_var, out_valid = np.empty_like(v), np.empty_like(var), np.empty_like(good)
    result.update(values=out, variance=out_var, valid=out_valid)
    out[ref], out_var[ref], out_valid[ref] = v[ref], var[ref], good[ref]
    if mode != "oracle":
        reference = _guide(v[ref], good[ref])
    if mode == "local":
        y, x = np.indices((h, w), dtype=np.float32)
    for i in range(n):
        if i == ref:
            continue
        if mode == "oracle":
            fields[i] = np.nan_to_num(flow[i].mean(axis=2), nan=0, posinf=0, neginf=0)
        else:
            source = _guide(v[i], good[i])
            delta = _translation(reference, source)
            if mode == "global":
                fields[i] = 2 * delta
            else:
                forward = _dense(reference, source, delta, x, y)
                reverse = _dense(source, reference, -delta, x, y)
                px, py = x + forward[..., 0], y + forward[..., 1]
                reverse_at_source = cv2.remap(
                    reverse, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                )
                fields[i] = 2 * forward
                error = 2 * np.linalg.norm(forward + reverse_at_source, axis=-1)
                inside = (px >= 0) & (py >= 0) & (px <= w - 1) & (py <= h - 1)
                fb[i] = np.where(inside, error, 2 * np.hypot(h, w))
                confidence[i] = np.where(inside, 1 / (1 + (error / 1.5) ** 2), 0)
        for channel, (cy, cx) in enumerate(offsets):
            if mode == "oracle":
                displacement = flow[i, ..., channel, :] * np.float32(0.5)
            elif mode == "local":
                # Evaluate the same vector field at the physical CFA locations.
                displacement = _shift(forward, (cx - 0.5) / 2, (cy - 0.5) / 2)
            else:
                displacement = np.broadcast_to(delta, (h, w, 2))
            k = (i, slice(None), slice(None), channel)
            _resample_plane(v[k], var[k], good[k], displacement[..., 0],
                            displacement[..., 1], out[k], out_var[k], out_valid[k])
        if mode == "oracle":
            out_valid[i] &= visible[i]
    return result
