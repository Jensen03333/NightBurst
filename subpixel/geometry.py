"""Two-motion registration and texture-weighted same-colour Keys interpolation.

Only the noisy input pair enters a motion estimate. All public displacement and
round-trip errors are in full-resolution sensor pixels, as in nightburst.align.
"""
from __future__ import annotations

import cv2
import numpy as np

from compact.fusion import texture
from nightburst.align import _guide, _resample_plane, _shift
from nightburst.sensor import offsets


def _spectrum(a):
    high = a - cv2.GaussianBlur(a, (0, 0), 2)
    return np.fft.rfft2(high)


def _peaks(reference_spectrum, source):
    """Find two separated, non-aliased translations in a softened phase spectrum."""
    h, w = source.shape
    if min(h, w) < 16:
        return None
    cross = reference_spectrum.conj() * _spectrum(source)
    corr = np.fft.fftshift(np.fft.irfft2(cross / (abs(cross) + 1.e-6)**.85, s=(h, w)))
    maxima = cv2.dilate(corr, np.ones((5, 5), np.uint8))
    y, x = np.nonzero((corr == maxima) & (corr > .22 * corr.max()))
    ranked = sorted(zip(corr[y, x], x-w//2, y-h//2, strict=True), reverse=True)
    if len(ranked) < 2 or ranked[1][0] < 7 * corr.std():
        return None
    if len(ranked) > 2 and ranked[2][0] >= .7*ranked[1][0]:
        return None  # ambiguous repetition or more than two strong layers
    shifts = np.array([row[1:] for row in ranked[:2]], np.float32)
    if (np.any(abs(shifts) >= np.array([w, h])/3)
            or np.linalg.norm(shifts[0]-shifts[1]) < 3):
        return None
    return shifts


def _gradient(a):
    return (cv2.Sobel(a, cv2.CV_32F, 1, 0, scale=.125),
            cv2.Sobel(a, cv2.CV_32F, 0, 1, scale=.125))


def _inside(x, y, delta):
    return ((x + delta[0] >= 0) & (x + delta[0] <= x.shape[1]-1) &
            (y + delta[1] >= 0) & (y + delta[1] <= x.shape[0]-1))


def _refine(a, b, shifts, x, y):
    """Joint robust Lucas-Kanade updates with soft competition between layers."""
    shifts = shifts.copy()
    ax, ay = _gradient(a)
    for _ in range(5):
        warped = [_shift(b, *d) for d in shifts]
        residual = [a-u for u in warped]
        costs = [cv2.blur(np.minimum(abs(e), 14.), (5, 5)) for e in residual]
        for i, delta in enumerate(shifts):
            bx, by = _gradient(warped[i])
            ix, iy = (ax + bx) * .5, (ay + by) * .5
            error = residual[i]
            weight = np.clip(.5 + (costs[1-i] - costs[i]) * .25, 0., 1.)
            weight *= _inside(x, y, delta) / (1. + (error/5.)**2)
            weight[[0, -1]] = weight[:, [0, -1]] = 0.
            wx, wy = weight*ix, weight*iy
            xx, xy, yy = (wx*ix).sum(), (wx*iy).sum(), (wy*iy).sum()
            ridge = (xx+yy)*1.e-4 + 1.e-5
            step = np.linalg.solve(np.array([[xx+ridge, xy], [xy, yy+ridge]], np.float64),
                                   np.array([(wx*error).sum(), (wy*error).sum()], np.float64))
            delta += np.clip(step, -.5, .5).astype(np.float32)
    return shifts


def _assign(a, b, shifts, x, y):
    costs = []
    for delta in shifts:
        error = np.minimum(abs(a - _shift(b, *delta)), 18.)
        cost = cv2.GaussianBlur(error, (3, 3), .8) + .5*cv2.blur(error, (5, 5))
        costs.append(np.where(_inside(x, y, delta), cost, 50.))
    # Favour the smaller translation on textureless patches and tied costs.
    small, large = np.argsort(np.linalg.norm(shifts, axis=1))
    mask = (costs[large] + 3. < costs[small]) & (costs[small] < 50.)
    mask &= cv2.medianBlur(mask.astype(np.uint8), 3).astype(bool)
    return np.where(mask[..., None], shifts[large], shifts[small])


def _motion(pipe, base):
    values, _, valid = pipe.inputs
    ref = pipe.ref
    a = _guide(values[ref], valid[ref])
    spectrum = _spectrum(a)
    y, x = np.indices(a.shape, dtype=np.float32)
    result = {k: base[k].copy() for k in ("flow", "fb", "consistency")}
    result["layered"] = np.zeros(pipe.n, bool)
    for i in range(pipe.n):
        if i == ref:
            continue
        b = _guide(values[i], valid[i])
        peaks = _peaks(spectrum, b)
        if peaks is None:
            continue
        shifts = _refine(a, b, peaks, x, y)
        forward = _assign(a, b, shifts, x, y)
        result["layered"][i] = True
        reverse = _assign(b, a, _refine(b, a, -peaks, x, y), x, y)
        px, py = x + forward[..., 0], y + forward[..., 1]
        back = cv2.remap(reverse, px, py, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
        error = 2 * np.linalg.norm(forward + back, axis=-1)
        inside = (px >= 0) & (py >= 0) & (px <= x.shape[1]-1) & (py <= y.shape[0]-1)
        result["flow"][i] = 2 * forward
        result["fb"][i] = np.where(inside, error, 2*np.hypot(*a.shape))
        result["consistency"][i] = np.where(inside, 1/(1+(error/1.5)**2), 0.)
    return result


def _weights(t):
    """Bilinear and Keys a=-1/2 coefficients at offsets -1, 0, 1, 2."""
    u = 1.-t
    zero = np.zeros_like(t)
    return ((zero, u, t, zero),
            (-.5*t*u*u, u*(1.+t-1.5*t*t), t*(1.+u-1.5*u*u), -.5*u*t*t))


def _upgrade(value, variance, valid, dx, dy, amount, out, out_var, out_valid):
    """Upgrade eligible bilinear samples, keeping the original near invalid support."""
    h, w = value.shape
    y, x = np.nonzero(out_valid & (amount > 0))
    sx, sy = x.astype(np.float32) + dx[y, x], y.astype(np.float32) + dy[y, x]
    ok = (sx >= 1) & (sx < w-2) & (sy >= 1) & (sy < h-2)
    if not ok.any():
        return
    x, y, sx, sy = x[ok], y[ok], sx[ok], sy[ok]
    x0, y0 = sx.astype(np.int32), sy.astype(np.int32)
    lx, kx = _weights(sx-x0.astype(np.float32))
    ly, ky = _weights(sy-y0.astype(np.float32))
    mix = amount[y, x]
    eligible = np.ones_like(x, bool)
    total, var = np.zeros_like(mix), np.zeros_like(mix)
    for j in range(4):
        for i in range(4):
            index = y0+j-1, x0+i-1
            eligible &= valid[index]
            # The two estimates share their inner taps. Combine coefficients
            # before squaring, retaining their covariance exactly.
            coeff = (1.-mix)*lx[i]*ly[j] + mix*kx[i]*ky[j]
            total += coeff * value[index]
            var += coeff**2 * variance[index]
    # Reject ringing outside the inner four observations instead of clipping
    # a signed estimate and accidentally retaining its propagated variance.
    inner = [value[y0+j, x0+i] for j in (0, 1) for i in (0, 1)]
    eligible &= (total >= np.minimum.reduce(inner)) & (total <= np.maximum.reduce(inner))
    target = y[eligible], x[eligible]
    out[target], out_var[target] = total[eligible], var[eligible]


def _project(pipe, linear, fields, *, cubic):
    """Use a precomputed linear projection when only the kernel changes."""
    v, var, good = pipe.inputs
    ref = pipe.ref
    phases = offsets(pipe.capture.cfa, pipe.capture.origin)
    result = dict(linear, **fields)
    out, out_var, out_valid = [linear[k].copy() for k in ("values", "variance", "valid")]
    result.update(values=out, variance=out_var, valid=out_valid)
    if cubic:
        mix = .25 * texture(v[ref], var[ref], good[ref])
    for i in range(pipe.n):
        if i == ref:
            continue
        layered = "layered" in result and result["layered"][i]
        if not layered and not cubic:
            continue
        flow = result["flow"][i] * .5
        for channel, (cy, cx) in enumerate(phases):
            # Never interpolate a vector through a depth discontinuity between
            # fitted layers. All four sites use the closest guide cell's label.
            disp = flow if layered else _shift(flow, (cx-.5)/2, (cy-.5)/2)
            key = (i, slice(None), slice(None), channel)
            args = v[key], var[key], good[key], disp[..., 0], disp[..., 1]
            dst = out[key], out_var[key], out_valid[key]
            if fields and layered:
                _resample_plane(*args, *dst)
            if cubic:
                _upgrade(*args, mix[..., channel], *dst)
    return result


def variants(pipe):
    base = pipe.geometry("E7")
    linear = _project(pipe, base, _motion(pipe, base), cubic=False)
    return dict(E8G=base, FLOW=linear, CUBIC=_project(pipe, base, {}, cubic=True),
                E8H=_project(pipe, linear, {}, cubic=True))


def project(pipe, *, motion=True, resample=True):
    base = pipe.geometry("E7")
    if not (motion or resample):
        return base
    return _project(pipe, base, _motion(pipe, base) if motion else {}, cubic=resample)
