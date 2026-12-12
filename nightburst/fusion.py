"""Robust, inspectable temporal fusion on already aligned Bayer planes."""

from __future__ import annotations

from operator import index

import numpy as np


FIXED_SCALE = 0.01  # Fraction of black-to-white span, independent of signal level.
VAR_FLOOR = 1e-10
EPS = 1e-12
METHODS = ("E0", "E1", "E2", "E3", "E4", "IV", "E5", "E6", "E7")


def _spatial(image, variance, valid, tau):
    """5x5 bilateral reference baseline without cross-colour mixing."""
    h, w, _ = image.shape
    total = np.zeros_like(image)
    norm = np.zeros_like(image)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            if abs(dy) >= h or abs(dx) >= w:
                continue
            dst = (slice(max(0, -dy), min(h, h - dy)),
                   slice(max(0, -dx), min(w, w - dx)))
            src = (slice(max(0, dy), min(h, h + dy)),
                   slice(max(0, dx), min(w, w + dx)))
            delta2 = np.square(image[dst] - image[src])
            denom = tau * tau * (variance[dst] + variance[src] + EPS)
            penalty = (dx * dx + dy * dy) / (1.2 * 1.2)
            weight = np.exp(-0.5 * (penalty + delta2 / denom)) * valid[src]
            total[dst] += weight * image[src]
            norm[dst] += weight
    return np.divide(total, norm, out=image.copy(), where=valid & (norm > 0))


def fuse(aligned, ref=3, method="E7", tau=1.0, indices=None):
    """Fuse the selected frame indices and return per-site diagnostics.

    Callers supply unaligned frames for E0-E2, globally registered frames for
    E3, and the same local projection for E4, IV and E5-E7. All diagnostics
    keep the original frame axis. A false reference validity flag is retained
    as 'invalid' even if auxiliary samples provide a finite replacement.
    Optional aligned['saturated'] has shape (N,h,w,4). Its reference mask
    forces a clipped placeholder with no reported evidence or reconstruction.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}")
    if not np.isfinite(tau) or not 1e-6 <= tau <= 1e6:
        raise ValueError("tau must be finite and positive, in [1e-6,1e6]")
    tau = float(tau)
    values = np.asarray(aligned["values"], np.float32)
    variance = np.asarray(aligned["variance"], np.float32)
    valid = np.asarray(aligned["valid"], bool)
    if (values.ndim != 4 or values.shape[-1] != 4 or min(values.shape) < 1
            or variance.shape != values.shape or valid.shape != values.shape):
        raise ValueError("expected matching (N,h,w,4) arrays")
    n, h, w, _ = values.shape
    ref = index(ref)
    selected = tuple(range(n)) if indices is None else tuple(index(i) for i in indices)
    if (len(set(selected)) != len(selected) or ref not in selected
            or any(i < 0 or i >= n for i in selected)):
        raise ValueError("indices must be distinct, in range and include the reference")
    if method in ("E0", "E1"):
        selected = (ref,)
    consistency = aligned.get("consistency")
    if method == "E7" and consistency is not None:
        consistency = np.asarray(consistency, np.float32)
        if consistency.shape != (n, h, w):
            raise ValueError("expected consistency of shape (N,h,w)")
    weights = np.zeros_like(values)
    z = np.zeros_like(values)

    def frame(i):
        x, v = values[i], variance[i]
        numeric = np.isfinite(x) & np.isfinite(v) & (v >= 0)
        ok = valid[i] & numeric
        if not numeric.all():
            x = np.nan_to_num(x, nan=0, posinf=0, neginf=0)
            v = np.maximum(np.nan_to_num(v, nan=0, posinf=0, neginf=0), 0)
        return x, v, ok

    r, vr, good_ref = frame(ref)
    saturated = aligned.get("saturated")
    clipped = None
    if saturated is not None:
        if np.shape(saturated) != values.shape:
            raise ValueError("expected saturation flags of shape (N,h,w,4)")
        clipped = np.asarray(saturated[ref], bool)
        good_ref &= ~clipped
    total = np.zeros_like(r)
    norm = np.zeros_like(r)
    sum_sq = np.zeros_like(r)
    has_aux = np.zeros_like(good_ref)
    for i in range(n):
        u, vi, ok = (r, vr, good_ref) if i == ref else frame(i)
        if i != ref:
            difference = abs(u - r)
            # An invalid reference does not define a useful residual. In that
            # branch auxiliary samples use their own validity and precision.
            np.divide(difference, np.sqrt(vi + vr + EPS), out=z[i], where=good_ref & ok)
        if i not in selected:
            continue
        if method in ("E0", "E1", "E2", "E3", "E4"):
            w_i = ok.astype(np.float32)
        else:
            w_i = np.divide(ok, np.maximum(vi, VAR_FLOOR), dtype=np.float32)
            if i != ref and method != "IV":
                residual = (np.where(good_ref, difference / FIXED_SCALE, 0)
                            if method == "E5" else z[i])
                w_i /= 1 + np.square(residual / tau)
                if method == "E7" and consistency is not None:
                    factor = np.nan_to_num(consistency[i], nan=0, posinf=0, neginf=0)
                    w_i *= np.clip(factor, 0, 1)[..., None]
        if clipped is not None:
            # An occluding dark auxiliary frame cannot recover a clipped
            # highlight from the reference instant. Keep its display value.
            w_i[clipped] = 0
        weights[i] = w_i
        total += w_i * u
        norm += w_i
        sum_sq += w_i * w_i
        if i != ref:
            has_aux |= w_i > 0
    supported = norm > 0
    for i in selected:
        np.divide(weights[i], norm, out=weights[i], where=supported)
    fallback = good_ref & ~has_aux
    # Preserve the reference bit-for-bit in the single-frame and fallback
    # cases, avoiding the round-trip error of (w_ref * ref) / w_ref.
    image = np.divide(total, norm, out=r.copy(), where=supported & ~fallback)
    if method == "E1":
        image = _spatial(r, vr, good_ref, tau)
    neff = np.divide(norm * norm, sum_sq, out=np.zeros_like(r), where=sum_sq > 0)
    np.clip(neff, 0, len(selected), out=neff)
    return dict(image=image, neff=neff, fallback=fallback, invalid=~good_ref,
                weights=weights, z=z)
