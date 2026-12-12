"""CFA-coordinate operations and the shared, deterministic display transform."""

from __future__ import annotations

import cv2
import numpy as np

_PATTERNS = ("RGGB", "GRBG", "GBRG", "BGGR")


def offsets(cfa: str = "RGGB", origin=(0, 0)) -> tuple[tuple[int, int], ...]:
    """Return local (row, column) phases for R, green-in-R-row, green-in-B-row, B."""
    if cfa not in _PATTERNS:
        raise ValueError("cfa must be one of " + ", ".join(_PATTERNS))
    row, col = origin
    if not isinstance(row, (int, np.integer)) or not isinstance(col, (int, np.integer)):
        raise ValueError("origin requires integer row and column offsets")
    red_y, red_x = divmod(cfa.index("R"), 2)
    y, x = (red_y - int(row)) % 2, (red_x - int(col)) % 2
    return ((y, x), (y, 1 - x), (1 - y, x), (1 - y, 1 - x))


def pack(mosaic, cfa="RGGB", origin=(0, 0)):
    """Losslessly pack (..., H, W) mosaics as (..., H/2, W/2, 4)."""
    mosaic = np.asarray(mosaic)
    if mosaic.ndim < 2 or any(n % 2 or n == 0 for n in mosaic.shape[-2:]):
        raise ValueError("pack expects nonempty, even height and width")
    return np.stack(
        [mosaic[..., y::2, x::2] for y, x in offsets(cfa, origin)], axis=-1
    )


def unpack(planes, cfa="RGGB", origin=(0, 0)):
    """Invert pack without mixing colours or changing data type."""
    planes = np.asarray(planes)
    if planes.ndim < 3 or planes.shape[-1] != 4 or 0 in planes.shape[-3:-1]:
        raise ValueError("unpack expects (..., H/2, W/2, 4) planes")
    h, w = planes.shape[-3:-1]
    out = np.empty((*planes.shape[:-3], h * 2, w * 2), dtype=planes.dtype)
    for k, (y, x) in enumerate(offsets(cfa, origin)):
        out[..., y::2, x::2] = planes[..., k]
    return out


def linear_rgb(planes, cfa="RGGB", origin=(0, 0), wb=(1., 1., 1.), ccm=None):
    """Apply R/G/B or R/Gr/Gb/B gains, bilinear demosaicing and a 3x3 CCM.

    No clipping or automatic contrast. Input is linear, black-subtracted and
    scaled by white minus black. The matrix acts on RGB column vectors.
    """
    p = np.asarray(planes, dtype=np.float32)
    if p.ndim != 3 or p.shape[-1] != 4 or min(p.shape[:2]) == 0:
        raise ValueError("expected one H/2 x W/2 x 4 image")
    gains = np.asarray(wb, dtype=np.float32)
    if gains.shape == (3,):
        gains = gains[[0, 1, 1, 2]]
    if gains.shape != (4,) or not np.isfinite(gains).all() or np.any(gains <= 0):
        raise ValueError("wb requires three or four finite, positive gains")
    h, w = p.shape[:2]
    rgb = np.zeros((2 * h, 2 * w, 3), np.float32)
    for k, (y, x) in enumerate(offsets(cfa, origin)):
        rgb[y::2, x::2, (0, 1, 1, 2)[k]] = p[..., k] * gains[k]

    # REFLECT_101 preserves parity at boundaries, including a 2 x 2 mosaic.
    rb = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) * 0.25
    green = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]], np.float32) * 0.25
    for k, weights in enumerate((rb, green, rb)):
        rgb[..., k] = cv2.filter2D(
            rgb[..., k], -1, weights, borderType=cv2.BORDER_REFLECT_101
        )
    if ccm is not None:
        matrix = np.asarray(ccm, dtype=np.float32)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            raise ValueError("ccm requires a finite 3x3 RGB matrix")
        rgb = cv2.transform(rgb, matrix)
    return rgb


def develop(planes, cfa="RGGB", origin=(0, 0), wb=(1., 1., 1.), ccm=None):
    """Return a fixed-rendering uint8 RGB image with a mild global shoulder."""
    rgb = linear_rgb(planes, cfa, origin, wb, ccm)
    np.clip(rgb, 0.0, 1.0, out=rgb)
    rgb = (1.35 * rgb) / (1.0 + 0.35 * rgb)
    srgb = np.where(rgb <= 0.0031308, 12.92 * rgb,
                    1.055 * rgb ** (1.0 / 2.4) - 0.055)
    return np.rint(srgb * 255.0).clip(0, 255).astype(np.uint8)
