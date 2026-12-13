"""Two-frame motion estimates with local proposals and a same-colour boundary test."""
from __future__ import annotations

import cv2
import numpy as np

from nightburst.align import _guide, _shift
from subpixel import geometry as previous

RADIUS = 36
HALF = 4


def _match(template, image, centre):
    """Peak of normalized patch correlation, with a separate runner-up."""
    x, y = centre
    r = RADIUS + HALF
    left, top = max(0, x-r), max(0, y-r)
    window = image[top:y+r+1, left:x+r+1]
    if np.ptp(template) < .01:
        return None
    scores = cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED)
    _, peak, _, (px, py) = cv2.minMaxLoc(scores)
    if peak < .82:
        return None
    scores[max(0, py-2):py+3, max(0, px-2):px+3] = -1.
    if scores.max() > peak - .055:
        return None
    return left+px+HALF, top+py+HALF


def _propose(a, b, bg):
    """Require nearby, reciprocal, individually distinctive patch correspondences."""
    h, w = a.shape
    if min(h, w) < 2*HALF+3:
        return None
    residual = np.minimum(abs(a-_shift(b, *bg)), 22.)
    keep = (cv2.blur(residual, (5, 5)) > 5.).astype(np.uint8)
    keep[:HALF] = keep[-HALF:] = 0
    keep[:, :HALF] = keep[:, -HALF:] = 0
    if not keep.any():
        return None
    coords = cv2.goodFeaturesToTrack(a, 64, .008, 4., mask=keep, blockSize=3)
    if coords is None or len(coords) < 3:
        return None
    def patch(img, x, y):
        return img[y-HALF:y+HALF+1, x-HALF:x+HALF+1]
    matches = []
    for x, y in coords.reshape(-1, 2).astype(int):
        hit = _match(patch(a, x, y), b, (x, y))
        if hit is None:
            continue
        dx, dy = hit[0]-x, hit[1]-y
        if (dx-bg[0])**2 + (dy-bg[1])**2 < 2.5**2:
            continue
        back = _match(patch(b, *hit), a, hit)
        if back is not None and max(abs(back[0]-x), abs(back[1]-y)) <= 1:
            matches.append((x, y, dx, dy))
    if len(matches) < 3:
        return None
    votes = np.array(matches, np.float32)
    dist = votes[:, None, :] - votes[None, :, :]
    same = (abs(dist[..., 2:]).max(2) <= 1) & ((dist[..., :2]**2).sum(2) <= 26**2)
    cluster = votes[same[same.sum(1).argmax()]]
    if len(cluster) < 3 or np.max(np.ptp(cluster[:, :2], axis=0)) < 6:
        return None
    shift = np.median(cluster[:, 2:], axis=0)
    return np.stack((bg, shift)), cluster


def _colour(v, valid):
    """A variance-stabilized guide per CFA phase. Keep the phases separate."""
    return np.sqrt(np.clip(v, 0., 1.)+.002)*254., valid.astype(np.float32)


def _cost(target, source, shift):
    a, support = target
    b, good = source
    valid = (support > .5) & (_shift(good, *shift) >= .999)
    diff = np.minimum(abs(a-_shift(b, *shift)), 24.)
    return diff, valid


def _select(a, b, colours, shifts, x, y, refined):
    # Keep the same thresholds as E8.3. The local background can have the
    # larger norm when the camera follows a subject, so preserve its identity.
    costs = []
    for d in shifts:
        error = np.minimum(abs(a-_shift(b, *d)), 18.)
        score = cv2.GaussianBlur(error, (3, 3), .8) + .5*cv2.blur(error, (5, 5))
        costs.append(np.where(previous._inside(x, y, d), score, 50.))
    mask = (costs[1]+3. < costs[0]) & (costs[0] < 50.)
    mask &= cv2.medianBlur(mask.astype(np.uint8), 3).astype(bool)
    if refined:
        d0, v0 = _cost(*colours, shifts[0])
        d1, v1 = _cost(*colours, shifts[1])
        common = v0 & v1
        count = common.sum(axis=-1, dtype=np.float32)
        penalty = np.sum((d1-d0)*common, axis=-1)
        # Check only the uncertain rim of the label. A large spatial window
        # alone can absorb quiet background next to a strong moving edge.
        interior = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        mask &= interior | ((count >= 2) & (penalty < count))
    return mask

def _field(a, b, colours, estimates, votes, x, y, refined):
    shifts, backwards = estimates
    take = _select(a, b, colours, shifts, x, y, refined)
    reverse = _select(b, a, colours[::-1], backwards, x, y, refined)
    if votes is not None:
        # A local proposal has no authority away from its supporting features.
        seeds = np.zeros(a.shape, np.uint8)
        pos = votes[:, :2].astype(np.int32)
        seeds[pos[:, 1], pos[:, 0]] = 1
        take &= cv2.dilate(seeds, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))) > 0
    forward = np.where(take[..., None], shifts[1], shifts[0])
    px, py = x+forward[..., 0], y+forward[..., 1]
    inside = (px >= 0) & (py >= 0) & (px <= a.shape[1]-1) & (py <= a.shape[0]-1)
    select = cv2.remap(reverse.astype(np.uint8), px, py, cv2.INTER_NEAREST).astype(bool)
    returned = np.where(select[..., None], backwards[1], backwards[0])
    error = 2*np.linalg.norm(forward+returned, axis=-1)
    if votes is not None:
        take &= inside & select & (error <= 1.5)
        if int(take.sum()) < 9:
            return None
    else:
        take.fill(True)
    return dict(flow=2*forward, fb=np.where(inside, error, 2*np.hypot(*a.shape)),
                consistency=np.where(inside, 1./(1.+(error/1.5)**2), 0.),
                discrete=take)


def _estimate(a, b, peaks, votes, x, y):
    if votes is not None:
        sites = np.vstack((votes[:, :2], votes[:, :2]+votes[:, 2:]))
        x0, y0 = np.maximum(sites.min(0).astype(int)-12, 0)
        x1, y1 = sites.max(0).astype(int)+13
        crop = np.s_[y0:y1, x0:x1]
        a, b = a[crop], b[crop]
        y, x = np.indices(a.shape, dtype=np.float32)
    fwd = previous._refine(a, b, peaks, x, y)
    rev = previous._refine(b, a, -peaks, x, y)
    if votes is None:
        return tuple(u[np.argsort(np.linalg.norm(u, axis=1))] for u in (fwd, rev))
    if (np.linalg.norm(fwd[1]-peaks[1]) > 1.25 or np.linalg.norm(rev[1]+peaks[1]) > 1.25
            or np.linalg.norm(fwd[1]+rev[1]) > .75):
        return None
    return fwd, rev


def _layers(pipe, prior, requested):
    v, _, valid = pipe.inputs
    ref = pipe.ref
    a = _guide(v[ref], valid[ref])
    target = _colour(v[ref], valid[ref])
    y, x = np.indices(a.shape, dtype=np.float32)
    spectrum = previous._spectrum(a)
    results = {k: {} for k in requested}
    for i in range(pipe.n):
        if i == ref:
            continue
        global_pair = prior["layered"][i]
        if not global_pair and requested == ("EDGE",):
            continue
        b = _guide(v[i], valid[i])
        if global_pair:
            peaks = previous._peaks(spectrum, b)
            votes = None
        else:
            bg = .5*np.median(prior["flow"][i].reshape(-1, 2), axis=0)
            proposal = _propose(a, b, bg)
            if proposal is None:
                continue
            peaks, votes = proposal
        estimates = _estimate(a, b, peaks, votes, x, y)
        if estimates is None:
            continue
        colours = target, _colour(v[i], valid[i])
        for refine, methods in ((True, ("EDGE", "E9") if global_pair else ("E9",)),
                                (False, () if global_pair else ("LOCAL",))):
            wanted = [key for key in methods if key in requested]
            if not wanted:
                continue
            update = _field(a, b, colours, estimates, votes, x, y, refine)
            if update is not None:
                for key in wanted:
                    results[key][i] = update
    return results


def _apply(pipe, prior, changes):
    fields = {k: prior[k].copy() for k in ("flow", "consistency", "fb")}
    shape = prior["fb"].shape
    local = np.zeros(pipe.n, bool)
    discrete = np.broadcast_to(prior["layered"][:, None, None], shape).copy()
    for i, patch in changes.items():
        use = patch["discrete"]
        discrete[i] = use
        local[i] = not prior["layered"][i]
        for key in fields:
            fields[key][i, use] = patch[key][use]
    result = dict(prior, **fields, local=local, discrete=discrete, layered=prior["layered"] | local)
    if not changes:
        return result
    # Start untouched cells at E8.3, including the original fractional CFA
    # interpolation. Replace only the sites explicitly claimed by this method.
    v, variance, valid = pipe.inputs
    ref = pipe.ref
    mix = .25*previous.texture(v[ref], variance[ref], valid[ref])
    for key in ("values", "variance", "valid"):
        result[key] = prior[key].copy()
    for i, patch in changes.items():
        mask = discrete[i]
        dx, dy = np.moveaxis(.5*patch["flow"], -1, 0)
        for ch in range(4):
            key = (i, slice(None), slice(None), ch)
            src = v[key], variance[key], valid[key], dx, dy
            dst = (np.empty_like(dx), np.empty_like(dx), np.empty_like(mask))
            previous._resample_plane(*src, *dst)
            previous._upgrade(*src, mix[..., ch]*mask, *dst)
            for name, plane in zip(("values", "variance", "valid"), dst, strict=True):
                result[name][key][mask] = plane[mask]
    return result


def project(pipe, *, method="E9"):
    if method not in ("E9", "EDGE", "LOCAL"):
        raise ValueError("Expected E9, EDGE or LOCAL")
    prior = previous.project(pipe)
    changes = _layers(pipe, prior, (method,))
    return _apply(pipe, prior, changes[method])


def variants(pipe):
    prior = previous.project(pipe)
    updates = _layers(pipe, prior, ("EDGE", "LOCAL", "E9"))
    return dict(E8G=pipe.geometry("E7"), E8H=prior,
                **{k: _apply(pipe, prior, change) for k, change in updates.items()})
