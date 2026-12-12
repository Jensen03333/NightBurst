"""Check ideal holdout geometry with direct subpixel indexing, without a camera pipeline."""
import numpy as np
import pytest

from learn.scenes import _gondola, _parade, make_holdout
from nightburst.metrics import edge_width, sign_contrast

STEPS = {"gondola": (6.25,-3.25), "parade": (-15.5,.75)}
SLOPES = {"gondola": 3/16, "parade": -7/32}


@pytest.fixture(scope="module", params=tuple(STEPS))
def burst(request):
    name = request.param
    static, actor, _ = (_gondola if name == "gondola" else _parade)()
    return make_holdout(name), np.asarray(static.img), np.asarray(actor.img)


def _linear_lut():
    encoded = np.arange(256)/255.
    lut = np.where(encoded <= .04045, encoded/12.92, ((encoded+.055)/1.055)**2.4)
    lut[-1] = 1.28
    return lut


def _coverage(actor, delta):
    # These particular objects never cross the image boundary, even with camera motion.
    dx,dy = (np.asarray(delta)*4).astype(int)
    alpha = actor[...,3]
    moved = np.roll(alpha, (dy,dx), axis=(0,1))
    if dx:
        wrapped = moved[:, :dx] if dx > 0 else moved[:, dx:]
        assert not wrapped.any()
    if dy:
        wrapped = moved[:dy] if dy > 0 else moved[dy:]
        assert not wrapped.any()
    return moved.reshape(192,4,320,4).sum(axis=(1,3))/(16*255)


def test_reference_and_shapes(burst):
    s, _, _ = burst
    assert s["cfa"] == "RGGB" and s["ref"] == 3
    for key in ("signal","clean"):
        a = s[key]
        assert a.shape == (8,192,320) and a.dtype == np.float32 and np.isfinite(a).all()
    assert 0 <= s["signal"].min() < 1 < s["signal"].max()
    np.testing.assert_array_equal(s["clean"],np.minimum(1.,s["signal"]))
    assert s["visible"].dtype == bool and s["visible"].shape == (8,192,320)
    assert s["flow"].dtype == np.float32 and s["flow"].shape == (8,192,320,2)
    assert s["visible"][3].all() and not s["flow"][3].any()
    assert s["shake"].shape == (8,2) and not s["shake"][3].any()
    np.testing.assert_array_equal(s["flicker"],np.ones(8))
    for roi in s["masks"].values():
        assert roi.dtype == bool and roi.shape == (192,320) and roi.any()
    assert set(s["points"]) == {"motion","wall","sign"}
    for region,(x,y) in s["points"].items():
        assert s["masks"][region][y,x]


def test_geometry_visibility_and_swept_regions(burst):
    s, _, actor = burst
    m = s["masks"]
    relative = (np.arange(8)-3)[:,None]*np.array(STEPS[s["variant"]])
    np.testing.assert_array_equal(s["travel"],relative)
    np.testing.assert_array_equal(s["walk"],relative[:,0])
    occ = np.array([_coverage(actor,d) for d in relative])
    covered = occ >= .5
    person = covered[3]
    mixed = (occ[3] > 0.) & (occ[3] < 1.)
    np.testing.assert_array_equal(m["person"], person)
    np.testing.assert_array_equal(m["mixed"], mixed)
    np.testing.assert_array_equal(m["swept"], covered.any(axis=0))
    np.testing.assert_array_equal(m["motion"], (covered != person).any(axis=0))
    np.testing.assert_array_equal(m["occluded"], (~person & covered).any(axis=0))
    np.testing.assert_array_equal(m["revealed"], (person & ~covered).any(axis=0))
    y,x = np.indices((192,320))
    for i in range(8):
        dx,dy = s["shake"][i]
        fx = dx + relative[i,0]*person
        fy = dy + relative[i,1]*person
        np.testing.assert_array_equal(s["flow"][i],np.stack((fx,fy),axis=-1))
        in_bounds = (0 <= x+fx) & (x+fx <= 319) & (0 <= y+fy) & (y+fy <= 191)
        if i != 3:
            wanted = in_bounds & ~mixed & (person | (occ[i] == 0.))
            np.testing.assert_array_equal(s["visible"][i], wanted)
    px,py = s["points"]["motion"]
    assert m["occluded"][py,px] and not mixed[py,px]
    np.testing.assert_array_equal(np.flatnonzero(~s["visible"][:,py,px]), [5,6,7])


def test_rggb_values_by_direct_subpixel_lookup(burst):
    s, static, actor = burst
    lut = _linear_lut()
    sy,sx = np.indices((4,4))
    for i in range(8):
        dx,dy = (4*s["shake"][i]).astype(int)
        shift = s["travel"][i] + s["shake"][i]
        ux,uy = (4*shift).astype(int)
        occ = _coverage(actor, shift)
        # Include partially covered sites so nonlinear or post-CFA compositing is detected.
        for group in (occ == 1., (occ > 0.) & (occ < 1.)):
            y,x = np.nonzero(group)
            assert len(y) >= 128
            subset = np.linspace(0,len(y)-1,128,dtype=int)
            y,x = y[subset],x[subset]
            ch = ((y%2)+(x%2))[:,None,None]
            xx,yy = 4*x[:,None,None]+sx, 4*y[:,None,None]+sy
            alpha = actor[yy-uy,xx-ux,3] / 255.
            fg = lut[actor[yy-uy,xx-ux,ch]]
            bg = lut[static[yy-dy,xx-dx,ch]]
            expected = (alpha*fg+(1.-alpha)*bg).mean(axis=(1,2))
            np.testing.assert_allclose(s["signal"][i,y,x], expected, atol=3.e-7)


def test_dark_interior_and_two_sided_contour(burst):
    s, _, actor = burst
    m = s["masks"]
    blocks = np.lib.stride_tricks.sliding_window_view(np.pad(m["person"],2), (5,5))
    interior = blocks.all(axis=(-1,-2))
    np.testing.assert_array_equal(m["moving_edge"], blocks.any(axis=(-1,-2)) ^ interior)
    assert not (interior & m["mixed"]).any()
    y,x = np.nonzero(interior)
    dy,dx = np.indices((4,4))
    patch = actor[4*y[:,None,None]+dy,4*x[:,None,None]+dx,:3]
    radiance = _linear_lut()[patch].mean(axis=(1,2))
    dark = np.zeros_like(interior)
    dark[y,x] = radiance.max(axis=-1) < .065
    np.testing.assert_array_equal(m["moving_dark"], dark)
    assert dark.sum() > 3000 and m["moving_edge"].sum() > 3000
    assert not (dark & m["moving_edge"]).any()


def test_static_targets_phase_levels_and_measured_camera_direction(burst):
    s, _, _ = burst
    m, signal = s["masks"], s["signal"]
    for region in ("edge","wall","sign","flat"):
        assert not (m[region] & m["swept"]).any()
        assert s["visible"][:,m[region]].all()
    y,x = np.nonzero(m["wall"])
    expected = np.array([.012,.021,.032])[(y%2)+(x%2)]
    np.testing.assert_allclose(signal[:,y,x],np.broadcast_to(expected,(8,len(x))),atol=1.e-6)
    for j,level in enumerate((.009,.035,.10,.25,.55)):
        np.testing.assert_allclose(signal[:,m[f"gray_{j}"]],level,atol=1.e-6)
    assert sign_contrast(s["clean"][3],m["sign"]) > .8
    assert 1. < edge_width(s["clean"][3],m["edge"]) < 2.
    y,x = np.where(m["edge"])
    patch = signal[:,y.min():y.max()+1,x.min():x.max()+1]
    measured = (patch[3]-patch).sum(axis=2).mean(axis=1)/(.28-.025)
    expected = s["shake"][:,0]-SLOPES[s["variant"]]*s["shake"][:,1]
    np.testing.assert_allclose(measured,expected,atol=1.e-5)


def test_exact_regeneration(burst):
    s, _, _ = burst
    copy = make_holdout(s["variant"])
    for key in ("signal","clean","flow","visible","shake","travel"):
        np.testing.assert_array_equal(s[key],copy[key])
    for region,mask in s["masks"].items():
        np.testing.assert_array_equal(copy["masks"][region],mask)


def test_foreign_scene_is_not_a_fallback():
    with pytest.raises(ValueError):
        make_holdout("ferry")
