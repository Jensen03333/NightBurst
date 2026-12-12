"""Independent geometric tests only. No registration, inference or noisy observations."""
import numpy as np
import pytest

from subpixel.scenes import _balloon, _courier, make_holdout
from contour.benchmark import _points
from learn.benchmark import REGIONS
from nightburst.metrics import edge_width, sign_contrast
from nightburst.sensor import pack


@pytest.fixture(scope="module", params=("balloon", "courier"))
def burst(request):
    name = request.param
    static, actor, _ = (_balloon if name == "balloon" else _courier)()
    step = (-6.5,-5.25) if name == "balloon" else (14.75,3.5)
    relative = (np.arange(8)-3)[:,None] * np.asarray(step)
    return make_holdout(name), np.asarray(static.img), np.asarray(actor.img), relative


def _radiance():
    u = np.arange(256,dtype=np.float64)/255.
    table = np.where(u < .04045,u/12.92,((u+.055)/1.055)**2.4)
    table[255] = 1.28
    return table


def _coverage(actor, offset):
    """Bin nonzero alpha samples into destination RAW pixels. No warp or padding."""
    y,x = np.nonzero(actor[...,3])
    dx,dy = offset*4
    assert float(dx).is_integer() and float(dy).is_integer()
    xx,yy = (x+int(dx))//4, (y+int(dy))//4
    assert 0 < xx.min() <= xx.max() < 319 and 0 < yy.min() <= yy.max() < 191
    energy = np.bincount(320*yy+xx, weights=actor[y,x,3],minlength=320*192)
    return energy.reshape(192,320)/(16*255.)


def test_clean_burst_contract_and_named_regions(burst):
    s,_,_,relative = burst
    assert s["ref"] == 3 and s["cfa"] == "RGGB"
    assert s["signal"].shape == (8,192,320) and s["flow"].shape == (8,192,320,2)
    assert s["visible"].shape == (8,192,320) and s["visible"].dtype == bool
    for field in ("signal","clean","flow","shake","travel","walk","flicker"):
        assert s[field].dtype == np.float32 and np.isfinite(s[field]).all()
    assert 0 <= s["signal"].min() < 1 < s["signal"].max()
    np.testing.assert_array_equal(s["clean"],np.minimum(s["signal"],1.))
    np.testing.assert_array_equal(s["travel"],relative)
    np.testing.assert_array_equal(s["walk"],relative[:,0])
    np.testing.assert_array_equal(s["flicker"],np.ones(8))
    assert s["shake"].shape == (8,2) and not s["shake"][3].any()
    assert set(s["points"]) == {"motion","sign","wall"}
    for name,(x,y) in s["points"].items():
        assert s["masks"][name][y,x]
    for m in s["masks"].values():
        assert m.shape == (192,320) and m.dtype == bool and m.any()


def test_occlusion_and_forward_correspondences(burst):
    s,_,actor,relative = burst
    cov = np.array([_coverage(actor,offset) for offset in relative])
    occupied = cov >= .5
    front = occupied[3]
    mixed = (cov[3] > 0.) & (cov[3] < 1.)
    masks = s["masks"]
    expected = dict(person=front, mixed=mixed, swept=occupied.any(axis=0),
                    occluded=(occupied & ~front).any(axis=0), revealed=(~occupied & front).any(axis=0),
                    motion=(occupied != front).any(axis=0))
    for name,mask in expected.items():
        np.testing.assert_array_equal(masks[name],mask,err_msg=name)
    y,x = np.indices(front.shape)
    for i,(shake,delta) in enumerate(zip(s["shake"],relative,strict=True)):
        dx,dy = shake
        x2,y2 = x+dx+delta[0]*front,y+dy+delta[1]*front
        np.testing.assert_array_equal(s["flow"][i,...,0],x2-x)
        np.testing.assert_array_equal(s["flow"][i,...,1],y2-y)
        visible = (x2 >= 0) & (x2 <= 319) & (y2 >= 0) & (y2 <= 191)
        visible &= ~mixed & (front | (cov[i] == 0))
        if i == 3:
            visible.fill(True)
        np.testing.assert_array_equal(s["visible"][i],visible)
    px,py = s["points"]["motion"]
    assert masks["occluded"][py,px] and not mixed[py,px]
    hidden = [4,5,6,7]
    np.testing.assert_array_equal(np.flatnonzero(~s["visible"][:,py,px]),hidden)


def test_mixed_footprints_and_cfa_from_exact_layer_coordinates(burst):
    s,static,actor,relative = burst
    lut = _radiance()
    sy,sx = np.indices((4,4))
    for i,camera in enumerate(s["shake"]):
        shift = camera+relative[i]
        occ = _coverage(actor,shift)
        # Test every partial pixel and a regular subsample of the opaque ones.
        border = np.flatnonzero((occ > 0.) & (occ < 1.))
        body = np.flatnonzero(occ == 1.)[::19]
        assert len(border) > 300 and len(body) > 300
        y,x = np.unravel_index(np.concatenate((border,body)),occ.shape)
        channel = ((y % 2)+(x % 2))[:,None,None]
        xx,yy = x[:,None,None]*4+sx,y[:,None,None]*4+sy
        bx,by = (camera*4).astype(int)
        fx,fy = (shift*4).astype(int)
        alpha = actor[yy-fy,xx-fx,3]/255.
        foreground = lut[actor[yy-fy,xx-fx,channel]]
        background = lut[static[yy-by,xx-bx,channel]]
        expected = (foreground*alpha + background*(1.-alpha)).mean(axis=(1,2))
        np.testing.assert_allclose(s["signal"][i,y,x],expected,rtol=1.e-6,atol=2.e-7)


def test_dark_sites_and_contour_support(burst):
    s,_,actor,_ = burst
    m = s["masks"]
    patches = np.lib.stride_tricks.sliding_window_view(np.pad(m["person"],2),(5,5))
    core = patches.all(axis=(-1,-2))
    np.testing.assert_array_equal(m["moving_edge"],patches.any(axis=(-1,-2)) ^ core)
    assert not (core & m["mixed"]).any()
    y,x = np.nonzero(core)
    dy,dx = np.indices((4,4))
    samples = actor[4*y[:,None,None]+dy,4*x[:,None,None]+dx,:3]
    rgb = _radiance()[samples].mean(axis=(1,2))
    dark = np.zeros_like(core)
    dark[y,x] = np.all(rgb < .065,axis=1)
    np.testing.assert_array_equal(m["moving_dark"],dark)
    assert m["moving_edge"].sum() > 3000 and dark.sum() > 3000
    assert not (m["moving_edge"] & dark).any()


def test_stationary_calibration_and_camera_sign(burst):
    s,_,_,_ = burst
    m,signal = s["masks"],s["signal"]
    for key in ("wall","flat","edge","sign"):
        assert not (m[key] & m["swept"]).any()
        assert s["visible"][:,m[key]].all()
    y,x = np.nonzero(m["wall"])
    wall = np.array([[.012,.021],[.021,.032]])[y%2,x%2]
    np.testing.assert_allclose(signal[:,y,x],np.broadcast_to(wall,(8,len(x))),atol=1.e-6)
    for i,level in enumerate((.009,.035,.10,.25,.55)):
        np.testing.assert_allclose(signal[:,m[f"gray_{i}"]],level,atol=1.e-6)
    assert 1. < edge_width(s["clean"][3],m["edge"]) < 2.
    assert sign_contrast(s["clean"][3],m["sign"]) > .8
    slope = -7/32 if s["variant"] == "balloon" else 5/32
    y,x = np.where(m["edge"])
    patch = signal[:,y.min():y.max()+1,x.min():x.max()+1].astype(np.float64)
    # Integrating a linearly shifted step recovers the horizontal shift of its intercept.
    measured = (patch[3]-patch).sum(axis=2).mean(axis=1)/(.28-.025)
    np.testing.assert_allclose(measured,s["shake"][:,0]-slope*s["shake"][:,1],atol=1.e-5)


def test_reproducible_without_global_rng(burst):
    s,_,_,_ = burst
    again = make_holdout(s["variant"])
    for name in ("signal","visible","flow","shake"):
        np.testing.assert_array_equal(again[name],s[name])
    for key,mask in s["masks"].items():
        np.testing.assert_array_equal(again["masks"][key],mask)


def test_rejects_older_scene_names():
    with pytest.raises(ValueError):
        make_holdout("skater")


def test_clean_reference_probes_and_epe_domains(burst):
    s,_,_,relative = burst
    m = s["masks"]
    valid = s["signal"][3] < 1.
    assert all((valid & m[name]).any() for name in REGIONS)
    points = _points(s,valid)
    for label,region in (("dark","moving_dark"),("contour","moving_edge")):
        x,y = points[label]
        assert valid[y,x] and m[region][y,x]

    # A location that becomes occupied can still be background at reference time.
    pure = m["person"] & ~m["mixed"]
    assert (m["motion"] & ~m["person"]).any()
    assert pure.sum() > 10000
    for i in range(8):
        if i == s["ref"]:
            continue
        same = s["visible"][i] & ~m["mixed"]
        moving = same & m["person"]
        still = same & ~m["person"]
        assert not (moving & still).any()
        np.testing.assert_array_equal(moving,pure)
        np.testing.assert_array_equal(moving | still,s["visible"][i])
        for mask,delta in [(moving,s["shake"][i]+relative[i]), (still,s["shake"][i])]:
            # Complete RGGB cells have one physical motion shared by all four sites.
            cells = pack(mask).all(axis=-1)
            assert cells.sum() > 2000
            for axis in (0,1):
                phases = pack(s["flow"][i,...,axis])
                assert np.all(phases[cells] == delta[axis])
