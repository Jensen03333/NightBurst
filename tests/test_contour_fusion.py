"""Public numerical and data-access contracts for the fourth-stage estimator."""
import numpy as np
import pytest

from contour.fusion import fuse
from nightburst.fusion import fuse as baseline


def observations(n=6,h=8,w=11):
    rng = np.random.default_rng(33001)
    shape = (n,h,w,4)
    return dict(values=rng.normal(.08,.012,size=shape).astype("f4"),
                variance=rng.uniform(.00001,.0003,size=shape).astype("f4"),
                consistency=rng.uniform(-.1,1.1,size=shape[:3]).astype("f4"),
                valid=rng.random(shape)>.08,saturated=np.zeros(shape,bool))


def test_full_projection_compatible_with_baseline_diagnostics():
    g = observations()
    g["saturated"][2,1,3,1] = True
    g["variance"][3,0,2,3] = -2
    g["consistency"][4,3,3] = np.nan
    g["values"][0,1,1] = np.nan
    g["values"][2,3,4,0] = np.inf
    for a in g.values():
        a.setflags(write=False)
    b = baseline(g,2,"E7")
    r = fuse(g,2)
    assert set(b) == set(r)
    assert all(np.isfinite(x).all() for x in r.values())
    for k in ("z","invalid","fallback"):
        np.testing.assert_array_equal(r[k],b[k])
    for k in ("neff","image"):
        np.testing.assert_array_equal(r[k][b["invalid"]],b[k][b["invalid"]])
    np.testing.assert_array_equal(r["weights"][:,b["invalid"]],b["weights"][:,b["invalid"]])
    assert (r["weights"] >= 0.).all()
    w = r["weights"].astype(float)
    good = ~r["invalid"]
    np.testing.assert_allclose(w.sum(0)[good],1.,atol=3.e-7)
    np.testing.assert_allclose((np.where(w!=0.,g["values"],0)*w).sum(0)[good],r["image"][good],atol=1.e-7)
    np.testing.assert_allclose(1./np.square(w).sum(0)[good],r["neff"][good],rtol=7.e-7)
    assert not w[~g["valid"]].any()


@pytest.mark.parametrize("size",[(1,1),(1,13),(8,1),(17,9)])
def test_only_reference_and_failed_auxiliaries_reproduce_input_exactly(size):
    g = observations(h=size[0],w=size[1])
    g["valid"][2] = True
    for ids in ((2,),None):
        if ids is None:
            g["consistency"].fill(0)
        result = fuse(g,2,indices=ids)
        assert result["fallback"].all()
        assert (result["neff"]==1.).all()
        assert (result["weights"][2]==1.).all()
        np.testing.assert_array_equal(result["image"],g["values"][2])


def test_cfa_independence_and_frame_selection():
    g = observations()
    h = {k:t.copy() for k,t in g.items()}
    h["values"][:,:,:,0] = 500.
    h["values"][[1,5]] = -999.
    h["variance"][[1,5]] = 0.
    g1 = fuse(g,3,indices=(0,2,3,4))
    g2 = fuse(h,3,indices=(4,3,2,0))
    for k in g1:
        np.testing.assert_array_equal(g1[k][...,1:],g2[k][...,1:])
    assert not g1["weights"][[1,5]].any()


def test_static_flat_equal_weights_and_exact_zero_variance_input():
    g = observations(8)
    for key,level in (("values",.125),("variance",0.),("consistency",1.),("valid",True)):
        g[key].fill(level)
    result = fuse(g,3)
    np.testing.assert_allclose(result["image"],.125,atol=1.e-7)
    np.testing.assert_allclose(result["weights"],1/8.,rtol=2.e-7)
    np.testing.assert_allclose(result["neff"],8.,rtol=2.e-7)


def test_no_neighbour_brightness_in_output_or_invalid_neighbour_in_guidance():
    g = observations()
    g["valid"][:,2,3] = True
    g["valid"][3,2,4] = False
    g["values"][:,2,3] = .05
    result = fuse(g,3)
    np.testing.assert_allclose(result["image"][2,3],.05,atol=1.e-7)
    g["values"][3,2,4] = 1.
    changed = fuse(g,3)
    np.testing.assert_array_equal(changed["weights"][:,2,3],result["weights"][:,2,3])


@pytest.mark.parametrize("kwargs",[dict(indices=()),dict(indices=(1,2)),dict(indices=(3,3)),
                                    dict(indices=(-1,3)),dict(indices=(3,6)),dict(tau=0.),
                                    dict(tau=np.inf),dict(tau=np.nan)])
def test_reject_invalid_selection(kwargs):
    with pytest.raises(ValueError):
        fuse(observations(),3,**kwargs)


@pytest.mark.parametrize("field",["values","variance","valid","saturated","consistency"])
def test_reject_inconsistent_arrays(field):
    g = observations()
    g[field] = g[field][:,:-1]
    with pytest.raises(ValueError):
        fuse(g,2)


def test_controls_are_real_changes_to_the_weights():
    g = observations()
    r = fuse(g,3)
    for option in ("guided","protect"):
        control = fuse(g,3,**{option:False})
        assert not np.array_equal(control["weights"],r["weights"])
        np.testing.assert_array_equal(control["z"],r["z"])
