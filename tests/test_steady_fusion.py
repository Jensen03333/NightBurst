"""Check the precision rule independently and compare its disabled path to frozen E8F."""
import numpy as np
import pytest

from compact import fusion as old
from steady import fusion as f
from nightburst.fusion import fuse as e7


def sample():
    rng = np.random.default_rng(2701)
    shape = (7,9,13,4)
    return dict(values=rng.uniform(.01,.3,shape).astype("f"),
                variance=rng.uniform(1.e-5,.001,shape).astype("f"),
                valid=rng.random(shape)>.09,
                consistency=rng.uniform(-.15,1.1,shape[:-1]).astype("f"),
                saturated=rng.random(shape)<.05)


@pytest.mark.parametrize("ratio,texture,q", [
    (0.,1.,.8),(.1,.23,.2),(.5,1.,0.),(2.5,1.,.7),(2.5,0.,1./3.),
    (4.,.4,.9),(5.,0.,0.),(1.e9,1.,.5),
])
def test_closed_form(ratio,texture,q):
    v = 1.e-5
    scale = ratio*(1.-q)/v
    p,a,g = f.correction(*[np.float32(x) for x in (scale,v,texture,q)])
    mix = 1.-(1.-texture)*(1.-q)
    assert p==pytest.approx(ratio,rel=2e-6)
    assert a==pytest.approx(mix,abs=1e-6)
    assert g==pytest.approx((1.-mix)+mix*min(3.,3./(.5+ratio)),rel=2e-6)
    assert 0.<g<=3.


@pytest.mark.parametrize("indices", [None,[3],[2,3,6],[6,3,2,0]])
@pytest.mark.parametrize("tau",[.25,.625,1.,4.])
def test_no_adjustment_is_bit_exact(indices,tau):
    g = sample()
    found = f.fuse(g,3,tau,indices,variant="off")
    expected = old.fuse(g,3,tau,indices)
    assert found.keys()==expected.keys()
    for key in found:
        np.testing.assert_array_equal(found[key],expected[key])


def test_multiplier_and_reference_can_reconstruct_all_normalized_weights():
    g = sample()
    ref = 2
    tau = .625
    solver = f.Prepared(g,ref,diagnostics=True)
    result = solver.result(tau)
    np.testing.assert_array_equal(result["z"], e7(g,ref)["z"])
    weights = old.fuse(g,ref,tau)["weights"].astype(float)
    assert ref not in solver.factors
    for i,(ratio,active,gain) in solver.factors.items():
        ci = np.clip(g["consistency"][i],0,1)[...,None]
        expected = ci*g["variance"][ref]/g["variance"][i]
        use = g["valid"][i] & ~g["saturated"][ref]
        np.testing.assert_allclose(ratio[use],expected[use],rtol=2.e-6)
        assert np.all((0<=active)&(active<=1))
        weights[i] *= gain
    total = weights.sum(0)
    weights /= np.where(total>0,total,1.)
    np.testing.assert_allclose(result["weights"],weights,atol=2e-7,rtol=2e-6)
    assert not f.Prepared(g,ref).factors


@pytest.mark.parametrize("tau",[1e-6,.25,.625,1.,4.,1.e6])
def test_bounded_weighted_average_and_validity(tau):
    g = sample()
    for a in g.values():
        a.flags.writeable = False
    x = f.fuse(g,3,tau)
    w = x["weights"]
    assert all(np.isfinite(v).all() for v in x.values())
    assert w.min()>=0. and w.max()<=1.
    assert not w[~g["valid"]].any() and not w[:,g["saturated"][3]].any()
    for i in (0,1,2,4,5,6):
        assert not w[i][g["consistency"][i]<=0].any()
    use = w.sum(0)>0.
    np.testing.assert_allclose(w.sum(0),use,atol=5e-7)
    np.testing.assert_allclose(x["image"][use],(w*g["values"]).sum(0)[use],atol=2e-7)
    np.testing.assert_allclose(x["neff"][use],1./(w*w).sum(0)[use],rtol=2e-6)


def test_excluded_observations_and_other_phases_do_not_cross():
    g = sample()
    r = f.fuse(g,2,indices=[5,2,3])
    g["values"][[0,1,4,6]] += .017
    g["values"][...,0] *= .25
    other = f.fuse(g,2,indices=[2,3,5])
    for k in r:
        np.testing.assert_array_equal(r[k][...,1:],other[k][...,1:])
    assert not r["weights"][[0,1,4,6]].any()


def test_flat_consistent_unchanged():
    g = sample()
    g["values"][:] = .05
    for k in ("invalid","fallback","image","weights","neff"):
        np.testing.assert_array_equal(f.fuse(g,3)[k],old.fuse(g,3)[k])


def test_zero_variance_saturation_and_invalid_recovery():
    g = sample()
    g["variance"][:] = 0
    g["valid"][:] = True
    g["saturated"][:] = False
    g["saturated"][3,0] = True
    g["consistency"][:] = 1.
    g["consistency"][:,1] = np.nan
    g["values"][3,2,0,0] = np.nan
    g["variance"][0,2,0,0] = np.inf
    g["variance"][1,2,0,0] = -1.
    x = f.fuse(g,3)
    assert not x["weights"][:,0].any()
    assert x["fallback"][1].all()
    np.testing.assert_array_equal(x["image"][1],g["values"][3,1])
    assert all(np.isfinite(v).all() for v in x.values())
    np.testing.assert_array_equal(x["weights"][:,2,0,0],[0.,0.,.25,0.,.25,.25,.25])
    assert x["invalid"][2,0,0]


@pytest.mark.parametrize("bad", ["unknown","",None])
def test_unknown_variant(bad):
    with pytest.raises(ValueError,match="variant"):
        f.fuse(sample(),3,variant=bad)


def test_disagreement_safely_bypassed_when_reference_is_unusable():
    g = sample()
    g["valid"][3] = False
    g.pop("saturated")
    g.pop("consistency")
    for k,v in f.fuse(g,3).items():
        np.testing.assert_array_equal(v,old.fuse(g,3)[k])
