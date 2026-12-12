"""Training parity, zero correction, branch protection and shared CFA geometry."""
import numpy as np
import pytest

from contour.fusion import fuse as analytic
from learn.fusion import ROOT
from nightburst.fusion import fuse as e7
from compact import fusion as f, train


def observations():
    rng = np.random.default_rng(193)
    shape = (6,11,13,4)
    return dict(values=rng.uniform(.02,.08,shape).astype("f"),
                variance=rng.uniform(.00001,.0005,shape).astype("f"),
                valid=rng.random(shape)>.12,consistency=rng.uniform(-.1,1.1,shape[:3]).astype("f"),
                saturated=rng.random(shape)>.95)


@pytest.mark.parametrize("tau",[.25,.625,1.,4.])
def test_identity_is_r2(tau):
    g=observations()
    a=analytic(g,3,tau)
    b=f.fuse(g,3,tau,model=train.initial())
    for key in a:
        np.testing.assert_allclose(a[key],b[key],atol=3.e-6,rtol=2.e-6)


@pytest.mark.parametrize("tau",[1.e-6,.25,.625,1.,4.,1.e6])
def test_finite_masked_and_convex(tau):
    g=observations()
    for a in g.values():
        a.flags.writeable=False
    r=f.fuse(g,3,tau)
    w=r["weights"]
    np.testing.assert_array_equal(r["z"],e7(g,3)["z"])
    assert all(np.isfinite(a).all() for a in r.values())
    assert not w[~g["valid"]].any() and not w[:,g["saturated"][3]].any()
    assert w.min()>=0.
    supported=w.sum(0)>0.
    np.testing.assert_allclose(w.sum(0),supported,atol=5e-7)
    np.testing.assert_allclose(r["image"][supported],(w*g["values"]).sum(0)[supported],atol=2e-7)
    np.testing.assert_allclose(r["neff"][supported],1./(w*w).sum(0)[supported],rtol=2e-6)


def test_no_information_leak_across_phases_or_frames():
    g=observations()
    p=f.Prepared(g,3,[0,3,5])
    x=p.result()
    g["values"][...,0]*=3
    g["values"][[1,2,4]]+=.15
    y=f.fuse(g,3,indices=[5,0,3])
    for k in x:
        np.testing.assert_array_equal(x[k][...,1:],y[k][...,1:])
    assert not y["weights"][[1,2,4]].any()


def test_invalid_recovery_and_reference_only():
    g=observations()
    g["valid"][:]=True
    g["saturated"][:]=False
    g["consistency"][:]=1.
    g["values"][3,0,0,0]=np.nan
    g["variance"][:,0,0,0]=[0,0,np.nan,0,-1.,np.inf]
    g["consistency"][:,2]=np.nan
    g["saturated"][3,1]=True
    r=f.fuse(g,3)
    assert all(np.isfinite(a).all() for a in r.values())
    assert r["invalid"][0,0,0]
    np.testing.assert_array_equal(r["weights"][:,0,0,0],[.5,.5,0.,0.,0.,0.])
    assert not r["weights"][:,1].any()
    assert r["fallback"][2].all()
    np.testing.assert_array_equal(r["image"][2],g["values"][3,2])
    g.pop("consistency")
    g.pop("saturated")
    y=f.fuse(g,0,indices=[0])
    np.testing.assert_array_equal(y["image"],g["values"][0])


def test_flat_and_consistent_corner_is_exact():
    g=observations()
    g["values"][:]=.04
    g["valid"][:]=True
    g["saturated"][:]=False
    p=f.Prepared(g,3)
    assert not p.activity.any()
    np.testing.assert_array_equal(p.result()["weights"],f.fuse(g,3,model=train.initial())["weights"])


def test_interpolation_bounded_for_arbitrary_activity():
    rng=np.random.default_rng(310)
    t=rng.uniform(0,1,(3,7,4)).astype("f")
    q=rng.uniform(0,1,t.shape).astype("f")
    states=np.array([[4,.25,2],[.25,2.,4]],dtype="f")
    for (a,b),(x,y,z) in zip(f._bases(t,states),states):
        actual=a+b*q
        expected=(1.-t)*(1.-q)+x*t*(1.-q)+y*q*(1.-t)+z*q*t
        np.testing.assert_allclose(actual,expected,atol=5e-7)
        assert actual.min()>=.25 and actual.max()<=4.


@pytest.mark.parametrize("bad",[np.inf,np.nan,0.,4.1,-1])
def test_bad_coefficients(bad):
    m=train.initial()
    m["corners"][0][1]=bad
    with pytest.raises(ValueError):
        f.load_model(m)


@pytest.mark.parametrize("tau",[0.,-1.,np.nan,np.inf])
def test_bad_width(tau):
    with pytest.raises(ValueError):
        f.fuse(observations(),3,tau=tau)


def test_record_and_pairing():
    saved=train.record()
    assert saved["parameters"]==6
    assert saved["samples"]=={"train":294912,"validation":49152}
    draws=saved["draws"]
    for a,b in zip(draws[::2],draws[1::2],strict=True):
        assert a["selection_sha256"]==b["selection_sha256"]
        assert a["dn_sha256"]!=b["dn_sha256"]
        assert a["clean_sha256"]==b["clean_sha256"]
        assert a["name"] not in {"express","lantern"}


def test_framework_and_deployed_weight_parity():
    if not (ROOT/".local/torch-cpu/torch").is_dir():
        pytest.skip("Optional CPU training environment")
    from compact.network import torch, Gate, objective
    torch.set_num_threads(1)
    c=torch.tensor(f.load_model())
    net=Gate()
    assert net.export()==train.initial()
    with torch.no_grad():
        net.raw.copy_(torch.atanh(torch.log(c)/np.log(f.BOUND)))
    g=observations()
    # Exercise all three non-flat corners, including texture with little motion.
    g["values"][:, :, 1:6:2, :] += .16
    obs=f.Observations(g,3)
    x=np.stack(list(train.design(obs)),axis=-2)
    data=torch.tensor(x[obs.good])
    for tau in (.625,1.,2.):
        pred,weights=net(data,tau)
        r=f.fuse(g,3,tau)
        np.testing.assert_allclose(pred.detach(),r["image"][obs.good],atol=1e-7)
        np.testing.assert_allclose(weights.detach(),r["weights"][:,obs.good].T,atol=1.e-6)
    y=pred[:200].reshape(-1,2)
    v=torch.full_like(y,.001)
    truth=torch.full_like(y[:,0],.04)
    cost=objective(y,truth,v,.12)
    assert cost > objective(y,truth,v,0.)
    cost.backward()
    assert torch.isfinite(net.raw.grad).all() and (net.raw.grad!=0).all()
