"""Invariant checks against the frozen E7 implementation and independent arithmetic."""
import numpy as np
import pytest

from nightburst.fusion import fuse as e7
from refine.fusion import CANDIDATES, Prepared, fuse, _centre, _ring


def data(n=8, h=9, w=16):
    rng = np.random.default_rng(901)
    shape = (n,h,w,4)
    return dict(values=rng.normal(.025,.005,shape).astype('f4'),
                variance=rng.uniform(1e-5,4e-5,size=shape).astype('f4'),
                valid=rng.random(shape) > .08, saturated=np.zeros(shape,bool),
                consistency=rng.uniform(.3,1,size=shape[:-1]).astype('f4'))


@pytest.mark.parametrize('method', CANDIDATES)
def test_cross_frame_reconstruction_reference_fallback_and_saturation(method):
    d = data()
    d['valid'][:,1] = False
    d['valid'][3,1] = True
    d['saturated'][3,0] = True
    d['valid'][3,4] = False
    d['consistency'][1,5] = 0
    d['values'][6,7,0] = np.nan
    d['variance'][1,7,8] = -1
    d['consistency'][2,8] = np.nan
    before = {k:a.copy() for k,a in d.items()}
    ref = e7(d,3)
    out = fuse(d,3,method)
    w, bad = out['weights'],ref['invalid']
    assert all(np.isfinite(x).all() for x in out.values())
    assert np.array_equal(bad,out['invalid'])
    assert np.array_equal(out['image'][bad],ref['image'][bad])
    assert np.array_equal(w[:,bad],ref['weights'][:,bad])
    assert np.array_equal(out['z'],ref['z'])
    assert not w[:,0].any() and not out['neff'][0].any()
    assert out['fallback'][1].all()
    assert np.array_equal(out['image'][1],d['values'][3,1])
    assert not w[1,5].any() and not w[6,7,0].any() and not w[1,7,8].any()
    assert not w[2,8].any() and np.all(w>=0)
    use = ~bad
    np.testing.assert_allclose(w[:,use].sum(axis=0),1,atol=5e-7)
    predicted = (np.nan_to_num(d['values'])*w).sum(axis=0)
    np.testing.assert_allclose(out['image'][use],predicted[use],atol=5e-7)
    np.testing.assert_allclose(out['neff'][use],1/(w[:,use]**2).sum(axis=0),rtol=2e-6)
    for key, a in before.items():
        np.testing.assert_equal(d[key],a)


@pytest.mark.parametrize("method", CANDIDATES)
def test_inactive_frames_and_other_colours_never_enter_gate(method):
    d = data()
    keep = [0,2,3,5]
    d['valid'][:] = True
    a = fuse(d,3,method,indices=keep)
    d['values'][[1,4,6,7]] += 10
    d['values'][...,1:] /= 100.
    b = fuse(d,3,method,indices=keep[::-1])
    for name in ('image','weights','centre','neff','blend','z','centre_z'):
        assert np.array_equal(a[name][...,0],b[name][...,0]), name
    assert not a['weights'][[1,4,6,7]].any()


@pytest.mark.parametrize("method", CANDIDATES)
def test_reference_only_and_one_pixel(method):
    d=data(1,1,1)
    d['valid'][:]=True
    result=fuse(d,0,method)
    assert np.array_equal(result['image'],d['values'][0])
    assert result['fallback'].all()
    assert np.all(result['neff']==1)
    assert np.all(result['weights']==1)


def test_empty_median_and_masked_border_ring():
    x=np.array([1,5,2,8],dtype='f4')[:,None,None,None]*np.ones((4,3,3,4),'f4')
    good=np.ones_like(x,bool)
    good[:,0]=False
    good[1,1]=False
    m=_centre(x,good)
    assert not m[0].any() and (m[1]==2).all() and (m[2]==3.5).all()
    a=np.ones_like(m)
    a[1,1]=55
    ring=_ring(a,np.ones_like(m,bool))
    assert np.all(ring[1,1]==1)
    np.testing.assert_allclose(ring[0,0],6.)


def test_odd_reference_noise_relaxed_and_coherent_reveal_protected():
    d=data()
    d['valid'][:]=True
    d['values'][:]=.02
    d['consistency'][:]=1.
    d['variance'][:]=.0001
    d['values'][3,3,3]=.04
    d['values'][3,:,9:]=.32
    current=fuse(d,3)
    baseline=e7(d,3)
    centre=fuse(d,3,'CTR')
    assert (current['blend'][3,3]>.9).all()
    assert (current['image'][3,3] < baseline['image'][3,3]).all()
    assert (current['blend'][:,10:]==0).all()
    assert (current['image'][:,10:] > baseline['image'][:,10:]).all()
    assert (centre['image'][:,10:] < .03).all()


@pytest.mark.parametrize('bad', [[0,0,3], [], [3,8], [-1,3], [0,1]])
def test_selection_validation(bad):
    with pytest.raises(ValueError):
        Prepared(data(),3,bad)


def test_legacy_exactness_and_prepared_reuse():
    d=data()
    expected=e7(d,3)
    actual=fuse(d,3,'E7')
    for key in expected:
        assert np.array_equal(expected[key],actual[key])
    p=Prepared(d,3)
    for tau in (.5,1.,6.):
        np.testing.assert_array_equal(p.result('R1',tau)['image'],fuse(d,3,'R1',tau)['image'])
    for bad in (np.nan,0,-1):
        with pytest.raises(ValueError):
            p.result('R1',bad)
    with pytest.raises(ValueError):
        p.result('unknown')
