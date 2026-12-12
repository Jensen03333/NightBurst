"""CFA, display, ground-truth geometry and photon-statistics regression tests."""

import numpy as np
import pytest

from nightburst.scene import make_scene, observe
from nightburst.sensor import develop, linear_rgb, offsets, pack, unpack


@pytest.mark.parametrize("cfa", ["RGGB", "GRBG", "GBRG", "BGGR"])
@pytest.mark.parametrize("origin", [(0, 0), (1, 0), (0, 1), (7, 9)])
def test_phase_identity_and_layout(cfa, origin):
    data = np.arange(3 * 8 * 10, dtype=np.uint16).reshape(3, 8, 10)
    packed = pack(data, cfa, origin)
    assert packed.shape == (3, 4, 5, 4)
    assert packed.dtype == data.dtype
    assert np.array_equal(unpack(packed, cfa, origin), data)
    # Check phase semantics independently. A roundtrip alone would miss a
    # systematic swap of the two greens, or an inverted red/blue mapping.
    expected = []
    for px in packed[0, 0, 0]:
        row, col = divmod(int(px), 10)
        row, col = (row + origin[0]) % 2, (col + origin[1]) % 2
        color = cfa[2 * row + col]
        if color == "G":
            color += cfa[2 * row + 1 - col].lower()
        expected.append(color)
    assert expected == ["R", "Gr", "Gb", "B"]
    assert len(set(offsets(cfa, origin))) == 4


def test_reject_malformed_sensor_data():
    with pytest.raises(ValueError):
        pack(np.empty((5, 8)))
    with pytest.raises(ValueError):
        unpack(np.empty((5, 8, 3)))
    with pytest.raises(ValueError):
        offsets("RGBW")
    with pytest.raises(ValueError):
        develop(np.ones((4, 6, 4)), wb=(1., np.nan, 1.))
    with pytest.raises(ValueError):
        develop(np.ones((4, 6, 4)), ccm=np.eye(4))


@pytest.mark.parametrize("cfa", ["RGGB", "GRBG", "GBRG", "BGGR"])
def test_bilinear_preserves_constant_each_color_even_at_border(cfa):
    planes = np.tile(np.float32([.1, .2, .2, .3]), (7, 8, 1))
    rgb = linear_rgb(planes, cfa, (3, 5), wb=(2., 2., 2., 1.), ccm=np.eye(3)[::-1])
    np.testing.assert_allclose(rgb, np.broadcast_to([.3, .4, .2], rgb.shape), atol=1e-6)
    red = planes.copy()
    red[..., 1:] = 0
    rendered = develop(red, cfa, (3, 5))
    assert rendered.shape == (14, 16, 3)
    assert rendered.dtype == np.uint8
    assert rendered[..., 0].min() > 0
    assert rendered[..., 1:].max() == 0


def test_fixed_isp_is_local_and_does_not_rescale_different_methods():
    p = np.full((8, 8, 4), .04, np.float32)
    a = develop(p)
    p[:3] = 1.5
    b = develop(p)
    assert np.all(b[0] == 255)
    assert np.array_equal(b[9:], a[9:])
    p.fill(-.04)
    assert np.all(linear_rgb(p) < 0)
    assert not develop(p).any()


@pytest.fixture(scope="module")
def scene():
    return make_scene(width=320, height=192)


def test_replay_and_quantisation(scene):
    a = observe(scene, seed=81)
    assert a.dtype == np.uint16 and a.shape == (8, 192, 320)
    assert np.array_equal(observe(scene, seed=81), a)
    assert not np.array_equal(observe(scene, seed=82), a)
    expected = np.rint(scene["clean"] * 4031 + 64).astype(np.uint16)
    assert np.array_equal(observe(scene, a=0., b=0.), expected)
    assert scene["signal"].max() > 1 and scene["clean"].max() == 1
    for kw in (dict(a=-1), dict(b=np.inf), dict(white=64)):
        with pytest.raises(ValueError):
            observe(scene, **kw)


def test_noise_model_and_negative_black_subtracted_samples():
    levels = np.float32([0., .02, .15, .50])
    flat = np.broadcast_to(levels[None, :, None], (8, 4, 10000))
    a, b = .00045, .000004
    raw = observe({"clean": flat}, a=a, b=b, seed=119)
    obs = (raw.astype(np.float64) - 64) / 4031
    assert obs[:, 0].min() < 0
    np.testing.assert_allclose(obs.mean(axis=(0, 2)), levels, atol=2.e-4)
    expected = levels * a + b + 1. / (12 * 4031**2)
    np.testing.assert_allclose(obs.var(axis=(0, 2)), expected, rtol=.025)
    np.testing.assert_allclose(
        obs.mean(axis=0).std(axis=1), np.sqrt(expected / 8), rtol=.03
    )


def test_visibility_and_true_displacements(scene):
    flow, mask, visible = scene["flow"], scene["masks"], scene["visible"]
    assert flow.shape == (8, 192, 320, 2)
    assert not flow[3].any() and visible[3].all()
    assert mask["wall"].any() and mask["motion"].any() and mask["edge"].any()
    for key, (x, y) in scene["points"].items():
        assert mask[key][y, x]
        if key == "motion":
            assert not mask["person"][y, x] and not visible[:, y, x].all()
        else:
            assert visible[:, y, x].all()
    np.testing.assert_allclose(flow[:, 62, 41], scene["shake"])
    person = mask["person"] & ~mask["mixed"]
    assert person.any()
    dx = flow[..., 0][:, person]
    expected = scene["shake"][:, 0] + scene["walk"]
    np.testing.assert_allclose(dx, np.broadcast_to(expected[:, None], dx.shape))
    assert np.all(visible[:, person])
    for i, value in enumerate((.009, .035, .1, .25, .55)):
        np.testing.assert_allclose(scene["clean"][:, mask[f"gray_{i}"]], value, atol=1e-6)


def test_camera_motion_precedes_cfa_sampling(scene):
    # Recover the known camera shift from the centre of a linear step. This
    # tests the sign of the generated images independently of the flow labels.
    target = scene["masks"]["edge"]
    y, x = np.where(target)
    roi = scene["clean"][:, y.min():y.max() + 1, x.min():x.max() + 1]
    # For a dark-to-light step, translating right removes bright samples.
    recovered = (roi[3] - roi).sum(axis=2).mean(axis=1) / (.28 - .025)
    expected = scene["shake"][:, 0] - .16 * scene["shake"][:, 1]
    np.testing.assert_allclose(recovered, expected, atol=.04)
    # All tenable camera translations preserve the exact R/Gr/Gb/B order.
    wall = pack(scene["clean"])[:, 27:36, 8:29]
    target_color = np.float32([.013, .021, .021, .028])
    np.testing.assert_allclose(wall, np.broadcast_to(target_color, wall.shape), atol=1e-6)


def test_variants_and_flicker_have_explicit_truth(scene):
    stress = make_scene(320, 192, variant=3)
    assert np.ptp(stress["flicker"]) > .5
    np.testing.assert_allclose(scene["flicker"], 1.)
    assert not np.array_equal(scene["clean"], stress["clean"])
    with pytest.raises(ValueError):
        make_scene(319, 192)
    with pytest.raises(ValueError):
        make_scene(320, 192, variant=10)
