"""Regression and isolation tests for the local and boundary-only paths."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from nightburst.pipeline import Capture, Pipeline
from nightburst.synthetic import simulate
from subpixel import geometry as previous
from boundary import controls, geometry as geom, motion


@pytest.fixture(scope="module")
def miniature():
    cv2.setNumThreads(1)
    scene = controls.develop()
    cap = simulate(scene, 92000, .00115, .000016)
    p = Pipeline(cap)
    return scene, cap, p, geom.variants(p)


def test_no_temporal_oracle_or_other_frame_dependency(miniature):
    _, cap, _, gs = miniature
    for i in (0, 4):
        pair = Capture(cap.dn[[3, i]], 0, a=cap.a, b=cap.b)
        result = geom.project(Pipeline(pair))
        for key, x in result.items():
            np.testing.assert_array_equal(x, gs["E9"][key][[3, i]])


def test_repeated_texture_and_no_texture_proposals():
    rng = np.random.default_rng(61)
    patch = rng.random((9, 9), dtype=np.float32)
    image = np.zeros((56, 50), np.float32)
    image[17:26, 15:24] = patch
    assert geom._match(patch, image, (18, 13)) == (19, 21)
    image[35:44, 29:38] = patch
    assert geom._match(patch, image, (18, 13)) is None
    assert geom._match(np.ones_like(patch), image, (16, 20)) is None
    assert geom._propose(image, image, np.zeros(2)) is None


@pytest.mark.parametrize("mode", ["E9", "EDGE", "LOCAL"])
def test_variant_identity_outside_selected_locations(miniature, mode):
    scene, cap, p, gs = miniature
    actual = geom.project(p, method=mode)
    prior = gs["E8H"]
    for k, a in actual.items():
        np.testing.assert_array_equal(a, gs[mode][k])
    assert not actual["discrete"][cap.ref].any()
    assert not (actual["local"] & prior["layered"]).any()
    np.testing.assert_array_equal(actual["layered"], prior["layered"] | actual["local"])
    unchanged = ~actual["discrete"]
    for k in ("values", "variance", "valid", "flow", "fb", "consistency"):
        np.testing.assert_array_equal(actual[k][unchanged], prior[k][unchanged])
    assert not prior["layered"].any()
    if mode != "EDGE":
        assert actual["local"].sum() >= 4
        assert np.mean(actual["discrete"]) < .08
        evidence = motion.measure(scene, gs, cap)
        assert evidence[mode]["subject"] < evidence["E8H"]["subject"]*.75


def test_static_control_retains_smaller_camera_translation():
    s = controls.develop(False)
    c = simulate(s, 92000, .00115, .000016)
    p = Pipeline(c)
    g = geom.project(p)
    assert not g["local"].any()
    for key, a in previous.project(p).items():
        np.testing.assert_array_equal(g[key], a)


@pytest.mark.parametrize("cfa", ["RGGB", "BGGR", "GRBG", "GBRG"])
@pytest.mark.parametrize("size", [(4, 2), (36, 54), (48, 66)])
def test_single_reference_and_flat_fallback(cfa, size):
    data = np.full((2, *size), 311, np.uint16)
    data[:, 1::2, 1::2] = 4095
    for n in (1, 2):
        p = Pipeline(Capture(data[:n], 0, cfa=cfa, origin=(1, 0)))
        g = geom.project(p)
        assert not g["layered"].any()
        assert not g["local"].any()
        for k, a in previous.project(p).items():
            np.testing.assert_array_equal(g[k], a)


def test_patch_never_enters_dense_interpolation_of_its_neighbour():
    c = SimpleNamespace(cfa="GBRG", origin=(1, 1), ref=0)
    scene = dict(flow=np.zeros((2, 6, 6, 2), np.float32), visible=np.ones((2, 6, 6), bool),
                 masks=dict(mixed=np.zeros((6, 6), bool)))
    original = {"flow": np.zeros((2, 3, 3, 2), np.float32)}
    original["flow"][1, ..., 0] = [0, 4, 8]
    g = dict(flow=original["flow"].copy(), discrete=np.zeros((2, 3, 3), bool))
    g["discrete"][1, 1, 1] = True
    g["flow"][1, 1, 1] = (0, 17)
    _, error, _ = next(motion.samples(scene, g, c, original))
    assert error[2].tolist() == [0., 1., 17., 17., 7., 8.]
    assert error[4].tolist() == [0., 1., 3., 5., 7., 8.]


def test_degenerate_method_rejected():
    with pytest.raises(ValueError):
        geom.project(None, method="unknown")
