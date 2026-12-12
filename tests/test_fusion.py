"""Deterministic invariants of registration, noise propagation and fusion."""

import cv2
import numpy as np
import pytest

from nightburst.align import prepare
from nightburst.fusion import FIXED_SCALE, METHODS, fuse


def burst(n=3, h=16, w=24, value=0.20, var=0.0001):
    values = np.full((n, h, w, 4), value, np.float32)
    return values, np.full_like(values, var), np.ones_like(values, bool)


def oracle(data, dx, dy, ref=0):
    flow = np.zeros(data[0].shape + (2,), np.float32)
    flow[1:] = dx, dy
    return prepare(*data, ref=ref, mode="oracle", flow=flow, visible=np.ones_like(data[2]))


@pytest.mark.parametrize("mode", ["none", "global", "local"])
def test_flat_scene_keeps_every_valid_frame(mode):
    data = burst(n=8, value=-0.002)
    aligned = prepare(*data, mode=mode)
    np.testing.assert_array_equal(aligned["flow"], 0)
    for method in METHODS:
        out = fuse(aligned, method=method)
        np.testing.assert_allclose(out["image"], -0.002, atol=1e-8)
        np.testing.assert_allclose(out["neff"], 1 if method in {"E0", "E1"} else 8)
        np.testing.assert_allclose(out["weights"].sum(axis=0), 1)
        assert all(np.isfinite(x).all() for x in out.values())


def test_single_frame_and_failed_auxiliaries_are_exact_identity():
    data = burst(n=1)
    data[0][0] = np.random.default_rng(3).normal(0, 0.04, data[0].shape[1:])
    aligned = prepare(*data, ref=0)
    out = fuse(aligned, ref=0)
    np.testing.assert_array_equal(out["image"], data[0][0])
    np.testing.assert_array_equal(out["neff"], 1)
    assert out["fallback"].all()

    data = burst(n=4)
    data[2][:3] = False
    for method in ("E2", "IV", "E5", "E6", "E7"):
        out = fuse(prepare(*data, mode="none"), method=method)
        np.testing.assert_array_equal(out["image"], data[0][3])
        np.testing.assert_array_equal(out["weights"][:3], 0)
        np.testing.assert_array_equal(out["neff"], 1)
        assert out["fallback"].all()


def test_selected_indices_preserve_the_original_frame_axis():
    data = burst(n=8)
    data[0][:] = np.arange(8, dtype=np.float32)[:, None, None, None] / 10
    aligned = prepare(*data, mode="none")
    out = fuse(aligned, method="E4", indices=[1, 3, 5, 7])
    np.testing.assert_allclose(out["image"], 0.4)
    np.testing.assert_array_equal(out["weights"][::2], 0)
    np.testing.assert_array_equal(out["weights"][1::2], 0.25)
    np.testing.assert_allclose(out["neff"], 4)
    for bad in ([0, 1], [3, 3], [3, -1], [3, 8], []):
        with pytest.raises(ValueError):
            fuse(aligned, indices=bad)
    for tau in (0, -1, np.inf, np.nan):
        with pytest.raises(ValueError):
            fuse(aligned, tau=tau)


def test_invalid_reference_and_all_invalid_are_explicit():
    data = burst(n=2)
    data[2][0] = False
    data[0][0] = 0.93
    data[0][1] = 0.12
    data[2][1, 0] = False
    aligned = prepare(*data, mode="none", ref=0)
    out = fuse(aligned, ref=0)
    assert out["invalid"].all()
    assert not out["fallback"].any()
    np.testing.assert_allclose(out["image"][1:], 0.12)
    np.testing.assert_allclose(out["image"][0], 0.93)
    np.testing.assert_array_equal(out["neff"][0], 0)
    np.testing.assert_array_equal(out["neff"][1:], 1)
    np.testing.assert_array_equal(out["weights"][:, 0], 0)


@pytest.mark.parametrize("method", METHODS)
def test_clipped_highlights_never_borrow_from_a_dark_occluder(method):
    data = burst(n=2)
    data[0][0, 2:5, :, 0] = 1.0
    data[0][1] = 0.01
    data[2][0, 2:5, :, 0] = False
    data[2][0, 0, :, 0] = False  # Separately flagged bad reference pixels.
    aligned = prepare(*data, ref=0, mode="none")
    saturated = np.zeros_like(data[2])
    saturated[0, 2:5, :, 0] = True
    aligned["saturated"] = saturated
    out = fuse(aligned, ref=0, method=method)
    mask = saturated[0]
    assert out["invalid"][mask].all()
    assert not out["fallback"][mask].any()
    np.testing.assert_array_equal(out["image"][mask], 1)
    np.testing.assert_array_equal(out["weights"][:, mask], 0)
    np.testing.assert_array_equal(out["neff"][mask], 0)
    if method not in ("E0", "E1"):
        np.testing.assert_allclose(out["image"][0, :, 0], 0.01)
        np.testing.assert_array_equal(out["neff"][0, :, 0], 1)


def test_nonfinite_values_and_zero_variance_cannot_poison_the_burst():
    data = burst(n=4, var=0)
    data[0][0, 0] = np.nan
    data[1][1, 0] = np.inf
    data[1][2, 0] = -1
    data[0][3, 0] = -np.inf
    aligned = prepare(*data, mode="none")
    assert not aligned["valid"][:, 0].any()
    for method in METHODS:
        out = fuse(aligned, method=method)
        assert all(np.isfinite(x).all() for x in out.values())
        np.testing.assert_array_equal(out["neff"][0], 0)
        np.testing.assert_array_equal(out["weights"][:, 0], 0)


@pytest.mark.parametrize("dx, dy, factor", [(0, 0, 1), (1, 0, 0.5), (1, 1, 0.25),
                                          (0.5, -0.5, (0.25**2 + 0.75**2)**2)])
def test_oracle_bilinear_variance_and_same_colour_only(dx, dy, factor):
    data = burst(n=2, var=0.002)
    ramp = np.arange(24, dtype=np.float32)[:, None] * 0.001
    data[0][:] = np.array([0.8, 0.25, 0.35, 0.04], np.float32) + ramp
    aligned = oracle(data, dx, dy)
    np.testing.assert_allclose(aligned["variance"][1, 1:-1, 1:-1], 0.002 * factor)
    np.testing.assert_allclose(aligned["values"][1, 1:-1, 1:-1],
                               data[0][0, 1:-1, 1:-1] + 0.001 * dx / 2, atol=1e-7)
    if dx > 0:
        assert not aligned["valid"][1, :, -1].any()
    if dy < 0:
        assert not aligned["valid"][1, 0].any()
    if dx == dy == 0:
        assert aligned["valid"].all()


def test_nonzero_interpolation_coefficients_require_all_neighbours_valid():
    data = burst(n=2)
    data[2][1, 4, 5, 1] = False
    exact = oracle(data, 0, 0)
    assert exact["valid"][1, 4, 4].all()
    half = oracle(data, 1, 0)
    assert not half["valid"][1, 4, 4, 1]
    assert half["valid"][1, 4, 4, [0, 2, 3]].all()


def test_visibility_oracle_and_integer_motion_preserve_noiseless_red_blue_edges():
    data = burst(n=2, var=0)
    data[0][0, :, :12] = [1, 0, 0, 0]
    data[0][0, :, 12:] = [0, 0, 0, 1]
    data[0][1] = np.roll(data[0][0], 2, axis=1)
    visible = np.ones_like(data[2])
    visible[1, :, 6:10] = False
    flow = np.zeros(data[0].shape + (2,), np.float32)
    flow[1, ..., 0] = 4
    aligned = prepare(*data, ref=0, mode="oracle", flow=flow, visible=visible)
    out = fuse(aligned, ref=0)
    np.testing.assert_array_equal(out["image"], data[0][0])
    np.testing.assert_array_equal(out["neff"][:, :6], 2)
    np.testing.assert_array_equal(out["neff"][:, 6:10], 1)
    np.testing.assert_array_equal(out["neff"][:, -2:], 1)
    with pytest.raises(ValueError, match="ground truth"):
        prepare(*data, ref=0, mode="local", flow=flow, visible=visible)


@pytest.mark.parametrize("dx,dy", [(4, -3), (0.5, -0.75), (-0.25, 0.6)])
def test_estimated_motion_points_from_reference_to_source_in_sensor_units(dx, dy):
    rng = np.random.default_rng(100)
    h, w = 96, 160
    data = burst(n=2, h=h, w=w)
    base = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (7, 7), 1.2)
    shifted = cv2.warpAffine(base, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h),
                             borderMode=cv2.BORDER_REFLECT)
    data[0][0] = base[..., None]
    data[0][1] = shifted[..., None]
    for mode in ("global", "local"):
        result = prepare(*data, ref=0, mode=mode)
        estimate = np.median(result["flow"][1], axis=(0, 1))
        np.testing.assert_allclose(estimate, [2*dx, 2*dy], atol=0.12)
        np.testing.assert_array_equal(result["values"][0], data[0][0])


def test_visible_moving_patch_retains_information_after_local_alignment():
    rng = np.random.default_rng(101)
    data = burst(n=2, h=100, w=150)
    a = cv2.GaussianBlur(rng.uniform(0.01, 0.25, (100, 150)).astype("f"), (5, 5), 1)
    b = a.copy()
    patch = cv2.GaussianBlur(rng.uniform(0.3, 0.9, (48, 55)).astype("f"), (5, 5), 0.7)
    a[25:73, 44:99], b[25:73, 48:103] = patch, patch
    data[0][0], data[0][1] = a[..., None], b[..., None]
    local = prepare(*data, ref=0, mode="local")
    crop = (slice(35, 63), slice(54, 89))
    np.testing.assert_allclose(np.median(local["flow"][1][crop], axis=(0, 1)),
                               [8, 0], atol=0.2)
    assert np.median(local["consistency"][1][crop]) > 0.9
    out = fuse(local, ref=0)
    assert np.median(out["neff"][crop]) > 1.9


def test_soft_gates_have_their_documented_scales():
    data = burst(n=2, value=0, var=0.00005)
    data[0][1] = FIXED_SCALE
    aligned = prepare(*data, mode="none", ref=0)
    for method in ("E5", "E6", "E7"):
        out = fuse(aligned, ref=0, method=method, tau=1)
        np.testing.assert_allclose(out["z"][1], 1, atol=1e-6)
        np.testing.assert_allclose(out["weights"][1], 1 / 3, atol=1e-6)
        np.testing.assert_allclose(out["neff"], 1.8, atol=1e-6)
    aligned["consistency"][1] = 0
    assert fuse(aligned, ref=0, method="E7")["fallback"].all()
    assert not fuse(aligned, ref=0, method="E6")["fallback"].any()


def test_fusion_preserves_the_expected_iid_flat_field_noise_ratio():
    rng = np.random.default_rng(190)
    data = burst(n=8, h=96, w=128, var=0.0001)
    data[0][:] += rng.normal(0, 0.01, data[0].shape)
    out = fuse(prepare(*data, mode="none"), method="E2")
    np.testing.assert_allclose(np.std(out["image"]), 0.01 / np.sqrt(8), rtol=0.015)



@pytest.mark.parametrize("cfa,origin", [("RGGB", (0, 0)), ("GRBG", (0, 1)),
                                        ("GBRG", (1, 1)), ("BGGR", (1, 0))])
def test_nonuniform_flow_is_sampled_at_each_colour_phase(monkeypatch, cfa, origin):
    from nightburst import align

    def varying_flow(a, b, shift, x, y):
        return np.stack((x * 0.125, y * 0.125), axis=-1)

    monkeypatch.setattr(align, "_dense", varying_flow)
    data = burst(n=2)
    y, x = np.indices(data[0].shape[1:3], dtype=np.float32)
    data[0][:] = (x * 0.02 + y * 0.01)[..., None]
    out = prepare(*data, ref=0, mode="local", cfa=cfa, origin=origin)
    # Reconstruct phases by labelling the physical CFA tile independently.
    tile = np.array(list(cfa)).reshape(2, 2)
    tile = np.roll(tile, (-origin[0], -origin[1]), axis=(0, 1))
    for cy in (0, 1):
        for cx in (0, 1):
            colour = tile[cy, cx]
            k = {"R": 0, "G": 1 if "R" in tile[cy] else 2, "B": 3}[colour]
            sx = 6 + 0.125 * (6 + (cx - 0.5) / 2)
            sy = 5 + 0.125 * (5 + (cy - 0.5) / 2)
            np.testing.assert_allclose(out["values"][1, 5, 6, k], sx * 0.02 + sy * 0.01,
                                       atol=1e-7)


def test_identical_dn_discrepancies_have_different_normalized_confidence():
    data = burst(n=2, value=0)
    scale = 4031
    data[0][1] = 8 / scale
    data[1][:, :, :12] = (2 / scale)**2 / 2
    data[1][:, :, 12:] = (10 / scale)**2 / 2
    aligned = prepare(*data, ref=0, mode="none")
    fixed = fuse(aligned, ref=0, method="E5", tau=1)
    norm = fuse(aligned, ref=0, method="E6", tau=1)
    np.testing.assert_allclose(norm["z"][1, :, :12], 4, rtol=3e-6)
    np.testing.assert_allclose(norm["z"][1, :, 12:], 0.8, rtol=3e-6)
    np.testing.assert_allclose(fixed["weights"][1, :, :12], fixed["weights"][1, :, 12:])
    assert norm["weights"][1, 0, 0, 0] < norm["weights"][1, 0, -1, 0]
