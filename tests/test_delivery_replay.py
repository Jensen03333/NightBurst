"""Failure cases for the final read-only reproduction of the synthetic baseline."""
import json

import numpy as np
import pytest

from delivery import replay
from nightburst.pipeline import Capture, Pipeline


@pytest.fixture
def pipe():
    # A small non-integral flow, clipped reference, and invalid auxiliary sample.
    dn = np.random.default_rng(1001).integers(64, 2048, (8, 32, 32), dtype=np.uint16)
    dn[3, 14, 19] = dn[5, 10, 15] = 4095
    return Pipeline(Capture(dn, ref=3))


@pytest.mark.parametrize("method,count", replay.CASES)
def test_rebuild_all_frozen_conditions(pipe, method, count):
    g = pipe.geometry(method)
    out = pipe.result(method, count)
    assert replay.weights(g, out, method, count, pipe.ref) < 5.e-7
    assert not out["weights"][:, out["invalid"]].any()


@pytest.mark.parametrize("key", ["values", "variance", "valid", "flow", "consistency", "fb"])
def test_geometry_rejects_one_changed_cell(pipe, key):
    g = pipe.geometry("E7")
    replay.geometry(pipe)
    if key == "valid":
        g[key][4, 3, 5, 2] ^= True
    elif key in ("flow", "fb"):
        g[key][1, 0, 0] = np.nan
    else:
        g[key][2, 6, 6] += 1.
    with pytest.raises(ValueError):
        replay.geometry(pipe)


@pytest.mark.parametrize("field", ["weights", "image", "invalid", "fallback", "neff", "z"])
def test_weight_audit_detects_corruption(pipe, field):
    result = pipe.result("E7", 4)
    if field in ("invalid", "fallback"):
        result[field][2, 2, 0] ^= True
    elif field == "weights":
        # Preserve total weight but move all reference evidence to an unselected frame.
        result["weights"][[0, 3]] = result["weights"][[3, 0]]
    elif field == "z":
        result["z"][4] += 1.
    else:
        result[field][2, 2, 0] += .1
    with pytest.raises(ValueError):
        replay.weights(pipe.geometry("E7"), result, "E7", 4, pipe.ref)


def test_all_reference_can_reconstruct_but_still_fails_the_gate_audit(pipe):
    result = pipe.result("E7", 1)
    with pytest.raises(ValueError, match="support"):
        replay.weights(pipe.geometry("E7"), result, "E7", 8, pipe.ref)


def test_two_pass_statistics_keep_temporal_variation_separate_from_bias():
    # Edge and sign are measured on the same known pattern in both repetitions.
    truth = np.tile(np.linspace(.05, .95, 16), (6, 1))
    active = np.ones_like(truth, bool)
    masks = dict.fromkeys(("motion", "wall", "revealed", "occluded", "edge", "sign"), active)
    stack = np.stack([truth+.1, truth-.1])
    observations = [dict(psnr_db=20.)] * 2
    report, mean, sigma = replay.summarize(stack, observations, truth, active, masks)
    np.testing.assert_allclose(mean, truth)
    np.testing.assert_allclose(sigma, np.sqrt(.02))
    assert report["motion_mae"] < 1.e-14
    assert report["wall_sigma"] == pytest.approx(np.sqrt(.02))


def test_duplicate_rows_are_not_hidden_by_dictionary_indexing(tmp_path):
    path = tmp_path / "scores.csv"
    path.write_text("seed,method,count,tau\n9,E7,8,1\n9,E7,8,1.0\n", encoding="utf8")
    with pytest.raises(ValueError, match="Duplicate"):
        replay.records(path, "seed")


@pytest.mark.parametrize("metric", [float("nan"), float("inf"), .5])
def test_measurements_must_be_finite_and_match_the_archive(metric):
    with pytest.raises(ValueError, match="motion_mae"):
        replay.compare({"motion_mae": metric}, {"motion_mae": "0.3"}, "single draw")


def test_verify_is_read_only_even_on_failure(monkeypatch, tmp_path):
    path = tmp_path/"summary.json"
    sample = {"n": 5}
    monkeypatch.setattr(replay, "OUTPUT", path)
    monkeypatch.setattr(replay, "replay", lambda: sample)
    with pytest.raises(FileNotFoundError):
        replay.run(verify=True)
    assert not path.exists()
    replay.run()
    assert json.loads(path.read_text(encoding="utf8")) == sample
    original = path.read_bytes()
    assert replay.run(verify=True) == sample
    sample["n"] = 6
    with pytest.raises(ValueError, match="mismatch"):
        replay.run(verify=True)
    assert path.read_bytes() == original
