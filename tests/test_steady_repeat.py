"""Post-hoc repeat tests on tiny controlled readings. No real data or model is run."""
import json
import shutil
from statistics import mean, stdev
from types import SimpleNamespace

import numpy as np
import pytest

from nightburst.experiment import write_json
from nightburst.sensor import pack
from steady import repeat as r


def test_sitewise_sample_sd_and_paired_ratio_error_against_scalar_deletions():
    rng = np.random.default_rng(720)
    samples = rng.normal(size=(2, 12, 5)) * np.arange(1., 6.)
    samples[1] += .7*samples[0]
    record = r._statistics(samples, 801)

    def score(series):
        return mean(stdev(column) for column in series.T)
    f, g = map(score, samples)
    ratios = []
    for j in range(12):
        a, b = map(score, np.delete(samples, j, axis=1))
        ratios.append(b/a)
    se = stdev(ratios)*11/np.sqrt(12)
    assert record == pytest.approx(dict(start=801, count=12, e8f=f, e8g=g, ratio=g/f, ratio_se=se))


def test_pooled_measurement_uses_all_draws_instead_of_mean_block_ratio():
    first = np.arange(48, dtype=float)
    second = first % 12
    x = np.stack((first, second))[:, :, None]
    assert all(r._statistics(x[:, j:j+12], j)["ratio"] == 1. for j in range(0, 48, 12))
    assert r._statistics(x, 0)["ratio"] == pytest.approx(stdev(second)/stdev(first))
    with pytest.raises(ValueError, match="Undefined"):
        r._statistics(np.zeros_like(x), 0)


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    home = tmp_path_factory.mktemp("repeat_mock")
    main = home/"primary"
    out = home/"repeat"
    cfg = r._read(r.CONFIG)
    primary = r.benchmark.config()
    mask = np.zeros((4, 6), bool)
    mask[:, 1:5] = True
    valid = np.ones_like(mask)
    valid[0, 1] = False
    truth = np.full(mask.shape, .25, np.float32)
    scene = dict(ref=3, clean=np.stack([truth]*8), masks={"moving_edge": mask})
    records = []
    for spec in primary["eval_scenes"]:
        folder = main/spec["name"]
        folder.mkdir(parents=True)
        path = folder/"evidence.npz"
        np.savez(path, truth=truth, valid=valid, moving_edge=mask)
        records.append(dict(spec, seeds=list(range(spec["seed"], spec["seed"]+12)),
                            archives={path.name: r._sha(path)}))
    frozen = {"weights": "mock"}
    write_json(main/"summary.json", dict(config=primary, sources=frozen, scenes=records))
    write_json(home/"protocol.json", cfg)
    calls = []

    def simulate(current, seed, a, b):
        assert current is scene and a > 0 and b > 0
        dn = np.full((8, *mask.shape), 1024, np.uint16)
        dn[3] += 4*(seed % 17)
        if seed % 1000 == 0:
            dn[3, 1, 2] = 4095  # Clip in just one draw of the first block.
        return SimpleNamespace(ref=3, white=4095, dn=dn, cfa="RGGB")

    class Projection:
        def __init__(self, cap):
            self.dn = cap.dn

        def geometry(self, method):
            assert method == "E7"
            raw = pack(self.dn)
            output = dict(values=raw.astype(np.float32)/4096., saturated=raw == 4095,
                          valid=raw < 4095, consistency=np.ones(raw.shape[:-1], np.float32))
            calls.append([id(output)])
            return output

    def mock(g, ref, method, tau):
        assert tau == 1. and ref == 3 and all(not v.flags.writeable for v in g.values())
        assert calls[-1][0] == id(g)
        calls[-1].append(method)
        values = g["values"]
        good = g["valid"][ref]
        w = np.zeros_like(values)
        w[ref] = good
        if method == "E8G":
            w[ref] *= .5
            w[0] = w[ref]
        y = np.where(good, (w*values).sum(axis=0), values[ref])
        return dict(image=y, weights=w, invalid=~good, fallback=good & (method == "E8F"),
                    neff=good.astype(np.float32) * (2 if method == "E8G" else 1))

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(r, "CONFIG", home/"protocol.json")
        patch.setattr(r, "MAIN", main)
        patch.setattr(r.benchmark, "_sources", lambda: frozen)
        patch.setattr(r.benchmark, "source", lambda spec: scene)
        patch.setattr(r, "simulate", simulate)
        patch.setattr(r, "Pipeline", Projection)
        patch.setattr(r, "_estimate", mock)
        result = r.run(out)
        yield SimpleNamespace(out=out, main=main, report=result, calls=calls)


def test_new_seed_blocks_shared_support_and_read_only_rerun(experiment):
    ex = experiment
    before = {p: p.stat().st_mtime_ns for p in ex.out.rglob("*") if p.is_file()}
    count = len(ex.calls)
    report = r.run(ex.out, verify=True)
    assert report == ex.report and report["posthoc"] and not report["changes_acceptance"]
    assert len(ex.calls) == count + 96
    assert all(call[1:] == ["E8F", "E8G"] for call in ex.calls)
    assert before == {p: p.stat().st_mtime_ns for p in ex.out.rglob("*") if p.is_file()}
    for record, start in zip(report["scenes"], (84000, 85000), strict=True):
        assert record["seeds"] == list(range(start, start+48))
        assert [block["start"] for block in record["blocks"]] == [start+i for i in (0, 12, 24, 36)]
        assert record["pooled"]["count"] == 48
        assert (record["original_pixels"], record["excluded_pixels"], record["pixels"]) == (15, 1, 14)
        for stats in [record["pooled"], *record["blocks"]]:
            assert stats["ratio"] == pytest.approx(.5)
            assert stats["ratio_se"] == pytest.approx(0.)
        with np.load(ex.out/record["name"]/"evidence.npz", allow_pickle=False) as z:
            assert z["outputs"].shape == (2, 48, 15)
            assert np.array_equal(z["keep"], (z["reference_dn"] < 4095).all(axis=0))
            assert np.array_equal(z["seeds"], record["seeds"])
            assert 1 not in z["positions"]  # Initially invalid in the main benchmark.
            assert z["positions"][~z["keep"]].tolist() == [8]
    assert len(r._table(ex.out/"metrics.csv")) == 10


@pytest.mark.parametrize("change", ["old_seed", "overlap", "count", "tau", "blocks"])
def test_reject_overlapping_seeds_or_protocol_changes(experiment, monkeypatch, tmp_path, change):
    cfg = r._read(r.CONFIG)
    if change == "old_seed":
        cfg["starts"]["umbrella"] = 82000
    elif change == "overlap":
        cfg["starts"]["skater"] = cfg["starts"]["umbrella"] + 47
    else:
        cfg[change] += 1
    path = tmp_path/"protocol.json"
    write_json(path, cfg)
    monkeypatch.setattr(r, "CONFIG", path)
    with pytest.raises(ValueError):
        r._plan()


@pytest.mark.parametrize("change", ["trajectory", "mask", "summary", "projection", "csv"])
def test_replay_detects_changes(experiment, tmp_path, change):
    out = shutil.copytree(experiment.out, tmp_path/"edited")
    if change in ("trajectory", "mask"):
        path = out/"umbrella/evidence.npz"
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        if change == "trajectory":
            arrays["outputs"][1, 35, 7] += .1
        else:
            arrays["keep"][0] ^= True
        np.savez_compressed(path, **arrays)
    elif change in ("summary", "projection"):
        report = json.loads((out/"summary.json").read_text(encoding="utf8"))
        record = report["scenes"][0]
        if change == "summary":
            record["pooled"]["ratio"] = .8
        else:
            record["inputs"][0]["projection_sha256"] = "f"*64
        write_json(out/"summary.json", report)
    else:
        (out/"metrics.csv").write_text("wrong", encoding="utf8")
    with pytest.raises(ValueError):
        r.run(out, verify=True)


def test_main_report_cannot_be_overwritten(experiment):
    with pytest.raises(ValueError, match="separate"):
        r.run(experiment.main)
