"""Synthetic check fixtures. No downloaded data or previous execution is required."""
from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from nightburst.experiment import write_csv, write_json
from nightburst.pipeline import source_hash
from nightburst.sensor import develop, pack
from nightburst.web import png
from refine import verify_benchmark as verify


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


def test_locked_conditions_and_pairing():
    config = _read(verify.CONFIG)
    grid = verify._expected(config)
    assert len(grid)==53 and len(grid)*config["repeats"]*len(config["scenes"]) == 2544
    assert ("R1", 2, 1.) in grid and ("E7", 8, 6.) in grid
    assert ("R1", 2, 6.) not in grid and ("E1", 8, 1.) not in grid
    with pytest.raises(ValueError,match="duplicate"):
        verify._index([{"seed":1},{"seed":1}], lambda r:r["seed"])


def test_shared_interval_reproduces_linear_interpolation_without_extrapolation():
    def row(m,x,y):
        return dict(method=m,count=8,wall_sigma=x,motion_mae=y,sign_contrast=1,edge_px=2)
    a=[row("E7",5,10),row("E7",1,2)]
    b=[row("R1",2,6),row("R1",4,12)]
    match=verify._matched(a+b)
    assert (match["low"],match["sigma"],match["high"]) == (2,3,4)
    assert match["interpolated"]["E7"]["motion_mae"]==6
    assert match["interpolated"]["R1"]["motion_mae"]==9
    assert verify._matched(a+[row("R1",7,14)]) is None
    assert verify._matched(a+[row("R1",5,1)])["sigma"]==5


def test_direct_seed_deletion_and_paired_standard_error():
    a = np.array([0.,1.,3.,4.])[:,None,None]
    b = np.array([0.,1.,1.,2.])[:,None,None]
    m = np.ones((1,1),bool)
    data=dict(valid=m,truth=np.zeros_like(m,float),E7=a,R1=b,wall=m,motion=m,
              moving_edge=m,moving_dark=m)
    got = verify._paired(data)
    assert got["motion_mae"]["delta"] == -1.
    assert got["motion_mae"]["ratio"] == .5
    assert got["motion_mae"]["se"] == pytest.approx(np.std([0,0,-2,-2],ddof=1)/2)
    assert got["dark_sigma"]["delta"] == pytest.approx(np.sqrt(2/3)-np.sqrt(10/3))


def test_decision_fails_on_one_guard_or_unmatched_support():
    rules = _read(verify.CONFIG)["acceptance"]
    a = dict(dark_sigma=1.,motion_mae=1.,edge_px=1.,sign_contrast=1.,motion_neff=2.)
    b = dict(a,dark_sigma=.95,edge_px=1.10,sign_contrast=.98,motion_neff=1.5)
    match = dict(interpolated={"E7":a,"R1":b})
    assert all(verify._checks(a,b,match,rules).values())
    assert not verify._checks(a,b,None,rules)["matched_mae"]
    assert not verify._checks(a,dict(b,dark_sigma=.951),match,rules)["dark_sigma"]


@pytest.fixture
def fixed_export(tmp_path, monkeypatch):
    """Three quantised reference draws with a one-step edge and identical display levels."""
    cfg = _read(verify.CONFIG)
    spec = dict(name="sample",title="Sample",role="holdout",variant=0,a=0.,b=0.,seed=101)
    cfg.update(size=[24,20], repeats=3, counts=[8], grid=[1.], scenes=[spec])
    local = tmp_path/"config.json"
    write_json(local,cfg)
    monkeypatch.setattr(verify,"CONFIG",local)
    folder = tmp_path/"sample"
    folder.mkdir()
    dn = np.full((20,24),1400,np.uint16)
    dn[:,12:] = 2900
    yy,xx = np.indices(dn.shape)
    def norm(image):
        return (image.astype("f4")-64)/4031
    truth = norm(dn)
    stack = np.stack([norm(dn+i) for i in (1,2,3)])
    mask = np.ones_like(dn,bool)
    data = dict(truth=truth,valid=mask,wall=xx<10,motion=mask,moving_dark=xx<10,
                moving_edge=abs(xx-12)<=1,sign=mask,occluded=xx<12,revealed=xx>=12,edge=mask)
    points = {"motion":[13,14]}
    truth_scene = dict(ref=3,points=points,clean=np.stack([truth]*8),masks=data)
    monkeypatch.setattr(verify,"make_scene",lambda *args, **kwargs: truth_scene)
    monkeypatch.setattr(verify,"observe",lambda s, seed, a, b: np.stack([dn+(seed-100)]*8))
    for method in ("E7","R1"):
        data[method] = stack
        data[method+"_neff"] = np.full_like(stack,3.)
    np.savez(folder/"evidence.npz",**data)
    rgb = develop(pack(truth))
    assert all(np.array_equal(rgb, develop(pack(v))) for v in stack)
    display = cv2.transform(rgb.astype("f4"),np.float32([[.2126,.7152,.0722]]))
    profile=dict(x=list(range(24)), y=14, truth=display[14].round(4).tolist())
    mean = stack.mean(axis=0,dtype=float)
    sd = stack.std(axis=0,dtype=float,ddof=1)
    bias = abs(mean-truth)
    error = cv2.applyColorMap((bias/.05*255).astype("u1"),cv2.COLORMAP_VIRIDIS)
    (folder/"truth.png").write_bytes(png(rgb))
    seeds = [101,102,103]
    rows, draws, timings = [], [], []
    for method in cfg["methods"]:
        count = 1 if method in ("E0","E1") else 8
        neff = 1 if count==1 else 3
        (folder/(method+".png")).write_bytes(png(rgb))
        (folder/("error_"+method+".png")).write_bytes(png(error[...,::-1]))
        profile[method] = profile["truth"]
        fields = dict(name="sample",method=method,count=count,tau=1.)
        static = dict(ssim_y=1.,motion_neff=neff,ref_weight=1/neff,dark_neff=neff,
                      dark_ref_weight=1/neff,fallback_rate=float(count==1),blend=0.)
        psnr = [-10*np.log10(np.square(raw.astype(float)-truth).mean()) for raw in stack]
        for seed,q in zip(seeds,psnr,strict=True):
            draws.append(dict(**fields,**static,seed=seed,psnr_db=float(q)))
            if method in ("E7","R1"):
                timings.append(dict(seed=seed,method=method,solve_s=.01,prepare_s=0.))
        regions = dict(wall_sigma=float(sd[:,:10].mean()),dark_sigma=float(sd[:,:10].mean()),
                       motion_mae=float(bias.mean()),dark_mae=float(bias[:,:10].mean()),
                       edge_mae=float(bias[:,11:14].mean()),edge_sigma=float(sd[:,11:14].mean()),
                       occluded_mae=float(bias[:,:12].mean()),revealed_mae=float(bias[:,12:].mean()))
        contrast = float((mean.max()-mean.min())/(mean.max()+mean.min()))
        rows.append(dict(**fields,**static,**regions,repeats=3,psnr_db=float(np.mean(psnr)),
                         edge_px=.8,sign_contrast=contrast))
    write_json(folder/"profile.json",profile)
    write_csv(folder/"timings.csv",timings)
    write_csv(tmp_path/"metrics.csv",rows)
    write_csv(tmp_path/"draws.csv",draws)
    checks = dict(dark_sigma=False,motion_mae=True,matched_mae=True,
                  edge_px=True,sign_contrast=True,motion_neff=True)
    paired = {k:dict(delta=0.,se=0.,ratio=1.) for k in verify.PAIRED}
    matched = dict(low=rows[0]["wall_sigma"],high=rows[0]["wall_sigma"],sigma=rows[0]["wall_sigma"],
                   interpolated={m: dict(motion_mae=rows[0]["motion_mae"],sign_contrast=contrast,
                                         edge_px=.8) for m in ("E7","R1")})
    record = dict(**spec,seeds=seeds,points=points,rows=rows,matched=matched,checks=checks,passed=False,
                  paired=paired,median_fusion_s={"E7":.01,"R1":.01},valid_pixels=480,
                  pixels={k:int(data[k].sum()) for k in verify.MASKS[1:]})
    write_json(folder/"summary.json",record)
    write_json(tmp_path/"summary.json",dict(config=cfg,scenes=[record],source_sha256=source_hash(),
                                           passed=False))
    return tmp_path


def test_full_miniature_archive(fixed_export):
    assert verify.verify(fixed_export) == dict(scenes=1,conditions=7,draws=21,paired_outputs=6,passed=False)


@pytest.mark.parametrize("key",["valid","motion","R1_neff","E7","truth","seed","draw","metrics",
                                "interpolation","threshold","paired","overall","profile","render","time"])
def test_reject_changed_export(fixed_export,key):
    out = fixed_export
    scene = out/"sample"
    if key in ("valid","motion","R1_neff","E7","truth"):
        with np.load(scene/"evidence.npz") as f:
            data = dict(f)
        a = data[key]
        a.flat[0] = not a.flat[0] if a.dtype==bool else .5
        np.savez(scene/"evidence.npz",**data)
    elif key in ("seed","draw","metrics","time"):
        path = {"time":scene/"timings.csv","metrics":out/"metrics.csv"}.get(key,out/"draws.csv")
        rows=verify._rows(path)
        rows[0][{"seed":"seed","time":"prepare_s"}.get(key,"psnr_db")] = "1000"
        write_csv(path,rows)
    elif key == "profile":
        p = _read(scene/"profile.json")
        p["R1"][0] += 1
        write_json(scene/"profile.json",p)
    elif key == "render":
        (scene/"R1.png").write_bytes(png(np.zeros((20,24,3),np.uint8)))
    else:
        root = _read(out/"summary.json")
        record = root["scenes"][0]
        if key == "overall": root["passed"] = True
        if key == "paired": record["paired"]["dark_sigma"]["se"] = .5
        if key == "threshold": record["checks"]["dark_sigma"] = True
        if key == "interpolation": record["matched"]["sigma"] *= 2
        write_json(scene/"summary.json",record)
        write_json(out/"summary.json",root)
    with pytest.raises(ValueError):
        verify.verify(out)
