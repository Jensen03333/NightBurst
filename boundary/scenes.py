"""Noiseless night bursts for evaluating large and small moving silhouettes."""
from __future__ import annotations

import cv2
import numpy as np

from compact.scenes import _labels
from contour.scenes import _integrate, _translate
from nightburst.sensor import offsets
from refine.scenes import _Canvas, _H, _REF, _S, _W, _linear, _targets

# (x, y) displacements in quarter-pitch units. One pixel integrates 4 x 4 samples.
_STEP = {"busker": (-41, -14), "rover": (37, 15)}
_SHAKE = {
    "busker": ((3, -4), (-3, -1), (1, 4), (0, 0), (-5, 1), (2, 3), (4, -2), (-2, 1)),
    "rover": ((-3, 1), (2, -4), (5, 2), (0, 0), (-1, 5), (-4, -2), (3, -1), (-2, 3)),
}


def _jazz_club():
    """Art deco club, arched windows, illuminated marquee and wet paving."""
    b = _Canvas((17, 23, 53), (109, 57, 80))
    rng = np.random.default_rng(90457)
    for y in range(0, 150, 6):
        for x in range(-(y % 12), 320, 14):
            b.rect((x, y, x+13, y+5), rng.choice(["#4c3447", "#563843", "#49334a", "#583e50"]))
    for x in (-6, 64, 134, 204, 274):
        b.rect((x, 21, x+55, 134), "#251d37", 3)
        for y, h, tint in ((27, 17, "#382842"), (40, 20, "#f49954"), (49, 15, "#6a4c5b")):
            b.rect((x+4, y, x+51, y+h), tint, 1.5)
        b.oval((x+4, 43, x+51, 95), "#bf7861")
        b.oval((x+6, 45, x+49, 93), "#ffc979")
        b.rect((x+4, 68, x+51, 125), "#aa5743")
        b.rect((x+6, 68, x+49, 122), "#e99859")
        for theta in np.linspace(np.pi, 2*np.pi, 9):
            b.line((x+27, 68, x+27+21*np.cos(theta), 68+23*np.sin(theta)), "#613750", 1.35)
        b.oval((x+20, 61, x+34, 75), "#4d2a44")
        b.line((x+4, 68, x+51, 68), "#301c35", 3.2)
        for t in (7, 17, 29, 40):
            b.rect((x+t, 70, x+t+8, 116), rng.choice(["#be6650", "#f7ab4d", "#9a4a55"]))
            b.line((x+t, 69, x+t, 118), "#2c2035", 1.5)
        for y in (85, 105, 118):
            b.line((x+4, y, x+51, y), "#442641", 2.)
        for j in range(5):
            y = int(rng.integers(91, 106))
            x0 = x+6+8*j
            b.oval((x0, y, x0+8, y+9), "#2b2235")
            b.oval((x0-4, y+7, x0+13, y+24), "#232038")
        b.line((x+3, 120, x+53, 120), "#502d47", 3.7)
        b.line((x+3, 120, x+53, 120), "#e29460", .8)
        for dx in (57, 61, 65):
            b.line((x+dx, 20, x+dx, 135), "#b76656" if dx==61 else "#3b2b41", 2.25)
        b.rect((x+56, 126, x+68, 135), "#392b47", 1)
    for y, col, width in ((6, "#a1535b", 2.), (13, "#211e37", 4.),
                          (18, "#e1a55f", 1.5), (23, "#201d35", 2.7)):
        b.line((0, y, 320, y), col, width)
    for x in range(3, 320, 9):
        b.oval((x, 8, x+3, 11), "#ffbb6b")
    b.rect((0, 135, 320, 192), "#222036")
    for y in (137, 141, 147, 161, 184):
        b.line((0, y, 320, y), "#785267" if y < 150 else "#433248", 1.4)
    for x in range(-240, 345, 34):
        b.line((x, 139, x*.87+97, 192), "#49344e", 1.2)
    for _ in range(250):
        x, y = rng.uniform([0, 137], [320, 192])
        col = rng.choice(["#7b4864", "#3b3250", "#a66252", "#c87b51", "#485375"])
        b.line((x, y, x+rng.uniform(1., 12.), y), col, rng.uniform(.25, 1.25))
    # The brass lamp pair and an overhead neon sign flank the performance space.
    for x in (77, 252):
        b.line((x, 75, x, 150), "#161c34", 3.3)
        b.rect((x-4, 137, x+4, 151), "#151c33", 1)
        b.line((x+1, 76, x+1, 137), "#d69054", .85)
        b.poly((x-9, 57, x+9, 57, x+5, 77, x-5, 77), "#131b32")
        b.poly((x-7, 59, x+7, 59, x+4, 73, x-4, 73), "#fb9654")
        b.oval((x-4, 61, x+4, 71), "#ffed9c")
        b.poly((x-12, 58, x, 48, x+12, 58), "#2a263e")
        b.line((x-10, 57, x, 49, x+8, 56), "#f6b16a", 1.2)
    b.rect((212, 3, 316, 35), "#eb7268", 6)
    b.rect((214, 5, 314, 33), "#172136", 5)
    b.line((217, 28, 308, 28), "#379591", 1.)
    b.text(221, 10, "LATE  JAZZ", 15.5, "#a0ffe1")
    b.line((301, 19, 301, 10, 306, 12), "#ff9858", 1.5)
    b.oval((296, 18, 302, 22), "#ff9858")
    for x in (4, 259):
        b.rect((x, 87, x+57, 145), "#12162e", 3)
        b.rect((x+2, 89, x+55, 143), "#996552", 2)
        b.rect((x+3, 90, x+54, 142), "#211e32", 2)
        b.text(x+10, 93, "CLUB  52", 7.3, "#edb277")
    b.rect((6, 164, 61, 187), "#1a1932", 3)
    b.line((8, 165, 59, 165), "#d28c5a", 1.5)
    return b


def _saxophonist():
    """One rigid silhouette including brim, scarf, backpack, hands and polished brass."""
    c = _Canvas()
    # Trousers, two distinct shoe silhouettes and a forward stride.
    c.poly((141, 107, 181, 103, 190, 120, 194, 143, 214, 162, 202, 171,
            177, 156, 161, 128, 145, 149, 143, 170, 121, 169, 120, 143), "#0f1b32")
    c.poly((146, 116, 171, 114, 150, 138, 136, 147, 130, 164, 122, 164,
            124, 143), "#233250")
    c.line((160, 124, 138, 143, 134, 166), "#375073", 2.)
    c.line((175, 119, 184, 148, 206, 164), "#364768", 2.7)
    c.line((190, 124, 196, 143, 211, 158), "#856674", 1.7)
    c.poly((120, 162, 144, 163, 144, 177, 101, 177, 101, 172, 115, 168), "#311e32")
    c.line((102, 177, 145, 177), "#c98968", 2.2)
    c.line((119, 165, 126, 168), "#b5846d", 1.5)
    c.poly((201, 163, 214, 156, 224, 167, 208, 178, 189, 178, 190, 172), "#281d34")
    c.line((189, 178, 208, 178, 224, 167), "#d19b76", 2.1)
    # Instrument case and flared coat tails.
    c.rect((176, 57, 211, 114), "#10172d", 8)
    c.rect((183, 61, 208, 107), "#243147", 6)
    c.line((201, 61, 206, 66, 209, 101), "#499593", 1.6)
    c.rect((180, 79, 211, 102), "#172338", 4)
    c.line((186, 86, 205, 86), "#d28a61", 1.5)
    c.rect((194, 85, 199, 89), "#efc05a", 1)
    c.poly((142, 60, 159, 50, 182, 56, 197, 77, 190, 94, 200, 124, 177, 122,
            167, 115, 156, 128, 126, 122, 134, 96, 126, 82), "#14233b")
    c.poly((150, 64, 157, 65, 151, 90, 153, 118, 131, 118, 138, 99, 132, 77), "#21505b")
    c.poly((159, 61, 175, 62, 188, 76, 182, 96, 192, 119, 167, 109, 157, 90), "#1a3445")
    c.line((180, 59, 188, 83, 186, 99, 195, 121), "#4e887f", 1.8)
    c.line((153, 77, 157, 98, 157, 117), "#58807a", 1.2)
    for y in (79, 91, 103):
        c.oval((158, y, 161, y+3), "#d4a053")
    # The face in profile and a wide-banded, asymmetrical felt hat.
    c.poly((132, 34, 171, 35, 175, 48, 165, 60, 146, 62, 132, 57,
            132, 51, 126, 49, 131, 42), "#b85f46")
    c.poly((132, 38, 148, 39, 147, 52, 135, 55, 129, 48), "#e89961")
    c.poly((147, 37, 172, 35, 176, 45, 172, 55, 157, 58, 147, 52), "#2d1b2e")
    c.oval((148, 43, 155, 52), "#cf8056")
    c.line((136, 52, 142, 52), "#712f30", 1.5)
    c.line((127, 41, 153, 40), "#16172b", 2.4)
    c.oval((131, 40, 142, 47), "#111b31")
    c.line((134, 41, 139, 41), "#66bbac", 1.3)
    c.poly((125, 31, 132, 19, 145, 17, 152, 20, 173, 18, 181, 35), "#1b2a43")
    c.poly((128, 29, 174, 26, 178, 34, 126, 36), "#bd4750")
    c.line((134, 20, 145, 18, 153, 21, 170, 19), "#587493", 1.35)
    c.poly((111, 35, 141, 32, 188, 30, 192, 34, 169, 39, 131, 40, 112, 38), "#11182e")
    c.line((112, 35, 144, 32, 187, 30), "#78c3af", 1.6)
    # Windblown red scarf and the far hand.
    c.poly((145, 60, 167, 53, 196, 52, 212, 42, 231, 43, 215, 53,
            209, 62, 190, 63, 179, 70, 151, 70, 137, 65), "#c6404c")
    c.line((140, 63, 159, 60, 177, 57, 201, 55, 216, 46, 228, 44), "#ff9b57", 1.7)
    c.poly((141, 65, 152, 67, 141, 88, 130, 86), "#e45944")
    c.line((133, 80, 144, 83), "#ffe1a4", 1.4)
    c.poly((131, 70, 138, 78, 117, 96, 106, 90, 112, 80), "#1c354a")
    c.oval((106, 79, 122, 92), "#d47748")
    # Curved tenor saxophone, its bell and the small highlights on separate keys.
    c.line((134, 53, 122, 54, 118, 59, 121, 69), "#3f2732", 3.7)
    c.line((121, 54, 118, 59, 120, 68, 140, 103, 139, 111, 133, 117, 120, 118,
            110, 111, 102, 96), "#b26a32", 10.)
    c.line((121, 54, 118, 59, 120, 68, 140, 103, 138, 112, 132, 116, 121, 116,
            111, 109, 104, 96), "#eda038", 6.5)
    c.line((119, 55, 118, 61, 123, 71, 141, 102, 138, 112, 132, 116,
            121, 116, 113, 110), "#fff2a3", 1.7)
    c.poly((110, 111, 94, 99, 85, 94, 111, 82, 109, 96, 115, 109), "#dc7d30")
    c.line((91, 96, 107, 107), "#ffcf68", 2.7)
    c.line((85, 94, 112, 82), "#ffe88e", 5.3)
    c.line((86, 94, 111, 82), "#783632", 2.45)
    for x, y in ((122, 72), (125, 78), (128, 84), (131, 90), (134, 96), (137, 102)):
        c.line((x-5, y+2, x+5, y-2), "#9e5734", 1.25)
        c.oval((x-4, y-1, x, y+3), "#fff19f")
    c.poly((169, 66, 181, 69, 185, 83, 175, 100, 160, 103, 137, 95, 140, 84,
            162, 87), "#1d354c")
    c.line((179, 74, 178, 85, 167, 95, 146, 92), "#486877", 2.5)
    c.line((143, 84, 139, 95), "#f29257", 3.4)
    c.poly((142, 86, 130, 79, 124, 81, 128, 89, 135, 95, 140, 94), "#df8050")
    c.line((129, 83, 136, 87), "#ffcb83", 1.3)
    return c


def _busker():
    return _jazz_club(), _saxophonist(), dict(wall=(11, 103, 54, 136),
        edge=(266, 103, 309, 136), tiles=(11, 171, 9), slope=-9/32,
        sign=(219, 8, 300, 26), probe=(121, 48))

def _botanical_station():
    """Glass growing bays over a wet tile walkway, viewed from slightly above."""
    b = _Canvas((8, 26, 49), (64, 114, 112))
    rng = np.random.default_rng(76132)
    for _ in range(135):
        x, y = rng.uniform((0, 0), (320, 52))
        b.oval((x, y, x+.45, y+.45), rng.choice(["#bedcd4", "#7489ac", "#ffdf9d"]))
    b.oval((239, 5, 260, 26), "#b8dccd")
    b.oval((235, 3, 255, 23), "#102940")
    # Turquoise evening glass, mullions, lit shelves and individual seedling silhouettes.
    for bay in range(-1, 5):
        x = bay*74+14
        top = int(rng.integers(20, 35))
        b.poly((x, 48, x+35, top, x+74, 48, x+74, 113, x, 113), "#1c3f53")
        b.line((x, 48, x+35, top, x+74, 48), "#a8bdb4", 2.2)
        for u in range(5, 73, 12):
            b.line((x+u, 48, x+35, top), "#5c8992", 1.)
        b.line((x+34, top-2, x+37, 96), "#121e30", 2.6)
        for row in range(2):
            y = 50+row*23
            b.rect((x, y, x+74, y+23), rng.choice(["#1d5e5b", "#49646d", "#235365"]))
            b.rect((x+2, y+4, x+72, y+20), "#193d48")
            b.line((x+3, y+2, x+71, y+2), "#bbf4b4", 1.6)
            for u in range(x+3, x+71, 6):
                height = rng.uniform(5., 14.)
                b.line((u, y+20, u, y+20-height), "#69b685", 1.1)
                for side in (-1, 1):
                    v = y+21-height*.55
                    b.poly((u, v, u+side*2, v-4, u+side*5, v-6,
                            u+side*3, v-1), rng.choice(["#4b9980", "#8bbb6c", "#2f765b"]))
                if rng.random() < .27:
                    b.oval((u-1, y+19-height, u+2, y+22-height), "#ec8652")
            b.line((x, y+21, x+74, y+21), "#142431", 3.)
        for j in range(5):
            u = x+18*j
            b.line((u, 48, u, 108), "#183343", 2.5)
            b.line((u+.75, 48, u+.75, 108), "#59898b", .65)
        b.rect((x, 96, x+74, 118), "#1d384a")
        b.line((x, 97, x+74, 97), "#98beb2", 1.4)
        for u in range(x+3, x+72, 7):
            b.line((u, 99, u, 113), "#274b56", 1.2)
    b.line((0, 111, 320, 111), "#70b69a", 2.)
    b.rect((0, 113, 320, 192), "#20374a")
    # Distinct drainage channels and foreshortened floor markings behind the rover.
    for y in (114, 121, 131, 146, 167, 191):
        b.line((0, y, 320, y), "#152539", 2.)
        b.line((0, y+1, 320, y+1), "#506476", .8)
    for x in range(-32, 368, 19):
        b.line((x, 112, x*1.6-122, 192), "#11263b", 1.4)
    for _ in range(590):
        x, y = rng.uniform((0, 113), (320, 192))
        col = rng.choice(["#365268", "#526e7a", "#263745", "#304556", "#39596d"])
        b.line((x, y, x+rng.uniform(1., 6.), y+.4), col, rng.choice([.5, .8, 1.2]))
    for left, right in ((48, 88), (240, 209)):
        b.line((left, 113, right, 192), "#0e2836", 6.)
        b.line((left, 113, right, 192), "#5a8284", 3.)
        for t in np.arange(.02, 1., .08):
            x = left*(1-t)+right*t
            y = 113+79*t
            b.line((x-1.7, y, x+1.7, y-1.5), "#122235", 1.45)
    for x in range(-14, 340, 37):
        b.poly((x, 158, x+15, 158, x+10, 162, x-5, 162), "#ac9764")
    b.line((10, 181, 60, 181), "#d5b36c", 1.7)
    b.line((57, 176, 64, 181, 57, 186), "#d5b36c", 1.7)
    b.rect((77, 5, 193, 27), "#88caa8", 3)
    b.rect((79, 7, 191, 25), "#112937", 2)
    b.text(86, 10, "BAY  7    /    LAB", 12., "#edffd6")
    b.poly((180, 11, 185, 16, 180, 21, 175, 16), "#efab47")
    b.rect((237, 171, 292, 187), "#0c2533", 2)
    for x in (5, 259):
        b.rect((x, 8, x+56, 58), "#668f90", 2)
        b.rect((x+2, 10, x+54, 56), "#0d2639", 2)
        b.line((x+5, 54, x+51, 54), "#5eaa88", 1.)
    return b


def _inspector():
    """A compact dark chassis with an amber beacon, mast camera and three visible tyres."""
    c = _Canvas()
    c.line((148, 115, 148, 106), "#29384c", 1.65)
    c.line((148, 106, 148, 103), "#73b2af", .8)
    c.oval((146, 102, 150, 106), "#e77b39")
    c.oval((147, 102, 149, 104), "#ffef7f")
    c.rect((158, 106, 163, 114), "#1b2a3b", 1)
    c.rect((157, 103, 165, 108), "#2e5160", 1.2)
    c.rect((157, 103, 165, 105), "#7ad7c3", 1)
    c.line((160, 108, 161, 111), "#5f7181", 1.)
    c.rect((167, 106, 170, 116), "#142432", 1)
    c.rect((164, 104, 174, 110), "#162839", 1.75)
    c.line((166, 105, 172, 105), "#ecd48e", .8)
    c.oval((169, 105, 173, 109), "#4d8b99")
    c.oval((170, 106, 172, 108), "#c1fff6")
    c.rect((142, 116, 178, 127), "#0d192c", 2.3)
    c.poly((142, 114, 146, 111, 170, 111, 178, 115, 176, 122, 142, 123), "#15253b")
    c.poly((142, 114, 146, 111, 170, 111, 176, 114), "#32505d")
    c.line((144, 114, 174, 114), "#73c5ae", .95)
    c.rect((141, 116, 146, 122), "#9c4228", 1)
    c.rect((142, 116, 144, 120), "#ff6930", .6)
    for x in (148, 150, 152):
        c.line((x, 116, x, 120), "#57717a", 1.)
    c.poly((157, 116, 160, 116, 158, 120, 155, 120), "#ecaa47")
    c.poly((162, 116, 165, 116, 163, 120, 160, 120), "#ecaa47")
    c.rect((171, 115, 180, 122), "#22505b", 1.5)
    c.rect((174, 116, 180, 120), "#f0a950", .8)
    c.rect((176, 116, 180, 119), "#ffffc6", .8)
    c.line((141, 122, 179, 122), "#3e5965", 1.4)
    for x in (147, 159, 172):
        for r, col in ((5.6, "#0c1629"), (4.1, "#33485e"), (3.3, "#0e202e"), (1.8, "#7fa6a7")):
            c.oval((x-r, 127-r, x+r, 127+r), col)
        c.oval((x-.65, 126.35, x+.65, 127.65), "#102436")
        c.line((x-4, 124, x-2, 122, x+3, 122), "#558087", .8)
    return c


def _rover():
    return _botanical_station(), _inspector(), dict(wall=(11, 16, 54, 48),
        edge=(265, 16, 308, 48), tiles=(243, 174, 9), slope=7/32,
        sign=(84, 9, 176, 23), probe=(182, 127))


def make_scene(name):
    """Generate an ideal 8-frame RGGB burst and independent reference-site labels."""
    if name not in _STEP:
        raise ValueError("Expected 'busker' or 'rover'")
    static, subject, layout = (_busker if name == "busker" else _rover)()
    masks = {k: np.zeros((_H, _W), bool) for k in ("wall", "edge", "flat", "sign")}
    background = _linear(static)
    _targets(background, layout, masks)
    alpha = np.asarray(subject.img)[..., 3].astype(np.float32)/255.
    premultiplied = _linear(subject)*alpha[..., None]
    camera = np.array(_SHAKE[name], dtype=np.int32)
    steps = (np.arange(len(camera), dtype=np.int32)-_REF)[:, None]*np.array(_STEP[name], np.int32)
    pad = int(abs(camera).max())
    background = cv2.copyMakeBorder(background, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    shape = len(camera), _H, _W
    signal, coverage = np.empty(shape, np.float32), np.empty(shape, np.float32)
    for i, (shake, step) in enumerate(zip(camera, steps, strict=True)):
        left, top = pad-shake
        bg = background[top:top+_H*_S, left:left+_W*_S]
        delta = shake+step
        opacity = _translate(alpha, delta)
        source = bg*(1.-opacity[..., None]) + _translate(premultiplied, delta)
        rgb = _integrate(source)
        for (dy, dx), k in zip(offsets(), (0, 1, 1, 2), strict=True):
            signal[i, dy::2, dx::2] = rgb[dy::2, dx::2, k]
        if i == _REF:
            dark = rgb.max(axis=-1) < .065
        # Remove the common camera translation when testing foreground occlusion.
        coverage[i] = _integrate(_translate(alpha, step))

    shake, travel = camera.astype(np.float32)/_S, steps.astype(np.float32)/_S
    labels, flow, visible = _labels(coverage, shake, travel, dark)
    masks.update(labels)
    points = {"motion": list(layout["probe"])}
    for key in ("wall", "sign"):
        left, top, right, bottom = layout[key]
        points[key] = [(left+right)//2, (top+bottom)//2]
    return dict(variant=name, cfa="RGGB", ref=_REF, signal=signal, clean=np.minimum(signal, 1.),
                masks=masks, points=points, flow=flow, visible=visible, shake=shake, travel=travel,
                walk=travel[:, 0].copy(), flicker=np.ones(len(camera), np.float32))
