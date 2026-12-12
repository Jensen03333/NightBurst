"""Two new held-out motion scenes. Geometry is analytic and inputs contain no noise."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from nightburst.sensor import offsets

_W, _H, _S, _REF = 320, 192, 4, 3
# Quarter-RAW-pixel units. Every translation is exact on the supersampled grid.
_SHAKE = {
    "tram": [(4,-2), (-3,1), (2,4), (0,0), (-5,-3), (1,3), (3,-1), (-2,2)],
    "rain": [(-3,3), (3,-1), (-1,-4), (0,0), (2,3), (-4,2), (5,-2), (1,1)],
}
_STEP = {"tram": (55, 0), "rain": (-29, -1)}


def _scale(values):
    return tuple(round(x * _S) for x in values)


class _Canvas:
    """Vector primitives in final-pixel coordinates on an oversampled RGB or RGBA image."""
    def __init__(self, top=None, bottom=None):
        size = (_W*_S, _H*_S)
        if top is None:
            self.img = Image.new("RGBA", size)
        else:
            ramp = np.linspace(top, bottom, _H*_S).astype("uint8")
            self.img = Image.fromarray(np.broadcast_to(ramp[:, None], (*size[::-1], 3)))
        self.draw = ImageDraw.Draw(self.img)

    def rect(self, box, color, radius=0):
        l, t, r, b = _scale(box)
        self.draw.rounded_rectangle((l,t,r-1,b-1), fill=color, radius=round(radius*_S))

    def line(self, points, color, width=1):
        self.draw.line(_scale(points), fill=color, width=max(1, round(width*_S)), joint="curve")

    def poly(self, points, color):
        self.draw.polygon(_scale(points), fill=color)

    def oval(self, box, color):
        self.draw.ellipse(_scale(box), fill=color)

    def text(self, x, y, value, size, color):
        self.draw.text(_scale((x, y)), value, font=ImageFont.load_default(round(size*_S)),
                       fill=color, anchor="lt", stroke_width=0)


def _station():
    """An elevated blue-hour station, platform lights and a heritage streetcar."""
    static = _Canvas((21, 31, 68), (66, 136, 157))
    rng = np.random.default_rng(80617)
    for x, y, w in [(0,32,36), (36,44,26), (62,15,19), (82,38,26), (108,24,34),
                    (142,10,23), (166,19,54), (220,30,29), (250,9,36), (286,28,36)]:
        static.rect((x,y,x+w,99), "#1a2b43")
        for j in range(y+3,83,5):
            for i in range(x+2,x+w-2,5):
                if rng.random() < .45:
                    static.rect((i,j,i+2,j+2), rng.choice(["#efba73","#446a83","#96bcc7"]))
    static.oval((280,5,292,17), "#f9edd5")
    static.line((0,11,108,30,238,33,320,16), "#111b2f", .65)
    static.rect((0,81,320,156), "#406379")
    for x in range(5,320,26):
        static.rect((x,81,x+1,150), "#243e54")
        static.rect((x+3,88,x+24,123), "#273c52", 1)
        static.rect((x+5,90,x+22,94), "#a2cccd")
        static.line((x+4,119,x+23,119), "#6e8a92", 1.5)
    # Canopy and amber strip lights.
    static.poly((0,20,320,39,320,52,0,29), "#132434")
    static.line((0,23,320,42), "#7697a4", 1.2)
    for x in range(58,320,54):
        y = 28+x*.064
        static.line((x,y,x+34,y+2), "#fff6bc", 1.6)
        static.line((x+24,y+3,x+24,148), "#243448", 2.8)
        static.line((x+25,y+3,x+25,148), "#678ba0", .7)
    static.rect((83,38,240,65), "#748a96", 2)
    static.rect((84,39,239,64), "#0b2339", 2)
    static.rect((86,41,107,62), "#db7629", 1)
    static.text(89,45,"04",12,"#fff1d1")
    static.text(114,43,"NORTH PIER",13,"#fbf5d6")
    static.text(115,56,"RIVERSIDE     /     NIGHT SERVICE",5.3,"#92c5d7")
    static.text(203,45,"22:17",9,"#ffc178")
    static.line((203,56,232,56), "#ef9341", .8)
    static.oval((269,51,292,74), "#132137")
    static.oval((271,53,290,72), "#e1e8d9")
    for x, y in ((280.5,55),(288,62.5),(280.5,70),(273,62.5)):
        static.oval((x-.65,y-.65,x+.65,y+.65), "#162637")
    static.line((276,58,280.5,62.5,285,65), "#1e4052", 1.2)
    static.line((0,137,320,137), "#192d43", 2)
    for x in range(44,320,11):
        static.line((x,137,x,149), "#23394d", .8)
    static.rect((0,148,320,192), "#23344a")
    static.rect((0,150,320,156), "#b07a3d")
    for x in range(0,320,9):
        static.line((x,151,x+4,155), "#efd48d", 1.5)
    for y in (161,179):
        static.rect((0,y,320,y+4), "#101c2f")
        static.line((0,y,320,y), "#94a7b6", 1.15)
    for _ in range(95):
        x, y = rng.uniform([1,157], [319,191])
        static.line((x,y,x+rng.uniform(1,14),y), rng.choice(["#43657a","#35455d","#765b45"]), .5)
    # A column shelters three stationary optical targets.
    static.rect((0,29,49,149), "#13253b")
    static.rect((3,31,46,148), "#3c566a")
    static.text(8,35,"PLATFORM",7.2,"#e3ebe4")
    static.line((5,45,44,45), "#97bfce", 1.25)
    static.rect((4,49,45,88), "#162639")
    static.rect((4,90,45,125), "#101c24")
    static.rect((4,129,45,145), "#101c24")

    front = _Canvas()
    for x in (120,201):
        front.oval((x-10,136,x+10,155), "#101826")
        front.oval((x-6,140,x+6,152), "#394452")
        front.oval((x-2,144,x+2,148), "#181e2b")
    front.rect((101,133,222,146), "#1b242d", 3)
    front.rect((110,70,212,87), "#48505a", 4)
    front.rect((100,74,225,142), "#b44524", 9)
    front.rect((99,72,225,139), "#e76b28", 9)
    front.rect((100,72,224,82), "#ffc67b", 6)
    front.rect((99,79,225,119), "#ebe0ba", 5)
    for i, (left, right) in enumerate(((103,127),(131,155),(160,184),(190,220))):
        front.rect((left,83,right,114), "#392d2b", 2)
        front.rect((left+1,84,right-1,112), "#152839" if i != 3 else "#172533", 2)
        front.line((left+2,86,right-2,86), "#69929d", .8)
        front.line((left+4,88,left+9,88), "#34536c", .8)
        front.line((left+2,109,right-2,109), "#233648", 1.2)
        front.line((left+3,90,left+3,107), "#233c53", .7)
        if i % 2:
            front.poly((left+10,85,left+14,85,left+7,95,left+4,95), "#21364a")
    front.rect((193,84,218,92), "#1e2228", 1)
    front.text(196,85.4,"04    PIER",4.7,"#f7b34c")
    front.line((100,117,224,117), "#b64323", 1.1)
    front.line((100,132,224,132), "#ffb85f", 1)
    front.rect((129,81,130,138), "#833e2a")
    front.rect((157,81,158,138), "#833e2a")
    front.line((163,124,185,124), "#ffe3ac", 1)
    front.text(105,122,"N. 17",6.3,"#ffe4be")
    front.oval((210,121,219,130), "#9f3924")
    front.oval((211,122,218,129), "#fff7b2")
    front.oval((103,133,106,136), "#ffb453")
    front.rect((105,138,220,142), "#543330", 1)
    return static, front, dict(wall=(7,53,42,84), edge=(9,95,40,120),
                               sign=(113,42,199,62), tiles=(5,132,8), slope=.16,
                               probe=(89,103))


def _bookshop():
    """A warm bookshop window viewed through rainy glass, and a passing umbrella."""
    static = _Canvas((35, 21, 34), (82, 40, 39))
    rng = np.random.default_rng(40999)
    static.rect((0,15,320,71), "#482c33")
    static.rect((0,19,320,20), "#996044")
    static.rect((0,46,320,48), "#251e2a")
    static.rect((11,21,246,44), "#171d2a", 1)
    static.text(25,25,"PAPER  &  INK",15.8,"#ffe8ab")
    static.text(165,29,"OPEN  LATE",8.4,"#d9a46b")
    static.rect((255,20,315,45), "#28323b", 1)
    static.text(263,26,"N o  18",11,"#ecb47e")
    static.rect((4,57,253,154), "#171c24")
    for base in (10,90,170):
        static.rect((base,56,base+76,143), "#b47a53")
        static.rect((base+2,59,base+74,140), "#553233")
        for row in (85,109,134):
            left = base+3
            while left < base + 70:
                width, height = int(rng.integers(3,8)), int(rng.integers(11,23))
                color = rng.choice(["#e59853","#b95035","#597c70","#bd843c","#d3b87f","#8f5b53"])
                static.rect((left,row-height,left+width-.5,row), color)
                static.line((left+.3,row-height+3,left+width-1,row-height+3), "#ead195", .7)
                if width > 4:
                    static.line((left+.5,row-3,left+width-1,row-3), "#5d3933", .55)
                left += width
            static.rect((base+1,row,base+75,row+2), "#563032")
            static.line((base+2,row,base+74,row), "#f1c488", .75)
        static.line((base+1,141,base+75,141), "#fac080", 1.2)
        x = base+38
        static.line((x,48,x,63), "#38242c", 1.4)
        static.oval((x-4,63,x+4,70), "#fff0a0")
        static.poly((x-13,67,x+13,67,x+5,60,x-5,60), "#603935")
        static.line((x-12,67,x+12,67), "#ffcf79", 1)
    # Droplets on the shop glass are attached to the background surface.
    for _ in range(270):
        x, y = rng.uniform([4,62], [250,146])
        static.line((x,y,x-.8,y+rng.uniform(.6,4.5)), rng.choice(["#a67760","#b78f74","#f1cda3"]), .35)
    for x in (5,86,166,246):
        static.rect((x,50,x+5,152), "#281e2a")
        static.line((x+4,60,x+4,149), "#ab7352", .8)
    for x in range(0,249,12):
        static.poly((x,47,x+12,47,x+10,57,x-2,57), "#944739" if x%24 else "#cb9969")
        static.oval((x-2,54,x+10,60), "#723232" if x%24 else "#b4875f")
    static.rect((0,151,320,192), "#272134")
    static.line((0,151,320,151), "#c78c57", 1.5)
    for _ in range(275):
        x,y = rng.uniform([0,154], [319,192])
        color = (rng.choice(["#b9825f","#784b41","#955a47","#5b3d40"])
                 if min(abs(x-i) for i in (48,128,208)) < 20 else
                 rng.choice(["#453245","#41445b","#634247"]))
        static.line((x,y,x+rng.uniform(1,16),y), color, rng.uniform(.35,1.1))
    static.rect((253,46,320,164), "#20313c")
    static.rect((258,49,315,100), "#171e32")
    static.rect((258,103,315,144), "#13232c")
    static.rect((258,147,315,161), "#13232c")
    static.line((254,46,254,159), "#64898d", 1.4)
    static.line((0,3,98,12,218,11,320,5), "#16151e", .8)
    for x,y in ((17,6),(51,9),(85,12),(119,13),(153,13),(187,13),(221,12),(255,10),(289,8)):
        static.oval((x-1.25,y-1.25,x+1.25,y+1.25), "#ffe8aa")

    front = _Canvas()
    # Walking pose, navy raincoat and a folded scarf. One rigid pose per burst.
    front.poly((137,132,151,132,145,151,130,170,124,168,136,147), "#172032")
    front.poly((155,128,165,133,164,150,174,172,167,174,154,153), "#101728")
    front.poly((124,165,132,168,133,174,118,174), "#141622")
    front.poly((166,170,174,169,183,174,182,176,165,176), "#241e2d")
    front.oval((139,70,162,99), "#5e3d37")
    front.poly((143,77,159,82,158,91,150,98,138,92), "#c88a67")
    front.oval((132,73,155,92), "#21182a")
    front.poly((129,100,141,92,156,93,166,107,173,143,123,143), "#17243c")
    front.poly((140,98,132,116,128,139,124,139,129,100), "#36405a")
    front.poly((148,94,164,99,173,116,162,120,149,109), "#202d45")
    front.line((155,111,164,120,172,117), "#3f4458", 1.3)
    front.line((151,102,151,141), "#273851", .75)
    for y in (111,119,127,135):
        front.oval((153,y,154.5,y+1.5), "#906143")
    front.poly((139,94,154,92,164,98,150,103,134,99), "#b84c48")
    front.poly((140,99,132,119,137,122,149,102), "#923848")
    front.line((166,75,166,121,167,123,170,123,171,120), "#cc8d5f", 1.35)
    front.oval((163,109,169,116), "#c68b73")
    front.oval((153,47,156,53), "#351e30")
    # All five fabric panels share the exact same arcs, from apex to hem.
    def rib(end):
        t = np.linspace(0, np.pi/2, 37)
        return list(zip(155+(end-155)*np.sin(t), 81-31*np.cos(t), strict=True))

    endpoints = (103,122,147,172,194,207)
    colors = ("#8b3246","#ce4654","#e9595f","#bd3c53","#762944")
    for left, right, color in zip(endpoints[:-1], endpoints[1:], colors, strict=True):
        points = [*rib(left), ((left+right)/2,79), *reversed(rib(right))]
        front.poly(np.asarray(points).ravel(), color)
    for end in endpoints:
        rim = end in (103,207)
        front.line(np.asarray(rib(end)).ravel(), "#fa896f" if rim else "#892941", .8)
    return static, front, dict(wall=(263,54,310,94), edge=(264,109,309,138),
                               sign=(24,24,138,42), tiles=(263,149,9), slope=-.12,
                               probe=(94,71))


def _linear(canvas):
    values = np.arange(256, dtype=np.float32) / 255
    lut = np.where(values <= .04045, values/12.92, ((values+.055)/1.055)**2.4)
    lut[-1] = 1.28  # isolated emissive fixtures have real, explicitly clipped samples
    return lut[np.asarray(canvas.img)[..., :3]]


def _targets(background, layout, masks):
    def box(key, pad):
        l, t, r, b = layout[key]
        masks[key][t:b, l:r] = True
        return np.s_[(t-pad)*_S:(b+pad)*_S, (l-pad)*_S:(r+pad)*_S]

    background[box("wall", 3)] = [.012, .021, .032]
    area = box("edge", 3)
    l, t, r, b = layout["edge"]
    y, x = np.ogrid[area]
    d = (x+.5)/_S - (l+r)/2 - layout["slope"]*((y+.5)/_S - (t+b)/2)
    background[area] = np.where(d[..., None] >= 0, .28, .025)
    x0, y0, step = layout["tiles"]
    for j, level in enumerate((.009, .035, .100, .250, .550)):
        x = x0+j*step
        background[y0*_S:(y0+10)*_S, x*_S:(x+step-1)*_S] = level
        region = np.zeros_like(masks["wall"])
        region[y0+2:y0+8, x+2:x+step-3] = True
        masks[f"gray_{j}"] = region
        masks["flat"] |= region
    l, t, r, b = layout["sign"]
    masks["sign"][t:b, l:r] = True


def make_holdout(name):
    """Return an eight-frame RGGB scene, containing only ideal signals and labels.

    flow[i,y,x] is the displacement from reference (x,y) to its location in
    frame i, measured in RAW pixels. For mixed pixels the dominant surface
    determines the vector, but no auxiliary is labelled visible.
    """
    if name not in _STEP:
        raise ValueError("Choose 'tram' or 'rain'")
    static, front, layout = _station() if name == "tram" else _bookshop()
    bg, fg = _linear(static), _linear(front)
    alpha = np.asarray(front.img)[..., 3]
    masks = {k: np.zeros((_H, _W), bool) for k in ("wall", "edge", "sign", "flat")}
    _targets(bg, layout, masks)
    shake = np.asarray(_SHAKE[name], np.int32)
    travel = (np.arange(8, dtype=np.int32)[:, None]-_REF) * np.asarray(_STEP[name], np.int32)
    signal = np.empty((8, _H, _W), np.float32)
    flow = np.empty((*signal.shape, 2), np.float32)
    visible = np.empty(signal.shape, bool)
    y, x = np.indices((_H, _W), dtype=np.float32)

    def integrate(a):
        return cv2.resize(a, (_W, _H), interpolation=cv2.INTER_AREA)

    def shifted(a, tx, ty, stationary=False):
        # Shifts are *integers* in subpixel units. No bilinear raster warping.
        border = cv2.BORDER_REFLECT_101 if stationary else cv2.BORDER_CONSTANT
        matrix = np.float32([[1,0,tx],[0,1,ty]])
        return cv2.warpAffine(a, matrix, (_W*_S, _H*_S), flags=cv2.INTER_NEAREST, borderMode=border)

    cover = integrate(alpha.astype(np.float32)/255.)
    person = cover >= .5
    mixed = (cover > 0) & (cover < 1)
    swept = np.zeros_like(person)
    always = np.ones_like(person)
    for i, ((dx, dy), (mx, my)) in enumerate(zip(shake, travel, strict=True)):
        # Integrate the visible surface over each sensor cell *before* selecting its CFA colour.
        rgb = shifted(bg, dx, dy, stationary=True)
        overlay = shifted(fg, dx+mx, dy+my)
        hit = shifted(alpha, dx+mx, dy+my)
        np.copyto(rgb, overlay, where=(hit != 0)[..., None])
        rgb = integrate(rgb)
        for (row, col), channel in zip(offsets(), (0, 1, 1, 2)):
            signal[i, row::2, col::2] = rgb[row::2, col::2, channel]
        if i == _REF:
            ref_rgb = rgb
        # Undo camera motion when testing an initially uncovered background sample.
        cover_i = integrate(shifted(alpha, mx, my).astype(np.float32)/255.)
        swept |= cover_i >= .5
        always &= cover_i >= .5
        flow[i, ..., 0] = (dx + mx * person) / _S
        flow[i, ..., 1] = (dy + my * person) / _S
        u, v = x+flow[i, ..., 0], y+flow[i, ..., 1]
        inside = (u >= 0) & (u <= _W-1) & (v >= 0) & (v <= _H-1)
        visible[i] = inside & ~mixed & (person | (cover_i == 0))
    visible[_REF] = True
    kernel = np.ones((5,5), np.uint8)
    inner = cv2.erode(person.astype(np.uint8), kernel).astype(bool)
    outer = cv2.dilate(person.astype(np.uint8), kernel).astype(bool)
    masks.update(person=person, mixed=mixed, swept=swept, motion=swept & ~always,
                 occluded=~person & swept, revealed=person & ~always,
                 moving_dark=inner & (ref_rgb.max(axis=-1) < .065),
                 moving_edge=outer & ~inner)
    points = {}
    for key in ("wall", "sign", "motion"):
        if key == "motion":
            tx, ty = layout["probe"]
            eligible = masks["occluded"] & ~mixed
        else:
            l, t, r, b = layout[key]
            tx, ty = (l+r)//2, (t+b)//2
            eligible = masks[key]
        idx = np.argmin(np.where(eligible, (x-tx)**2+(y-ty)**2, np.inf))
        points[key] = [int(idx % _W), int(idx // _W)]
    return dict(clean=np.minimum(signal, 1.), signal=signal, masks=masks, points=points,
                visible=visible, flow=flow, ref=_REF, cfa="RGGB", variant=name,
                shake=shake.astype(np.float32)/_S, walk=travel[:, 0].astype(np.float32)/_S,
                travel=travel.astype(np.float32)/_S, flicker=np.ones(8, np.float32))
