"""A fully procedural eight-exposure street corner with independent RAW noise.

Coordinates are expressed in pixels of a 640 x 384 design. Only the rendered
geometry scales with the requested output size. Flow is always expressed in
full-resolution output pixels, and maps reference pixel centres to each input.
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .sensor import offsets

_REF = 3
_SCALE = 2
_W, _H = 640, 384
_SHOPS = (
    ("NIGHT MART", "FRESH FOOD   /   OPEN ALL NIGHT", "24", "#38e5ce", "#ff924c"),
    ("CAFE ORBIT", "COFFEE    /    BREAD    /    TEA", "08", "#ffc458", "#f07563"),
    ("VINYL CLUB", "DUSTY RECORDS   /   LIVE MUSIC", "33", "#bc96ff", "#5ddefc"),
    ("NOODLES", "HANDMADE   /   HOT SOUP", "06", "#ff717e", "#fbdd8a"),
)
_SHAKE = np.array([
    [-1.65, 0.75], [0.65, -0.72], [1.28, 0.52], [0.0, 0.0],
    [-0.85, -1.20], [0.55, 1.00], [1.88, -0.32], [-0.42, 0.45],
], dtype=np.float32)


@lru_cache(maxsize=32)
def _font(size):
    # Pillow's bundled Aileron font makes the input independent of OS fonts.
    return ImageFont.load_default(size=size * _SCALE)


class _Canvas:
    def __init__(self, mode="RGB"):
        self.image = Image.new(mode, (_W * _SCALE, _H * _SCALE))
        self.pen = ImageDraw.Draw(self.image)

    @staticmethod
    def _xy(coords):
        return tuple(round(v * _SCALE) for v in coords)

    def box(self, coords, color):
        self.pen.rectangle(self._xy(coords), fill=color)

    def poly(self, coords, color):
        self.pen.polygon(self._xy(coords), fill=color)

    def line(self, coords, color, w=1):
        self.pen.line(self._xy(coords), fill=color, width=max(1, round(w * _SCALE)))

    def oval(self, coords, color):
        self.pen.ellipse(self._xy(coords), fill=color)

    def text(self, x, y, label, size, color, stroke=0):
        self.pen.text(self._xy((x, y)), label, font=_font(size), anchor="mm",
                      fill=color, stroke_width=stroke, stroke_fill=color)


def _street(variant):
    """Paint static geometry at twice target design resolution."""
    c = _Canvas()
    name, line, number, neon, accent = _SHOPS[variant]
    rng = np.random.default_rng(1157 + variant * 197)
    c.box((0, 0, 640, 384), "#142442")
    for i in range(12):
        x = i * 57 - 28
        top = int(rng.integers(0, 59))
        c.box((x, top, x + 53, 250), rng.choice(["#17203a", "#0e1b31", "#11203a"]))
        for y in range(top + 6, 115, 10):
            for j in range(5):
                if rng.random() < .27:
                    c.box((x + 4 + j * 10, y, x + 9 + j * 10, y + 3),
                          rng.choice(["#8d7962", "#376384", "#205170", "#ebb878"]))
    # Side wall, masonry, drainpipe, roller shutter and the street number.
    c.poly((0, 46, 169, 27, 169, 284, 0, 301), "#1c2b39")
    for y in range(56, 300, 11):
        c.line((0, y, 165, y - 4), "#162534", .6)
        for x in range((y % 2) * 22, 158, 44):
            c.line((x, y - 3, x, y + 7), "#152330", .5)
    c.box((0, 48, 148, 66), "#101e2e")
    c.box((15, 75, 140, 258), "#243748")
    c.box((17, 77, 138, 256), "#172636")
    c.box((3, 56, 8, 284), "#0c1c2a")
    c.line((9, 54, 9, 284), "#4a6773")
    for y in (84, 156, 238):
        c.box((2, y, 10, y + 3), "#364d59")
    c.text(70, 88, "N O R T H    /    B L O C K", 7, "#5e7f8a")
    c.box((29, 164, 132, 218), "#0b1421")
    c.box((20, 223, 140, 251), "#0b1421")
    c.line((0, 272, 157, 266), "#325169", 2)
    c.text(73, 269, "S T R E E T    0 7", 8, "#96a195")
    # Far side and its narrow perspective alley.
    c.poly((465, 56, 580, 87, 580, 266, 465, 290), "#182139")
    for x in range(491, 580, 13):
        c.line((x, 107, x, 269), "#273951", .8)
    c.poly((571, 78, 639, 42, 639, 287, 571, 265), "#1f3443")
    c.poly((577, 111, 639, 90, 639, 105, 577, 123), "#10172b")
    c.line((580, 122, 639, 105), accent, 2)
    for j in range(4):
        x = 585 + j * 15
        c.box((x, 131 - j * 4, x + 11, 240 + j * 5), "#132131")
        c.box((x + 1, 135 - j * 4, x + 10, 196), "#976244")
        c.line((x + 5, 134 - j * 4, x + 5, 233), "#3e3740")
        c.box((x + 1, 200, x + 10, 227), "#795344")
    c.box((498, 88, 548, 195), "#0f1b2e")
    c.box((500, 90, 546, 193), accent)
    c.box((502, 92, 544, 191), "#1b2333")
    c.text(523, 113, number, 27, accent, 1)
    c.text(523, 135, "HOURS", 10, "#fff0d1")
    c.line((509, 147, 537, 147), accent, .8)
    c.text(523, 166, ">", 26, accent, 1)
    # Distant cables above a luminous commercial facade.
    for y, tilt in ((4, 35), (15, 44), (74, -56)):
        c.line(tuple(v for x in range(-8, 656, 8) for v in
                     (x, y + tilt * x / 640 + 19 * np.sin(x / 640 * np.pi))), "#080e1d", 1.5)
    c.box((149, 38, 486, 289), "#101c2c")
    c.box((154, 49, 480, 146), "#263944")
    c.box((157, 52, 477, 143), "#091b25")
    c.box((149, 34, 486, 43), "#283842")
    c.line((149, 43, 487, 43), "#587179", 1)
    c.line((163, 57, 471, 57, 471, 139, 163, 139, 163, 57), neon, 1.6)
    c.box((172, 67, 214, 119), neon)
    c.box((175, 70, 211, 116), "#112536")
    c.oval((179, 78, 205, 104), neon)
    c.oval((187, 75, 207, 95), "#112536")
    c.line((181, 109, 205, 109), neon, 2)
    c.text(344, 90, name, 36, "#e6f9ef", 1)
    c.text(339, 121, line, 11, neon)
    c.line((171, 132, 461, 132), "#2b4d55", .7)
    c.box((146, 145, 488, 153), "#243643")
    c.line((151, 154, 484, 154), "#fcdfac", 2)
    # Window displays provide repeated patterns, thin details and depth cues.
    c.box((162, 157, 474, 278), "#956a4b")
    c.box((166, 162, 470, 266), "#413834")
    for x in (171, 267, 369):
        c.box((x, 161, x + 90, 165), "#fff3bd")
        c.line((x, 173, x + 86, 173), "#ac8153", 2)
    colors = ("#cf7851", "#aac4b0", "#e7cb88", "#588894", "#9e503b", "#e5bd95")
    for col, x0 in enumerate((170, 275, 376)):
        for j, y in enumerate((188, 211, 234, 257)):
            c.box((x0, y, x0 + 88, y + 3), "#ba9767")
            c.box((x0, y + 4, x0 + 88, y + 5), "#171f24")
            if variant == 2:
                for x in range(x0, x0 + 86, 16):
                    c.box((x, y - 13, x + 14, y - 1), rng.choice(colors))
                    c.oval((x + 2, y - 12, x + 12, y - 2), "#233340")
                    c.oval((x + 6, y - 8, x + 8, y - 6), accent)
            elif variant == 1:
                for x in range(x0 + 1, x0 + 86, 17):
                    c.oval((x, y - 10, x + 14, y), rng.choice(colors))
                    c.line((x + 3, y - 3, x + 8, y - 8), "#eac490", 1.5)
            else:
                for x in range(x0 + 2, x0 + 85, 7):
                    h = int(rng.integers(8, 16))
                    c.box((x, y - h, x + 5, y - 1), rng.choice(colors))
                    c.box((x + 1, y - h - 2, x + 4, y - h), "#ceb883")
                    c.line((x, y - 5, x + 5, y - 5), "#f5d699", 1.5)
    for x in (161, 262, 271, 365, 373, 470):
        c.box((x, 156, x + 4, 277), "#142433")
        c.line((x + 4, 157, x + 4, 277), "#62848a")
    c.box((162, 263, 473, 280), "#1e3441")
    c.line((160, 264, 473, 264), neon, 2)
    c.box((187, 179, 244, 226), "#142935")
    c.line((190, 182, 241, 182, 241, 223, 190, 223, 190, 182), accent, .8)
    c.text(216, 197, "OPEN", 16, accent, 1)
    c.text(216, 213, "EVERY DAY", 7, "#f4eacb")
    c.box((400, 178, 438, 215), "#e2d3a0")
    c.text(419, 191, "2 / 1", 13, "#613936", 1)
    c.text(419, 205, "TONIGHT", 7, "#613936")
    for x in (184, 230, 309, 406):
        c.line((x, 172, x + 48, 254), "#9b9276", .6)
    c.box((142, 280, 489, 286), "#425256")
    c.line((141, 286, 488, 286), "#738180", 1.5)
    c.poly((0, 286, 490, 286, 570, 262, 640, 280, 640, 384, 0, 384), "#142233")
    c.line((0, 301, 456, 301, 570, 272, 640, 293), "#576870", 2)
    c.line((0, 306, 456, 306, 570, 277, 640, 298), "#0a1623", 3)
    for x in range(-95, 680, 100):
        c.line((x, 286, x - 27, 300), "#192731")
    for x in (446, 500, 554, 608, 662):
        c.poly((x, 332, x + 30, 332, x + 12, 353, x - 24, 353), "#526268")
    # Street lamp on the right, with a warm light source and thin poles.
    c.box((563, 53, 567, 284), "#0b1725")
    c.line((568, 54, 568, 283), "#728088", .7)
    c.line((566, 54, 576, 43, 602, 43), "#0e1825", 4)
    c.oval((585, 41, 613, 50), "#121b2b")
    c.oval((589, 46, 609, 51), "#fff4c3")
    c.box((558, 280, 571, 284), "#0c1422")
    for x in (510, 535):
        c.box((x - 2, 250, x + 2, 290), "#273240")
        c.box((x - 3, 253, x + 3, 259), accent)
        c.oval((x - 3, 247, x + 3, 253), "#65757c")
    return np.asarray(c.image)


def _pedestrian(variant):
    """Layer geometry is rigid within a burst so a translation is exact."""
    c = _Canvas("RGBA")
    coat = ("#26394b", "#75442f", "#48395c", "#254849")[variant]
    trim = ("#d08a4f", "#f7b651", "#85b7c8", "#e19254")[variant]
    skin = ("#b17155", "#bf856c", "#966751", "#ba8c6a")[variant]
    c.oval((259, 333, 392, 344), (4, 9, 18, 100))
    # A trouser leg swings forward as the rear heel leaves the pavement.
    c.poly((301, 228, 337, 230, 343, 276, 366, 320, 347, 327, 315, 286), "#111e2d")
    c.poly((347, 322, 365, 316, 372, 322, 390, 325, 392, 331, 350, 334), "#0a111c")
    c.line((350, 333, 391, 330), "#718085", 2)
    c.poly((298, 220, 332, 230, 315, 285, 278, 331, 262, 322, 290, 271), "#172634")
    c.poly((264, 317, 279, 325, 278, 330, 287, 337, 286, 341, 259, 339, 254, 334), "#091320")
    c.line((256, 336, 285, 341), "#799295", 2)
    c.line((296, 242, 292, 270, 261, 319), "#426374", 2)
    # Far arm, face, neck, hair and a different hat on each source scene.
    c.poly((326, 155, 342, 170, 353, 199, 377, 190, 383, 200, 352, 218, 327, 201), "#142332")
    c.oval((375, 189, 388, 201), skin)
    c.box((309, 134, 329, 158), skin)
    c.oval((302, 105, 339, 147), skin)
    c.poly((335, 116, 346, 129, 339, 131, 338, 140, 327, 145), skin)
    c.line((334, 121, 338, 122), "#242435", 2)
    c.poly((300, 108, 323, 98, 337, 110, 323, 119, 318, 135, 307, 143, 298, 134), "#211e27")
    if variant in (0, 3):
        c.oval((296, 96, 338, 124), "#202c3c")
        c.poly((296, 116, 339, 107, 341, 115, 296, 125), "#344854")
        c.line((299, 115, 337, 107), "#6a929a", 1)
    elif variant == 1:
        c.oval((295, 99, 338, 116), "#c16e38")
        c.poly((299, 110, 347, 110, 355, 114, 298, 118), "#904a34")
        c.oval((280, 104, 305, 132), "#1c2130")
    else:
        c.oval((293, 88, 337, 117), "#513950")
        c.box((294, 109, 340, 117), "#724459")
        c.oval((308, 80, 321, 93), "#c9b1b2")
    # Coat, rim light, cuff, hand, satchel and its diagonal strap.
    c.poly((300, 147, 327, 144, 341, 162, 345, 214, 353, 241, 285, 241, 291, 181), coat)
    c.poly((299, 147, 310, 160, 336, 147, 332, 138, 310, 142), trim)
    c.poly((291, 156, 317, 163, 307, 192, 282, 212, 275, 204, 290, 186), "#243b4c")
    c.line((300, 146, 290, 158, 286, 185, 274, 202), "#81b5bb", 1.7)
    c.oval((266, 201, 279, 214), skin)
    c.line((338, 158, 345, 212, 351, 240), "#a78664", 1.5)
    c.line((327, 155, 299, 214), "#0d1a29", 4)
    c.line((329, 155, 301, 214), "#74818a", .8)
    if variant != 2:
        c.poly((280, 205, 310, 207, 308, 230, 278, 228), "#5d4438")
        c.poly((278, 205, 311, 207, 309, 217, 278, 216), trim)
        c.box((293, 215, 296, 221), "#e5c397")
    else:
        c.poly((281, 198, 310, 204, 318, 249, 279, 248), "#ae8862")
        c.line((287, 201, 293, 185, 300, 201), "#dca878", 2)
    rgba = np.asarray(c.image)
    # Shadow is attached to the same rigid foreground for geometry bookkeeping.
    return rgba[..., :3], rgba[..., 3].astype(np.float32) / 255.0



def _radiance(rgb):
    v = np.arange(256, dtype=np.float32) / 255.0
    lut = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    return lut[rgb]


def _background(variant):
    """Add light bloom and wet-road reflections before placing calibrated targets."""
    bg = _radiance(_street(variant))
    rng = np.random.default_rng(913 + 73 * variant)
    y, x = np.mgrid[:_H * _SCALE, :_W * _SCALE].astype(np.float32) / _SCALE
    # Broad local pools of light and a reflected, rippled storefront on the road.
    glow = np.maximum(bg - 0.25, 0)
    glow_small = cv2.resize(glow, (_W // 2, _H // 2), interpolation=cv2.INTER_AREA)
    for radius, gain in ((1.3, 0.21), (5.0, 0.42)):
        halo = cv2.GaussianBlur(glow_small, (0, 0), radius)
        bg += cv2.resize(halo, (_W * _SCALE, _H * _SCALE)) * gain
    lamp = np.exp(-((x - 599) ** 2 + (y - 49) ** 2) / 810)
    bg += lamp[..., None] * np.array([.29, .19, .075], np.float32)
    start = 308 * _SCALE
    road_y, road_x = y[start:], x[start:]
    jitter = rng.standard_normal((len(road_y), 1), dtype=np.float32)
    ripple = cv2.resize(rng.standard_normal((105, 66), dtype=np.float32),
                        (road_y.shape[1], road_y.shape[0]))
    reflected = cv2.remap(bg, (road_x + jitter * 4 + ripple * 3) * _SCALE,
                          (270 - (road_y - 308) * 2.8 + ripple * 5) * _SCALE,
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    reflected = cv2.GaussianBlur(reflected, (23, 3), 5.5, sigmaY=0.7)
    bg[start:] += reflected * np.clip(.11 + .06 * ripple + .03 * jitter, .01, .30)[..., None]
    bg *= .88
    # The following calibration patches are defined directly in linear units.
    s = _SCALE
    bg[97*s:157*s, 22*s:134*s] = [.013, .021, .028]
    edge = (x + .5/s >= 81 + .16 * (y + .5/s - 191))
    region = np.s_[166*s:216*s, 31*s:130*s]
    bg[region] = np.where(edge[region][..., None], .28, .025)
    for i, level in enumerate((.009, .035, .100, .250, .550)):
        left = (23 + i * 23) * s
        bg[227*s:248*s, left:left+21*s] = level
    return bg


def _shift(layer, dx, dy):
    """Translate a supersampled layer in output-pixel units."""
    if dx == dy == 0:
        return layer
    matrix = np.array([[1., 0., dx * _SCALE], [0., 1., dy * _SCALE]], np.float32)
    return cv2.warpAffine(layer, matrix, (layer.shape[1], layer.shape[0]),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def make_scene(width=640, height=384, variant=0):
    """Create eight noiseless linear RAW frames and separate geometric labels.

    Variants 0/1/2/3 are the demo/development, evaluation, held-out and flicker scenes.
    The sign flickers in the last one. No observations or noise enter the labels.
    """
    if any(not isinstance(n, (int, np.integer)) or n < 32 or n % 2
           for n in (width, height)):
        raise ValueError("width and height must be even integers >= 32")
    if variant not in range(len(_SHOPS)):
        raise ValueError("variant must be 0, 1, 2 or 3")
    sx, sy = width / _W, height / _H
    out_size = (width, height)

    def large(layer):
        if layer.shape[:2] == (height * _SCALE, width * _SCALE):
            return layer
        return cv2.resize(layer, (width * _SCALE, height * _SCALE),
                          interpolation=cv2.INTER_AREA)

    def small(layer):
        return cv2.resize(layer, out_size, interpolation=cv2.INTER_AREA)

    bg = large(_background(variant))
    fg_rgb, fg_alpha = _pedestrian(variant)
    fg = large(_radiance(fg_rgb) * fg_alpha[..., None])
    alpha = large(fg_alpha)
    # Trajectories are independent of noise. The reference has zero displacement.
    shake = _SHAKE * np.array([sx, sy], np.float32) * (1., .8, 1.45, 1.)[variant]
    step = (17.4, -12.8, 23.9, 18.3)[variant]
    walk = (np.arange(8, dtype=np.float32) - _REF) * (step * sx)
    flicker = [1.0, .56, 1.23, 1., .62, 1.16, .70, .88] if variant == 3 else [1.] * 8
    sign_slice = np.s_[round(50*sy*_SCALE):round(142*sy*_SCALE),
                       round(156*sx*_SCALE):round(478*sx*_SCALE)]
    clean = np.empty((8, height, width), np.float32)
    flow = np.empty((*clean.shape, 2), np.float32)
    visible = np.empty(clean.shape, bool)
    y, x = np.indices((height, width), dtype=np.float32)
    ref_alpha = small(alpha)
    person = ref_alpha >= .5
    swept = np.zeros_like(person)
    always = np.ones_like(person)
    occluded = np.zeros_like(person)
    mixed = (ref_alpha > 0.) & (ref_alpha < 1.)
    for i, ((dx, dy), motion_x) in enumerate(zip(shake, walk)):
        if flicker[i] != 1.:
            static = bg.copy()
            static[sign_slice] *= flicker[i]
        else:
            static = bg
        # Sampling is done after linear RGB compositing, never on a CFA mosaic.
        opacity = _shift(alpha, dx + motion_x, dy)
        rgb = _shift(static, dx, dy) * (1 - opacity[..., None])
        rgb += _shift(fg, dx + motion_x, dy)
        rgb = small(rgb)
        for (row, col), channel in zip(offsets(), (0, 1, 1, 2)):
            clean[i, row::2, col::2] = rgb[row::2, col::2, channel]

        # Cancelling camera shake leaves the foreground at motion_x. Projecting
        # a foreground point with its own translation preserves its visibility.
        stationary_alpha = small(_shift(alpha, motion_x, 0))
        source_person = stationary_alpha >= .5
        swept |= source_person
        always &= source_person
        occluded |= ~person & source_person
        flow[i, ..., 0] = dx + motion_x * person
        flow[i, ..., 1] = dy
        src_x, src_y = x + flow[i, ..., 0], y + dy
        inside = (src_x >= 0) & (src_x <= width - 1) & (src_y >= 0) & (src_y <= height - 1)
        visible[i] = inside & ~mixed & (person | (stationary_alpha == 0))
    visible[_REF] = True

    def region(x0, y0, x1, y1):
        return ((x >= round(x0 * sx)) & (x < round(x1 * sx)) &
                (y >= round(y0 * sy)) & (y < round(y1 * sy)))

    masks = {
        "wall": region(27, 102, 129, 152),
        "sign": region(223, 72, 463, 105) & ~swept,
        "edge": region(36, 170, 125, 212),
        "person": person, "occluded": occluded,
        "revealed": person & ~always, "swept": swept, "motion": swept & ~always,
        "mixed": mixed, "flat": np.zeros_like(person),
    }
    for j in range(5):
        masks[f"gray_{j}"] = region(27 + 23*j, 231, 40 + 23*j, 244)
        masks["flat"] |= masks[f"gray_{j}"]

    def select(area, target_x, target_y):
        # Scale to arbitrary output size and snap to a labelled pixel.
        dist = (x - target_x * sx) ** 2 + (y - target_y * sy) ** 2
        pos = int(np.argmin(np.where(area, dist, np.inf)))
        return [pos % width, pos // width]

    points = {
        "wall": select(masks["wall"], 82, 124),
        "motion": select(occluded, 269 if step > 0 else 365, 163),
        "sign": select(masks["sign"], 255, 87),
    }
    return dict(clean=np.minimum(clean, 1.), signal=clean, flow=flow, visible=visible, masks=masks,
                points=points, ref=_REF, cfa="RGGB", variant=variant,
                shake=shake, walk=walk, flicker=np.array(flicker, np.float32))


def observe(scene, seed=42, a=0.00045, b=0.000004, black=64, white=4095):
    """Quantise independently sampled Poisson shot and Gaussian read noise.

    Var[Y|x] = a*x + b in linear units before clipping and quantisation. Values
    between zero DN and the black level deliberately retain negative excursions.
    """
    if not np.isfinite([a, b]).all() or a < 0 or b < 0:
        raise ValueError("a and b must be finite and nonnegative")
    if not 0 <= black < white <= 65535 or int(black) != black or int(white) != white:
        raise ValueError("expected integer 0 <= black < white <= 65535")
    clean = np.asarray(scene.get("signal", scene["clean"]), dtype=np.float32)
    if not np.isfinite(clean).all() or clean.min() < 0:
        raise ValueError("clean signal must be finite and nonnegative")
    rng = np.random.default_rng(seed)
    result = np.empty(clean.shape, np.uint16)
    for i, signal in enumerate(clean):
        y = rng.poisson(signal / a) * a if a else signal.copy()
        if b:
            y += rng.normal(0., np.sqrt(b), size=y.shape)
        result[i] = np.rint(black + y * (white - black)).clip(0, white)
    return result
