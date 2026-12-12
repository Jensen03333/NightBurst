"""Two unseen night bursts for E8. No training inputs, sensor noise or fusion code."""
from __future__ import annotations

import cv2
import numpy as np

from contour.scenes import _integrate, _translate
from nightburst.sensor import offsets
from refine.scenes import _Canvas, _H, _REF, _S, _W, _linear, _targets

# Camera and foreground displacements in quarter-RAW-pixel units.
_SHAKE = {
    "gondola": ((-2,-4),(4,1),(1,3),(0,0),(-5,2),(2,-3),(-3,4),(4,-2)),
    "parade": ((3,-4),(-2,1),(4,2),(0,0),(1,-3),(-4,4),(2,3),(-3,-2)),
}
_STEP = {"gondola": (25,-13), "parade": (-62,3)}


def _alpine_valley():
    """Cold moonbeams, faceted snow faces, pine woods and a cable station."""
    rng = np.random.default_rng(21437)
    b = _Canvas((10,15,48),(107,159,192))
    # Faint auroral folds in the upper sky.
    xs = np.arange(0,321,2)
    for j in range(23):
        ys = 22 + 6*np.sin(xs*.05+j*.04) + 9*np.sin(xs*.025) + j*.8
        shade = (17+j//2, 35+int(35*np.sin(j*.13)), 68+int(25*np.sin(j*.13)))
        b.line(np.column_stack((xs,ys)).ravel(), shade, 1.4)
    for _ in range(155):
        x,y = rng.uniform([0,0],[320,72])
        r = rng.uniform(.15,.48)
        b.oval((x-r,y-r,x+r,y+r),rng.choice(["#b2cbe8","#ebeaf6","#6b8bb9"]))
    for x,y in [(92,13),(16,58),(195,29),(302,16)]:
        b.line((x-1.5,y,x+1.5,y),"#9fbcdc",.45)
        b.line((x,y-2,x,y+2),"#f5f9fe",.65)
    b.oval((29,11,59,41),"#a4b9db")
    b.oval((30,12,58,40),"#edf3fe")
    for x,y,r in [(35,25,2),(41,36,1),(34,29,1),(50,16,1.5),(54,27,2)]:
        b.oval((x-r,y-r,x+r,y+r),"#c8daed")
    for x,y,w in [(3,32,37),(33,35,39),(60,30,22),(211,40,34),(277,28,36)]:
        b.line((x,y,x+w,y-.5),"#8fa9ce",.8)
    b.poly((0,69,25,47,46,68,83,43,104,54,141,25,153,40,161,38,194,68,215,54,
            229,57,270,26,287,53,300,49,320,65,320,148,0,148),"#425f86")
    # Each peak has its own lit ridge, shadow wall and smaller snow channels.
    for x,y,w,h in [(145,26,55,70),(266,24,69,74),(89,37,86,81),(16,68,49,62),
                    (219,56,69,66)]:
        b.poly((x-w,y+h,x-.42*w,y+.45*h,x,y,x+.18*w,y+.24*h,x+.32*w,y+.27*h,
                x+.52*w,y+.52*h,x+w,y+h),"#263e61")
        b.poly((x-w,y+h,x-.42*w,y+.45*h,x,y,x-.09*w,y+.36*h,x+.03*w,y+.28*h,
                x-.14*w,y+.63*h,x-.3*w,y+.58*h,x-.35*w,y+.77*h),"#88a9cd")
        b.poly((x,y,x+.16*w,y+.21*h,x+.1*w,y+.19*h,x+.21*w,y+.44*h,x+.06*w,y+.34*h,
                x+.09*w,y+.51*h,x-.045*w,y+.26*h),"#54769b")
        b.poly((x,y,x-.19*w,y+.32*h,x-.12*w,y+.26*h,x-.32*w,y+.55*h,
                x-.25*w,y+.36*h,x-.52*w,y+.56*h),"#d4e0ed")
        for j in range(5):
            a = (j+1)*.07
            b.line((x+w*a,y+h*(a+.11),x+w*(a+.11),y+h*(a+.34),
                    x+w*(a+.15),y+h*(a+.36)),"#5e7f9f",.9)
    b.poly((0,78,52,110,99,96,162,114,239,90,270,108,320,84,320,192,0,192),"#294567")
    for row in (0,1):
        for x in range(-2,327,4 if row == 0 else 6):
            bottom = 126+row*23+np.sin(x*.07)*7
            h = rng.uniform(7,28)
            for j in range(3):
                y = bottom-h*(1.-.23*j)
                w = h*(.11+.04*j)
                b.poly((x,y,x-w,y+h*.55,x+w,y+h*.55),("#1b364e","#102642")[row])
    # Scattered cabins in a narrow lit valley.
    for x,y,w in [(5,121,18),(29,124,12),(46,116,28),(80,126,23),(248,129,23),(289,113,19)]:
        b.rect((x,y,x+w,y+14),"#362d39")
        b.poly((x-3,y+2,x+w*.5,y-7,x+w+3,y+2),"#132032")
        b.line((x-3,y+1,x+w*.5,y-8,x+w+3,y+1),"#bccee4",2)
        for i in range(x+2,x+w-3,6):
            b.rect((i,y+4,i+3,y+9),"#ffcb70")
            b.line((i,y+6,i+3,y+6),"#ae6a3d",.5)
    b.poly((0,139,46,144,110,139,181,154,214,152,288,135,320,140,320,192,0,192),"#6590b4")
    b.poly((0,145,75,155,134,149,177,164,232,155,320,151,320,192,0,192),"#345472")
    for _ in range(88):
        x,y = rng.uniform((0,152),(320,191))
        b.line((x,y,x+rng.uniform(1,16),y-.75),rng.choice(["#274462","#5981a3","#7c9ebc"]),.65)
    # The carriage follows y = 134 - (13/25)x through the central coupling.
    for intercept,col,width in [(128,"#102136",1.4),(133,"#a4bec8",1),(134,"#10182c",2.4)]:
        b.line((0,intercept,290,intercept-150.8),col,width)
    # Static station instruments and back-lit departure board.
    b.rect((263,60,319,192),"#101b31",3)
    b.rect((265,62,317,190),"#48617b",3)
    b.rect((267,64,315,186),"#19253b",2)
    b.line((261,62,319,62),"#a9c8de",3.5)
    b.text(273,106,"ALT   2380 M",6.7,"#aed6e7")
    b.text(272,174,"NORTH    03",7,"#f9bc59")
    b.rect((4,157,139,188),"#8eafc0",3)
    b.rect((5,158,138,187),"#0c2236",2)
    b.line((10,176,17,164,23,173,29,163,37,177,10,177),"#62e7ca",1.4)
    b.text(42,164,"ALPINE  /  03",13.7,"#e5f3fa")
    b.line((43,181,128,181),"#6caebe",.7)
    return b


def _cabin():
    c = _Canvas()
    # Twin running wheels, suspension arm and roof ribs.
    c.line((164,49,185,38,186,44,173,51,173,63),"#101923",5.3)
    c.line((186,43,175,51,175,62),"#94a6ac",1.2)
    for x in (166,182):
        y = 134-.52*x
        for r,col in [(4.7,"#101a2b"),(3.1,"#7896a4"),(1.65,"#f2ac47")]:
            c.oval((x-r,y-r,x+r,y+r),col)
    c.line((135,65,150,57,195,57,204,65),"#172233",3)
    for x in range(148,198,6):
        c.line((x,58,x,65),"#5c7683",1.7)
    c.rect((105,65,227,148),"#18212c",17)
    c.rect((103,63,226,143),"#d5631f",16)
    c.rect((104,63,225,139),"#fab535",15)
    c.rect((113,62,217,70),"#e5e6d3",4)
    c.line((113,70,214,70),"#b95727",1.7)
    c.rect((106,74,223,123),"#122039",9)
    for l,r in [(109,131),(134,161),(165,192),(195,220)]:
        c.rect((l,77,r,119),"#263953",3)
        c.rect((l+1,78,r-1,117),"#112136",2)
        c.poly((l+2,104,l+7,96,l+10,101,r-2,89,r-2,114,l+2,114),"#1e3344")
        c.line((l+2,82,r-2,79),"#547183",.8)
        c.line((l+4,85,r-3,82),"#2f4a5e",.8)
        c.line((l+2,116,r-2,116),"#485c70",.65)
    for x,y in [(145,97),(182,100),(209,96)]:
        c.oval((x-6,y-7,x+5,y+5),"#0c192c")
        c.poly((x-9,y+19,x-8,y+8,x-4,y+5,x+4,y+5,x+8,y+11,x+8,y+19),"#0a1727")
    c.line((164,72,164,142),"#394053",1.5)
    for x in (133,194):
        c.line((x,74,x,142),"#704737",.9)
    c.line((108,125,220,125),"#fff3bc",2.5)
    c.poly((111,138,118,129,122,133,126,128,135,138),"#fff1cb")
    c.text(199,129,"18",9.4,"#391e24")
    c.line((119,142,207,142),"#7f392c",1.7)
    c.rect((123,145,208,150),"#112035",2)
    for x in (110,218):
        c.oval((x-2,128,x+2,132),"#fffbcd")
    # External ski rack and two thin grab rails break up the cabin silhouette.
    for x in (229,234):
        c.line((x-4,143,x,88,x+2,83),"#142335",3.2)
        c.line((x-4,140,x,88),"#8dacae",.9)
        c.line((x-1,96,x,89),"#f56637",2)
    c.rect((221,89,230,95),"#663c32",1)
    c.rect((221,110,236,120),"#243b44",1)
    c.line((222,111,236,111,235,119,222,119),"#101a31",2.5)
    for x in (225,232):
        c.oval((x-1,114,x+1,116),"#f7bd61")
    c.line((105,91,98,92,98,122,106,125),"#15263b",2.4)
    return c


def _gondola():
    return _alpine_valley(), _cabin(), dict(wall=(271,69,311,101), edge=(271,118,311,150),
                                           tiles=(268,157,9), slope=3/16,
                                           sign=(41,163,131,177), probe=(241,103))


def _festival_court():
    """Fireworks above tiled temple roofs and a procession route lined with spectators."""
    b = _Canvas((24,12,47),(155,58,64))
    rng = np.random.default_rng(86325)
    for x,y,r,spark,tail in [(52,24,31,"#ffc991","#a65e66"),(263,34,39,"#ffc56b","#af5459"),
                             (294,20,21,"#b8f7e4","#736593"),(82,44,18,"#f6a9bf","#a85282")]:
        for angle in np.linspace(0,2*np.pi,31,endpoint=False):
            length = r*rng.uniform(.57,1.07)
            a = length*np.cos(angle)
            d = length*np.sin(angle)
            b.line((x+a*.17,y+d*.17,x+a*.6,y+d*.6+1,x+a*.84,y+d*.84+3),tail,.6)
            b.line((x+a*.84,y+d*.84+3,x+a*.94,y+d*.94+4),spark,.85)
            b.oval((x+a-.6,y+d+4.5,x+a+.6,y+d+5.7),spark)
        b.oval((x-1.25,y-1.25,x+1.25,y+1.25),"#fff6b8")
    # A sweeping tiled roof and repeating timber posts behind the moving float.
    b.rect((0,73,320,140),"#3c2035")
    for x in range(0,321,17):
        b.rect((x,78,x+14,126),"#ca5840")
        b.rect((x+2,82,x+12,114),"#f4b765")
        for i in range(4):
            b.line((x+2,85+7*i,x+12,85+7*i),"#aa4b41",1.3)
        b.line((x+7,81,x+7,117),"#6d2734",1.5)
        b.rect((x+14,76,x+17,130),"#691e37")
    for x,y,w in [(72,44,78),(243,53,87)]:
        b.poly((x-w,y+11,x-.65*w,y+18,x-.4*w,y+14,x,y-5,x+.5*w,y+16,
                x+.8*w,y+17,x+w,y+11,x+.91*w,y+29,x-w*.91,y+29),"#15243d")
        for d in np.linspace(-.84,.84,34):
            origin = x+w*d*.65
            b.line((origin,y+2+abs(d)*18,x+w*d,y+27),"#405267",.85)
        b.line((x-w,y+11,x-w*.78,y+21,x,y+26,x+w*.78,y+21,x+w,y+11),"#43888a",2.)
        b.line((x-w*.85,y+25,x,y+30,x+w*.85,y+25),"#ffc266",1.35)
        b.oval((x-2.5,y-9,x+2.5,y-4),"#efb555")
        for dx in range(-58,59,13):
            b.rect((x+dx-2,y+29,x+dx+2,y+35),"#8c3141")
            b.line((x+dx-2,y+31,x+dx+2,y+31),"#f19850",1.5)
    for x in range(0,321,8):
        y = rng.uniform(109,125)
        tint = rng.choice(["#201c30","#341c31","#3b2a43","#172134"])
        b.oval((x-4,y-5,x+4,y+4),tint)
        b.oval((x-7,y+3,x+7,y+25),tint)
        b.line((x-3,y-3,x-1,y-5,x+2,y-4),"#b8524b",.7)
    b.rect((0,139,320,192),"#291c33")
    b.line((0,137,320,137),"#8a4655",1.5)
    for y in (147,160,179):
        b.line((0,y,320,y),"#633447",.75)
    for x in range(-35,381,36):
        b.line((x,139,x*1.3-48,192),"#542d44",.65)
    for _ in range(175):
        x,y = rng.uniform((0,141),(320,191))
        b.line((x,y,x+rng.uniform(.8,8),y+rng.uniform(-1,1)),
               rng.choice(["#dc6641","#74414f","#96515a","#40263e","#eeaa58"]),.65)
    # Gilded lintel over the street, with a ceremonial drum emblem.
    for x in (90,222):
        b.line((x,0,x,22),"#b36d53",2.4)
    b.rect((81,9,231,38),"#8e3643",4)
    b.rect((83,11,229,36),"#f3ae5b",3)
    b.rect((84,12,228,35),"#24152b",3)
    b.oval((90,16,104,30),"#f09a49")
    b.oval((92,18,102,28),"#90233a")
    b.line((92,14,103,28),"#f5dfb4",1.35)
    b.line((103,14,92,28),"#f5dfb4",1.35)
    b.text(110,17,"DRAGON NIGHT",13.25,"#ffe2a0")
    b.line((218,19,222,23,218,27),"#ef7151",1.3)
    b.rect((0,63,55,183),"#341932",2)
    b.rect((2,65,53,181),"#a64c3d",2)
    b.rect((4,67,51,179),"#28192e",2)
    b.text(9,106,"COURT  07",6.8,"#edbc75")
    b.line((4,174,51,174),"#d3834e",1.3)
    b.poly((0,64,8,58,47,58,55,64),"#a0544c")
    return b


def _dragon_float():
    """A carved dragon with a gilt mane and a taiko on a deep-blue brocade wagon."""
    c = _Canvas()
    # Spoked wheels, platform and an embroidered skirt.
    for x in (152,226):
        for r,tint in [(13,"#140e20"),(10,"#7b4844"),(8,"#23172d")]:
            c.oval((x-r,164-r,x+r,164+r),tint)
        for angle in np.arange(0,np.pi,np.pi/5):
            dx,dy = 8*np.cos(angle),8*np.sin(angle)
            c.line((x-dx,164-dy,x+dx,164+dy),"#bc8146",1)
        c.oval((x-3,161,x+3,167),"#ebb15a")
    c.rect((129,126,249,162),"#121830",2)
    c.rect((134,130,245,158),"#1a2239",2)
    c.rect((125,121,253,130),"#8d2934",2)
    c.line((126,122,252,122),"#fcd372",2)
    c.line((131,130,248,130),"#d3673d",1.2)
    for x in range(135,248,14):
        c.oval((x-1.5,124,x+1.5,127),"#e49543")
        c.line((x-6,153,x,158,x+7,153),"#496078",.95)
        c.line((x-6,150,x,155,x+7,150),"#2e495e",.95)
    for x in (141,173,205,237):
        c.poly((x-5,141,x,135,x+5,141,x,147),"#446275")
        c.poly((x-3,141,x,137,x+3,141,x,145),"#18283a")
        c.oval((x-1,140,x+1,142),"#f6b54b")
    for x in (127,251):
        c.line((x,127,x,148),"#eea653",1)
        c.oval((x-2,143,x+2,148),"#ffe1a4")
        c.poly((x,147,x+4,161,x-4,161),"#be3e32")
        c.line((x,149,x+1,161),"#ffaf46",.9)
    # Drum cradle, barrel, skin and brass pegs.
    c.line((197,121,214,94,238,121),"#4c2333",5)
    c.line((197,121,214,94,238,121),"#e59e48",1)
    c.line((226,102,241,55),"#dba65c",2.2)
    c.line((220,102,214,54),"#e4b871",2.2)
    c.oval((238,49,245,57),"#f6d28c")
    c.oval((210,48,217,56),"#f6d28c")
    c.rect((204,71,244,110),"#8d262e",13)
    c.oval((217,71,248,110),"#6c1727")
    c.line((232,73,231,108),"#ee8c47",2)
    for r,tint in [(22,"#19172b"),(20,"#cb7333"),(18.5,"#ffdd93"),(15,"#f4b55c")]:
        c.oval((214-r,90-r,214+r,90+r),tint)
    for angle in np.linspace(0,2*np.pi,18,endpoint=False):
        x,y = 214+18*np.cos(angle),90+18*np.sin(angle)
        c.oval((x-1,y-1,x+1,y+1),"#2c1b31")
    c.line((192,78,198,80),"#985038",6)
    c.oval((206,82,222,98),"#92282e")
    c.oval((209,85,219,95),"#f4b55c")
    # Horns, flame-like crest, mane and carved face.
    c.poly((164,80,171,62,185,52,179,45,191,51,202,43,199,53,187,62,181,76),"#f2b351")
    c.line((173,71,196,51),"#fff3be",1.4)
    c.poly((149,80,148,66,135,61,135,48,140,57,149,58,152,45,156,62,162,67),"#ce6c38")
    c.line((153,69,153,56),"#ffe499",1.6)
    c.poly((162,69,179,62,199,64,188,70,201,74,194,80,203,87,193,89,203,101,
            189,97,200,112,182,106,190,119,161,111),"#eba63d")
    c.poly((162,72,191,68,181,76,191,79,186,85,194,94,184,93,190,105,168,100),"#147375")
    c.poly((143,79,152,69,174,68,185,79,181,96,171,110,180,121,155,121,152,111,
            131,106,121,96,126,84,141,84),"#a32b3c")
    c.poly((127,94,151,95,176,88,172,105,159,112,136,108),"#311829")
    c.poly((128,98,142,100,139,109,132,106),"#f4d997")
    c.poly((146,98,153,98,150,105),"#fff4b7")
    c.poly((156,110,160,102,165,108),"#ffefb1")
    c.line((133,107,148,111,163,112,172,104),"#ee6935",3.2)
    c.oval((119,83,147,99),"#f09536")
    c.oval((122,84,143,94),"#db4431")
    c.oval((125,87,132,91),"#522039")
    c.line((122,96,141,97,155,93),"#ffdd71",2.)
    for r,tint in [(12,"#17353a"),(10,"#fdc34c"),(8,"#ffedb5"),(5.8,"#1b2a37")]:
        c.oval((157-r,82-r,157+r,82+r),tint)
    c.oval((152,78,156,82),"#fffed8")
    c.line((140,78,149,69,165,68,177,75),"#f7bd3e",3.4)
    c.line((142,76,149,67,162,67),"#f9f3bb",1.5)
    for x,y in [(175,82),(177,89),(171,95)]:
        c.line((x-3,y,x,y+3,x+3,y),"#5ed0ac",2)
    # Delicate curling whiskers and streamers leave open interior gaps in the silhouette.
    c.line((132,95,123,99,117,109,120,114,126,113,129,109),"#f9ca66",1.3)
    c.line((141,95,129,101,124,112,129,118,147,117,151,125),"#ff9451",1.9)
    c.line((186,103,197,114,210,117,218,112),"#48b2a2",2)
    c.line((242,80,252,72,258,60,262,58),"#f49b46",1.9)
    c.line((241,101,250,110,260,107,264,98),"#f8c877",1.4)
    return c


def _parade():
    return _festival_court(), _dragon_float(), dict(wall=(8,70,47,102), edge=(8,119,47,151),
                                                    tiles=(6,158,9), slope=-7/32,
                                                    sign=(109,16,215,30), probe=(109,140))


def make_holdout(name):
    """Render an ideal Bayer burst and analytic labels. Coordinates are in RAW pixels."""
    if name not in _STEP:
        raise ValueError("Expected 'gondola' or 'parade'")
    static, subject, layout = _gondola() if name == "gondola" else _parade()
    background = _linear(static)
    opacity = np.asarray(subject.img)[...,3].astype(np.float32)/255.
    foreground = _linear(subject)*opacity[...,None]
    masks = {key: np.zeros((_H,_W), bool) for key in ("wall","edge","flat","sign")}
    _targets(background, layout, masks)

    shake = np.asarray(_SHAKE[name], dtype=np.int32)
    travel = (np.arange(8,dtype=np.int32)-_REF)[:,None]*np.asarray(_STEP[name],np.int32)
    pad = int(np.max(abs(shake)))
    padded = cv2.copyMakeBorder(background,pad,pad,pad,pad,cv2.BORDER_REFLECT_101)
    shape = (len(shake), _H, _W)
    signal = np.empty(shape,np.float32)
    flow = np.empty((*shape,2),np.float32)
    visible = np.empty(shape,bool)
    y,x = np.indices((_H,_W), dtype=np.float32)
    # Visibility is evaluated in the reference camera, with the common shake removed.
    coverage = np.stack([_integrate(_translate(opacity,d)) for d in travel])
    fixed = coverage[_REF]
    person = fixed >= .5
    mixed = (fixed > 0.) & (fixed < 1.)
    swept = (coverage >= .5).any(axis=0)
    always = (coverage >= .5).all(axis=0)

    for i,(camera, relative) in enumerate(zip(shake,travel,strict=True)):
        # Integrate linear scene radiance over the 4x4 footprint before selecting the CFA.
        left,top = pad-camera
        base = padded[top:top+_H*_S,left:left+_W*_S]
        shift = camera+relative
        alpha = _translate(opacity,shift)
        rgb = _integrate(base*(1.-alpha[...,None])+_translate(foreground,shift))
        for (dy,dx),ch in zip(offsets(),(0,1,1,2),strict=True):
            signal[i,dy::2,dx::2] = rgb[dy::2,dx::2,ch]
        if i == _REF:
            dark = rgb.max(axis=-1) < .065
        flow[i] = (camera + person[...,None]*relative)/_S
        u,v = x+flow[i,...,0],y+flow[i,...,1]
        inside = (u >= 0) & (u <= _W-1) & (v >= 0) & (v <= _H-1)
        visible[i] = inside & ~mixed & (person | (coverage[i] == 0.))
    visible[_REF] = True

    kernel = np.ones((5,5),np.uint8)
    interior = cv2.erode(person.astype(np.uint8),kernel).astype(bool)
    expanded = cv2.dilate(person.astype(np.uint8),kernel).astype(bool)
    masks.update(person=person, mixed=mixed, swept=swept, motion=swept & ~always,
                 occluded=~person & swept, revealed=person & ~always,
                 moving_dark=interior & dark, moving_edge=expanded & ~interior)
    points = {"motion":list(layout["probe"])}
    for key in ("wall","sign"):
        l,t,r,b = layout[key]
        points[key] = [(l+r)//2,(t+b)//2]
    return dict(clean=np.minimum(signal,1.), signal=signal, ref=_REF, cfa="RGGB", variant=name,
                flow=flow, visible=visible, masks=masks, points=points, flicker=np.ones(8,np.float32),
                shake=shake.astype(np.float32)/_S, travel=travel.astype(np.float32)/_S,
                walk=travel[:,0].astype(np.float32)/_S)
