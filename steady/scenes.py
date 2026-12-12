"""Two unseen night scenes with static optical targets and clean reference labels."""
from __future__ import annotations

import cv2
import numpy as np

from compact.scenes import _labels
from contour.scenes import _integrate, _translate
from nightburst.sensor import offsets
from refine.scenes import _Canvas, _H, _REF, _S, _W, _linear, _targets

# Displacements on the 4x sensor grid. Camera motion is independent of the subject.
_STEP = {"umbrella": (30,-17), "skater": (-67,0)}
_SHAKE = {
    "umbrella": ((-3,-2),(4,-1),(-2,4),(0,0),(3,-4),(-4,1),(2,5),(1,-2)),
    "skater": ((2,3),(-4,2),(3,-3),(0,0),(-1,5),(4,-1),(-3,-4),(2,1)),
}


def _blossom(c, x, y, size, color):
    for a in np.arange(5)*2*np.pi/5:
        u,v = x+size*.6*np.cos(a),y+size*.6*np.sin(a)
        r = size*.47
        c.oval((u-r,v-r,u+r,v+r),color)
    r = size*.28
    c.oval((x-r,y-r,x+r,y+r),"#ffe8a0")


def _flower_lane():
    """Foreshortened cobbles, a florist, shuttered tenements and reflected neon."""
    b = _Canvas((16,18,49),(93,115,149))
    rng = np.random.default_rng(41029)
    for x in range(60,271,17):
        y = int(rng.integers(4,50))
        b.rect((x,y,x+18,108),rng.choice(["#293254","#382844","#1d2949"]))
        for j in range(y+4,98,9):
            for k in (3,10):
                if rng.random() < .6:
                    b.rect((x+k,j,x+k+4,j+5),rng.choice(["#ffd58e","#9295bd","#b85671"]))
    # Sloping roof lines lead to a narrow bend in the alley.
    b.poly((0,0,66,0,147,78,172,110,0,156),"#22223a")
    b.poly((320,0,267,0,200,63,182,107,320,151),"#17374b")
    for x in (80,102,122,139):
        y = 25+.97*(x-80)
        bottom = 133-.26*(x-80)
        b.poly((x,y,x+13,y+12,x+13,bottom-3,x,bottom),"#592f45")
        b.line((x+1,y,x+1,bottom),"#cd7267",1.3)
        for j in range(3):
            b.line((x+3,y+19+8*j,x+11,y+22+8*j),"#ed975e",1.3)
    for x in range(209,318,20):
        y = 72-(x-209)*.68
        b.poly((x,y,x+16,y-11,x+16,117,x,111),"#20536a")
        for d in range(0,16,5):
            b.line((x+d,y+2,x+d,112),"#112b43",1.8)
        b.line((x,y+8,x+15,y-2),"#53c7c5",1.4)
    b.line((0,36,50,39,90,53,128,72),"#ca5367",3.4)
    b.rect((0,40,73,138),"#6b3147")
    for x in (6,27,48):
        b.rect((x,45,x+18,126),"#fbba75",2)
        b.rect((x+2,47,x+16,124),"#773656",2)
        for y in range(48,124,4):
            b.line((x+2,y,x+15,y),"#e98c64",1.4)
    b.rect((0,6,124,32),"#c94871",4)
    b.rect((3,8,121,30),"#321433",3)
    _blossom(b,16,19,7,"#f37995")
    b.text(29,13,"BLOOM   17",13.5,"#fbe1be")
    b.line((29,26,111,26),"#eb6880",.7)
    # Point sources and vertical reflections break up the wet paving.
    b.poly((0,151,164,104,191,104,320,144,320,192,0,192),"#202b41")
    for x in range(-160,481,44):
        b.line((177,104,x,192),"#3c4b65",.75)
    for y in (110,117,127,140,156,178):
        b.line((0,y+9,160,y,319,y+7),"#151c34",1.25)
    for x,palette in [(31,["#b43f67","#ff8d6e"]),(85,["#a44661","#ee9659"]),
                      (184,["#766186","#efd0af"]),(234,["#287a8b","#59c7bc"]),
                      (303,["#1d5273","#6083a7"])]:
        for _ in range(36):
            y = rng.uniform(106+abs(x-176)*.29,192)
            u = x+rng.normal(0,6+(y-115)*.07)
            width = rng.uniform(1.,13.)
            b.line((u-width,y,u+width,y-.5),rng.choice(palette),rng.uniform(.35,1.15))
    for x,y in [(16,140),(43,133),(71,126),(239,127)]:
        b.poly((x-11,y-16,x+11,y-16,x+7,y,x-7,y),"#542e3c")
        b.line((x-12,y-16,x+12,y-16),"#c06057",3)
        for _ in range(18):
            u,v = rng.uniform((x-12,y-39),(x+12,y-16))
            b.line((x,y-17,u,v),"#26615c",1.7)
            _blossom(b,u,v,rng.uniform(1.5,3.1),rng.choice(["#ed6296","#ffba79","#ad477a"]))
    # Beads and streaks on the glass roofs, puddle ripples at the kerb.
    for _ in range(160):
        x,y = rng.uniform((0,32),(320,131))
        b.line((x,y,x-1.1,y+rng.uniform(1.,6.)),rng.choice(["#9aa2bd","#7098b1"]),.35)
    for x,y in [(20,166),(62,178),(99,161),(228,174),(301,181)]:
        a = np.linspace(0,2*np.pi,32)
        b.line(np.column_stack((x+9*np.cos(a),y+1.6*np.sin(a))).ravel(),"#6f8aab",.8)
    # Static enamel instrument panel under the overhang.
    b.rect((257,37,316,169),"#102235",3)
    b.rect((259,39,314,166),"#527589",3)
    b.rect((261,41,312,165),"#152439",2)
    b.line((254,39,319,39),"#6bc9c4",2.5)
    b.text(266,46,"LANE   04",8,"#cce4e5")
    b.line((264,101,309,101),"#77a9bd",1.)
    return b


def _parasol():
    """A rear three-quarter view, a wheeled bag and a twelve-panel floral canopy."""
    c = _Canvas()
    # Walking boots, wide raincoat, folded belt and crossbody satchel.
    c.poly((119,126,143,127,136,148,122,165,108,166,118,148),"#121628")
    c.poly((143,128,165,126,166,157,171,169,157,169,150,153),"#1a2037")
    c.poly((108,160,123,163,122,169,108,171,103,167),"#231628")
    c.poly((155,163,167,162,177,168,176,172,156,171),"#12192a")
    c.line((156,170,175,171),"#ca977e",1.2)
    c.poly((105,94,117,80,155,80,169,90,185,113,178,122,167,116,179,144,157,150,
            121,146,95,137,108,108,100,115,93,108),"#102134")
    c.poly((117,91,147,98,157,138,142,146,113,141,123,123),"#193247")
    c.poly((114,93,105,119,98,132,112,123,124,95),"#263b48")
    c.line((104,94,96,108,101,112),"#80b8bc",1.5)
    c.line((99,136,121,144,156,148,177,143),"#387081",1.3)
    c.line((160,102,166,117,177,141),"#587280",1.5)
    c.line((116,112,149,117,163,114),"#61454a",2)
    c.line((156,93,124,124),"#b67455",2.4)
    c.rect((104,117,132,140),"#513142",4)
    c.rect((104,117,132,130),"#965052",3)
    c.rect((115,126,121,132),"#edac63",1)
    c.line((181,119,190,144),"#9ea2a9",1.8)
    c.oval((176,114,185,123),"#c58165")
    for x in (181,201):
        c.oval((x-3,165,x+3,171),"#1a1730")
    c.rect((175,136,207,168),"#132239",4)
    c.line((177,140,205,140),"#ee9560",1.7)
    for x in (180,188,196,203):
        c.line((x,144,x,163),"#33435b",1.4)
    c.line((134,95,151,94,172,102,190,99),"#f16f60",4)
    # Elliptical scallops, alternating silk panels and radial stitches. The canopy is
    # tilted in the image plane so each petal has a different contour against the lane.
    centre = np.array([144.,66.])
    def tip(a,r=1.):
        x = 70.*r*np.cos(a)
        return centre + np.array([x,34.*r*np.sin(a)-.12*x])
    angles = np.arange(13)*np.pi/6
    for k,(a,b) in enumerate(zip(angles[:-1],angles[1:],strict=True)):
        tt = np.linspace(a,b,21)
        rim = np.stack([tip(t,1.-.065*np.sin(6*(t-a))) for t in tt])
        c.poly(np.vstack((centre,rim)).ravel(),("#d74564","#ec755c","#932f5e","#bd3958")[k%4])
        c.line(rim.ravel(),"#ffd581",1.85)
        c.line((*centre,*tip(a)),"#f8a576",1.15)
        x,y = tip((a+b)*.5,.70)
        _blossom(c,x,y,4.1,("#f4c5a2","#ffd779","#f29299")[k%3])
        x,y = tip((a+b)*.5,.45)
        c.oval((x-1,y-1,x+1,y+1),"#ffda8e")
    for r,col in ((8,"#aa264d"),(5,"#e88e52"),(2.5,"#fce4ac")):
        c.oval((144-r,66-r,144+r,66+r),col)
    return c


def _umbrella():
    return _flower_lane(), _parasol(), dict(wall=(266,61,307,93),edge=(266,108,307,140),
                                           tiles=(265,150,9),slope=7/32,sign=(28,12,113,26),
                                           probe=(217,60))


def _arena():
    """An outdoor oval under floodlights, spectators and streaks of light in the ice."""
    b = _Canvas((12,15,41),(49,85,133))
    rng = np.random.default_rng(73916)
    for _ in range(106):
        x,y = rng.uniform((0,0),(320,63))
        b.oval((x,y,x+.7,y+.7),rng.choice(["#b8cfe8","#748aac","#fce1aa"]))
    # Grandstand and stadium mast lights.
    for k in range(4):
        row = 54+8*k
        b.rect((0,row,320,row+8),"#273353")
        for x in range(k%2*3,320,6):
            shade = rng.choice(["#626f94","#4a4367","#a05458","#324a68","#467373"])
            b.oval((x,row-1,x+4,row+4),"#19223b")
            b.rect((x-1,row+3,x+5,row+7),shade,1)
    for x in (77,241):
        b.line((x,14,x,85),"#7486a4",2)
        b.line((x-4,28,x+4,41,x-4,54,x+4,67,x-4,79),"#77859a",.75)
        b.rect((x-13,13,x+13,31),"#273654",2)
        for u in (-9,-3,3,9):
            for v in (17,23,28):
                for r,col in [(3.2,"#739bc4"),(2.2,"#c5f2fa"),(1.35,"#fffcea")]:
                    b.oval((x+u-r,v-r,x+u+r,v+r),col)
    for x in range(4,320,14):
        b.line((x,82,x,92),"#7492b3",1)
    b.rect((0,87,320,108),"#d2dee1")
    b.line((0,86,320,86),"#e3474b",2.7)
    b.line((0,107,320,107),"#ce8b57",2.3)
    for x in range(0,320,77):
        for j,col in enumerate(("#e46649","#277b99","#35537a")):
            d = x+5*j
            b.poly((d,102,d+6,92,d+9,92,d+3,102),col)
        b.text(x+23,94,"ICE   500",7.8,"#294568")
    # Floodlight reflections and the dark blue lane boundary, interrupted by blade marks.
    for y in range(109,192):
        j = y-109
        b.line((0,y,320,y),(112-j//2,159-j//2,186-j//3),1.25)
    for x in (15,79,234,294):
        for _ in range(66):
            y = rng.uniform(111,192)
            u = rng.normal(x,6+(y-110)*.08)
            b.line((u-4,y,u+rng.uniform(2,15),y-.3),rng.choice(["#9bc9d3","#accada","#5f9fbe"]),.7)
    for y in (119,166,181):
        xs = np.arange(-2,324,3)
        pts = np.column_stack((xs,y+.0004*(xs-188)**2))
        b.line(pts.ravel(),"#446e99",1.3 if y != 166 else 3.5)
    for _ in range(86):
        x,y = rng.uniform((-17,112),(311,189))
        b.line((x,y,x+15,y-1,x+27,y-3),rng.choice(["#cbe1e4","#537a9d","#779fad"]),.5)
    for x in (66,125,184,243,302):
        b.poly((x-4,124,x-1,118,x+2,118,x+5,124),"#ca5340")
        b.line((x-4,125,x+5,125),"#8c313e",1.)
    # Two static panels surround the clock and the ice oval's name.
    for x in (3,260):
        b.rect((x,1,x+57,46),"#3b5673",4)
        b.rect((x+1,2,x+56,45),"#12233f",3)
    b.rect((95,4,224,41),"#566987",3)
    b.rect((97,6,222,39),"#101932",2)
    b.text(105,9,"NIGHT    OVAL",14,"#ccedf2")
    b.text(105,27,"SPRINT    /    500  m",7.5,"#f2b470")
    b.text(186,27,"0:38.2",8.1,"#e57e5d")
    b.rect((261,174,312,190),"#2c4462",2)
    return b


def _speed_skater():
    """A low leftward push, tucked rear arm, mirrored visor and extended silver blades."""
    c = _Canvas()
    # Trailing leg and lifted skate.
    c.poly((164,82,184,84,203,104,226,131,234,140,222,149,204,137,181,124,158,109),
           "#16213b")
    c.poly((188,99,210,117,226,136,212,124,188,115),"#253849")
    c.line((184,87,202,106,223,130),"#52b8bc",2.4)
    c.line((198,109,220,134),"#f1cf8c",1.2)
    c.poly((225,133,236,135,246,145,246,153,234,153,218,145),"#132034")
    c.line((223,144,242,151),"#c8573e",2.4)
    c.line((226,148,224,153,245,160,249,158),"#152b3b",2.3)
    c.line((219,151,245,161,251,159),"#f4e9d2",1.2)
    # Weight-bearing thigh, bent knee, shin and forward blade.
    c.poly((151,85,185,96,173,113,144,123,147,145,146,161,127,162,120,139,
            113,120,118,109,136,97),"#101b31")
    c.poly((116,115,133,102,161,96,173,104,138,111,124,123,134,144,128,142),
           "#233547")
    c.line((115,115,114,121,122,142,125,149),"#6e9ab0",1.7)
    c.line((139,122,143,145,142,157),"#2a4654",2.3)
    c.poly((126,151,146,152,151,165,145,170,110,170,107,165,119,160),"#102033")
    c.line((112,164,124,161,131,161,136,156),"#eb704d",2.3)
    c.line((116,170,116,174,146,174,146,168),"#263649",2.3)
    c.line((98,171,102,175,154,175),"#f0f4ed",1.55)
    c.line((101,177,155,177),"#30485d",1.)
    # Navy racing suit, warm shoulder piping and reflective back stripe.
    c.poly((119,67,137,58,162,57,182,63,195,75,198,91,190,105,172,111,
            150,94,126,92,116,83),"#122138")
    c.poly((132,63,158,59,177,63,191,75,168,69,149,69,132,82),"#24394a")
    c.line((134,62,161,57,180,63,193,74),"#8ee1d7",2.4)
    c.line((147,64,160,62,181,68,191,77),"#d96a46",2)
    c.line((164,73,181,79,192,92),"#294459",1.5)
    c.line((159,87,180,99,192,97),"#365465",2)
    c.poly((157,56,184,56,208,68,221,79,218,87,201,81,174,73,165,71),"#1f3043")
    c.line((169,57,185,57,208,69,220,79),"#f28856",2.1)
    c.poly((214,77,225,79,230,84,225,90,217,88),"#182032")
    c.line((222,81,228,85),"#b5b4a3",1.1)
    c.oval((127,97,134,104),"#192a40")
    c.poly((136,71,151,74,142,90,123,107,105,113,88,110,88,102,107,100,119,92),
           "#182a40")
    c.line((136,74,127,91,107,103,89,105),"#34929c",2.)
    c.line((121,94,110,100,106,111),"#f5c571",3.4)
    c.poly((91,101,85,99,76,102,73,107,80,111,92,111),"#142037")
    c.line((76,104,83,103,88,106),"#d8e5d5",1.)
    # Helmet and swept visor.
    c.poly((108,56,130,52,138,72,127,81,120,87,109,84,107,78,101,76),"#a55242")
    c.line((124,72,129,78,135,79),"#271e31",3.2)
    c.oval((98,43,137,74),"#1c2b41")
    c.poly((98,61,103,49,116,43,128,46,138,54,124,52,112,57,103,63),"#e95c39")
    c.line((98,59,109,48,121,45,131,48),"#fee093",1.7)
    c.line((107,61,119,54,131,54),"#dd6b42",1.6)
    c.poly((96,63,119,58,129,62,113,75,102,76),"#236481")
    c.line((98,65,115,61,122,61),"#f3ffff",1.5)
    c.line((103,72,115,68),"#68ded4",1.9)
    c.oval((124,62,131,69),"#f3ad5b")
    c.line((114,80,118,79),"#41182e",.8)
    return c


def _skater():
    return _arena(), _speed_skater(), dict(wall=(10,6,53,38),edge=(267,8,310,40),
                                          tiles=(265,177,9),slope=-9/32,
                                          sign=(104,8,212,35),probe=(87,84))


def make_holdout(name):
    """Render 8 RGGB frames, 320 x 192, with displacement in full RAW pixels."""
    if name not in _STEP:
        raise ValueError("Expected 'umbrella' or 'skater'")
    static, subject, layout = _umbrella() if name == "umbrella" else _skater()
    masks = {key:np.zeros((_H,_W),bool) for key in ("wall","edge","sign","flat")}
    background = _linear(static)
    _targets(background,layout,masks)
    opacity = np.asarray(subject.img)[...,3].astype(np.float32)/255.
    moving = _linear(subject)*opacity[...,None]
    camera = np.asarray(_SHAKE[name],np.int32)
    motion = (np.arange(len(camera),dtype=np.int32)-_REF)[:,None]*np.array(_STEP[name],np.int32)
    pad = int(np.max(np.abs(camera)))
    padded = cv2.copyMakeBorder(background,pad,pad,pad,pad,cv2.BORDER_REFLECT_101)
    coverage = np.empty((len(camera),_H,_W),np.float32)
    signal = np.empty_like(coverage)
    for i,(shake,step) in enumerate(zip(camera,motion,strict=True)):
        left,top = pad-shake
        bg = padded[top:top+_H*_S,left:left+_W*_S]
        delta = shake+step
        alpha = _translate(opacity,delta)
        # The sensor integrates linear radiance before applying the Bayer selection.
        rgb = _integrate(bg*(1.-alpha[...,None])+_translate(moving,delta))
        for (dy,dx),k in zip(offsets(),(0,1,1,2),strict=True):
            signal[i,dy::2,dx::2] = rgb[dy::2,dx::2,k]
        if i == _REF:
            dark = rgb.max(axis=-1) < .065
        coverage[i] = _integrate(_translate(opacity,step))

    shake = camera.astype(np.float32)/_S
    travel = motion.astype(np.float32)/_S
    labels,flow,visible = _labels(coverage,shake,travel,dark)
    masks.update(labels)
    points = dict(motion=list(layout["probe"]))
    for key in ("wall","sign"):
        l,t,r,b = layout[key]
        points[key] = [(l+r)//2,(t+b)//2]
    return dict(variant=name, ref=_REF, cfa="RGGB", clean=np.minimum(signal,1.), signal=signal,
                flow=flow, visible=visible, masks=masks, points=points, shake=shake, travel=travel,
                walk=travel[:,0].copy(), flicker=np.ones(len(camera),np.float32))
