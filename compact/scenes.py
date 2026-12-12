"""Two unrehearsed E8.1 bursts. Separate artwork, exact motion and ideal Bayer fields."""
from __future__ import annotations

import cv2
import numpy as np

from contour.scenes import _integrate, _translate
from nightburst.sensor import offsets
from refine.scenes import _Canvas, _H, _REF, _S, _W, _linear, _targets

# One unit in either table is one subpixel of the 4 x 4 integration grid.
_STEP = {"express": (73,0), "lantern": (-35,-10)}
_SHAKE = {
    "express": ((-5,1),(3,4),(-1,-3),(0,0),(4,-2),(-2,3),(1,-4),(3,2)),
    "lantern": ((4,-3),(-1,5),(-4,-2),(0,0),(3,1),(-2,-4),(5,2),(-3,3)),
}


def _concourse():
    """Glass barrel vault, overhead clocks, service panels and an island platform."""
    b = _Canvas((9,16,33),(34,84,113))
    rng = np.random.default_rng(49124)
    # Reflected station lights in tall panes behind the far track.
    for x in range(-10,327,22):
        bottom = int(rng.integers(84,118))
        b.rect((x,34,x+21,135),"#16344a")
        b.rect((x+1,40,x+20,bottom),rng.choice(["#23536a","#346b79","#28526b"]))
        b.poly((x+1,51,x+10,42,x+19,42,x+1,68),"#427d89")
        b.line((x,39,x,135),"#0c172a",2.8)
        b.line((x+2,42,x+2,123),"#608094",.6)
        if x % 3:
            b.rect((x+3,bottom+2,x+17,bottom+6),"#f6ba7f")
        for y in range(86,127,8):
            if rng.random() < .42:
                b.rect((x+5,y,x+9,y+3),rng.choice(["#75bdc2","#fda574","#e4e9df"]))
    b.rect((0,127,320,144),"#263348")
    b.line((0,130,320,130),"#f4b461",1.4)
    # Segmental ribs curve over the hall. Their right-facing sides catch a blue rim.
    arc = np.linspace(-np.pi,0.,81)
    for x in (17,114,211,308):
        points = np.column_stack((x+67*np.cos(arc),104+81*np.sin(arc)))
        b.line(points.ravel(),"#111c31",5.4)
        b.line((points+(1.3,-1)).ravel(),"#587991",1.1)
    b.rect((0,0,320,45),"#111b30")
    for x in range(-21,338,24):
        b.line((x+8,2,x,21,x+19,42,x+24,20,x+8,2),"#293b53",2.5)
    for x in range(2,320,45):
        b.line((x,47,x+39,47),"#bae3ef",2)
        b.line((x+3,49,x+36,49),"#578ea4",.7)
    for x in (8,73,251,316):
        b.line((x,51,x,127),"#0d1d30",3)
        b.line((x-1,52,x-1,122),"#a0c3cc",.75)
    # A small analog clock and a hanging route display.
    for x in (88,229):
        b.line((x,0,x,19),"#65798a",1.6)
    b.rect((76,7,241,42),"#657688",4)
    b.rect((78,9,239,40),"#0a1829",3)
    b.rect((81,12,108,37),"#d84c39",2)
    b.text(86,16,"7",20,"#f8ebdb")
    b.text(113,13,"AIRPORT  X",13.4,"#ddf4f3")
    b.text(114,29,"EXPRESS       GATE   07",6.1,"#78bec9")
    b.oval((207,12,232,37),"#e0f2ed")
    for angle in np.linspace(0,2*np.pi,12,endpoint=False):
        x,y = 219.5+10.4*np.sin(angle),24.5+10.4*np.cos(angle)
        b.oval((x-.6,y-.6,x+.6,y+.6),"#23344b")
    b.line((214,19,219.5,24.5,227,21),"#1b3448",1.5)
    b.line((219.5,24.5,219.5,33),"#ce4f3b",.8)
    for x in (6,249):
        b.rect((x,2,x+65,44),"#466478",3)
        b.rect((x+1,3,x+64,43),"#172c43",2)
    # Rails, sleepers and the textured high-visibility line nearest the viewer.
    b.rect((0,142,320,192),"#111a29")
    for x in range(-18,345,17):
        b.line((x,144,x*1.2-29,166),"#354052",4.5)
        b.line((x+1,144,x*1.2-28,166),"#182a3a",.9)
    for y in (148,158):
        b.line((0,y,320,y),"#101b29",4)
        b.line((0,y-1,320,y-1),"#8aabb7",1.5)
    b.rect((0,165,320,192),"#414959")
    b.line((0,166,320,166),"#8e96a0",1.4)
    b.rect((0,169,320,174),"#f69c3f")
    for x in range(1,320,5):
        b.line((x,170,x+2,173),"#ffda89",1)
    for x in range(70,331,29):
        b.line((x,175,x-5,192),"#233347",1)
    b.rect((4,175,56,190),"#172333",2)
    b.text(103,179,"KEEP  CLEAR      > > >      KEEP  CLEAR",7.8,"#a4b0ba")
    for x in (15,268):
        b.rect((x,89,x+35,117),"#113043",1)
        b.line((x+4,94,x+31,94),"#75cad4",1)
        b.text(x+6,99,"EXIT",8.8,"#ddf0e9")
        b.line((x+5,111,x+22,111),"#f2af62",.8)
    b.line((0,54,320,54),"#0b1726",1.5)
    return b


def _locomotive():
    """Ivory electric power car with a sweeping red band, twin lamps and a glass nose."""
    c = _Canvas()
    # Pantograph shoe follows the level contact wire. All parts move with the cab.
    c.line((109,72,127,61,108,54,141,54),"#111c2d",2.8)
    c.line((115,72,135,61,126,54),"#b94f42",1.25)
    c.rect((112,53,118,56.5),"#122030",1)
    c.line((104,53,143,53),"#293744",2.1)
    c.line((118,67,147,67),"#6d889a",3)
    for x in (80,91,100,149,159):
        c.rect((x,66,x+7,74),"#122638",1)
        c.line((x,68,x+7,68),"#b5c6c1",1)
    c.rect((76,71,178,81),"#385169",2)
    c.rect((72,134,210,147),"#111a29",3)
    c.line((66,130,62,130,62,140,75,140),"#1d2c41",3.1)
    for x in (84,113,164,194):
        for r,tint in [(11.8,"#0b111e"),(9.2,"#425067"),(7.7,"#152336"),(3.1,"#7890a4")]:
            c.oval((x-r,145-r,x+r,145+r),tint)
    for x in (84,164):
        c.line((x-12,144,x-4,137,x+31,137,x+41,144),"#19283d",5.8)
        c.line((x,143,x+28,143),"#516176",1.5)
        for j in range(4):
            c.line((x+6,139+j*2,x+20,139+j*2),"#7e8e96",.7)
    # Tapered rear and low, sculpted nose with a contrasting lower fairing.
    c.poly((69,84,78,74,171,74,187,79,202,92,218,112,235,125,237,136,230,143,
            211,150,206,140,72,140,67,135),"#223246")
    c.poly((68,82,78,73,171,73,186,78,203,92,218,111,234,125,235,132,229,137,
            70,137,67,133),"#c7d9da")
    c.poly((71,83,78,74,169,74,187,80,196,88,145,82),"#eef3e9")
    c.poly((67,107,143,107,169,113,204,114,229,123,235,131,200,126,139,119,67,118),
           "#ca3345")
    c.line((69,120,139,121,207,129,233,133),"#f67852",1.75)
    c.poly((70,134,164,134,203,138,228,137,215,142,73,140),"#4f6678")
    c.rect((68,83,158,113),"#0b182a",3)
    for x,w in [(71,18),(92,20),(115,16),(134,21)]:
        c.rect((x,85,x+w,110),"#21374c",2)
        c.poly((x+1,104,x+w-2,90,x+w-2,107,x+1,108),"#192c40")
        c.line((x+1,88,x+w-2,88),"#5e9299",.9)
        c.line((x+2,91,x+w-2,91),"#365465",.6)
        c.line((x+w-4,87,x+4,105),"#394755",.75)
    for x in (90,113,132):
        c.line((x,83,x,113),"#98abb7",.85)
    c.line((113,79,113,135,132,135,132,79),"#516777",1.15)
    c.rect((115,123,130,132),"#23364a",1.5)
    c.line((118,127,127,127),"#68939b",1)
    c.oval((70,122,74,127),"#ff5338")
    c.line((69,115,106,115),"#f5ceab",.8)
    # Glossy windshield. Its broad black surface includes sparse fine reflections.
    c.poly((157,80,177,81,194,91,213,112,187,116,157,112),"#101a2b")
    c.poly((160,83,175,84,192,93,207,110,186,112,160,110),"#1c3447")
    c.poly((164,108,180,87,193,94,179,110),"#243544")
    c.line((177,84,187,113),"#0b1829",2)
    c.line((183,90,194,95,204,107),"#76aab4",1.35)
    c.line((162,108,174,107,178,97),"#0c1f35",1.2)
    c.line((191,109,196,108,197,103),"#0c1f35",.95)
    c.line((215,114,227,122,218,123,207,119),"#22394b",4)
    c.line((209,117,219,120,225,121),"#ffffd1",2.4)
    c.line((220,130,231,132),"#faf6da",1.5)
    c.line((69,77,101,77),"#e0f2e8",1.25)
    c.text(76,124,"NX  09",7.5,"#274661")
    c.rect((142,125,184,133),"#192c3a",2)
    for x in range(145,182,4):
        c.line((x,126,x+2,131),"#5b7081",.9)
    c.line((219,140,231,139,237,136),"#75a5bb",1.25)
    return c


def _express():
    return _concourse(), _locomotive(), dict(wall=(12,7,65,39), edge=(255,7,308,39),
                                             tiles=(8,177,9), slope=-5/32,
                                             sign=(112,12,200,35), probe=(241,123))


def _lotus_bank():
    """Jade river, old stone arches, a winding embankment and points of reflected fire."""
    rng = np.random.default_rng(72993)
    b = _Canvas((38,15,52),(184,90,77))
    for _ in range(80):
        x,y = rng.uniform((0,0),(320,58))
        r = rng.uniform(.2,.6)
        b.oval((x-r,y-r,x+r,y+r),rng.choice(["#f7c680","#c07e82","#e08c59"]))
    b.oval((69,12,103,46),"#f9b678")
    b.oval((74,8,107,40),"#402042")
    for x,y,w in [(34,31,38),(8,35,41),(83,35,38),(109,29,23),(274,44,52)]:
        b.line((x,y,x+w,y),"#b55e67",1.)
        b.line((x+w*.3,y+2,x+w*.8,y+2),"#854461",.65)
    b.poly((0,47,28,38,56,54,128,32,181,63,228,39,286,53,320,27,320,118,0,118),"#4c294d")
    b.poly((0,50,38,61,74,60,120,49,182,72,227,51,267,58,316,45,320,44,320,123,0,123),
           "#2b2442")
    # A tiny tiered tower emerges above the eastern bank.
    for j in range(4):
        x,y,w = 290,38+j*11,9+j*3
        b.rect((x-w+3,y,x+w-3,y+12),"#372137")
        for u in range(x-w+4,x+w-4,5):
            b.rect((u,y+3,u+2.5,y+9),"#f6a451")
        b.poly((x-w-2,y-3,x-w+3,y-2,x,y-8,x+w-4,y-2,x+w+2,y-3,x+w-1,y+2,x-w,y+2),
               "#191e34")
        b.line((x-w-1,y,x+w,y),"#e28754",.9)
    b.line((290,26,290,38),"#dda169",1.4)
    b.rect((0,89,320,192),"#133044")
    for y in range(90,192):
        shade = int(13+12*(y-90)/102)
        b.line((0,y,320,y),(shade,56-shade//2,68-shade//2),1.25)
    # Low parapet on the opposite bank and an arched bridge to the right.
    b.poly((0,71,87,76,191,69,320,78,320,92,0,96),"#3a293c")
    b.line((0,72,87,77,191,70,320,79),"#96636a",2)
    for x in range(5,319,10):
        y = 76+3*np.sin(.033*x)
        b.line((x,y-8,x,y+2),"#302038",1.7)
        b.line((x+1,y-7,x+1,y),"#a35551",.65)
    for x in (43,118,193,268):
        arc = np.linspace(-np.pi,0,61)
        path = np.column_stack((x+35*np.cos(arc),95+18*np.sin(arc)))
        b.poly(path.ravel(),"#181f36")
        b.line(path.ravel(),"#784051",2.1)
        b.line((path+(0,-2)).ravel(),"#b2624f",.85)
    # Rows of moored lamps and their vertically broken, static reflections.
    for x in (16,43,68,95,116,148,180,211,244,271,302):
        y = 61+3*np.sin(x*.08)
        b.line((x,y-13,x,y+12),"#26152e",1.7)
        for r,col in [(6.3,"#7d343f"),(5.1,"#cf472f"),(3.7,"#ff974b"),(1.9,"#fff1a2")]:
            b.oval((x-r,y-r,x+r,y+r),col)
        b.line((x-3,y-6,x+3,y-6),"#30233a",1.4)
        b.line((x-1,y+6,x+1,y+6),"#f8bb61",1.6)
        for j in range(20):
            cy = 97 + j*4.6 + rng.uniform(-1.,1.)
            cx = x + rng.normal(0.,1+j*.23)
            r = rng.uniform(1.,4.+j*.26)
            colors = (["#f99c57","#ce5d40","#7f4349"] if j < 8
                      else ["#7c414c","#514051","#de714a","#354054"])
            b.line((cx-r,cy,cx+r,cy),rng.choice(colors),rng.uniform(.6,1.45))
    for _ in range(235):
        x,y = rng.uniform((0,94),(320,192))
        b.line((x,y,x+rng.uniform(1,13),y-.5),rng.choice(["#275269","#18405a","#623b4d"]),.75)
    for x,y,r in [(67,153,6),(285,110,4),(93,171,8),(292,169,9),(256,155,5),(156,179,5)]:
        b.oval((x-r-2,y-1,x+r+2,y+2),"#bb5b31")
        b.poly((x-r,y-5,x-2,y-3,x,y-7,x+2,y-3,x+r,y-5,x+r*.5,y,x-r*.5,y),"#ffb765")
        b.oval((x-1,y-6,x+1,y-3),"#fff0b4")
        b.line((x-r*.7,y+4,x+r*.8,y+4),"#d66039",1.2)
        b.line((x-2,y+7,x+3,y+7),"#d58f55",.6)
    # Willow boughs and a carved quay marker bearing the measurement targets.
    b.line((0,4,27,6,40,13,62,9,81,0),"#17162d",4.8)
    for x in range(0,71,4):
        y = 5+rng.uniform(-2,5)
        h = rng.uniform(10,40)
        b.line((x,y,x-2,y+h*.6,x+1,y+h),"#1a2733",1.1)
        for j in np.arange(y+2,y+h,5):
            b.line((x-2,j,x+2,j+5),"#315244",1.1)
    b.rect((2,72,54,192),"#28172c",2)
    b.rect((4,75,52,190),"#774034",3)
    b.rect((6,78,50,189),"#302032",2)
    b.poly((0,75,6,68,25,64,48,68,56,75),"#442139")
    b.line((0,75,55,75),"#e39b49",1.6)
    b.text(12,80,"QUAY  9",6.6,"#f8bd65")
    b.line((7,127,49,127),"#a3503f",1.5)
    b.line((7,171,49,171),"#a3503f",1.5)
    for x in (169,268):
        b.line((x,0,x,20),"#b77751",1.5)
    b.rect((157,9,280,34),"#edaa5c",4)
    b.rect((159,11,278,32),"#301730",3)
    b.text(167,15,"LOTUS  PIER",13.4,"#ffe0a1")
    b.poly((259,18,264,22,267,16,269,23,274,18,271,26,262,26),"#f3804f")
    return b


def _silk_boat():
    """A lacquered canopy boat with a lotus finial, pendants, silk blinds and gold trim."""
    c = _Canvas()
    # Bows, deck and rubbed bronze gunwale above a broad, dark hull.
    c.poly((96,110,108,115,130,124,224,123,245,108,241,128,227,147,215,154,
            137,154,119,146,108,135),"#151734")
    c.poly((101,116,128,125,225,125,242,114,234,130,214,149,138,149,114,135),"#232039")
    c.rect((221,119,229,126),"#292337",1)
    c.line((96,109,116,119,136,123,221,122,240,111,246,105),"#b05831",4.2)
    c.line((96,107,113,116,136,121,221,120,238,111,246,104),"#fbc672",1.65)
    c.line((106,127,134,136,215,135,236,127),"#86413d",1.55)
    c.line((121,144,139,150,214,150,228,142),"#3f4b5c",1.35)
    c.line((111,130,136,138,216,137),"#4b3746",.9)
    for x in range(124,233,9):
        c.oval((x-1,127,x+1,129),"#cd8149")
    for x in (145,175,205):
        c.poly((x-5,143,x,139,x+5,143,x,147),"#445363")
        c.poly((x-3,143,x,141,x+3,143,x,145),"#241e37")
    # Five panels, slim slatted shutters and a raised canopy.
    c.rect((123,84,225,121),"#391f30")
    for j,x in enumerate(range(128,219,19)):
        c.rect((x,91,x+15,118),"#592c36")
        c.rect((x+1,93,x+14,116),("#18233a","#d2773c","#fab55d","#b45334","#152137")[j])
        for dx in (4,9):
            c.line((x+dx,92,x+dx,117),"#3f2133",1.2)
        for y in (98,111):
            c.line((x+1,y,x+14,y),"#432335",1)
    for x in (123,145,201,224):
        c.line((x,120,x,77),"#7f372c",3.5)
        c.line((x-1,119,x-1,80),"#da904c",1)
    c.poly((111,77,122,78,144,68,171,64,201,68,224,78,237,75,228,86,122,87),
           "#151e34")
    c.poly((120,79,146,70,174,66,203,72,224,79,218,83,130,83),"#205057")
    for x in range(130,224,8):
        c.line((x,80,172+(x-172)*.62,69+abs(x-172)*.11),"#4f7372",.9)
    c.line((111,76,124,81,174,84,225,80,237,74),"#e5953e",2.)
    c.line((119,84,158,88,193,88,228,84),"#b0452f",2.2)
    # Large translucent-looking petal shapes are solid painted lamp panels.
    c.line((173,66,173,53),"#cb7538",2.5)
    for dx,tip,shade in [(-22,51,"#c14e4a"),(22,51,"#c14e4a"),(-12,45,"#ec6953"),
                         (12,45,"#ec6953"),(0,40,"#ffb455")]:
        x = 173+dx
        c.poly((172,65,x-6,tip+11,x,tip,x+6,tip+11,175,65),shade)
        c.line((173,64,x,tip+3),"#ffe898",1.1)
    c.oval((164,61,182,67),"#ffdd84")
    for x,y,d,col in [(110,76,6,"#d64a43"),(131,85,5,"#ffbe4d"),(154,87,5,"#ba3540"),
                     (178,88,6,"#fda249"),(200,87,5,"#e74938"),(219,84,5,"#ffb345"),
                     (237,74,6,"#dc4c32")]:
        c.line((x,y,x,y+7),"#e6b766",.9)
        c.oval((x-d,y+6,x+d,y+9+d*2),col)
        c.oval((x-d*.52,y+7,x+d*.52,y+8+d*2),"#ffcf6a")
        c.line((x,y+9,x,y+6+d*2),"#fff0ac",1.25)
        for v in (y+6,y+9+d*2):
            c.line((x-3,v,x+3,v),"#60253b",1.55)
        c.line((x,y+10+d*2,x,y+17+d*2),"#df6c40",1)
    # Stern pennants and an oar cutting into the water.
    c.line((233,117,248,77),"#e8b572",1.8)
    c.poly((248,77,260,85,245,86),"#e54b37")
    c.line((218,116,248,155),"#9a5e41",2.2)
    c.poly((240,141,245,142,254,156,252,159,247,157),"#d68b51")
    return c


def _lantern():
    return _lotus_bank(), _silk_boat(), dict(wall=(10,91,46,123), edge=(10,134,46,166),
                                            tiles=(6,177,9), slope=9/32,
                                            sign=(166,14,256,28), probe=(95,127))


def _labels(coverage, camera, travel, dark):
    """Forward correspondences from reference sites. Test occlusion in the static frame."""
    ref = coverage[_REF]
    occupied = coverage >= .5
    actor = occupied[_REF]
    mixed = (ref > 0.) & (ref < 1.)
    swept, always = occupied.any(axis=0), occupied.all(axis=0)
    strel = np.ones((5,5),np.uint8)
    inner = cv2.erode(actor.astype(np.uint8),strel).astype(bool)
    outer = cv2.dilate(actor.astype(np.uint8),strel).astype(bool)
    masks = dict(person=actor, mixed=mixed, swept=swept, motion=swept & ~always,
                 occluded=swept & ~actor, revealed=actor & ~always,
                 moving_edge=outer & ~inner, moving_dark=inner & dark)
    flow = np.broadcast_to(camera[:,None,None,:],(*coverage.shape,2)).copy()
    flow[:,actor] += travel[:,None,:]
    y,x = np.indices(actor.shape,dtype=np.float32)
    u,v = x+flow[...,0], y+flow[...,1]
    inside = (u >= 0) & (u <= _W-1) & (v >= 0) & (v <= _H-1)
    visible = inside & ~mixed & (actor | (coverage == 0.))
    visible[_REF] = True
    return masks, flow, visible


def make_holdout(name):
    """Render 8 RGGB frames, 320 x 192, with displacement in full RAW pixels."""
    if name not in _STEP:
        raise ValueError("Expected 'express' or 'lantern'")
    static, subject, layout = _express() if name == "express" else _lantern()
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
