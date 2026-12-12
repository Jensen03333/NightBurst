"""New diagonal-motion bursts with analytical per-RAW-site EPE targets."""
from __future__ import annotations

import cv2
import numpy as np

from compact.scenes import _labels
from contour.scenes import _integrate, _translate
from nightburst.sensor import offsets
from refine.scenes import _Canvas, _H, _REF, _S, _W, _linear, _targets

# Quarter-pixel increments in (x,y), positive to the right and down.
_STEP = {"balloon": (-26,-21), "courier": (59,14)}
_SHAKE = {
    "balloon": ((2,-2),(-3,4),(5,1),(0,0),(-1,-4),(3,2),(-4,-1),(1,3)),
    "courier": ((-4,3),(1,-4),(3,2),(0,0),(-3,-1),(4,-3),(-2,5),(2,1)),
}


def _fairground():
    """A distant observation wheel and strands of tethered lights above a terraced fair."""
    b = _Canvas((13,19,62),(212,101,94))
    rng = np.random.default_rng(93188)
    for _ in range(155):
        x,y = rng.uniform((0,0),(320,94))
        r = rng.uniform(.15,.58)
        b.oval((x-r,y-r,x+r,y+r),rng.choice(["#676bb7","#ceb9d6","#ffdaa6"]))
    for x,y,w in [(0,59,47),(71,35,34),(171,41,44),(267,61,62)]:
        b.poly((x,y,x+w*.45,y-3,x+w*.55,y-2,x+w,y+1,x+w*.2,y+2),"#7f557a")
    b.poly((0,92,40,77,71,92,109,67,162,90,196,72,240,92,297,71,320,85,
            320,163,0,163),"#4c3d65")
    b.poly((0,101,68,93,99,101,168,86,199,103,249,90,320,110,320,192,0,192),"#23223f")
    # The far wheel is a fixed part of the backdrop. Tiny cabins and hubs form fine texture.
    arc = np.linspace(0.,2*np.pi,145)
    x,y = 265,73
    for r,tint,width in [(39,"#d47974",1.45),(36,"#ffcf8b",.85),(29,"#a46590",.8)]:
        b.line(np.column_stack((x+r*np.cos(arc),y+r*np.sin(arc))).ravel(),tint,width)
    for a in np.linspace(0.,2*np.pi,18,endpoint=False):
        u,v = x+38*np.cos(a),y+38*np.sin(a)
        b.line((x,y,u,v),"#ae7196",.65)
        b.line((u,v,u,v+3),"#ed9d70",.85)
        b.rect((u-3,v+2,u+3,v+7),"#272443",1)
        b.rect((u-2,v+2.5,u+2,v+5),"#ffc076",.5)
        b.oval((u-1,v-1,u+1,v+1),"#fffbcf")
    b.line((242,119,265,70,288,119),"#202342",4.2)
    b.line((245,119,265,73,285,119),"#a36c7b",1.25)
    for r,tint in [(6,"#271938"),(4,"#f8ab56"),(2,"#ffeab1")]:
        b.oval((x-r,y-r,x+r,y+r),tint)
    for x,y,r in [(7,29,2),(26,47,5),(52,53,3),(74,24,3),(89,16,2),(191,20,3),
                  (204,44,2),(55,11,1.5),(35,72,2.5),(309,93,4),(15,82,2)]:
        b.rect((x-r,y-r*1.6,x+r,y+r*1.6),"#df503c",r*.7)
        b.rect((x-r*.56,y-r,x+r*.56,y+.8*r),"#ffae52",r*.5)
        b.line((x-r*.75,y+r,x+r*.75,y+r),"#ffed93",1)
    # Two curving festoons with individual shades.
    for x0,x1,base in [(-8,115,49),(-3,165,76),(166,330,69)]:
        xs = np.linspace(x0,x1,65)
        ys = base+17*np.sin((xs-x0)/(x1-x0)*np.pi)
        b.line(np.column_stack((xs,ys)).ravel(),"#1f2143",1.2)
        for x,y in zip(xs[2::5],ys[2::5],strict=True):
            b.line((x,y,x,y+4),"#251f3b",1)
            b.oval((x-2,y+2,x+2,y+7),"#ef6942")
            b.oval((x-1,y+3,x+1,y+6),"#ffe896")
    b.rect((0,116,320,192),"#1b1c38")
    for x in range(6,320,24):
        y = int(rng.integers(106,125))
        b.rect((x,y,x+23,149),"#522d49")
        b.rect((x+2,y+2,x+20,y+15),"#e47c52")
        b.poly((x-3,y,x+10,y-13,x+25,y),"#bd4058")
        b.poly((x+6,y,x+10,y-13,x+18,y),"#f7ae68")
        for u in range(x+4,x+20,4):
            b.line((u,y+2,u,y+15),"#88384e",1)
    for _ in range(105):
        x,y = rng.uniform((20,142),(300,183))
        b.oval((x-2.5,y-3,x+2.5,y+2),"#141b30")
        b.line((x-2,y-2,x,y-3),rng.choice(["#f2a665","#665681","#ab505f"]),.9)
        b.oval((x-4,y+1,x+4,y+9),rng.choice(["#282340","#14192c","#26334d"]))
    # The festival marquee and two low control cabinets contain the static targets.
    b.rect((215,6,318,31),"#cd9250",4)
    b.rect((217,8,316,29),"#291839",3)
    b.text(222,12,"GLOW  FAIR",13.8,"#fbe1ac")
    for x in (2,257):
        b.rect((x,118,x+60,190),"#9f584f",4)
        b.rect((x+2,120,x+58,188),"#231a33",3)
        b.line((x,119,x+60,119),"#fac16f",1.3)
    b.text(266,171,"GATE  08",8.5,"#fbcd89")
    return b


def _aerostat():
    """A stitched silk envelope, scalloped gold belt, burner, suspension and wicker gondola."""
    c = _Canvas()
    for x in (137,148,172,183):
        end = 160+(x-160)*.68
        c.line((x,113,end,153),"#211b31",1.7)
        c.line((x+.5,113,end+.5,153),"#f8ae64",.55)
    c.rect((146,144,174,150),"#32304d",1)
    c.oval((152,132,168,143),"#d84f35")
    c.poly((156,141,153,128,160,122,166,129,164,141),"#ffa648")
    c.poly((158,141,159,130,163,138,162,141),"#ffffbc")
    for x in (149,171):
        c.line((x,145,x,154),"#8b4b36",2)
    c.poly((142,151,178,151,175,167,145,167),"#8e4e36")
    c.rect((141,149,179,153),"#e4a356",1.3)
    for x in range(146,177,5):
        c.line((x,153,x,166),"#542f36",1.5)
    for y in (155,159,163):
        c.line((145,y,175,y),"#d18847",1.1)
    c.line((145,166,175,166),"#251e35",2.2)

    # A smooth half-ellipse transitions into a tapered neck. Resolving each panel
    # along its projected meridian keeps the edges of the fabric physically joined.
    ys = np.arange(28.,130.1,.25)
    def width(y):
        q = np.asarray(y)
        top = np.sqrt(np.maximum(0.,1.-((q-76.)/48.)**2))
        lower = 1.-.81*np.maximum(0.,(q-76.)/54.)**1.6
        return 66.*np.where(q < 76.,top,lower)
    def curve(k):
        return np.column_stack((160.+k*width(ys),ys))
    def position(k,y):
        return (160.+k*width(y),y)
    def strip(l,r,y,ht,col):
        c.poly((*position(l,y),*position(r,y),*position(r,y+ht),*position(l,y+ht)),col)

    c.poly(np.vstack((curve(-1.),curve(1.)[::-1])).ravel(),"#12243c")
    seams = np.sin(np.linspace(-np.pi*.5,np.pi*.5,11))
    seams[[2,4,6,8]] = (-.86,-.28,.28,.86)
    colors = ["#b83c40","#f68739","#1f3143","#13283b","#bb3441",
              "#fac354","#102036","#1e3647","#dd5744","#f79941"]
    for k,col in enumerate(colors):
        l,r = seams[k:k+2]
        c.poly(np.vstack((curve(l),curve(r)[::-1])).ravel(),col)
        c.line(curve(l).ravel(),"#a16050" if k%2 else "#e99a55",.95)
        mid = (l+r)*.5
        if k in (2,3,6,7):
            c.line(curve(l+.18*(r-l)).ravel(),"#34455a",.75)
        # Star-shaped appliqué on the middle belt and a pattern of lit chevrons.
        c.poly((*position(l,59),*position(mid,53),*position(r,59),
                *position(mid,65)),"#fbb561")
        c.poly((*position(l+.04,59),*position(mid,56),*position(r-.04,59),
                *position(mid,62)),"#af3750")
        c.line((*position(l,97),*position(mid,103),*position(r,97)),"#f9cc7b",1.9)
        c.line((*position(l,100),*position(mid,106),*position(r,100)),"#bf4849",1.3)
        strip(l,r,110,3,"#f38746")
        strip(l,r,119,2,"#ffc26f")
        x,y = position(mid,88)
        c.oval((x-1.1,y-1.1,x+1.1,y+1.1),"#ffdc82")
    c.line(curve(1.).ravel(),"#ffe799",1.7)
    c.line(curve(-1.).ravel(),"#ffcc78",1.75)
    for side in (-1,1):
        # Festival streamers hang from the belt, clear of the basket and rigging.
        yy = np.arange(96,142,.5)
        xx = 160+side*(58+.26*(yy-96)+3*np.sin((yy-96)*.24))
        c.line(np.column_stack((xx,yy)).ravel(),"#d94446",3.2)
        c.line(np.column_stack((xx+side,yy)).ravel(),"#ffbb65",1.2)
        c.oval((xx[-1]-2,139,xx[-1]+2,144),"#ffc274")
    c.rect((146,126,174,132),"#722d36",2)
    c.line((147,129,173,129),"#ff9c44",1.8)
    c.oval((146,27,174,32),"#803542")
    c.oval((150,27,170,30),"#e87a3f")
    return c


def _balloon():
    return _fairground(), _aerostat(), dict(wall=(10,126,54,158),edge=(265,126,309,158),
                                            tiles=(9,171,9),slope=-7/32,
                                            sign=(221,11,311,26),probe=(91,71))


def _freight_yard():
    """Container stacks, a gantry, high mast lights and a striped service road."""
    b = _Canvas((13,31,51),(123,167,159))
    rng = np.random.default_rng(18251)
    for _ in range(85):
        x,y = rng.uniform((0,0),(320,58))
        b.oval((x,y,x+.55,y+.55),"#94bdd2")
    for x in range(-19,323,14):
        y = int(rng.integers(38,72))
        b.rect((x,y,x+15,105),rng.choice(["#24465d","#19394a","#365064"]))
        for k in range(3):
            b.rect((x+3,y+4+k*8,x+11,y+6+k*8),rng.choice(["#efb670","#55718a","#afd4cb"]))
    for x in (37,185,273):
        b.line((x,23,x,114),"#1f3342",1.8)
        b.line((x-11,25,x+11,25),"#1b2b3a",3)
        for d in (-7,0,7):
            b.oval((x+d-3,24,x+d+3,29),"#ec9b59")
            b.oval((x+d-2,25,x+d+2,28),"#ffffd8")
    # A lattice lifting gantry and the empty crane block between its rails.
    b.line((69,86,81,17,215,17,234,83),"#172b3d",6.7)
    b.line((80,13,215,13),"#9c5d40",2.6)
    b.line((78,23,218,23),"#ed8742",1.7)
    for x in range(82,210,12):
        b.line((x,13,x+6,22,x+12,13),"#d27540",1.6)
    b.line((89,23,75,81),"#c57547",2)
    b.line((208,23,224,84),"#c57547",2)
    b.rect((92,9,121,21),"#40505a",2)
    b.rect((96,10,106,18),"#f7bc65")
    for x in (99,114):
        b.line((x,23,x,55),"#293542",.95)
    b.rect((94,52,119,58),"#e28d40",1)
    for x in (96,103,110):
        b.line((x,52,x+4,58),"#1f3346",2)
    for row in range(2):
        for i in range(-1,8):
            x = 46*i + row*17
            y = 69+row*25
            shade = rng.choice(["#995246","#185968","#374663","#774658"])
            b.rect((x,y,x+45,y+24),shade,1)
            for k in range(4,44,5):
                b.line((x+k,y+2,x+k,y+22),"#263848",1.3)
                b.line((x+k+1,y+3,x+k+1,y+20),"#806f60",.55)
            b.line((x,y+1,x+44,y+1),"#d58754",1.)
            b.rect((x+5,y+6,x+20,y+13),"#203043")
            b.text(x+7,y+7,"CARGO",3.6,"#d5e3d7")
    b.rect((0,117,320,192),"#26364a")
    for x in range(-10,320,17):
        b.line((x,119,x+10,127),"#dd934c",3.1)
    b.line((0,128,320,128),"#14273c",3.4)
    b.line((0,132,320,132),"#79939b",1.8)
    for x in range(-11,390,38):
        b.poly((x,142,x+18,142,x-17,180,x-38,180),"#455767")
    for _ in range(230):
        x,y = rng.uniform((0,132),(320,192))
        b.line((x,y,x+rng.uniform(1.,8.),y-.25),rng.choice(["#5d7888","#1c3041","#675f56"]),.6)
    b.line((0,185,320,185),"#e5ad58",2.1)
    # Two large reflective signs and an overhead logistics display.
    for x,y in ((5,1),(257,18)):
        b.rect((x,y,x+57,y+42),"#26384d",3)
        b.rect((x+2,y+2,x+55,y+40),"#8b986f",2)
        for u in (x+6,x+50):
            b.line((u,y+41,u,99),"#162636",2)
    b.rect((6,174,58,189),"#23384d",2)
    b.rect((202,2,317,21),"#0c2033",2)
    b.line((205,20,314,20),"#86dfc7",1.)
    b.text(209,5,"NIGHT  SHIFT",13.2,"#d3f5d9")
    b.line((301,6,307,11,301,16),"#e9b855",1.5)
    return b


def _scooter():
    """Battery scooter with a glazed helmet, reflective piping and insulated rear trunk."""
    c = _Canvas()
    c.rect((109,63,124,106),"#152437",2)
    c.rect((118,123,132,137),"#142235",2)
    # Broad tyres with alloy hubs. These are rigid silhouettes over the short burst.
    for x in (105,207):
        for r,tint in [(22,"#101725"),(17.6,"#485765"),(15.7,"#192632"),(8,"#52606b")]:
            c.oval((x-r,143-r,x+r,143+r),tint)
        for a in np.linspace(0,2*np.pi,7,endpoint=False):
            dx,dy = np.cos(a),np.sin(a)
            c.line((x+6*dx,143+6*dy,x+15*dx,143+15*dy),"#809099",1.75)
        c.oval((x-4,139,x+4,147),"#1e2937")
        c.oval((x-2,141,x+2,145),"#c7b579")
    c.line((105,144,138,136,169,140),"#0f1829",8)
    c.line((105,143,133,138),"#425263",2.5)
    c.line((192,111,207,143),"#142239",7)
    c.line((192,113,207,143),"#afb8b4",2.4)
    c.poly((83,111,132,111,145,125,178,129,190,109,201,116,182,145,134,144,122,129,
            94,122,81,128,76,125),"#103043")
    c.poly((77,120,87,109,130,107,149,120,145,134,134,137,120,123,94,119,81,125),
           "#168e88")
    c.line((82,119,92,113,132,114,144,123),"#68dec2",1.8)
    c.rect((123,119,141,126),"#194757",1.5)
    c.poly((132,119,128,123,132,123,130,127,136,122,132,122,135,119),"#fff391")
    c.rect((136,137,184,144),"#1c293a",2)
    c.line((138,138,178,138),"#a4c7b7",1.3)
    c.rect((90,102,149,112),"#101726",4)
    c.line((92,102,141,103),"#b4794c",1.6)
    c.line((76,117,85,115),"#ff5338",3.2)
    # Rear carrier and safety-yellow compartment.
    c.rect((72,97,117,103),"#16273a",2)
    c.rect((71,60,116,99),"#be6132",4)
    c.rect((74,64,112,95),"#f6a83f",3)
    c.rect((69,58,117,67),"#192739",2)
    c.line((72,64,114,64),"#f5b343",1.8)
    c.rect((77,70,109,90),"#122536",2)
    c.line((79,83,91,83,97,76,107,76),"#bfe3c9",1.6)
    c.line((101,72,107,76,101,81),"#bfe3c9",1.6)
    for x in (74,110):
        c.line((x,92,x+3,95),"#fff8c0",1.4)
    # Rear leg, coat and gloved arms. A weather apron fills the footwell.
    c.poly((119,87,146,87,168,101,178,125,175,136,144,134,137,114,122,105),"#111b30")
    c.poly((135,98,162,100,170,110,157,124,171,127,181,135,147,135,138,123,145,113,
            125,109),"#253246")
    c.line((154,109,147,127,154,133),"#546070",1.3)
    c.poly((117,62,126,51,147,47,161,59,167,82,156,98,137,105,110,100,114,84),
           "#122338")
    c.poly((127,57,145,53,154,60,149,67,137,64,124,82,114,88),"#1d3641")
    c.line((118,68,123,56,139,50),"#deb346",2.3)
    c.line((115,84,152,92),"#93c6ad",2.6)
    c.line((111,98,134,102,154,96),"#455a6b",1.8)
    c.poly((148,59,159,59,175,78,192,79,193,89,165,90,148,79,140,69),"#1c3141")
    c.line((146,66,156,76,164,84),"#344956",2.)
    c.line((175,79,173,89),"#fdd663",3)
    c.oval((185,78,199,89),"#101d32")
    # Visor, chin guard and a row of vents.
    c.oval((131,23,172,61),"#e0d8b9")
    c.poly((129,44,132,34,144,25,160,25,170,33,171,45,160,44,147,50,139,49),"#f1c955")
    c.line((133,38,143,29,158,28),"#fff2ba",1.6)
    c.poly((147,38,169,33,176,42,174,51,155,54,148,48),"#112239")
    c.line((151,39,168,36,172,41),"#7ed4cc",1.8)
    c.line((158,47,166,41),"#335b68",1.7)
    c.poly((154,54,173,49,171,58,153,64,140,54),"#bf7d39")
    c.line((157,58,167,55),"#382536",1.6)
    c.oval((137,40,148,51),"#213144")
    c.oval((140,43,145,48),"#67908c")
    # Stepped fairing, mirrors, running light and front mudguard.
    c.line((196,87,197,70,203,63),"#142039",2.2)
    c.oval((200,58,213,66),"#10233a")
    c.line((203,60,211,61),"#8dbaba",1.)
    c.poly((185,84,198,80,206,88,206,105,196,121,179,140,175,137,188,109),
           "#195c60")
    c.poly((197,84,204,91,204,103,194,121,180,138,185,121,195,102),"#34aa99")
    c.rect((196,83,208,96),"#102235",3)
    c.rect((202,86,209,94),"#ffffbc",2)
    c.line((203,101,200,111),"#fff4af",1.4)
    xx = np.linspace(-2.85,-.36,35)
    c.line(np.column_stack((207+23.6*np.cos(xx),143+23.6*np.sin(xx))).ravel(),"#2d847d",5.25)
    return c


def _courier():
    return _freight_yard(), _scooter(), dict(wall=(12,6,55,38),edge=(264,23,307,55),
                                             tiles=(10,176,9),slope=5/32,
                                             sign=(208,4,298,18),probe=(233,138))


def make_holdout(name):
    """Render 8 RGGB frames. Flow points from the reference to each source in RAW pixels.

    For source i != 3 use person & ~mixed & visible[i] for moving-subject EPE.
    The motion region tracks changes in occupancy, not the instantaneous object.
    """
    if name not in _STEP:
        raise ValueError("Expected 'balloon' or 'courier'")
    static, subject, layout = _balloon() if name == "balloon" else _courier()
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
