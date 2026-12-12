"""Contour holdouts. Independent artwork, analytic layer motion and ideal RAW labels."""
from __future__ import annotations

import cv2
import numpy as np

from nightburst.sensor import offsets
from refine.scenes import _Canvas, _linear, _targets, _H, _W, _REF, _S


# Integer units on the 4x grid. Reference to source displacement, not the inverse.
_SHAKE = {
    "ferry": ((-4,2),(0,-3),(3,-1),(0,0),(-2,4),(4,1),(-3,-4),(1,3)),
    "market": ((2,4),(-4,-1),(1,-3),(0,0),(5,2),(-3,4),(2,-2),(-5,1)),
}
_STEP = {"ferry": (34,0), "market": (-41,6)}


def _ferry():
    """Moonlight, a cove, a lit harbour and a two-deck passenger ferry."""
    rng = np.random.default_rng(61344)
    bg = _Canvas((12,23,57),(121,147,169))
    for _ in range(78):
        x, y = rng.uniform((0,0),(320,67))
        r = rng.uniform(.2,.65)
        bg.oval((x-r,y-r,x+r,y+r), rng.choice(["#8592bf","#ebe2ce","#849fb4"]))
    # Concentric light gradients around the moon.
    for r in range(30,12,-1):
        t = (30-r)/18
        shade = tuple(int(a*(1-t)+b*t) for a,b in zip((30,43,76),(95,133,150)))
        bg.oval((263-r,31-r,263+r,31+r),shade)
    bg.oval((250,18,276,44), "#fff4ce")
    for x, y, w in [(222,38,38),(259,42,22),(210,42,28),(273,29,25)]:
        bg.line((x,y,x+w,y), "#8196b0", .8)
    bg.poly((0,67,48,51,88,67,128,40,166,61,207,49,230,64,259,55,312,71,320,66,
             320,112,0,112), "#2a425e")
    bg.poly((0,84,40,68,81,81,144,64,201,82,266,69,305,54,320,63,320,108,0,108), "#1d304b")
    for left in range(26,320,8):
        top = int(rng.integers(72,101))
        bg.rect((left,top,left+8,109),rng.choice(["#1d354d","#112437","#233a50"]))
        for j in range(top+2,104,4):
            if rng.random() < .63:
                bg.rect((left+1,j,left+3.5,j+1.4),rng.choice(["#f9ca83","#789ca8","#cb905c"]))
    # Seawall, lighthouse and repeating reflected city lights.
    bg.rect((0,104,320,109),"#14263b")
    bg.line((0,105,320,105),"#779bad",1)
    bg.poly((293,99,297,67,303,67,307,99),"#d8c8a7")
    bg.poly((294,89,295,83,305,83,306,89),"#a44335")
    bg.rect((295,62,305,69),"#27394d")
    bg.rect((297,63,303,68),"#fff6bd")
    bg.poly((293,62,300,57,307,62),"#dc6750")
    bg.rect((0,109,320,192),"#0b293d")
    for i in range(430):
        x,y = rng.uniform((0,109),(320,192))
        color = rng.choice(["#1a455a","#164158","#224d67","#4a6f81"])
        if abs(x-263) < rng.uniform(3,9+.2*(y-109)):
            color = rng.choice(["#72949f","#9fbcb6","#e2dbc2"])
        elif (x < 85 or x > 292) and i % 3 == 0:
            color = rng.choice(["#ad845e","#cf9f69","#74585a"])
        bg.line((x,y,x+rng.uniform(1,15),y),color,rng.uniform(.25,1.2))
    bg.poly((0,157,43,157,72,192,0,192),"#142033")
    bg.line((44,159,70,192),"#6c766f",1.7)
    bg.rect((9,6,14,163),"#101d30")
    bg.rect((2,8,115,36),"#6d9b9f",2)
    bg.rect((3,9,114,35),"#0b2635",2)
    bg.rect((6,12,28,32),"#d37d4f",1)
    bg.text(9,16,"07",12,"#fff3bf")
    bg.text(34,13,"NIGHT FERRY",11.2,"#f5eed0")
    bg.text(34,25,"EAST  BAY     /     21:30",6.3,"#83d5da")
    bg.rect((1,42,49,160),"#0c1c2c",2)
    bg.rect((3,44,47,158),"#406175",1)
    bg.text(9,47,"PIER   07",7.6,"#e2e9d4")
    bg.line((4,56,46,56),"#c99870",1)

    ship = _Canvas()
    # Thin mast, cable and striped exhaust stack.
    ship.line((118,91,175,51,226,96),"#e0c9a0",.65)
    ship.line((175,48,175,90),"#c2cec6",1.6)
    ship.oval((173.5,47,176.5,50),"#ffc28a")
    ship.poly((176,52,192,55,176,59),"#ee7440")
    ship.poly((123,89,118,63,136,63,143,89),"#a63e35")
    ship.poly((118,63,136,63,137,68,119,68),"#1a293d")
    ship.poly((120,72,138,72,139,77,121,77),"#f9dcad")
    ship.rect((114,85,210,91),"#327584")
    ship.poly((155,91,155,76,197,76,203,91),"#e3cda2")
    ship.rect((151,73,200,77),"#22445b",1.3)
    for x in (158,168,178,188):
        ship.rect((x,79,x+7,86),"#172e49",1)
        ship.line((x+1,80,x+5,80),"#53788a",.6)
    ship.poly((104,119,104,91,212,91,227,119),"#e5d5b3")
    ship.rect((101,89,215,93),"#519292",1)
    for i,x in enumerate(range(108,215,12)):
        ship.rect((x,96,x+9,107),"#173043",1.8)
        ship.rect((x+1,97,x+8,105),"#ffce7d" if i in (1,4,5,7) else "#26384d",1.2)
        ship.line((x+1,99,x+8,99),"#af7953" if i in (1,4,5,7) else "#43576c",.75)
    ship.rect((101,110,224,114),"#cb593d")
    for x in range(89,244,10):
        ship.line((x,114,x,121),"#c2cdbb",1)
    ship.line((88,114,239,114),"#e5ccaa",1)
    ship.poly((83,118,220,118,249,111,240,133,224,148,99,148),"#122339")
    ship.line((84,118,220,118,249,111),"#d56d4d",2.4)
    ship.line((98,143,229,143),"#237c81",2.8)
    ship.line((99,147,224,147),"#dc765b",1.6)
    for x in range(107,192,13):
        ship.oval((x,125,x+4,129),"#849697")
        ship.oval((x+1,126,x+3,128),"#142034")
    ship.text(196,124,"BAY  7",8,"#efd3a0")
    ship.oval((132,102,145,115),"#e04c2d")
    ship.oval((135,105,142,112),"#20344b")
    ship.line((138.5,102,138.5,105),"#fce5bb",2.5)
    ship.line((138.5,112,138.5,115),"#fce5bb",2.5)
    return bg, ship, dict(wall=(8,62,42,92), edge=(8,103,42,132),
                          tiles=(5,143,8), slope=.19, sign=(34,12,110,32), probe=(247,132))


def _market():
    """Street food stalls lit by lanterns and a delivery cyclist in a navy jacket."""
    rng = np.random.default_rng(4047)
    bg = _Canvas((32,17,43),(89,45,60))
    for x in range(0,320,13):
        top = int(rng.integers(1,20))
        bg.rect((x,top,x+12,53),"#291a35")
        for y in range(top+3,40,6):
            bg.rect((x+2,y,x+5,y+2),rng.choice(["#844256","#93504a","#4f354f"]))
    bg.rect((0,39,320,152),"#6a3743")
    for i,(left,right) in enumerate(((0,75),(78,165),(168,258))):
        bg.rect((left,53,right,147),"#462b36")
        bg.rect((left+2,57,right-2,98),"#bd7650" if i!=1 else "#83613d")
        for x in range(left+6,right-6,8):
            bg.line((x,58,x,97),"#885235",.65)
        # Chalk prices and hanging recipe cards.
        for x in range(left+6,right-10,17):
            bg.rect((x,59,x+11,81),"#ebc586",1)
            bg.line((x+2,63,x+9,63),"#9b382e",1.2)
            for y in (66,69,72,75):
                bg.line((x+4,y,x+7,y+1),"#4f3430",1)
        bg.rect((left+1,94,right-1,103),"#774234")
        bg.line((left+3,95,right-2,95),"#f0b075",1.6)
        for j in range(3):
            for x in range(left+5+2*(j%2),right-6,8):
                y=104+j*6
                bg.oval((x,y,x+7,y+7),rng.choice(["#d99449","#db6c34","#a9a14c","#905946"]))
                bg.line((x+2,y+1.5,x+4,y+.5),"#f9cb8b",.85)
        bg.rect((left,122,right,144),"#662637")
        bg.line((left,123,right,123),"#dda261",2)
        for x in range(left+6,right,11):
            bg.line((x,126,x,144),"#8b4340",1)
        for x in range(left,right,14):
            bg.rect((x,41,min(x+14,right),55),"#8a2838" if i!=1 else "#1a4b4e")
            bg.line((x+1,54,min(x+12,right-1),54),"#eba76d",1)
    bg.rect((0,145,320,192),"#231d32")
    for y in (152,167,186):
        bg.line((0,y,320,y),"#473141",.8)
    for i in range(195):
        x,y=rng.uniform((0,146),(320,191))
        color = rng.choice(["#633844","#54354b","#84444a","#372a43"])
        if i%5==0 and (x<65 or x>214):
            color=rng.choice(["#ae6044","#f1a75b","#b94e36"])
        bg.line((x,y,x+rng.uniform(2,17),y),color,rng.uniform(.3,1.2))
    bg.rect((63,15,205,42),"#c5784a",2)
    bg.rect((64,16,204,41),"#401c30",2)
    bg.text(73,21,"NIGHT MARKET",14.7,"#ffe6ac")
    bg.line((0,6,62,11,140,11,205,8,266,12,320,4),"#201a29",1.5)
    for x,y in ((10,20),(31,26),(52,23),(218,25),(241,22),(264,16),(288,16),(310,12)):
        bg.line((x,7,x,y),"#c6975d",1)
        bg.oval((x-9,y-2,x+9,y+20),"#bd3c2c")
        bg.oval((x-6,y-2,x+6,y+20),"#ee6131")
        bg.oval((x-3,y-2,x+3,y+20),"#ff9e47")
        bg.rect((x-5,y-3,x+5,y),"#63342e",1)
        bg.rect((x-5,y+18,x+5,y+21),"#703733",1)
        bg.line((x,y+21,x,y+27),"#f3b258",.9)
    bg.rect((259,41,320,171),"#281d30")
    bg.rect((261,43,318,169),"#774134")
    bg.text(269,47,"TEA   12",9,"#eece83")
    bg.line((266,59,312,59),"#d07a47",1)

    bike = _Canvas()
    for x in (114,195):
        for a in np.arange(12)*np.pi/6:
            bike.line((x,150,x+23*np.cos(a),150+23*np.sin(a)),"#81928c",.55)
        arc = np.linspace(0,2*np.pi,100)
        for r,color,w in [(24,"#101420",3.7),(21.7,"#788d8b",1.15)]:
            bike.line(np.column_stack((x+r*np.cos(arc),150+r*np.sin(arc))).ravel(),color,w)
        bike.oval((x-3,147,x+3,153),"#ce845a")
    bike.line((114,150,130,112,164,114,195,150,151,150,130,112),"#47a6a2",3.4)
    bike.line((151,150,169,103,177,104),"#d28d52",2.8)
    bike.line((114,100,124,100,130,112),"#81b1a8",2.8)
    bike.line((159,103,178,103),"#171726",4)
    bike.line((151,150,164,163),"#988878",1.6)
    bike.oval((145,144,157,156),"#976447")
    bike.oval((148,147,154,153),"#2e333d")
    bike.oval((115,104,121,110),"#ffda81")
    # Far leg and boot, torso, then near-side leg and pedal.
    bike.poly((148,100,168,99,168,112,149,131,169,157,160,162,137,133,138,118),"#252235")
    bike.poly((159,156,170,157,173,163,153,163),"#171823")
    bike.poly((152,88,171,96,171,107,137,117,146,140,137,144,121,113,125,107),"#151e31")
    bike.line((122,112,137,143),"#37465a",1.7)
    bike.poly((135,139,146,137,152,144,132,147,126,144),"#10182b")
    bike.line((127,145,151,143),"#e0b77d",1)
    bike.poly((120,68,128,60,151,61,176,74,180,101,142,108,135,88),"#17253d")
    bike.poly((143,62,159,68,170,74,174,86,164,73,146,69),"#38546b")
    bike.poly((135,70,141,79,140,91,122,104,113,102,126,87,123,72),"#24354c")
    bike.line((128,74,131,90,117,101),"#58758a",1.5)
    bike.oval((108,98,118,104),"#c38462")
    bike.poly((115,51,132,44,141,52,138,67,126,70,121,66,116,65),"#bd7452")
    bike.poly((132,48,144,54,139,65,134,66,132,57),"#221c29")
    bike.oval((112,39,143,57),"#d67938")
    bike.line((111,55,143,53),"#f6bb60",3)
    bike.line((116,48,125,43,134,43),"#f7ba62",1.3)
    bike.line((125,58,121,58),"#59353a",.8)
    bike.poly((137,64,149,70,145,78,124,71,122,67),"#ca4939")
    bike.poly((169,60,196,64,193,99,165,96),"#143c46")
    bike.poly((168,61,170,58,197,62,196,69,168,66),"#5caea4")
    bike.line((168,70,195,73),"#d5b46c",2)
    bike.line((173,90,189,92),"#478583",.9)
    return bg, bike, dict(wall=(268,65,311,97),edge=(268,108,311,137),
                          tiles=(266,151,9),slope=-.21,sign=(71,20,199,33),probe=(109,78))


def _translate(array, delta):
    """Translate only the opaque moving layer, filling uncovered samples with zeros."""
    x, y = map(int, delta)
    height, width = array.shape[:2]
    out = np.zeros_like(array)
    out[max(y,0):height+min(y,0), max(x,0):width+min(x,0)] = (
        array[max(-y,0):height-max(y,0), max(-x,0):width-max(x,0)])
    return out


def _integrate(layer):
    return cv2.resize(layer, (_W,_H), interpolation=cv2.INTER_AREA)


def make_holdout(name):
    """Return eight ideal RGGB exposures and evaluation-only visibility and motion labels."""
    if name not in _STEP:
        raise ValueError("Expected 'ferry' or 'market'")
    bg, fg, layout = _ferry() if name == "ferry" else _market()
    background, moving = _linear(bg), _linear(fg)
    opacity = np.asarray(fg.img)[...,3].astype(np.float32)/255
    moving *= opacity[...,None]
    masks = {k: np.zeros((_H,_W), bool) for k in ("wall","edge","sign","flat")}
    _targets(background, layout, masks)
    shake = np.asarray(_SHAKE[name], np.int32)
    travel = (np.arange(8, dtype=np.int32)-_REF)[:,None]*np.asarray(_STEP[name],np.int32)
    pad = int(abs(shake).max())
    padded = cv2.copyMakeBorder(background,pad,pad,pad,pad,cv2.BORDER_REFLECT_101)
    cover = _integrate(opacity)
    person, mixed = cover >= .5, (cover > 0) & (cover < 1)
    signal = np.empty((8,_H,_W), np.float32)
    flow = np.empty((*signal.shape,2), np.float32)
    visible = np.empty(signal.shape, bool)
    swept, always = np.zeros_like(person), np.ones_like(person)
    y, x = np.indices((_H,_W), dtype=np.float32)
    for i, (camera, motion) in enumerate(zip(shake, travel, strict=True)):
        # A positive image displacement shifts the source slice in the opposite direction.
        left, top = pad-camera
        source = padded[top:top+_H*_S, left:left+_W*_S]
        hit = _translate(opacity, camera+motion)
        rgb = source * (1-hit[...,None]) + _translate(moving, camera+motion)
        frame = _integrate(rgb)
        for (dy,dx), channel in zip(offsets(), (0,1,1,2), strict=True):
            signal[i,dy::2,dx::2] = frame[dy::2,dx::2,channel]
        if i == _REF:
            dark = frame.max(axis=-1) < .065
        # Background visibility depends on motion relative to the static layer.
        occupancy = _integrate(_translate(opacity, motion))
        swept |= occupancy >= .5
        always &= occupancy >= .5
        flow[i] = (camera + person[...,None]*motion)/_S
        sx, sy = x + flow[i,...,0], y + flow[i,...,1]
        inside = (sx >= 0) & (sx <= _W-1) & (sy >= 0) & (sy <= _H-1)
        visible[i] = inside & ~mixed & (person | (occupancy == 0))
    visible[_REF] = True
    kernel = np.ones((5,5), np.uint8)
    interior = cv2.erode(person.astype(np.uint8), kernel).astype(bool)
    expanded = cv2.dilate(person.astype(np.uint8), kernel).astype(bool)
    masks.update(person=person, mixed=mixed, motion=swept & ~always, swept=swept,
                 occluded=~person & swept, revealed=person & ~always,
                 moving_dark=interior & dark, moving_edge=expanded & ~interior)
    points = {"motion":list(layout["probe"])}
    for key in ("wall","sign"):
        l,t,r,b = layout[key]
        points[key] = [(l+r)//2,(t+b)//2]
    return dict(clean=np.minimum(signal,1.), signal=signal, ref=_REF, cfa="RGGB",
                variant=name, flow=flow, visible=visible, masks=masks, points=points,
                shake=shake.astype(np.float32)/_S, walk=travel[:,0].astype(np.float32)/_S,
                travel=travel.astype(np.float32)/_S, flicker=np.ones(8,np.float32))
