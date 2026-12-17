"""Widget 3 – Siti + GitHub: tetto innevato di notte, nero-ardesia e verde smeraldo."""
import math
import random

import numpy as np
from PIL import ImageDraw

from common import mask_eyes, C, SS, Scene, bokeh, catenary, gblur, ice_web, polyline, smoothstep, snow, spider

EMERALD = (60, 130, 240)  # accento blu della palette comune
RED = (240, 45, 55)
SLATE = (34, 50, 92)
DARK = (9, 11, 14)


def base(sc):
    sc.vgrad([(0, C(8, 15, 40)), (0.5, C(6, 12, 32)), (1, C(8, 15, 40))])
    n = sc.lowfreq_noise(2, seed=4)
    sc.img *= (1 + n * 0.05)[..., None]


def mast(sc, x, y_base, y_top, w0, seed=1, light=True):
    """traliccio d'antenna: x,y relativi; w0 larghezza alla base (unità)"""
    rng = random.Random(seed)
    L = sc.layer()
    d = ImageDraw.Draw(L)
    X = x * sc.W
    yb, yt = y_base * sc.H, y_top * sc.H
    wb, wt = sc.u(w0), sc.u(w0 * 0.3)
    col = SLATE + (255,)
    lw = max(1, int(SS * 1.4))
    d.line((X - wb, yb, X - wt, yt), fill=col, width=lw)
    d.line((X + wb, yb, X + wt, yt), fill=col, width=lw)
    n = 9
    snowpts = []
    for i in range(n):
        t0, t1 = i / n, (i + 1) / n
        ya, yb2 = yb + (yt - yb) * t0, yb + (yt - yb) * t1
        wa, wb2 = wb + (wt - wb) * t0, wb + (wt - wb) * t1
        d.line((X - wa, ya, X + wb2, yb2), fill=col, width=max(1, int(SS * 0.8)))
        d.line((X + wa, ya, X - wb2, yb2), fill=col, width=max(1, int(SS * 0.8)))
        d.line((X - wa, ya, X + wa, ya), fill=col, width=max(1, int(SS * 0.9)))
        snowpts.append((X - wa, X + wa, ya))
    # antenna sottile in cima
    tip = yt - sc.u(0.06)
    d.line((X, yt, X, tip), fill=col, width=lw)
    sc.over(L)
    # bordino di neve sulle traverse
    S = sc.layer()
    sd = ImageDraw.Draw(S)
    for (a, b, y) in snowpts:
        sd.line((a, y - SS * 0.8, b, y - SS * 0.8), fill=(225, 235, 240, 200), width=max(1, int(SS * 1.2)))
    sc.over(S, blur=0.4 * SS)
    # rim verde dal basso (riflesso delle lucine)
    if light:
        R = sc.layer()
        rd = ImageDraw.Draw(R)
        r = 1.8 * SS
        rd.ellipse((X - r, tip - r, X + r, tip + r), fill=RED + (255,))
        sc.glow(R, halos=((3, 1.0), (10, 0.7), (30, 0.3)))
    return (X, yt, tip)


def dish(sc, x, y, r, ang=-25, seed=2):
    L = sc.layer()
    d = ImageDraw.Draw(L)
    X, Y = sc.P(x, y)
    R = sc.u(r)
    # piede
    d.line((X, Y, X + R * 0.1, Y + R * 1.2), fill=SLATE + (255,), width=max(1, int(SS * 2)))
    # parabola: ellisse ruotata disegnata come poligono
    a = math.radians(ang)
    pts = []
    for k in range(48):
        t = k / 48 * math.tau
        ex, ey = math.cos(t) * R, math.sin(t) * R * 0.42
        pts.append((X + ex * math.cos(a) - ey * math.sin(a), Y + ex * math.sin(a) + ey * math.cos(a)))
    d.polygon(pts, fill=(44, 64, 110, 255))
    inner = [(X + (px - X) * 0.82, Y + (py - Y) * 0.82) for px, py in pts]
    d.polygon(inner, fill=(18, 30, 64, 255))
    # braccio dell'illuminatore
    fx, fy = X + math.cos(a - 1.2) * R * 0.9, Y + math.sin(a - 1.2) * R * 0.9
    d.line((X, Y, fx, fy), fill=SLATE + (255,), width=max(1, int(SS * 1.2)))
    d.ellipse((fx - R * 0.07, fy - R * 0.07, fx + R * 0.07, fy + R * 0.07), fill=(70, 92, 140, 255))
    sc.over(L)
    # neve sul bordo superiore
    S = sc.layer()
    sd = ImageDraw.Draw(S)
    top = [p for p in pts if p[1] < Y - R * 0.05]
    if len(top) > 2:
        sd.line(sorted(top), fill=(225, 235, 242, 230), width=max(1, int(SS * 2.2)), joint="curve")
    sc.over(S, blur=0.5 * SS)


def cable(sc, p0, p1, sag, n_bulbs=10, seed=1, bulbs=True):
    L = sc.layer()
    d = ImageDraw.Draw(L)
    pts = catenary(sc.P(*p0), sc.P(*p1), sc.u(sag), 80)
    polyline(d, pts, (22, 32, 60, 255), SS * 1.0)
    sc.over(L)
    if bulbs:
        B = sc.layer()
        bd = ImageDraw.Draw(B)
        for i in range(1, n_bulbs):
            x, y = pts[int(i / n_bulbs * 80)]
            col = EMERALD if i % 2 else RED
            r = 1.5 * SS
            bd.ellipse((x - r, y + SS * 0.5, x + r, y + SS * 0.5 + r * 2.3), fill=col + (255,))
        sc.glow(B, halos=((3, 1.0), (9, 0.6), (26, 0.3)))
    return pts


def far_city(sc, region, n=90, seed=5):
    rng = random.Random(seed)
    x0, y0, x1, y1 = region
    pts = []
    for _ in range(n):
        x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
        col = rng.choice([(240, 244, 255), (222, 34, 44), (70, 140, 245), (200, 220, 255)])
        pts.append((x, y, rng.uniform(0.004, 0.012), col, rng.randint(40, 110)))
    bokeh(sc, pts, blur=2.5)


def render(size):
    w, h = {"small": (486, 486), "medium": (1026, 486), "large": (1026, 1074)}[size]
    sc = Scene(w, h, seed={"small": 21, "medium": 22, "large": 23}[size])
    base(sc)
    if size == "small":
        sc.zones = [(0, 0, 0.85, 1)]
        prot = [(0, 0, 0.82, 1)]
        sc.radial(1.0, 0.0, 0.5, C(*EMERALD), gain=0.07)
        far_city(sc, (0.86, 0.8, 1.0, 1.0), n=25)
        m = mast(sc, 0.95, 1.05, 0.22, 0.03, seed=1)
        dish(sc, 0.9, 0.09, 0.05, ang=-30)
        cable(sc, (0.86, -0.02), (1.02, 0.3), 0.05, n_bulbs=6)
        ice_web(sc, 1.0, 0.1, 0.12, 120, 240, spokes=6, rings=5, seed=51, gain=0.7, crystals=0.3,
                glow=(80, 150, 255), line=(220, 236, 255))
        spider(sc, 0.925, 0.43, 0.028, accessory="elf", hat_col=(36, 104, 222), rim=(180, 210, 255), body=(6, 10, 24), thread_to=0.0,
               thread_col=(220, 232, 255), rim_gain=0.9)
        snow(sc, 0.6, seed=61, near=False, region=(0.82, 0, 1, 1))
    elif size == "medium":
        sc.zones = [(0, 0.1, 1, 0.95)]
        prot = [(0, 0.12, 0.9, 0.93), (0.9, 0.3, 1, 0.93)]
        sc.radial(1.0, 0.0, 0.45, C(*EMERALD), gain=0.07)
        sc.radial(0.0, 0.0, 0.35, C(*EMERALD), gain=0.03)
        far_city(sc, (0.0, 0.9, 0.16, 1.0), n=30, seed=6)
        far_city(sc, (0.84, 0.9, 1.0, 1.0), n=30, seed=7)
        cable(sc, (-0.02, 0.01), (0.6, 0.03), 0.06, n_bulbs=18, seed=2)
        cable(sc, (0.35, -0.03), (0.9, 0.02), 0.05, n_bulbs=14, seed=3)
        m1 = mast(sc, 0.968, 0.42, -0.05, 0.022, seed=2)
        m2 = mast(sc, 0.875, 0.16, -0.08, 0.014, seed=3)
        dish(sc, 0.8, 0.055, 0.04, ang=-20)
        cable(sc, (0.875, 0.0), (0.968, 0.03), 0.03, n_bulbs=4, seed=5)
        ice_web(sc, 0.92, 0.1, 0.085, 0, 360, spokes=9, rings=5, seed=52, gain=0.75, crystals=0.3,
                glow=(80, 150, 255), line=(220, 236, 255))
        spider(sc, 0.958, 0.17, 0.022, accessory="elf", hat_col=(36, 104, 222), rim=(180, 210, 255), body=(6, 10, 24), thread_to=0.0,
               thread_col=(220, 232, 255), rim_gain=0.9)
        snow(sc, 0.5, seed=62, near=False, region=(0, 0, 1, 0.12))
        snow(sc, 0.5, seed=63, near=False, region=(0.85, 0, 1, 1))
    else:
        sc.zones = [(0.03, 0.03, 0.95, 0.3), (0.03, 0.32, 0.97, 0.6), (0.03, 0.62, 0.97, 0.98)]
        prot = [(0.0, 0.045, 0.92, 0.97), (0.92, 0.36, 0.96, 0.97)]
        sc.radial(1.0, 0.0, 0.35, C(*EMERALD), gain=0.08)
        far_city(sc, (0.0, 0.975, 0.2, 1.0), n=20, seed=8)
        far_city(sc, (0.8, 0.975, 1.0, 1.0), n=20, seed=9)
        cable(sc, (-0.02, 0.0), (0.6, 0.012), 0.03, n_bulbs=16, seed=4)
        cable(sc, (0.45, -0.01), (1.02, 0.015), 0.025, n_bulbs=12, seed=7)
        mast(sc, 0.985, 0.36, -0.03, 0.01, seed=4)
        dish(sc, 0.955, 0.03, 0.022, ang=-35)
        ice_web(sc, 1.0, 0.0, 0.09, 90, 180, spokes=6, rings=5, seed=53, gain=0.75, crystals=0.3,
                glow=(80, 150, 255), line=(220, 236, 255))
        spider(sc, 0.965, 0.2, 0.016, accessory="elf", hat_col=(36, 104, 222), rim=(180, 210, 255), body=(6, 10, 24), thread_to=0.0,
               thread_col=(220, 232, 255), rim_gain=0.9)
        cable(sc, (1.0, 0.4), (0.988, 0.92), 0.0, n_bulbs=14, seed=6)
        snow(sc, 0.5, seed=64, near=False, region=(0.9, 0, 1, 0.4))
        snow(sc, 0.5, seed=65, near=False, region=(0, 0, 1, 0.05))
    # protezione leggera: il centro resta scuro e uniforme
    sc.protect(prot, darken=0.9, mix=0.8, feather=0.05, blur=25, lmax=0.06)
    sc.vignette(0.25)
    # occhi della maschera che spiano da un angolo
    ex, ey, es = {"small": (0.92, 0.7, 0.022), "medium": (0.06, 0.915, 0.025), "large": (0.06, 0.965, 0.022)}[size]
    mask_eyes(sc, ex, ey, es, rim=(150, 185, 255), glow=(120, 170, 255), gain=0.8)
    return sc


if __name__ == "__main__":
    import sys
    for s in (sys.argv[1:] or ["small", "medium", "large"]):
        render(s).finish(f"dev-{s}", grain=0.014)
