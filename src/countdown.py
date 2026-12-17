"""Widget 2 – Conto alla rovescia: tavola di fumetto, rosso e blu."""
import math
import random

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

from common import mask_eyes, C, SS, Scene, gblur, ice_web, smoothstep, snow, spider

PAPER = C(244, 237, 222)
RED = (C(222, 34, 44), C(150, 14, 26))
BLUE = (C(36, 104, 222), C(18, 52, 140))
NAVY = (C(16, 30, 72), C(8, 15, 40))


def poly_mask(sc, poly):
    m = Image.new("L", (sc.W, sc.H), 0)
    ImageDraw.Draw(m).polygon([sc.P(x, y) for x, y in poly], fill=255)
    return np.asarray(m).astype(np.float32) / 255


def halftone(sc, strength, cell=7.0, angle=15, max_r=0.62):
    """campo 0..1 di puntini (1=puntino) con raggio proporzionale a strength"""
    s = cell * SS
    a = math.radians(angle)
    x = sc.X * sc.W
    y = sc.Y * sc.H
    u = (x * math.cos(a) + y * math.sin(a)) / s
    v = (-x * math.sin(a) + y * math.cos(a)) / s
    du, dv = u - np.round(u), v - np.round(v)
    d = np.sqrt(du * du + dv * dv) * s
    r = strength * s * max_r
    return smoothstep(r + 0.8 * SS, r - 0.8 * SS, d) * (strength > 0.02)


def kinetic(sc, cx, cy, r0, n=70, seed=1, col=(255, 255, 255), alpha=(25, 70)):
    rng = random.Random(seed)
    L = sc.layer()
    d = ImageDraw.Draw(L)
    X, Y = sc.P(cx, cy)
    for i in range(n):
        a = rng.uniform(0, math.tau)
        w = rng.uniform(0.004, 0.012)
        r1 = sc.u(r0 * rng.uniform(1.0, 1.35))
        r2 = sc.u(3)
        p1 = (X + math.cos(a) * r1, Y + math.sin(a) * r1)
        pa = (X + math.cos(a - w) * r2, Y + math.sin(a - w) * r2)
        pb = (X + math.cos(a + w) * r2, Y + math.sin(a + w) * r2)
        d.polygon([p1, pa, pb], fill=col + (rng.randint(*alpha),))
    return L


def paper(sc):
    sc.img[:] = PAPER
    n1 = sc.lowfreq_noise(2.5, seed=3)
    rng = np.random.default_rng(2)
    fib = gblur(rng.normal(0, 1, (sc.H, sc.W)).astype(np.float32), 0.8 * SS)
    fib = fib / (fib.std() + 1e-6)
    sc.img *= (1 + n1 * 0.025 + fib * 0.02)[..., None]


def render(size):
    w, h = {"small": (486, 486), "medium": (1026, 486), "large": (1026, 1074)}[size]
    sc = Scene(w, h, seed={"small": 11, "medium": 12, "large": 13}[size])
    g = 0.022  # gutter
    if size == "small":
        panels = [
            ("red", [(0.03, 0.03), (0.64, 0.03), (0.632, 0.602), (0.03, 0.618)], (0.3, 0.3)),
            ("blue", [(0.67, 0.03), (0.97, 0.03), (0.97, 0.585), (0.662, 0.6)], (0.82, 0.3)),
            ("navy", [(0.03, 0.648), (0.97, 0.615), (0.97, 0.97), (0.03, 0.97)], (0.5, 0.8)),
        ]
        sc.zones = [(0, 0, 0.6, 0.58), (0, 0.66, 1, 1)]
        clean = [(0.06, 0.06, 0.6, 0.58), (0.06, 0.67, 0.94, 0.95)]
        spid = (0.815, 0.3, 0.045)
        webs = [(0.97, 0.03, 0.17, 90, 180, 31), (0.97, 0.97, 0.1, 180, 270, 33)]
    elif size == "medium":
        panels = [
            ("red", [(0.015, 0.03), (0.492, 0.03), (0.478, 0.97), (0.015, 0.97)], (0.25, 0.5)),
            ("blue", [(0.507, 0.03), (0.985, 0.03), (0.985, 0.565), (0.505, 0.595)], (0.75, 0.3)),
            ("navy", [(0.504, 0.64), (0.985, 0.61), (0.985, 0.97), (0.494, 0.97)], (0.75, 0.8)),
        ]
        sc.zones = [(0.06, 0.12, 0.43, 0.88), (0.55, 0.35, 0.95, 0.95)]
        clean = sc.zones
        spid = (0.905, 0.21, 0.04)
        webs = [(0.015, 0.03, 0.2, 0, 90, 34), (0.015, 0.97, 0.18, 270, 360, 35), (0.985, 0.97, 0.12, 180, 270, 36)]
    else:
        panels = [
            ("red", [(0.02, 0.02), (0.5, 0.02), (0.49, 0.52), (0.02, 0.52)], (0.26, 0.27)),
            ("blue", [(0.518, 0.02), (0.98, 0.02), (0.98, 0.505), (0.508, 0.52)], (0.75, 0.27)),
            ("navy", [(0.02, 0.548), (0.98, 0.533), (0.98, 0.98), (0.02, 0.98)], (0.5, 0.76)),
        ]
        sc.zones = [(0.07, 0.07, 0.45, 0.47), (0.54, 0.22, 0.8, 0.48), (0.1, 0.59, 0.9, 0.96)]
        clean = sc.zones
        spid = (0.875, 0.14, 0.034)
        webs = [(0.02, 0.02, 0.15, 0, 90, 37), (0.02, 0.98, 0.15, 270, 360, 38), (0.98, 0.98, 0.15, 180, 270, 39), (0.98, 0.533, 0.12, 90, 180, 40)]
    paper(sc)
    zm = sc.zone_mask(clean, feather=0.1)
    cols = {"red": RED, "blue": BLUE, "navy": NAVY}
    ink_noise = sc.lowfreq_noise(6, seed=9)
    for kind, poly, center in panels:
        m = poly_mask(sc, poly)
        ca, cb = cols[kind]
        # gradiente diagonale verso il centro della scena
        t = np.clip((sc.X - min(p[0] for p in poly)) * 0.6 + (sc.Y - min(p[1] for p in poly)) * 0.9, 0, 1)
        t = smoothstep(0, 1, t)[..., None]
        fill = ca * (1 - t) + cb * t
        # luce morbida al centro del pannello (dove andrà il testo): tinta unita più viva
        dc = np.sqrt((sc.X - center[0]) ** 2 + ((sc.Y - center[1]) * sc.H / sc.W) ** 2)
        fill = fill * (1 + 0.12 * np.exp(-(dc / 0.25) ** 2))[..., None]
        fill *= (1 + ink_noise * 0.03)[..., None]
        # retino: forte vicino ai bordi del pannello, nullo nelle zone testo
        dist = distance_transform_edt(m > 0.5) / (sc.unit * 0.18)
        edge = 1 - smoothstep(0.0, 1.0, dist)
        strength = edge * (1 - zm * 0.85) * 0.9
        dots = halftone(sc, strength, cell=6.5 if size == "small" else 7.5, angle=15 if kind != "red" else 45)
        dot_col = cb * 0.55 if kind != "navy" else C(40, 70, 140)
        fill = fill * (1 - dots[..., None] * 0.8) + dot_col * dots[..., None] * 0.8
        sc.img = sc.img * (1 - m[..., None]) + fill * m[..., None]
        # linee cinetiche leggere, solo fuori dal centro
        if kind in ("red", "blue"):
            K = kinetic(sc, center[0], center[1], 0.22 if size == "small" else 0.3, n=80, seed=len(poly) * 7 + ord(kind[0]),
                        col=(255, 235, 225) if kind == "red" else (200, 225, 255))
            rgb, a = sc._prem(K, 0)
            km = (m * (1 - zm * 0.9))[..., None]
            sc.img += rgb * km * 0.5
        # bordo d'inchiostro
        B = sc.layer()
        ImageDraw.Draw(B).line([sc.P(x, y) for x, y in poly + [poly[0]]], fill=(14, 12, 18, 255), width=int(3.2 * SS), joint="curve")
        sc.over(B, blur=0.3 * SS)
    # ragnatele ghiacciate negli angoli
    for (x, y, r, a0, a1, sd) in webs:
        ice_web(sc, x, y, r, a0, a1, spokes=6, rings=5, seed=sd, crystals=0.35, drops=0.3, line=(240, 250, 255),
                glow=(140, 200, 255), gain=0.55, width=1.0)
    # ragnetto con sciarpa a righe appeso dall'alto
    spider(sc, spid[0], spid[1], spid[2], accessory="scarf", rim=(245, 248, 255), body=(14, 16, 28), thread_to=0.03,
           thread_col=(250, 250, 255), rim_gain=0.9)
    snow(sc, 0.7, seed=44, near=True)
    # stampa: grana della carta su tutto (moltiplicativa)
    rng = np.random.default_rng(5)
    pg = gblur(rng.normal(0, 1, (sc.H, sc.W)).astype(np.float32), 0.6 * SS)
    sc.img *= (1 + pg / (pg.std() + 1e-6) * 0.025)[..., None]
    # occhi della maschera nel pannello blu
    ex, ey, es = {"small": (0.82, 0.5, 0.04), "medium": (0.68, 0.17, 0.045), "large": (0.9, 0.38, 0.035)}[size]
    mask_eyes(sc, ex, ey, es, use_rim=False, glow=(200, 225, 255), gain=0.6)
    return sc


if __name__ == "__main__":
    import sys
    for s in (sys.argv[1:] or ["small", "medium", "large"]):
        render(s).finish(f"countdown-{s}", grain=0.012)
