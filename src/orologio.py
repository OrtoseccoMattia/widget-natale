"""Widget 1 – Orologio: città notturna, blu notte e oro."""
import math
import random

import numpy as np
from PIL import ImageDraw

from common import (mask_eyes, C, SS, Scene, bokeh, catenary, gblur, ice_web, polyline, smoothstep, snow, spider)

SKY_TOP = C(5, 9, 26)
SKY_MID = C(9, 17, 44)
SKY_LOW = C(20, 44, 112)
GOLD = (255, 196, 110)


def sky(sc, horizon=0.75):
    sc.vgrad([(0, SKY_TOP), (horizon * 0.6, SKY_MID), (horizon, SKY_LOW), (1, C(16, 30, 72))])
    # leggera variazione: nuvole altissime appena percettibili (solo fuori dalle zone testo)
    n = sc.lowfreq_noise(3, seed=11)
    m = smoothstep(0.2, 1.0, sc.Y) * 0.035
    sc.img += (n * m)[..., None] * C(36, 80, 180)


def stars(sc, n=160, seed=5):
    rng = random.Random(seed)
    L = sc.layer()
    d = ImageDraw.Draw(L)
    for _ in range(n):
        x, y = rng.random(), rng.random() * 0.6
        if sc.in_zone(x, y, 0.02):
            continue
        r = rng.uniform(0.4, 1.1) * SS
        a = rng.randint(60, 200)
        px, py = sc.P(x, y)
        d.ellipse((px - r, py - r, px + r, py + r), fill=(230, 236, 255, a))
    sc.add(L, blur=0.4 * SS)


def moon(sc, cx, cy, r):
    """luna piena: disco con mari, oscuramento al bordo, alone dorato"""
    R = sc.u(r)
    dx = sc.X * sc.W - cx * sc.W
    dy = sc.Y * sc.H - cy * sc.H
    d = np.sqrt(dx * dx + dy * dy)
    # alone
    for rad, g, col in ((R * 1.15, 0.30, C(225, 235, 255)), (R * 2.2, 0.10, C(170, 200, 255)), (R * 5, 0.06, C(36, 104, 222))):
        sc.img += (np.exp(-(d / rad) ** 2) * g)[..., None] * col
    disk = smoothstep(R + SS * 0.8, R - SS * 0.8, d)
    nr = np.clip(d / R, 0, 1)
    limb = 0.72 + 0.28 * np.sqrt(np.clip(1 - nr * nr, 0, 1))
    n1 = sc.lowfreq_noise(sc.unit / R * 0.9, seed=7, octaves=2)
    n2 = sc.lowfreq_noise(sc.unit / R * 4, seed=8, octaves=3)
    n3 = sc.lowfreq_noise(sc.unit / R * 14, seed=9, octaves=2)
    maria = smoothstep(0.0, 1.4, n1) * 0.30 + n2 * 0.05 + smoothstep(1.6, 2.6, n3) * 0.08
    tex = np.clip(limb - maria, 0, 1.2)
    col = C(236, 241, 252)
    sc.img = sc.img * (1 - disk[..., None]) + (tex * disk)[..., None] * col * 1.02 + sc.img * 0 * disk[..., None]


def city_layer(sc, tops, seed, body, win_density, win_px, haze_col, haze, snow_a=200, antennas=0.25,
               chimneys=0.25, minw=0.05, maxw=0.12, bottom=1.02, win_bright=1.0, collect=None):
    """tops(x)->(lo,hi) intervallo dell'altezza relativa dei tetti in funzione di x."""
    rng = random.Random(seed)
    Lb, Lw, Ls = sc.layer(), sc.layer(), sc.layer()
    db, dw, ds = ImageDraw.Draw(Lb), ImageDraw.Draw(Lw), ImageDraw.Draw(Ls)
    reds, smokes, roofs = [], [], []
    bodyc = tuple(int(v * 255) for v in body) + (255,)
    x = -0.03
    while x < 1.03:
        w = sc.u(rng.uniform(minw, maxw)) / sc.W
        lo, hi = tops(x + w / 2)
        top = rng.uniform(lo, hi)
        x0, x1 = x * sc.W, (x + w) * sc.W
        yt, yb = top * sc.H, bottom * sc.H
        blocks = [(x0, yt, x1, yb)]
        if rng.random() < 0.45 and w > 0.04:
            inset = (x1 - x0) * rng.uniform(0.15, 0.3)
            h2 = sc.u(rng.uniform(0.03, 0.09))
            blocks.append((x0 + inset, yt - h2, x1 - inset, yt))
            if rng.random() < 0.4:
                inset2 = inset + (x1 - x0) * 0.12
                blocks.append((x0 + inset2, yt - h2 - sc.u(0.03), x1 - inset2, yt - h2))
        for (a, b, c, e) in blocks:
            db.rectangle((a, b, c, e), fill=bodyc)
            lit = tuple(min(255, int(v * 255 * 1.55 + 8)) for v in body) + (255,)
            db.rectangle((c - max(SS, (c - a) * 0.06), b, c, e), fill=lit)
        # finestre
        cw, ch = win_px[0] * SS, win_px[1] * SS
        gx, gy = cw * 2.1, ch * 1.9
        for (a, b, c, e) in blocks:
            rows_off = rng.random() < 0.12
            bdens = win_density * rng.uniform(0.4, 1.5)
            yy = b + gy * 0.9
            while yy + ch < min(e, sc.H):
                row_on = rng.random() > 0.25
                xx = a + gx * 0.6
                while xx + cw < c - gx * 0.3:
                    if row_on and not rows_off and rng.random() < bdens:
                        warm = rng.random()
                        if warm < 0.78:
                            col = (int(rng.uniform(225, 245)), int(rng.uniform(232, 245)), 255)
                        elif warm < 0.93:
                            col = (120, 170, 255)
                        else:
                            col = (240, 60, 70)
                        al = int(rng.uniform(140, 255) * win_bright)
                        dw.rectangle((xx, yy, xx + cw, yy + ch), fill=col + (min(255, al),))
                    xx += gx
                yy += gy
        # neve sui tetti e sui gradini
        for (a, b, c, e) in blocks:
            th = max(1.5 * SS, sc.u(0.006))
            pts = [(a - SS, b + SS)]
            k = 0
            n = max(3, int((c - a) / (6 * SS)))
            for i in range(n + 1):
                xx = a + (c - a) * i / n
                pts.append((xx, b - th * rng.uniform(0.6, 1.3)))
            pts.append((c + SS, b + SS))
            for i in range(n, -1, -1):
                xx = a + (c - a) * i / n
                pts.append((xx, b + th * rng.uniform(0.2, 0.9)))
            ds.polygon(pts, fill=(228, 236, 250, snow_a))
        roofs.append((x0, x1, blocks[-1][1], blocks[0][1]))
        top_block = blocks[-1]
        if rng.random() < antennas:
            ax = rng.uniform(top_block[0] + 2 * SS, top_block[2] - 2 * SS)
            ah = sc.u(rng.uniform(0.03, 0.08))
            db.line((ax, top_block[1], ax, top_block[1] - ah), fill=bodyc, width=max(1, int(SS * 1.2)))
            db.polygon([(ax - SS * 1.5, top_block[1]), (ax + SS * 1.5, top_block[1]), (ax, top_block[1] - ah * 0.45)], fill=bodyc)
            reds.append((ax, top_block[1] - ah))
        if rng.random() < chimneys:
            cx = rng.uniform(x0 + (x1 - x0) * 0.1, x1 - (x1 - x0) * 0.3)
            cwid = sc.u(0.012)
            chh = sc.u(0.022)
            db.rectangle((cx, blocks[0][1] - chh, cx + cwid, blocks[0][1]), fill=bodyc)
            ds.rectangle((cx - SS, blocks[0][1] - chh - SS * 1.5, cx + cwid + SS, blocks[0][1] - chh + SS * 0.5), fill=(228, 236, 250, snow_a))
            smokes.append((cx + cwid / 2, blocks[0][1] - chh))
        x += w + sc.u(rng.uniform(0.0, 0.012)) / sc.W
    # foschia dietro (sul livello precedente)
    sc.over(Lb)
    rgb, a = sc._prem(Lw, 0)
    sc.img += gblur(rgb, 3 * SS) * 0.6 + gblur(rgb, 12 * SS) * 0.25
    sc.img = sc.img * (1 - a) + rgb
    sc.over(Ls, blur=0.5 * SS)
    # luci rosse antenne
    R = sc.layer()
    rd = ImageDraw.Draw(R)
    for (ax, ay) in reds:
        r = 1.6 * SS
        rd.ellipse((ax - r, ay - r, ax + r, ay + r), fill=(240, 40, 52, 255))
    sc.glow(R, halos=((3, 1.0), (10, 0.6)))
    # foschia davanti a questo livello (prospettiva aerea)
    if haze > 0:
        f = haze * smoothstep(0.35, 1.0, sc.Y)
        sc.img = sc.img * (1 - f[..., None]) + haze_col * f[..., None]
    if collect is not None:
        collect.setdefault("smoke", []).extend(smokes)
        collect.setdefault("roofs", []).extend(roofs)
    return roofs


def smoke(sc, pts, seed=4, col=(110, 130, 185)):
    rng = random.Random(seed)
    L = sc.layer()
    d = ImageDraw.Draw(L)
    for (x, y) in pts:
        if sc.in_zone(x / sc.W, (y - sc.u(0.1)) / sc.H, 0.02):
            continue
        for i in range(14):
            t = i / 13
            r = sc.u(0.006 + 0.025 * t)
            px = x + sc.u(0.09) * t ** 1.4 + rng.uniform(-1, 1) * sc.u(0.006)
            py = y - sc.u(0.14) * t + rng.uniform(-1, 1) * sc.u(0.004)
            d.ellipse((px - r, py - r, px + r, py + r), fill=col + (int(115 * (1 - t) ** 1.2),))
    sc.over(L, blur=5 * SS)


def xmas_tree(sc, x, y, h, seed=9):
    """albero illuminato su un tetto: x,y px (base), h px"""
    rng = random.Random(seed)
    L = sc.layer()
    d = ImageDraw.Draw(L)
    tiers = 5
    for i in range(tiers):
        t0 = i / tiers
        w = h * (0.48 - 0.07 * i)
        yb = y - h * 0.08 - h * 0.17 * i
        yt = yb - h * 0.34
        d.polygon([(x - w, yb), (x + w, yb), (x + w * 0.1, yt), (x - w * 0.1, yt)], fill=(20, 56, 150, 255))
        d.polygon([(x - w, yb), (x - w * 0.6, yb - h * 0.04), (x + w * 0.5, yb - h * 0.03), (x + w, yb)], fill=(220, 232, 245, 150))
    d.rectangle((x - h * 0.05, y - h * 0.1, x + h * 0.05, y), fill=(10, 16, 40, 255))
    sc.over(L)
    Lt = sc.layer()
    dl = ImageDraw.Draw(Lt)
    cols = [(255, 255, 255), (240, 45, 55), (90, 150, 255), (235, 242, 255), (222, 34, 44)]
    for i in range(int(h / SS * 1.6)):
        t = rng.random()
        yy = y - h * 0.1 - t * h * 0.82
        ww = h * 0.46 * (1 - t) * rng.uniform(0.2, 0.95)
        xx = x + rng.choice([-1, 1]) * ww
        r = SS * rng.uniform(0.7, 1.2)
        dl.ellipse((xx - r, yy - r, xx + r, yy + r), fill=rng.choice(cols) + (255,))
    sc.glow(Lt, halos=((2, 0.9), (6, 0.5), (16, 0.25)))
    S = sc.layer()
    sd = ImageDraw.Draw(S)
    sy = y - h * 0.95
    r = h * 0.07
    pts = []
    for k in range(10):
        a = -math.pi / 2 + k * math.pi / 5
        rr = r if k % 2 == 0 else r * 0.45
        pts.append((x + math.cos(a) * rr, sy + math.sin(a) * rr))
    sd.polygon(pts, fill=(245, 248, 255, 255))
    sc.glow(S, halos=((3, 1.0), (10, 0.7), (30, 0.35)))


def string_lights(sc, p0, p1, sag, n=14, seed=3):
    rng = random.Random(seed)
    L = sc.layer()
    d = ImageDraw.Draw(L)
    pts = catenary(p0, p1, sag, 60)
    polyline(d, pts, (20, 22, 30, 255), SS * 0.9)
    sc.over(L)
    B = sc.layer()
    bd = ImageDraw.Draw(B)
    cols = [(255, 255, 255), (240, 45, 55), (90, 150, 255), (240, 45, 55), (235, 242, 255)]
    for i in range(1, n):
        x, y = pts[int(i / n * 60)]
        r = 1.6 * SS
        bd.ellipse((x - r, y + SS, x + r, y + SS + r * 2.2), fill=cols[i % len(cols)] + (255,))
    sc.glow(B, halos=((3, 1.0), (9, 0.6), (24, 0.25)))


def render(size):
    w, h = {"small": (486, 486), "medium": (1026, 486), "large": (1026, 1074)}[size]
    sc = Scene(w, h, seed={"small": 1, "medium": 2, "large": 3}[size])
    if size == "small":
        sc.zones = [(0, 0, 0.8, 0.5)]
        horizon, moonp, spid = 0.7, (0.95, 0.27, 0.15), (0.905, 0.25, 0.036, 0.0)
        web = (1.02, -0.02, 0.24, 92, 178)
        layers = [
            (lambda x: (0.5, 0.62), 0.04, 0.08, 0.30, (1.2, 1.6)),
            (lambda x: (0.58, 0.7), 0.05, 0.1, 0.34, (1.6, 2.2)),
            (lambda x: (0.66, 0.8), 0.07, 0.14, 0.42, (2.2, 3.0)),
            (lambda x: (0.76, 0.9), 0.09, 0.17, 0.5, (2.6, 3.6)),
        ]
        tree = (0.66, 0.11)
        lights = (0.18, 0.40)
    elif size == "medium":
        sc.zones = [(0, 0, 0.6, 0.7)]
        horizon, moonp, spid = 0.8, (0.8, 0.37, 0.235), (0.8, 0.36, 0.05, 0.0)
        web = (1.01, -0.03, 0.36, 92, 178)

        def ramp(lo_l, lo_r, span):
            return lambda x: (lo_l + (lo_r - lo_l) * smoothstep(0.45, 0.85, x), lo_l + (lo_r - lo_l) * smoothstep(0.45, 0.85, x) + span)
        layers = [
            (ramp(0.72, 0.6, 0.08), 0.03, 0.06, 0.3, (1.2, 1.6)),
            (ramp(0.76, 0.66, 0.09), 0.04, 0.08, 0.34, (1.6, 2.2)),
            (ramp(0.8, 0.72, 0.1), 0.05, 0.1, 0.42, (2.2, 3.0)),
            (ramp(0.87, 0.8, 0.08), 0.06, 0.12, 0.5, (2.6, 3.6)),
        ]
        tree = (0.66, 0.1)
        lights = (0.16, 0.36)
    else:
        sc.zones = [(0, 0, 0.8, 0.3)]
        horizon, moonp, spid = 0.7, (0.74, 0.47, 0.17), (0.835, 0.47, 0.042, 0.0)
        web = (1.01, -0.01, 0.3, 92, 178)
        layers = [
            (lambda x: (0.58, 0.66), 0.03, 0.06, 0.3, (1.2, 1.6)),
            (lambda x: (0.62, 0.72), 0.04, 0.08, 0.34, (1.6, 2.2)),
            (lambda x: (0.68, 0.8), 0.05, 0.1, 0.42, (2.2, 3.0)),
            (lambda x: (0.76, 0.88), 0.06, 0.12, 0.5, (2.6, 3.6)),
        ]
        tree = (0.66, 0.085)
        lights = (0.14, 0.34)
    sky(sc, horizon)
    stars(sc)
    moon(sc, *moonp)
    # livelli di città: dal più lontano (chiaro, nebbioso) al più vicino (scuro)
    bodies = [C(26, 52, 125), C(17, 37, 96), C(10, 21, 58), C(5, 10, 28)]
    hazes = [0.28, 0.22, 0.16, 0.06]
    haze_col = C(28, 60, 145)
    coll = {}
    roofs_by_layer = []
    for i, (tops, mn, mx, dens, win) in enumerate(layers):
        roofs = city_layer(sc, tops, seed=40 + i, body=bodies[i], win_density=dens, win_px=win,
                           haze_col=haze_col, haze=hazes[i], minw=mn, maxw=mx,
                           win_bright=0.55 + 0.15 * i, antennas=0.3 if i < 3 else 0.2,
                           chimneys=0.15 if i < 2 else 0.35, collect=coll if i >= 2 else None, snow_a=120 + 40 * i)
        roofs_by_layer.append(roofs)
        if i == 1:
            # foschia luminosa tra i piani
            band = np.exp(-((sc.Y - (horizon + 0.04)) / 0.08) ** 2) * 0.18
            sc.img += band[..., None] * C(50, 95, 200)
    smoke(sc, coll.get("smoke", []))
    # albero di Natale sul tetto del livello vicino più vicino alla x desiderata
    near = roofs_by_layer[3]
    tx = tree[0] * sc.W
    r = min(near, key=lambda r: abs((r[0] + r[1]) / 2 - tx) + (0 if r[1] - r[0] > sc.u(0.06) else 1e5))
    xmas_tree(sc, (r[0] + r[1]) / 2, r[3] - SS, sc.u(tree[1]))
    # lucine tra due palazzi del livello 2
    mid = roofs_by_layer[2]
    lx = lights[0] * sc.W
    cand = [i for i in range(len(mid) - 1) if mid[i][1] > lx]
    if cand:
        i = cand[0]
        a, b = mid[i], mid[i + 1]
        y0 = max(a[3], b[3]) + sc.u(0.03)
        string_lights(sc, (a[0] + (a[1] - a[0]) * 0.7, y0), (b[0] + (b[1] - b[0]) * 0.4, y0 + sc.u(0.01)), sc.u(0.035))
    # bagliore caldo delle strade
    sc.img += (smoothstep(0.82, 1.05, sc.Y) * 0.08)[..., None] * C(222, 34, 44)
    # nebbia bassa davanti
    f = smoothstep(0.88, 1.0, sc.Y) * 0.25
    sc.img = sc.img * (1 - f[..., None]) + C(16, 30, 72) * f[..., None]
    ice_web(sc, web[0], web[1], web[2], web[3], web[4], spokes=7, rings=7, seed=12, crystals=0.22, drops=0.3,
            line=(220, 238, 255), glow=(80, 150, 255), gain=0.9)
    spider(sc, spid[0], spid[1], spid[2], accessory="santa", rim=(225, 235, 255), body=(8, 12, 30),
           thread_to=0.0, thread_col=(240, 244, 255), rim_gain=1.2)
    snow(sc, 1.0, seed=21)
    sc.vignette(0.3)
    sc.protect(darken=0.88, mix=0.6, feather=0.1, blur=18, lmax=0.14)
    # occhi della maschera che spiano dal buio, tra i palazzi in basso
    ex, ey, es = {"small": (0.15, 0.87, 0.055), "medium": (0.2, 0.89, 0.04), "large": (0.15, 0.9, 0.05)}[size]
    d2 = ((sc.X - ex) * sc.W) ** 2 + ((sc.Y - ey) * sc.H * 1.6) ** 2
    sc.img *= (1 - 0.8 * np.exp(-d2 / (sc.u(es) * 2.6) ** 2))[..., None]
    mask_eyes(sc, ex, ey, es, rim=(170, 200, 255), glow=(150, 190, 255))
    return sc


if __name__ == "__main__":
    import sys
    for s in (sys.argv[1:] or ["small", "medium", "large"]):
        render(s).finish(f"orologio-{s}")
