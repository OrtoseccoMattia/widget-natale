"""Widget 4 – Musica Last.fm: davanzale innevato, giradischi, viola profondo e magenta."""
import math
import random

import numpy as np
from PIL import ImageDraw, ImageFont

from common import mask_eyes, C, SS, Scene, bokeh, gblur, ice_web, polyline, smoothstep, snow, spider, star_crystal

MAGENTA = (232, 40, 52)  # rosso della palette comune
VIOLET = (120, 50, 200)
FONT = "C:/Windows/Fonts/seguisym.ttf"


def base(sc):
    sc.vgrad([(0, C(6, 12, 32)), (0.6, C(8, 15, 40)), (1, C(14, 26, 64))])
    n = sc.lowfreq_noise(2, seed=5)
    sc.img *= (1 + n * 0.05)[..., None]


def window_lights(sc, region, n=14, seed=1):
    rng = random.Random(seed)
    x0, y0, x1, y1 = region
    pts = []
    for _ in range(n):
        col = rng.choice([(222, 34, 44), (240, 70, 80), (36, 104, 222), (220, 230, 255)])
        pts.append((rng.uniform(x0, x1), rng.uniform(y0, y1), rng.uniform(0.02, 0.06), col, rng.randint(90, 170)))
    bokeh(sc, pts, blur=7)


def sill(sc, y, x0=0.0, x1=1.0):
    """davanzale innevato: superficie di neve con bordo irregolare e fronte scuro"""
    rng = random.Random(int(y * 1000))
    L = sc.layer()
    d = ImageDraw.Draw(L)
    Y = y * sc.H
    pts = [(x0 * sc.W, sc.H + 10)]
    n = 40
    for i in range(n + 1):
        x = (x0 + (x1 - x0) * i / n) * sc.W
        pts.append((x, Y - sc.u(0.008) * (math.sin(i * 0.9) * 0.5 + rng.uniform(-0.6, 1.0))))
    pts.append((x1 * sc.W, sc.H + 10))
    d.polygon(pts, fill=(215, 225, 245, 255))
    rgb, a = sc._prem(L, 0.6 * SS)
    # luce magenta dall'alto sulla neve, ombra viola verso il basso
    shade = (1 - smoothstep(y, y + 0.08, sc.Y) * 0.55)[..., None]
    tint = C(228, 236, 255) * 0.95
    sc.img = sc.img * (1 - a) + rgb * shade * tint / np.maximum(C(215, 225, 245), 1e-3) * a * 0 + a * shade * tint * 0.55
    # brillantini nella neve
    S = sc.layer()
    sd = ImageDraw.Draw(S)
    for _ in range(int(200 * (x1 - x0))):
        x = rng.uniform(x0, x1) * sc.W
        yy = Y + rng.uniform(0, 0.05) * sc.H
        r = rng.uniform(0.4, 1.0) * SS
        sd.ellipse((x - r, yy - r, x + r, yy + r), fill=(255, 240, 255, rng.randint(90, 220)))
    sc.add(S, blur=0.3 * SS, gain=0.8)


def turntable(sc, cx, cy, a, ratio=0.42):
    """giradischi visto dall'alto in prospettiva: plinth in legno, piatto, vinile, braccio"""
    A = sc.u(a)
    X, Y = sc.P(cx, cy)
    # plinth
    L = sc.layer()
    d = ImageDraw.Draw(L)
    pw, ph = A * 1.35, A * ratio * 1.45
    d.rounded_rectangle((X - pw, Y - ph, X + pw * 1.05, Y + ph), radius=A * 0.08, fill=(255, 255, 255, 255))
    rgb, al = sc._prem(L, 0)
    grain = sc.lowfreq_noise(25, seed=3, octaves=2)
    gy = np.sin((sc.Y * sc.H - Y) / (SS * 3.0) + grain * 0.6) * 0.5 + 0.5
    wood = C(26, 44, 100) * (0.85 + 0.15 * gy)[..., None]
    wood = wood * (0.7 + 0.5 * smoothstep(sc.Y.max(), cy - 0.2, sc.Y))[..., None]
    sc.img = sc.img * (1 - al) + wood * al
    # bordo del plinth (riflesso magenta)
    E = sc.layer()
    ImageDraw.Draw(E).rounded_rectangle((X - pw, Y - ph, X + pw * 1.05, Y + ph), radius=A * 0.08, outline=(240, 60, 70, 160), width=int(SS * 1.5))
    sc.over(E, blur=0.6 * SS)
    # vinile
    u = (sc.X * sc.W - X) / A
    v = (sc.Y * sc.H - Y) / (A * ratio)
    r = np.sqrt(u * u + v * v)
    th = np.arctan2(v, u)
    disk = smoothstep(1.0 + 1.5 / A * SS, 1.0 - 1.5 / A * SS, r)
    grooves = 0.5 + 0.5 * np.sin(r * 260)
    vin = C(14, 11, 18) * (0.85 + 0.15 * grooves)[..., None]
    sheen = (np.exp(-((np.mod(th - 0.6, math.pi) - math.pi / 2) / 0.22) ** 2)) * smoothstep(0.35, 0.5, r)
    vin = vin + (sheen * (0.55 + 0.45 * grooves))[..., None] * C(150, 185, 245) * 0.45
    label = smoothstep(0.34, 0.33, r)
    lab = C(222, 34, 44) * (0.85 + 0.15 * smoothstep(0.1, 0.33, r))[..., None]
    lab = lab * (1 - (np.abs(r - 0.24) < 0.008)[..., None] * 0.4)
    spindle = smoothstep(0.035, 0.025, r)
    col = vin * (1 - label[..., None]) + lab * label[..., None]
    col = col * (1 - spindle[..., None]) + C(220, 220, 230) * spindle[..., None]
    sc.img = sc.img * (1 - disk[..., None]) + col * disk[..., None]
    # bordo luminoso del disco
    rim = np.exp(-((r - 1.0) / (2.0 * SS / A)) ** 2)
    sc.img += (rim * 0.35)[..., None] * C(240, 60, 70)
    # braccio
    T = sc.layer()
    td = ImageDraw.Draw(T)
    px, py = X + A * 1.2, Y - A * ratio * 1.05
    td.ellipse((px - A * 0.1, py - A * 0.1, px + A * 0.1, py + A * 0.1), fill=(180, 180, 195, 255))
    ex, ey = X + A * 0.55, Y + A * ratio * 0.1
    td.line((px, py, px - A * 0.15, py + A * ratio * 0.9, ex, ey), fill=(205, 205, 215, 255), width=int(max(2, A * 0.035)), joint="curve")
    td.rectangle((ex - A * 0.06, ey - A * 0.03, ex + A * 0.04, ey + A * 0.04), fill=(160, 160, 175, 255))
    sc.over(T)
    return X, Y, A


def sound_wave(sc, p0, p1, amp, waves=4, n=160, phase=0.0, width=1.2, seed=1, end_web=True, web_r=0.06):
    """onda luminosa magenta che sfuma in filo di ghiaccio"""
    rng = random.Random(seed)
    L = sc.layer()
    d = ImageDraw.Draw(L)
    (x0, y0), (x1, y1) = sc.P(*p0), sc.P(*p1)
    dx, dy = x1 - x0, y1 - y0
    Lg = math.hypot(dx, dy)
    nx, ny = -dy / Lg, dx / Lg
    pts = []
    for i in range(n + 1):
        t = i / n
        env = math.sin(math.pi * min(1, t * 1.4)) * (1 - t * 0.6)
        off = math.sin(t * waves * math.tau + phase) * sc.u(amp) * env
        pts.append((x0 + dx * t + nx * off, y0 + dy * t + ny * off))
    for i in range(n):
        t = i / n
        c0, c1 = np.array(MAGENTA), np.array((215, 238, 255))
        k = smoothstep(0.35, 0.85, np.float32(t))
        col = tuple(int(v) for v in c0 * (1 - k) + c1 * k)
        polyline(d, pts[i:i + 2], col + (230,), width * SS)
    sc.glow(L, halos=((3, 0.9), (10, 0.5), (28, 0.25)))
    # cristalli lungo la parte ghiacciata
    S = sc.layer()
    sd = ImageDraw.Draw(S)
    for i in range(int(n * 0.6), n, 18):
        x, y = pts[i]
        star_crystal(sd, x, y, sc.u(rng.uniform(0.006, 0.012)), (235, 248, 255, 240), rot=rng.random(), width=SS * 0.7)
    sc.glow(S, halos=((3, 0.6), (8, 0.3)))
    return pts[-1]


def frost_note(sc, x, y, size, glyph="♪", rot=0, seed=1):
    font = ImageFont.truetype(FONT, int(sc.u(size)))
    L = sc.layer()
    d = ImageDraw.Draw(L)
    X, Y = sc.P(x, y)
    d.text((X, Y), glyph, font=font, fill=(240, 246, 255, 255), anchor="mm")
    if rot:
        L = L.rotate(rot, center=(X, Y), resample=3)
    rgb, a = sc._prem(L, 0)
    # brina: rumore fine che rende la superficie granulosa
    rng = np.random.default_rng(seed)
    fr = gblur(rng.random((sc.H, sc.W)).astype(np.float32), 0.7 * SS)
    fr = 0.8 + 0.45 * (fr - fr.min()) / (fr.max() - fr.min() + 1e-6)
    sc.img += gblur(a, 6 * SS) * C(60, 120, 240) * 0.8 + gblur(a, 2 * SS) * C(210, 225, 255) * 0.4
    sc.img = sc.img * (1 - a * 0.85) + rgb * fr[..., None] * 0.85
    S = sc.layer()
    sd = ImageDraw.Draw(S)
    r = random.Random(seed)
    for _ in range(5):
        star_crystal(sd, X + r.uniform(-0.3, 0.3) * sc.u(size), Y + r.uniform(-0.35, 0.3) * sc.u(size),
                     sc.u(size) * r.uniform(0.05, 0.1), (240, 250, 255, 220), rot=r.random(), width=SS * 0.6)
    sc.glow(S, halos=((3, 0.6),))


def waves(sc, p0, p1, amp, waves=5, seed=1):
    for k, (ph, a, wdt) in enumerate(((0.0, 1.0, 1.6), (1.3, 0.7, 1.1), (2.6, 0.45, 0.9))):
        sound_wave(sc, p0, p1, amp * a, waves=waves + k, phase=ph, width=wdt, seed=seed + k)


def render(size):
    w, h = {"small": (486, 486), "medium": (1026, 486), "large": (1026, 1074)}[size]
    sc = Scene(w, h, seed={"small": 31, "medium": 32, "large": 33}[size])
    base(sc)
    if size == "small":
        sc.zones = [(0, 0, 1, 0.85)]
        prot = [(0, 0, 0.74, 0.86), (0.74, 0.36, 1, 0.84)]
        window_lights(sc, (0.75, -0.05, 1.05, 0.25), n=8)
        sc.radial(1.0, 0.0, 0.45, C(222, 34, 44), gain=0.10)
        sill(sc, 0.93)
        X, Y, A = turntable(sc, 0.9, 1.0, 0.14, ratio=0.5)
        waves(sc, (0.68, 0.955), (0.02, 0.935), 0.028, waves=4, seed=2)
        ice_web(sc, 1.0, 0.0, 0.17, 90, 180, spokes=6, rings=5, seed=71, gain=0.8, glow=(80, 150, 255))
        frost_note(sc, 0.77, 0.2, 0.12, "♫", rot=12, seed=3)
        spider(sc, 0.905, 0.2, 0.032, accessory="headphones", hat_col=(36, 104, 222), rim=(225, 235, 255), body=(8, 11, 26), thread_to=0.0,
               thread_col=(240, 244, 255))
        snow(sc, 0.8, seed=81, near=True)
    elif size == "medium":
        sc.zones = [(0, 0.06, 0.9, 0.94), (0.42, 0.1, 1.0, 0.85)]
        prot = [(0.0, 0.1, 0.86, 0.86)]
        window_lights(sc, (-0.05, -0.1, 0.25, 0.12), n=10, seed=2)
        window_lights(sc, (0.8, -0.1, 1.05, 0.15), n=8, seed=3)
        sc.radial(1.0, 0.0, 0.5, C(222, 34, 44), gain=0.09)
        sc.radial(0.0, 0.0, 0.4, C(36, 104, 222), gain=0.06)
        sill(sc, 0.95)
        X, Y, A = turntable(sc, 0.93, 0.975, 0.15, ratio=0.5)
        waves(sc, (0.78, 0.96), (0.12, 0.965), 0.03, waves=6, seed=3)
        ice_web(sc, 0.0, 1.0, 0.16, 270, 360, spokes=6, rings=5, seed=72, gain=0.8, glow=(80, 150, 255))
        ice_web(sc, 1.0, 0.0, 0.2, 90, 180, spokes=6, rings=5, seed=73, gain=0.8, glow=(80, 150, 255))
        frost_note(sc, 0.55, 0.055, 0.09, "♪", rot=-10, seed=4)
        frost_note(sc, 0.8, 0.06, 0.1, "♫", rot=10, seed=5)
        spider(sc, 0.95, 0.25, 0.03, accessory="headphones", hat_col=(36, 104, 222), rim=(225, 235, 255), body=(8, 11, 26), thread_to=0.0,
               thread_col=(240, 244, 255))
        snow(sc, 0.8, seed=82, near=True)
    else:
        sc.zones = [(0, 0, 0.8, 0.28), (0, 0.3, 0.94, 0.8), (0, 0.8, 0.78, 0.98)]
        prot = [(0, 0, 0.76, 0.29), (0, 0.31, 0.92, 0.79), (0, 0.81, 0.74, 0.97)]
        window_lights(sc, (0.86, -0.05, 1.05, 0.12), n=8, seed=4)
        sc.radial(1.0, 0.0, 0.45, C(222, 34, 44), gain=0.10)
        sc.radial(1.0, 1.0, 0.4, C(222, 34, 44), gain=0.08)
        sill(sc, 0.965)
        X, Y, A = turntable(sc, 0.93, 0.955, 0.125, ratio=0.45)
        waves(sc, (0.972, 0.86), (0.972, 0.4), 0.014, waves=5, seed=4)
        ice_web(sc, 1.0, 0.0, 0.17, 90, 180, spokes=7, rings=6, seed=74, gain=0.8, glow=(80, 150, 255))
        frost_note(sc, 0.035, 0.84, 0.06, "♪", rot=-8, seed=6)
        frost_note(sc, 0.73, 0.06, 0.06, "♫", rot=8, seed=7)
        spider(sc, 0.88, 0.16, 0.03, accessory="headphones", hat_col=(36, 104, 222), rim=(225, 235, 255), body=(8, 11, 26), thread_to=0.0,
               thread_col=(240, 244, 255))
        snow(sc, 0.8, seed=83, near=True)
    sc.protect(prot, darken=0.88, mix=0.75, feather=0.05, blur=25, lmax=0.09)
    sc.vignette(0.25)
    # occhi della maschera che spiano da un angolo
    ex, ey, es = {"small": (0.66, 0.08, 0.03), "medium": (0.68, 0.06, 0.022), "large": (0.955, 0.33, 0.02)}[size]
    mask_eyes(sc, ex, ey, es, rim=(170, 200, 255), glow=(150, 190, 255), gain=0.8)
    return sc


if __name__ == "__main__":
    import sys
    for s in (sys.argv[1:] or ["small", "medium", "large"]):
        render(s).finish(f"musica-{s}", grain=0.015)
