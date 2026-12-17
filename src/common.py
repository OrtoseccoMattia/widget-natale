"""Libreria comune per gli sfondi dei widget natalizi.

Tutto viene disegnato a 2x (SS) in float e ridotto alla fine con LANCZOS.
Coordinate "relative" = frazione di larghezza/altezza del canvas.
"""
import math
import os
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import gaussian_filter

SS = 2
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SIZES = {"small": (486, 486), "medium": (1026, 486), "large": (1026, 1074)}


def C(*rgb):
    """Colore 0-255 -> float 0-1."""
    return np.array(rgb, np.float32) / 255.0


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def gblur(a, sigma):
    if sigma <= 0:
        return a
    if a.ndim == 3:
        return gaussian_filter(a, (sigma, sigma, 0), mode="nearest")
    return gaussian_filter(a, sigma, mode="nearest")


class Scene:
    def __init__(self, w, h, seed=0):
        self.w, self.h = w, h
        self.W, self.H = w * SS, h * SS
        self.img = np.zeros((self.H, self.W, 3), np.float32)
        self.rng = random.Random(seed)
        self.nrng = np.random.default_rng(seed)
        yy, xx = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
        self.X = (xx + 0.5) / self.W
        self.Y = (yy + 0.5) / self.H
        self.zones = []          # rettangoli testo (x0,y0,x1,y1) relativi
        self.unit = min(self.W, self.H)  # unità di misura per dimensioni

    # ---- coordinate ----
    def P(self, x, y):
        return (x * self.W, y * self.H)

    def u(self, v):
        """dimensione relativa al lato corto -> px ss"""
        return v * self.unit

    def in_zone(self, x, y, pad=0.0):
        for (x0, y0, x1, y1) in self.zones:
            if x0 - pad <= x <= x1 + pad and y0 - pad <= y <= y1 + pad:
                return True
        return False

    # ---- layer ----
    def layer(self):
        return Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))

    def _prem(self, layer, blur):
        a = np.asarray(layer).astype(np.float32) / 255.0
        rgb = a[..., :3] * a[..., 3:4]
        al = a[..., 3:4]
        if blur > 0:
            rgb = gblur(rgb, blur)
            al = gblur(al, blur)
        return rgb, al

    def over(self, layer, blur=0, opacity=1.0):
        rgb, a = self._prem(layer, blur)
        self.img = self.img * (1 - a * opacity) + rgb * opacity

    def add(self, layer, blur=0, gain=1.0):
        rgb, _ = self._prem(layer, blur)
        self.img = self.img + rgb * gain

    def glow(self, layer, core=1.0, halos=((3, 0.9), (10, 0.6), (30, 0.35))):
        """layer disegnato, più aloni additivi"""
        rgb, a = self._prem(layer, 0)
        for r, g in halos:
            self.img += gblur(rgb, r * SS) * g
        if core:
            self.img = self.img * (1 - a * core) + rgb * core

    # ---- campi numpy ----
    def vgrad(self, stops):
        """stops: [(pos, color)] verticale"""
        y = self.Y[..., 0] if self.Y.ndim == 3 else self.Y
        out = np.zeros_like(self.img)
        for i in range(len(stops) - 1):
            p0, c0 = stops[i]
            p1, c1 = stops[i + 1]
            t = np.clip((y - p0) / max(p1 - p0, 1e-6), 0, 1)[..., None]
            m = ((y >= p0) & (y <= p1))[..., None] if i < len(stops) - 2 else (y >= p0)[..., None]
            if i == 0:
                m = m | (y < p0)[..., None]
            out = np.where(m, c0 * (1 - t) + c1 * t, out)
        self.img = out

    def radial(self, cx, cy, r, color, gain=1.0, power=2.0, aspect=1.0):
        d = np.sqrt(((self.X - cx) * self.W) ** 2 + ((self.Y - cy) * self.H * aspect) ** 2) / (r * self.unit)
        f = np.exp(-(d ** power))
        self.img += f[..., None] * color * gain

    def mult(self, field):
        self.img *= field[..., None] if field.ndim == 2 else field

    def lowfreq_noise(self, scale, seed=0, octaves=3):
        rng = np.random.default_rng(seed)
        acc = np.zeros((self.H, self.W), np.float32)
        amp, tot = 1.0, 0.0
        for o in range(octaves):
            s = max(2, int(self.unit / (scale * (2 ** o))))
            small = rng.random((max(2, self.H // s + 2), max(2, self.W // s + 2))).astype(np.float32)
            im = Image.fromarray(small, "F").resize((self.W, self.H), Image.BICUBIC)
            acc += np.asarray(im) * amp
            tot += amp
            amp *= 0.5
        acc /= tot
        return (acc - acc.mean()) / (acc.std() + 1e-6)

    def vignette(self, strength=0.35, cx=0.5, cy=0.5):
        d = np.sqrt(((self.X - cx) * 1.0) ** 2 + ((self.Y - cy) * self.H / self.W) ** 2)
        d = d / d.max()
        self.img *= (1 - strength * smoothstep(0.35, 1.0, d))[..., None]

    def zone_mask(self, zones=None, feather=0.12):
        """1 dentro le zone, scende a 0 fuori entro 'feather' (morbido, senza bordo visibile)."""
        zones = zones if zones is not None else self.zones
        m = np.zeros((self.H, self.W), np.float32)
        asp = self.W / self.H
        for (x0, y0, x1, y1) in zones:
            dx = np.maximum(np.maximum(x0 - self.X, self.X - x1), 0)
            dy = np.maximum(np.maximum(y0 - self.Y, self.Y - y1), 0) / asp
            d = np.sqrt(dx * dx + dy * dy)
            m = np.maximum(m, 1 - smoothstep(0, feather, d))
        return m

    def protect(self, zones=None, darken=0.85, mix=0.7, feather=0.12, blur=20, lmax=None):
        """Rende le zone testo pulite: ammorbidisce i dettagli e scurisce dolcemente."""
        zones = zones if zones is not None else self.zones
        if not zones:
            return
        m = self.zone_mask(zones, feather)[..., None]
        b = gblur(self.img, blur * SS)
        self.img = self.img * (1 - m * mix) + b * m * mix
        self.img *= 1 - m * (1 - darken)
        if lmax is not None:
            lum = (self.img * np.array([0.2126, 0.7152, 0.0722], np.float32)).sum(-1, keepdims=True)
            k = lmax / np.maximum(lum, 1e-6)
            soft = np.where(lum > lmax, k ** 0.7, 1.0)
            self.img = self.img * (1 - m) + self.img * soft * m

    # ---- uscita ----
    def finish(self, name, grain=0.018, max_kb=1000):
        img = np.clip(self.img, 0, None)
        # leggera compressione delle luci (tone map morbido)
        img = np.where(img > 0.85, 0.85 + (1 - np.exp(-(img - 0.85) * 4)) * 0.15 / 1.0, img)
        img = np.clip(img, 0, 1)
        chans = []
        for c in range(3):
            im = Image.fromarray(img[..., c].astype(np.float32), "F").resize((self.w, self.h), Image.LANCZOS)
            chans.append(np.asarray(im))
        out = np.stack(chans, -1)
        rng = np.random.default_rng(hash(name) & 0xFFFF)
        g = rng.normal(0, 1, (self.h, self.w, 1)).astype(np.float32)
        # grana più visibile nei medi, quasi nulla nei neri profondi
        lum = out.mean(-1, keepdims=True)
        out = out + g * grain * (0.35 + 0.65 * np.sqrt(np.clip(lum, 0, 1)))
        out = np.clip(out * 255 + rng.random(out.shape) - 0.5, 0, 255).astype(np.uint8)
        im = Image.fromarray(out, "RGB")
        path = os.path.join(OUT, name + ".png")
        im.save(path, optimize=True)
        if os.path.getsize(path) > max_kb * 1024:
            q = im.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG)
            q.save(path, optimize=True)
        print(f"{name}: {os.path.getsize(path) // 1024} KB")
        return path


# ------------------------------------------------------------------ disegno vettoriale

def bezier(p0, p1, p2, n=24):
    pts = []
    for i in range(n + 1):
        t = i / n
        x = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t * t * p2[0]
        y = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t * t * p2[1]
        pts.append((x, y))
    return pts


def cubic(p0, p1, p2, p3, n=32):
    pts = []
    for i in range(n + 1):
        t = i / n
        a, b, c, d = (1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t * t, t ** 3
        pts.append((a * p0[0] + b * p1[0] + c * p2[0] + d * p3[0], a * p0[1] + b * p1[1] + c * p2[1] + d * p3[1]))
    return pts


def tapered(draw, pts, w0, w1, fill):
    """polilinea con spessore variabile (estremi arrotondati)"""
    n = len(pts)
    left, right = [], []
    for i, (x, y) in enumerate(pts):
        if i == 0:
            dx, dy = pts[1][0] - x, pts[1][1] - y
        elif i == n - 1:
            dx, dy = x - pts[i - 1][0], y - pts[i - 1][1]
        else:
            dx, dy = pts[i + 1][0] - pts[i - 1][0], pts[i + 1][1] - pts[i - 1][1]
        L = math.hypot(dx, dy) or 1
        nx, ny = -dy / L, dx / L
        w = (w0 + (w1 - w0) * i / (n - 1)) / 2
        left.append((x + nx * w, y + ny * w))
        right.append((x - nx * w, y - ny * w))
    draw.polygon(left + right[::-1], fill=fill)
    for (x, y), w in ((pts[0], w0 / 2), (pts[-1], w1 / 2)):
        draw.ellipse((x - w, y - w, x + w, y + w), fill=fill)


def catenary(p0, p1, sag, n=40):
    pts = []
    for i in range(n + 1):
        t = i / n
        x = p0[0] + (p1[0] - p0[0]) * t
        y = p0[1] + (p1[1] - p0[1]) * t + sag * 4 * t * (1 - t)
        pts.append((x, y))
    return pts


def polyline(draw, pts, fill, width):
    draw.line(pts, fill=fill, width=max(1, int(round(width))), joint="curve")


def star_crystal(draw, x, y, r, fill, arms=6, rot=0.0, width=1.0):
    for k in range(arms):
        a = rot + k * math.pi * 2 / arms
        ex, ey = x + math.cos(a) * r, y + math.sin(a) * r
        draw.line((x, y, ex, ey), fill=fill, width=max(1, int(width)))
        # rametti
        for f in (0.45, 0.7):
            bx, by = x + math.cos(a) * r * f, y + math.sin(a) * r * f
            for s in (-1, 1):
                aa = a + s * 0.75
                l = r * 0.28 * (1.1 - f)
                draw.line((bx, by, bx + math.cos(aa) * l, by + math.sin(aa) * l), fill=fill, width=max(1, int(width * 0.8)))
    draw.ellipse((x - width, y - width, x + width, y + width), fill=fill)


def droplet(draw, x, y, size, fill, hi):
    """goccia di ghiaccio che pende (punta in basso)"""
    w = size * 0.55
    pts = [(x - w * 0.5, y), (x + w * 0.5, y)]
    body = cubic((x - w * 0.5, y), (x - w * 0.6, y + size * 0.55), (x - w * 0.12, y + size * 0.85), (x, y + size), 12)
    body2 = cubic((x, y + size), (x + w * 0.12, y + size * 0.85), (x + w * 0.6, y + size * 0.55), (x + w * 0.5, y), 12)
    draw.polygon(body + body2, fill=fill)
    r = max(1, size * 0.09)
    draw.ellipse((x - w * 0.22 - r, y + size * 0.3 - r, x - w * 0.22 + r, y + size * 0.3 + r * 1.6), fill=hi)


# ------------------------------------------------------------------ ragnatela ghiacciata

def ice_web(sc, cx, cy, radius, a0, a1, spokes=7, rings=6, seed=1, sag=0.22,
            line=(214, 236, 255), glow=(90, 170, 255), width=1.1, crystals=0.35, drops=0.25,
            gain=1.0, alpha=225, broken=0.12):
    """Ragnatela con centro (cx,cy) relativo, raggio in unità, angoli in gradi (0=destra, 90=giù)."""
    rng = random.Random(seed)
    L = sc.layer()
    d = ImageDraw.Draw(L)
    C0 = sc.P(cx, cy)
    R = sc.u(radius)
    angs = []
    for i in range(spokes):
        t = i / (spokes - 1) if spokes > 1 else 0
        a = a0 + (a1 - a0) * t + rng.uniform(-1, 1) * (a1 - a0) / spokes * 0.25
        angs.append(math.radians(a))
    lw = width * SS
    col = line + (alpha,)
    # raggi (leggermente curvi)
    ends = []
    for a in angs:
        Rr = R * rng.uniform(1.15, 1.45)
        ex, ey = C0[0] + math.cos(a) * Rr, C0[1] + math.sin(a) * Rr
        mx, my = (C0[0] + ex) / 2, (C0[1] + ey) / 2 + Rr * 0.03
        polyline(d, bezier(C0, (mx, my), (ex, ey), 20), col, lw)
        ends.append((ex, ey))
    # anelli
    nodes = []
    segs = []
    for k in range(rings):
        rr = R * (0.12 + 0.88 * (k + 1) / rings) ** 1.05
        pts = []
        for a in angs:
            r = rr * rng.uniform(0.9, 1.1)
            pts.append((C0[0] + math.cos(a) * r, C0[1] + math.sin(a) * r))
        nodes.extend(pts)
        for i in range(len(pts) - 1):
            if rng.random() < broken * (k / rings):
                continue
            p, q = pts[i], pts[i + 1]
            mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
            # cede verso il centro + un po' di gravità
            ctrl = (mx + (C0[0] - mx) * sag, my + (C0[1] - my) * sag + math.dist(p, q) * 0.12)
            curve = bezier(p, ctrl, q, 16)
            polyline(d, curve, col, lw * 0.85)
            segs.append(curve)
    # filo spezzato che pende
    for _ in range(2):
        if segs:
            s = rng.choice(segs)
            p = s[len(s) // 2]
            polyline(d, bezier(p, (p[0] + R * 0.04, p[1] + R * 0.15), (p[0] - R * 0.02, p[1] + R * rng.uniform(0.18, 0.3)), 12), line + (alpha // 2,), lw * 0.7)
    # gocce
    D = sc.layer()
    dd = ImageDraw.Draw(D)
    for s in segs:
        if rng.random() < drops:
            p = max(s, key=lambda t: t[1])
            droplet(dd, p[0], p[1] - lw, R * rng.uniform(0.06, 0.12), (200, 232, 255, 235), (255, 255, 255, 255))
    # cristalli a stella sui nodi
    for (x, y) in nodes:
        if rng.random() < crystals:
            star_crystal(dd, x, y, R * rng.uniform(0.04, 0.09), (235, 248, 255, 245), rot=rng.uniform(0, 1), width=SS * 0.8)
    # composizione: alone azzurro + linee
    g = C(*glow)
    rgb, a = sc._prem(L, 0)
    lum = a
    sc.img += gblur(lum, 2.5 * SS) * g * 0.9 * gain
    sc.img += gblur(lum, 9 * SS) * g * 0.7 * gain
    sc.img = sc.img * (1 - a * 0.9) + rgb * 0.9 + rgb * 0.25 * gain
    rgb2, a2 = sc._prem(D, 0)
    sc.img += gblur(a2, 4 * SS) * g * 0.8 * gain
    sc.img = sc.img * (1 - a2) + rgb2


# ------------------------------------------------------------------ neve

def snow(sc, density=1.0, seed=3, near=True, color=(240, 246, 255), avoid=True, region=None, tint_glow=None):
    """Tre piani di profondità. region=(x0,y0,x1,y1) per limitarla."""
    rng = random.Random(seed)
    x0, y0, x1, y1 = region or (0, 0, 1, 1)
    area = (x1 - x0) * (y1 - y0) * sc.W * sc.H / (1000 * 1000 * SS * SS)
    layers = [  # (quanti per area, raggio px finali, alpha, blur)
        (420, (0.5, 0.9), (70, 140), 0.3),
        (110, (1.1, 1.9), (120, 200), 0.8),
    ]
    if near:
        layers.append((9, (5, 11), (40, 85), 5))
    for count, (r0, r1), (a0, a1), bl in layers:
        L = sc.layer()
        d = ImageDraw.Draw(L)
        n = int(count * area * density)
        for _ in range(n):
            x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
            pad = 0.02 if bl < 1 else 0.06
            if avoid and sc.in_zone(x, y, pad):
                if bl >= 1 or rng.random() > 0.15:
                    continue
            r = rng.uniform(r0, r1) * SS
            a = rng.randint(a0, a1)
            px, py = sc.P(x, y)
            d.ellipse((px - r, py - r, px + r, py + r), fill=color + (a,))
        sc.over(L, blur=bl * SS)


def bokeh(sc, pts, blur=6):
    """pts: [(x,y,r_unit,(r,g,b),alpha)] dischi morbidi con bordo leggermente più chiaro"""
    L = sc.layer()
    d = ImageDraw.Draw(L)
    for x, y, r, col, a in pts:
        px, py = sc.P(x, y)
        R = sc.u(r)
        d.ellipse((px - R, py - R, px + R, py + R), fill=col + (a,))
        d.ellipse((px - R * 0.86, py - R * 0.86, px + R * 0.86, py + R * 0.86), fill=col + (int(a * 0.7),))
    sc.add(L, blur=blur * SS)


# ------------------------------------------------------------------ ragno

# punti (in unità di R) ginocchio1, ginocchio2, punta di ogni zampa del lato destro, dall'attacco
LEGS = [
    ((0.75, -0.62), (1.18, -1.55), (0.98, -2.35)),
    ((1.1, -0.42), (1.9, -1.0), (2.2, -1.62)),
    ((1.12, -0.12), (1.85, 0.5), (2.12, 1.2)),
    ((0.9, 0.08), (1.38, 1.05), (1.2, 2.05)),
]


def catmull(points, n=12):
    pts = [points[0]] + list(points) + [points[-1]]
    out = []
    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]
        for k in range(n):
            t = k / n
            t2, t3 = t * t, t * t * t
            out.append(tuple(0.5 * ((2 * p1[j]) + (-p0[j] + p2[j]) * t + (2 * p0[j] - 5 * p1[j] + 4 * p2[j] - p3[j]) * t2
                                    + (-p0[j] + 3 * p1[j] - 3 * p2[j] + p3[j]) * t3) for j in range(2)))
    out.append(points[-1])
    return out


# Sagoma "a stemma" (immagini di riferimento): coordinate in unità di R, origine al centro del torace.
# Zampe del lato destro: punti dall'attacco alla punta, con gomiti angolati e punte che si richiudono.
EMBLEM_LEGS = [
    [(0.18, -0.36), (0.95, -0.95), (1.32, -2.05), (1.12, -2.85)],   # alta, verso l'alto
    [(0.3, -0.16), (1.45, -0.62), (2.2, -1.32), (2.45, -1.78)],     # seconda, in alto di lato
    [(0.3, 0.16), (1.45, 0.6), (2.25, 1.3), (2.6, 1.95)],           # terza, in basso di lato
    [(0.18, 0.36), (0.98, 1.0), (1.42, 2.35), (1.08, 3.5)],        # bassa, verso il basso
]
EMBLEM_W = [0.36, 0.28, 0.17, 0.035]   # spessore ai punti della zampa


def spider(sc, cx, cy, size, accessory=None, rim=(210, 228, 255), body=(16, 17, 24), thread_to=0.0,
           thread_col=(220, 236, 255), light=(-0.6, -0.8), sway=0.0, hat_col=None, rim_gain=1.0, pose=0):
    """Ragno a stemma, senza occhi, appeso a un filo. cx,cy relativi (centro del torace), size = R in unità."""
    R = sc.u(size) * 0.62
    X, Y = sc.P(cx, cy)
    rw = max(1.1 * SS, R * 0.05)
    head = (X, Y - R * 0.66, R * 0.3, R * 0.32)
    if thread_to is not None:
        T = sc.layer()
        td = ImageDraw.Draw(T)
        polyline(td, [(X + sway * R, thread_to * sc.H), (X, head[1] - head[3])], thread_col + (215,), max(1, SS * 0.9))
        sc.img += gblur(sc._prem(T, 0)[1], 3 * SS) * C(*thread_col) * 0.25
        sc.over(T)
    S = sc.layer()
    E = sc.layer()
    sd, ed = ImageDraw.Draw(S), ImageDraw.Draw(E)
    bodyc = body + (255,)
    rimc = rim + (235,)

    def shape(draw, grow):
        # zampe
        for side in (1, -1):
            for pts in EMBLEM_LEGS:
                P = [(X + side * px * R, Y + py * R) for px, py in pts]
                for i in range(len(P) - 1):
                    # leggera curvatura di ogni tratto, verso l'esterno
                    (x0, y0), (x1, y1) = P[i], P[i + 1]
                    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
                    dx, dy = x1 - x0, y1 - y0
                    k = 0.08 * side * (1 if i != 1 else -1)
                    curve = bezier(P[i], (mx - dy * k, my + dx * k), P[i + 1], 10)
                    tapered(draw, curve, EMBLEM_W[i] * R + grow, EMBLEM_W[i + 1] * R + grow * 0.7, bodyc if grow == 0 else rimc)
        fill = bodyc if grow == 0 else rimc
        g = grow / 2
        # testa
        hx, hy, ha, hb = head
        draw.ellipse((hx - ha - g, hy - hb - g, hx + ha + g, hy + hb + g), fill=fill)
        # torace
        draw.ellipse((X - R * 0.48 - g, Y - R * 0.46 - g, X + R * 0.48 + g, Y + R * 0.42 + g), fill=fill)
        # addome a pugnale con piccole tacche sui fianchi
        top = Y + R * 0.18
        poly = [(X - R * 0.34, top), (X - R * 0.4, top + R * 0.55), (X - R * 0.3, top + R * 0.75),
                (X - R * 0.34, top + R * 1.05), (X - R * 0.12, top + R * 1.75), (X, top + R * 2.2),
                (X + R * 0.12, top + R * 1.75), (X + R * 0.34, top + R * 1.05), (X + R * 0.3, top + R * 0.75),
                (X + R * 0.4, top + R * 0.55), (X + R * 0.34, top)]
        if g:
            cxp = X
            cyp = top + R * 0.9
            poly = [(cxp + (px - cxp) * (1 + g / (R * 0.35)), cyp + (py - cyp) * (1 + g / (R * 1.3))) for px, py in poly]
        draw.polygon(poly, fill=fill)

    shape(ed, rw * 2)
    shape(sd, 0)
    rr, ra = sc._prem(E, 0)
    sc.img += gblur(ra, 5 * SS) * C(*rim) * 0.22 * rim_gain
    sc.img = sc.img * (1 - ra) + rr * (0.85 + 0.15 * rim_gain)
    br, ba = sc._prem(S, 0)
    sc.img = sc.img * (1 - ba) + br
    # volume: luce morbida dall'alto a sinistra su torace e addome
    lx, ly = light
    hl = np.zeros((sc.H, sc.W), np.float32)
    for (x, y, a2, b2) in ((X, Y, R * 0.4, R * 0.4), (X, Y + R * 1.0, R * 0.3, R * 0.9), head):
        dx = (sc.X * sc.W - (x + lx * a2 * 0.4)) / (a2 * 0.8)
        dy = (sc.Y * sc.H - (y + ly * b2 * 0.4)) / (b2 * 0.8)
        hl += np.exp(-(dx * dx + dy * dy) * 1.6)
    sc.img += (hl * ba[..., 0])[..., None] * C(*rim) * 0.08
    if accessory:
        # gli accessori sono tarati su una testa di raggio ~0.58 R_acc centrata in Y_acc
        ACCESSORIES[accessory](sc, head[0], head[1] + R * 0.1, R * 0.72, hat_col)


def _shade_poly(sc, draw_fn, base, light_col, shadow_col, blur=0):
    """disegna una forma piena e applica un gradiente diagonale per dare volume"""
    L = sc.layer()
    d = ImageDraw.Draw(L)
    draw_fn(d, base + (255,))
    rgb, a = sc._prem(L, blur)
    return rgb, a


def _compose(sc, L, shade=None):
    rgb, a = sc._prem(L, 0)
    if shade is not None:
        rgb = rgb * shade[..., None]
    sc.img = sc.img * (1 - a) + rgb


def _shade_field(sc, X, Y, R, lx=-0.7, ly=-0.7):
    dx = (sc.X * sc.W - X) / R
    dy = (sc.Y * sc.H - Y) / R
    t = (dx * lx + dy * ly)
    return np.clip(1.0 + 0.35 * t, 0.55, 1.35).astype(np.float32)


def santa_hat(sc, X, Y, R, col=None, tilt=1):
    red = col or (196, 22, 36)
    L = sc.layer()
    d = ImageDraw.Draw(L)
    base_y = Y - R * 0.42
    bl, br = (X - R * 0.66, base_y), (X + R * 0.66, base_y)
    tip = (X + tilt * R * 1.05, Y - R * 1.35)
    left = cubic(bl, (X - R * 0.55, Y - R * 1.2), (X + tilt * R * 0.2, Y - R * 1.75), tip, 24)
    right = cubic(tip, (X + tilt * R * 0.75, Y - R * 1.25), (X + R * 0.5, Y - R * 0.95), br, 24)
    d.polygon(left + right, fill=red + (255,))
    # pieghe
    sh = _shade_field(sc, X, Y - R * 0.9, R)
    _compose(sc, L, sh)
    F = sc.layer()
    fd = ImageDraw.Draw(F)
    fd.rounded_rectangle((X - R * 0.78, base_y - R * 0.2, X + R * 0.78, base_y + R * 0.14), radius=R * 0.17, fill=(246, 244, 240, 255))
    fd.ellipse((tip[0] - R * 0.24, tip[1] - R * 0.24, tip[0] + R * 0.24, tip[1] + R * 0.24), fill=(250, 248, 244, 255))
    _compose(sc, F, _shade_field(sc, X, Y - R * 0.8, R * 1.3))
    _fur(sc, [(X - R * 0.78, base_y - R * 0.2, X + R * 0.78, base_y + R * 0.14)], [(tip[0], tip[1], R * 0.24)], R)


def _fur(sc, rects, circles, R):
    """texture a pelo: puntini chiari/scuri dentro le forme bianche"""
    rng = random.Random(int(R * 100))
    L = sc.layer()
    d = ImageDraw.Draw(L)
    for (x0, y0, x1, y1) in rects:
        for _ in range(int((x1 - x0) * (y1 - y0) / (SS * SS * 6))):
            x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
            r = rng.uniform(0.6, 1.4) * SS
            c = rng.choice([(255, 255, 255, 160), (200, 200, 210, 120)])
            d.ellipse((x - r, y - r, x + r, y + r), fill=c)
    for (cx, cy, rr) in circles:
        for _ in range(int(rr * rr / (SS * SS * 2))):
            a, r0 = rng.uniform(0, 6.28), rr * math.sqrt(rng.random()) * 0.95
            x, y = cx + math.cos(a) * r0, cy + math.sin(a) * r0
            r = rng.uniform(0.6, 1.3) * SS
            d.ellipse((x - r, y - r, x + r, y + r), fill=rng.choice([(255, 255, 255, 160), (195, 195, 205, 120)]))
    sc.over(L, blur=0.4 * SS)


def elf_hat(sc, X, Y, R, col=None):
    green = col or (36, 104, 222)
    L = sc.layer()
    d = ImageDraw.Draw(L)
    base_y = Y - R * 0.42
    bl, br = (X - R * 0.62, base_y), (X + R * 0.62, base_y)
    tip = (X + R * 1.15, Y - R * 1.75)
    left = cubic(bl, (X - R * 0.45, Y - R * 1.3), (X + R * 0.1, Y - R * 2.05), tip, 24)
    right = cubic(tip, (X + R * 0.45, Y - R * 1.45), (X + R * 0.45, Y - R * 0.95), br, 24)
    d.polygon(left + right, fill=green + (255,))
    _compose(sc, L, _shade_field(sc, X, Y - R, R))
    # banda a zig-zag rossa e bianca
    B = sc.layer()
    bd = ImageDraw.Draw(B)
    bd.rounded_rectangle((X - R * 0.72, base_y - R * 0.17, X + R * 0.72, base_y + R * 0.13), radius=R * 0.1, fill=(200, 30, 40, 255))
    n = 6
    for i in range(n):
        x0 = X - R * 0.72 + i * R * 1.44 / n
        bd.polygon([(x0, base_y - R * 0.17), (x0 + R * 1.44 / n, base_y - R * 0.17), (x0 + R * 0.72 / n, base_y + R * 0.05)], fill=(240, 236, 228, 255))
    _compose(sc, B, _shade_field(sc, X, base_y, R))
    # campanellino dorato
    G = sc.layer()
    gd = ImageDraw.Draw(G)
    r = R * 0.17
    gd.ellipse((tip[0] - r, tip[1] - r * 0.6, tip[0] + r, tip[1] + r * 1.4), fill=(225, 232, 245, 255))
    gd.ellipse((tip[0] - r * 0.45, tip[1] - r * 0.2, tip[0] - r * 0.05, tip[1] + r * 0.25), fill=(255, 255, 255, 255))
    _compose(sc, G)
    sc.radial(tip[0] / sc.W, (tip[1] + r * 0.4) / sc.H, r * 2.2 / sc.unit, C(200, 220, 255), gain=0.25)


def scarf(sc, X, Y, R, col=None):
    c1 = col or (210, 30, 40)
    c2 = (245, 240, 232)
    L = sc.layer()
    d = ImageDraw.Draw(L)
    y0, y1 = Y + R * 0.18, Y + R * 0.5
    d.rounded_rectangle((X - R * 0.72, y0, X + R * 0.72, y1), radius=R * 0.14, fill=c1 + (255,))
    # coda che pende di lato, ondeggiante
    tail = [(X + R * 0.25, y0 + R * 0.1), (X + R * 0.62, y0 + R * 0.05), (X + R * 0.95, Y + R * 1.25), (X + R * 0.6, Y + R * 1.32)]
    d.polygon(tail, fill=c1 + (255,))
    M = Image.new("L", L.size, 0)
    md = ImageDraw.Draw(M)
    # righe diagonali
    step = R * 0.2
    for i in range(-12, 12):
        x = X + i * step
        md.polygon([(x, y0 - R), (x + step * 0.5, y0 - R), (x + step * 0.5 + R * 0.8, Y + R * 1.6), (x + R * 0.8, Y + R * 1.6)], fill=255)
    stripes = Image.new("RGBA", L.size, c2 + (255,))
    L2 = Image.composite(stripes, L, Image.fromarray((np.asarray(M) // 255 * np.asarray(L.split()[3])).astype(np.uint8)))
    _compose(sc, L2, _shade_field(sc, X, Y + R * 0.3, R))
    # frange
    F = sc.layer()
    fd = ImageDraw.Draw(F)
    for i in range(5):
        t = i / 4
        x = tail[3][0] + (tail[2][0] - tail[3][0]) * t
        y = tail[3][1] + (tail[2][1] - tail[3][1]) * t
        fd.line((x, y, x + R * 0.03, y + R * 0.16), fill=c1 + (255,), width=max(1, int(R * 0.05)))
    _compose(sc, F)


def headphones(sc, X, Y, R, col=None):
    santa_hat(sc, X, Y, R, tilt=-1)
    band = col or (36, 104, 222)
    L = sc.layer()
    d = ImageDraw.Draw(L)
    w = R * 0.16
    arc = cubic((X - R * 0.78, Y - R * 0.05), (X - R * 0.9, Y - R * 1.05), (X + R * 0.9, Y - R * 1.05), (X + R * 0.78, Y - R * 0.05), 30)
    tapered(d, arc, w, w, (40, 38, 48, 255))
    tapered(d, arc[4:-4], w * 0.45, w * 0.45, band + (255,))
    for s in (-1, 1):
        cx = X + s * R * 0.74
        d.rounded_rectangle((cx - R * 0.2, Y - R * 0.3, cx + R * 0.2, Y + R * 0.28), radius=R * 0.14, fill=(30, 28, 38, 255))
        d.rounded_rectangle((cx - R * 0.13, Y - R * 0.22, cx + R * 0.13, Y + R * 0.2), radius=R * 0.1, fill=band + (255,))
    _compose(sc, L, _shade_field(sc, X, Y - R * 0.4, R))
    # piccolo bagliore dei padiglioni
    for s in (-1, 1):
        sc.radial((X + s * R * 0.74) / sc.W, Y / sc.H, R * 0.35 / sc.unit, C(*band), gain=0.18)


ACCESSORIES = {
    "santa": lambda sc, X, Y, R, c: santa_hat(sc, X, Y, R, c),
    "elf": lambda sc, X, Y, R, c: elf_hat(sc, X, Y, R, c),
    "scarf": lambda sc, X, Y, R, c: scarf(sc, X, Y, R, c),
    "headphones": lambda sc, X, Y, R, c: headphones(sc, X, Y, R, c),
}


# ------------------------------------------------------------------ anteprima di controllo

def check_preview(path, boxes, out):
    """boxes: [(x0,y0,x1,y1)] relativi: rettangoli bianchi semitrasparenti al posto dei testi."""
    im = Image.open(path).convert("RGBA")
    W, H = im.size
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    for (x0, y0, x1, y1) in boxes:
        d.rounded_rectangle((x0 * W, y0 * H, x1 * W, y1 * H), radius=6, fill=(255, 255, 255, 150))
    Image.alpha_composite(im, ov).convert("RGB").save(out)


def zone_stats(path, zones):
    im = np.asarray(Image.open(path).convert("RGB")).astype(np.float32) / 255
    H, W, _ = im.shape
    lum = im @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    res = []
    for (x0, y0, x1, y1) in zones:
        z = lum[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)]
        res.append((round(float(z.mean()), 3), round(float(z.std()), 3), round(float(np.percentile(z, 99)), 3)))
    return res


# ------------------------------------------------------------------ occhi della maschera

def _eye_shapes(cx, cy, s, side):
    """bianco e cornice di un occhio (side=1 destro, -1 sinistro); s = larghezza occhio in px.
    Forma dell'immagine di riferimento: angolo interno basso e appuntito, bianco a mandorla inclinato,
    cornice nera spessa che in alto all'esterno finisce con una punta rivolta verso l'alto."""
    def P(x, y):
        return (cx + side * x * s, cy + y * s)
    white = (cubic(P(0.0, 0.78), P(0.25, 0.3), P(0.62, 0.08), P(0.95, 0.1), 16)
             + cubic(P(0.95, 0.1), P(1.02, 0.45), P(0.88, 0.86), P(0.55, 0.9), 16)
             + cubic(P(0.55, 0.9), P(0.3, 0.93), P(0.1, 0.88), P(0.0, 0.78), 16))
    frame = (cubic(P(-0.2, 0.86), P(0.1, 0.1), P(0.55, -0.16), P(0.86, -0.12), 16)
             + cubic(P(0.86, -0.12), P(0.96, -0.25), P(0.98, -0.42), P(0.9, -0.62), 10)
             + cubic(P(0.9, -0.62), P(1.22, -0.38), P(1.32, 0.05), P(1.25, 0.45), 14)
             + cubic(P(1.25, 0.45), P(1.18, 1.0), P(0.8, 1.2), P(0.5, 1.14), 16)
             + cubic(P(0.5, 1.14), P(0.15, 1.1), P(-0.1, 1.02), P(-0.2, 0.86), 16))
    return white, frame


def mask_eyes(sc, cx, cy, size, rim=(200, 215, 255), use_rim=True, frame=(8, 10, 20), glow=(170, 200, 255), tilt=0.0, gain=1.0):
    """Occhi della maschera che spiano: cx,cy relativi, size = larghezza di un occhio in unità."""
    s = sc.u(size)
    X, Y = sc.P(cx, cy)
    gap = s * 0.42
    F, Wt, Rm = sc.layer(), sc.layer(), sc.layer()
    fd, wd, rd = ImageDraw.Draw(F), ImageDraw.Draw(Wt), ImageDraw.Draw(Rm)
    for side in (1, -1):
        ex = X + side * gap
        ey = Y + side * tilt * s
        white, fr = _eye_shapes(ex, ey - s * 0.45, s, side)
        # bordino chiaro attorno alla cornice: si legge anche sul buio
        grown = [(x + (x - ex) * 0.0, y) for x, y in fr]
        rd.polygon(grown, fill=rim + (255,))
        fd.polygon(fr, fill=frame + (255,))
        wd.polygon(white, fill=(248, 250, 255, 255))
    rr, ra = sc._prem(Rm, 0)
    # il bordino è la cornice allargata di ~1.5px (dilatazione con sfocatura + soglia)
    ra2 = np.clip(gblur(ra, 1.2 * SS) * 3, 0, 1)
    if use_rim:
        sc.img += gblur(ra2, 6 * SS) * C(*rim) * 0.18 * gain
        sc.img = sc.img * (1 - ra2 * 0.8) + ra2 * C(*rim) * 0.8
    fr_, fa = sc._prem(F, 0)
    sc.img = sc.img * (1 - fa) + fr_
    wr, wa = sc._prem(Wt, 0)
    sc.img += gblur(wa, 5 * SS) * C(*glow) * 0.35 * gain + gblur(wa, 16 * SS) * C(*glow) * 0.2 * gain
    # leggera sfumatura nel bianco (più scuro in basso), come una lente
    lens = (1 - 0.12 * smoothstep(-0.2, 1.0, (sc.Y * sc.H - (Y - s * 0.45)) / s))[..., None]
    sc.img = sc.img * (1 - wa) + wr * lens
