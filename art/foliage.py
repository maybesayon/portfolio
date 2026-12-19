"""Paints leaf clumps, grass and flowers.
leaves.webp (4x2 tiles): R = tone, G = leaf-to-leaf hue shift, B = blossom mask, A = cover.
flowers.webp (4x1 tiles): real colours. brush.webp: R = dry-brush strokes, G = soft cloud, B = fine grain."""
import numpy as np
from PIL import Image, ImageDraw
from brush import *
T = 1024
def leafpoly(x, y, L, W, a, bend=0., n=9):
    t = np.linspace(0, 1, n); w = np.sin(np.pi * t ** .8) * W / 2; cx = (t - .12) * L; cy = bend * L * (t * (1 - t)) * 2; up = np.stack([cx, cy + w], 1); dn = np.stack([cx, cy - w], 1)[::-1]; mid = np.stack([cx, cy], 1); R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]); f = lambda p: [tuple(q) for q in (p @ R + [x, y])]
    return f(np.vstack([up, dn])), f(np.vstack([up, mid[::-1]]))
def leaf(d, x, y, L, W, a, tone, hue, bl=0, bend=0., two=.16):
    p, h = leafpoly(x, y, L, W, a, bend); c = lambda k: (int(np.clip(k, 0, 1) * 255), int(np.clip(hue, 0, 1) * 255), int(bl * 255), 255); d.polygon(p, fill=c(tone)); d.polygon(h, fill=c(tone + two))
def new(): im = Image.new('RGBA', (T, T), (110, 128, 0, 0)); return im, ImageDraw.Draw(im)
def clump(seed, n=430, sq=(1., 1.), LL=(74, 120), droop=0., wid=.42, R0=.36, lobes=7):
    r = rng(seed); im, d = new(); J = []; ph = r.uniform(0, 6.28, 3)
    for i in range(n):
        a = r.uniform(0, 2 * np.pi); q = np.sqrt(r.random()); rim = 1 + .20 * np.sin(a * lobes + ph[0]) + .12 * np.sin(a * 3 + ph[1]); x, y = np.cos(a) * q * R0 * T * rim * sq[0], -np.sin(a) * q * R0 * T * rim * sq[1]; J.append((q + r.normal(0, .12), x, y, a, q))
    J.sort(key=lambda t: -t[0])
    for k, (_, x, y, a, q) in enumerate(J):
        f = k / n; up = np.clip(-y / (R0 * T), -1, 1); tone = .20 + .34 * f + .22 * (up * .5 + .5) + r.normal(0, .07); L = r.uniform(*LL) * (1.05 - .25 * f); an = -a + r.normal(0, .75) + droop * np.cos(a); leaf(d, T / 2 + x, T / 2 + y, L, L * wid, -an if False else an, tone, .5 + r.normal(0, .22), 0, r.uniform(-.18, .18))
    return im
def pine(seed):
    r = rng(seed); im, d = new(); J = []
    for i in range(150): x = np.clip(r.normal(0, .17), -.36, .36) * T; y = r.uniform(-.07, .13) * T + abs(x) * .18; J.append((y, x))
    for k, (y, x) in enumerate(sorted(J, key=lambda q: -q[0])):
        f = k / 150
        for j in range(16): a = -np.pi / 2 + r.uniform(-1.35, 1.35); L = r.uniform(66, 120); x0, y0 = T / 2 + x, T / 2 + y; tone = .18 + .5 * f + r.normal(0, .06) + .1 * np.sin(-a); c = int(np.clip(tone, 0, 1) * 255); d.line((x0, y0, x0 + np.cos(a) * L, y0 + np.sin(a) * L), fill=(c, int(128 + r.normal(0, 30)), 0, 255), width=int(r.integers(5, 9)))
    return im
def blossom(seed):
    im = clump(seed, 230, (1, .9), (70, 110), .2, .42, .33); d = ImageDraw.Draw(im); r = rng(seed + 1)
    for i in range(120):
        a = r.uniform(0, 6.28); q = np.sqrt(r.random()) * .35 * T; x, y = T / 2 + np.cos(a) * q, T / 2 + np.sin(a) * q * .9; R = r.uniform(20, 34); tone = np.clip(.45 + .5 * (i / 120) - .25 * (y - T / 2) / T + r.normal(0, .05), 0, 1); a0 = r.uniform(0, 6.28)
        for k in range(5): b = a0 + k * 1.2566; c = int(tone * 255 * r.uniform(.92, 1)); d.ellipse((x + np.cos(b) * R * .62 - R * .52, y + np.sin(b) * R * .62 - R * .52, x + np.cos(b) * R * .62 + R * .52, y + np.sin(b) * R * .62 + R * .52), fill=(c, 128, 255, 255))
        d.ellipse((x - R * .2, y - R * .2, x + R * .2, y + R * .2), fill=(int(tone * 120), 128, 255, 255))
    return im
def maple(seed):
    r = rng(seed); im, d = new(); J = sorted([(np.sqrt(r.random()) + r.normal(0, .1), r.uniform(0, 6.28)) for _ in range(210)], key=lambda q: -q[0])
    for k, (q, a) in enumerate(J):
        x, y = T / 2 + np.cos(a) * q * .37 * T, T / 2 + np.sin(a) * q * .30 * T; tone = .2 + .5 * k / 210 + r.normal(0, .08); a0 = a + r.normal(0, .8); L = r.uniform(52, 78); h = .5 + r.normal(0, .25)
        for j, s in zip((-2, 2, -1, 1, 0), (.6, .6, .88, .88, 1.)): leaf(d, x, y, L * s, L * .26, a0 + j * .62, tone, h, 0, 0, .12)
    return im
def grass(seed, n=64, plume=False):
    r = rng(seed); im, _ = new(); ss = np.zeros((T, T, 4), np.float32); d = ImageDraw.Draw(im); J = sorted([(r.random(), r.normal(0, .13), r.normal(0, .30)) for _ in range(n)])
    for k, (_, x, lean) in enumerate(J):
        f = k / n; H = r.uniform(.45, .92) * T * (1 - abs(x) * 1.2); w = r.uniform(13, 24); lean += x * 1.4; h = .5 + r.normal(0, .2); t = np.linspace(0, 1, 12); cx = T / 2 + x * T + lean * H * .55 * t ** 2; cy = T - t * H * (1 - .16 * abs(lean) * t); ww = w * (1 - t ** 1.7) / 2 + .6
        for j in range(11): tone = .10 + .55 * t[j] + .25 * f + (.08 if j % 2 else 0) * 0; c = (int(np.clip(tone, 0, 1) * 255), int(np.clip(h, 0, 1) * 255), 0, 255); d.polygon([(cx[j] - ww[j], cy[j]), (cx[j + 1] - ww[j + 1], cy[j + 1]), (cx[j + 1] + ww[j + 1], cy[j + 1]), (cx[j] + ww[j], cy[j])], fill=c)
    if plume:
        for i in range(7):
            x = T / 2 + r.normal(0, .10) * T; lean = (x - T / 2) / T * 1.6 + r.normal(0, .14); H = r.uniform(.66, .80) * T; t = np.linspace(0, 1, 20); cx = x + lean * H * .5 * t ** 2; cy = T - t * H; d.line([tuple(p) for p in np.stack([cx, cy], 1)], fill=(120, 120, 0, 255), width=7)
            for j in range(130): s = r.random() ** .8; k = min(19, int(19 * (.74 + .26 * s))); px, py = cx[-1] + lean * s * 150 + 10 * np.sign(lean) * s, cy[-1] + 60 - s * 190; a = -np.pi / 2 + np.sign(lean + 1e-3) * r.uniform(.2, 1.1); L = r.uniform(34, 70) * (1.15 - s * .7); c = int(np.clip(.55 + .4 * r.random(), 0, 1) * 255); d.line((px, py, px + np.cos(a) * L, py + np.sin(a) * L), fill=(c, 128, 255, 255), width=5)
    return im
def flowers():
    out = []; r = rng(9)
    def C(c, k=1.): return tuple(int(np.clip(v * k, 0, 255)) for v in c) + (255,)
    im, d = new(); x0 = T / 2; t = np.linspace(0, 1, 16)                                                                                          # sunflower
    d.line([(x0 + 26 * np.sin(v * 2.2), T - v * T * .70) for v in t], fill=C((74, 122, 58)), width=24); d.line([(x0 + 6 + 26 * np.sin(v * 2.2), T - v * T * .70) for v in t], fill=C((128, 172, 76)), width=7)
    for s, y, L in ((-1, .80, 300), (1, .68, 290), (-1, .55, 230), (1, .90, 250)):
        for k, c in ((0, (62, 112, 58)), (1, (112, 160, 72))): p, h = leafpoly(x0 + 14, y * T, L, L * .56, (np.pi + .25 if s < 0 else -.25), .2 * s); d.polygon(h if k else p, fill=C(c))
    cx, cy, R = x0 + 24, T * .27, 250
    for ring, (n, L, c) in enumerate(((22, 1., (226, 140, 28)), (20, .92, (250, 184, 40)), (16, .78, (255, 212, 72)))):
        for i in range(n): a = i / n * 2 * np.pi + ring * .17 + r.normal(0, .05); p, h = leafpoly(cx + np.cos(a) * R * .36, cy + np.sin(a) * R * .36, R * .70 * L * r.uniform(.9, 1.08), R * .25, a); d.polygon(p, fill=C(c, r.uniform(.92, 1.02))); d.polygon(h, fill=C(c, 1.10))
    d.ellipse((cx - R * .46, cy - R * .46, cx + R * .46, cy + R * .46), fill=C((92, 52, 34))); d.ellipse((cx - R * .42, cy - R * .46, cx + R * .34, cy + R * .30), fill=C((138, 84, 44)))
    for i in range(210): a, q = i * 2.39996, np.sqrt(i / 210) * R * .42; s = 6 + 5 * (i / 210); d.ellipse((cx + np.cos(a) * q - s, cy + np.sin(a) * q - s, cx + np.cos(a) * q + s, cy + np.sin(a) * q + s), fill=C((70, 38, 30) if i % 3 else (186, 122, 58)))
    out.append(im); im, d = new()                                                                                                                # red spider lilies
    for m in range(5):
        bx = T * (.26 + .12 * m) + r.normal(0, 16); top = T * r.uniform(.26, .46); d.line([(bx + (x0 - bx) * .2 * (1 - v), T - v * (T - top)) for v in t], fill=C((96, 146, 74)), width=13)
        for i in range(15):
            a = -np.pi / 2 + (i - 7) * .31 + r.normal(0, .05); u = np.linspace(0, 1, 9); L = r.uniform(120, 160); X = bx + np.cos(a) * L * u + np.cos(a) * 26 * np.sin(u * 3); Y = top + np.sin(a) * L * u * .9 - 40 * u * (1 - u) * 2 + 58 * u ** 3; d.line([tuple(q) for q in np.stack([X, Y], 1)], fill=C((206, 34, 48) if i % 2 else (246, 74, 66)), width=14 if i % 2 else 10)
            if i % 2 == 0: d.line([(bx, top), (bx + np.cos(a) * L * 1.35, top + np.sin(a) * L * 1.2 - 26)], fill=C((255, 132, 108)), width=4)
    out.append(im); im = clump(31, 150, (1.05, .8), (110, 160), .2, .6, .30); a = np.asarray(im).astype(np.float32); k = a[..., :1] / 255; im = Image.fromarray(np.dstack([np.clip(np.array([40, 96, 70]) + k * np.array([90, 110, 40]), 0, 255), a[..., 3]]).astype(np.uint8)); d = ImageDraw.Draw(im)      # hydrangea
    for cx, cy, R, c in ((.32, .42, 150, (110, 130, 226)), (.66, .36, 165, (150, 120, 220)), (.52, .62, 150, (96, 160, 236)), (.80, .62, 110, (190, 140, 226)), (.20, .66, 112, (128, 150, 240))):
        cx, cy = cx * T, cy * T; d.ellipse((cx - R, cy - R * .9, cx + R, cy + R * .9), fill=C(c, .62))
        for i in range(150):
            q = np.sqrt(r.random()) * R * .96; an = r.uniform(0, 6.28); x, y = cx + np.cos(an) * q, cy + np.sin(an) * q * .9; lum = np.clip(.86 - .34 * (y - cy) / R - .12 * (x - cx) / R + r.normal(0, .07), .5, 1.25); s = r.uniform(13, 20); a0 = r.uniform(0, 1.57)
            for m in range(4): b = a0 + m * 1.5708; d.ellipse((x + np.cos(b) * s * .75 - s * .7, y + np.sin(b) * s * .75 - s * .7, x + np.cos(b) * s * .75 + s * .7, y + np.sin(b) * s * .75 + s * .7), fill=C(c, lum * r.uniform(.95, 1.08)))
            d.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(255, 250, 220, 255))
    out.append(im); im, d = new()                                                                                                                # rice plant with heavy ears
    for i in range(40):
        x = r.normal(0, .09) * T; lean = x / T * 2.6 + r.normal(0, .2); H = r.uniform(.5, .86) * T; w = r.uniform(12, 20); cx = x0 + x + lean * H * .5 * t ** 2; cy = T - t * H * (1 - .2 * abs(lean) * t); f = i / 40
        for j in range(15): ww = w * (1 - t[j] ** 1.8) / 2 + 1; d.polygon([(cx[j] - ww, cy[j]), (cx[j + 1] - ww * .9, cy[j + 1]), (cx[j + 1] + ww * .9, cy[j + 1]), (cx[j] + ww, cy[j])], fill=C((44 + 110 * t[j] * (.6 + .5 * f), 100 + 92 * t[j] * (.7 + .4 * f), 52 + 20 * t[j])))
    out.append(im); return out
if __name__ == '__main__':
    N = T // 2
    def down(im):                                                                                                                                # shrink without dark fringes, then bleed colour outward
        a = np.asarray(im).astype(np.float32) / 255; al = a[..., 3:]; c = half(a[..., :3] * al); m = half(al); c = np.where(m > .004, c / np.maximum(m, .004), 0); f, w = c * m, m.copy()
        for s in (2, 6, 18): f2, w2 = nd.gaussian_filter(c * m, (s, s, 0)), nd.gaussian_filter(m, (s, s, 0)); f = np.where(m > .02, f, np.where(w2 > 1e-3, f2, f)); w = np.where(m > .02, w, np.where(w2 > 1e-3, w2, w)); 
        c = np.where(m > .02, c, np.where(w > 1e-4, f / np.maximum(w, 1e-4), a[..., :3].mean((0, 1)))); return np.dstack([np.clip(c, 0, 1), m])
    tiles = [clump(1), clump(2, 400, (1.16, .74), (72, 116), .5, .42, .29), pine(3), blossom(4), maple(5), grass(6), grass(7, 54, True), clump(8, 520, (1., 1.), (44, 74), 0., .5, .34, 9)]; A = [down(t) for t in tiles]
    W = np.vstack([np.hstack(A[:4]), np.hstack(A[4:])]); Image.fromarray((W * 255).astype(np.uint8)).save('world/assets/paint/leaves.webp', quality=88, method=5, exact=True)
    F = np.hstack([down(f) for f in flowers()]); Image.fromarray((F * 255).astype(np.uint8)).save('world/assets/paint/flowers.webp', quality=88, method=5, exact=True)
    g = np.repeat(fbm(512, 60, 1)[..., None], 3, 2).astype(np.float32); s = paint(g, 2600, 70, 15, None, .30, 0, 3, 40, .85); s = paint(s, 4200, 30, 7, None, .25, 0, 4, 40, .7)[..., 0]; s = (np.argsort(np.argsort(s.ravel())) / s.size).reshape(s.shape)
    Image.fromarray((np.dstack([s, fbm(512, 150, 5), noise(512, 4, 6)]) * 255).astype(np.uint8)).save('world/assets/paint/brush.webp', quality=90, method=5)
    lo, hi = col(40, 84, 66), col(176, 206, 92); sh = np.ones((N * 3, N * 4, 3), np.float32) * col(150, 190, 226); q = lo + (hi - lo) * W[..., :1]; q = q * (1 - W[..., 2:3]) + (col(180, 110, 150) + (col(255, 226, 236) - col(180, 110, 150)) * W[..., :1]) * W[..., 2:3]; sh[:N * 2] = sh[:N * 2] * (1 - W[..., 3:]) + q * W[..., 3:]; sh[N * 2:] = sh[N * 2:] * (1 - F[..., 3:]) + F[..., :3] * F[..., 3:]
    Image.fromarray((np.clip(sh, 0, 1) * 255).astype(np.uint8)).resize((1600, 1200), Image.LANCZOS).save(BUILD + 'foliage.png')
