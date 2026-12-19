"""Paints the wall, roof, stone, window and ground tiles into one sheet, six across (assets/paint/surfaces.webp).
Alpha carries how much a pixel glows: alpha = 255 - glow * 127, so colour is never lost to premultiplying."""
import numpy as np, sys
from PIL import Image, ImageDraw
from brush import *
S = 1024; OUT = {}
yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
def pil(a): return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
def arr(i): return np.asarray(i, np.float32) / 255
def put(name, rgb, glow=None): OUT[name] = (half(np.clip(rgb, 0, 1)), np.zeros((S // 2, S // 2)) if glow is None else half(np.clip(glow, 0, 1)))
def lines(a, segs, c, w, k=1.):
    im = Image.new('L', (S, S), 0); d = ImageDraw.Draw(im)
    for s in segs: d.line([tuple(p) for p in s], fill=255, width=w, joint='curve')
    m = blur(arr(im), .8) * k; return mix(a, flat(S, c), m)
def wob(x0, y0, x1, y1, seed, amp=2., n=14):
    r = rng(seed); t = np.linspace(0, 1, n); j = np.cumsum(r.normal(0, amp * .5, n)); j -= np.linspace(j[0], j[-1], n)
    dx, dy = x1 - x0, y1 - y0; L = np.hypot(dx, dy) + 1e-6; return np.stack([x0 + dx * t - dy / L * j, y0 + dy * t + dx / L * j], 1)

def plaster():
    a = flat(S, (238, 228, 208)); a = mix(a, flat(S, (206, 188, 172)), fbm(S, 420, 1) ** 2 * .55); a = mix(a, flat(S, (250, 244, 228)), fbm(S, 260, 5) ** 2 * .6)
    drip = noise(S, 60, 9, aniso=(9, .5)) ** 3; a = mix(a, flat(S, (170, 152, 146)), drip * .28)
    a = paint(a, 2600, 92, 26, None, .022, .006, 2); a = paint(a, 5200, 34, 10, 20, .03, .008, 3, 50, .7)
    put('plaster', a)
def planks(name, vert, n, base, seed, gap=6, lap=False):
    r = rng(seed); e = np.sort(np.concatenate([[0], (np.arange(1, n) + r.uniform(-.16, .16, n - 1)) / n, [1]])) * S; a = flat(S, base); c = xx if vert else yy
    for i in range(n):
        m = (c >= e[i]) & (c < e[i + 1]); k = 1 + r.uniform(-.2, .2); a[m] *= k; a[m] += r.normal(0, .012, 3)
        if lap: t = (c[m] - e[i]) / (e[i + 1] - e[i]); a[m] *= (.66 + .5 * np.clip(t * 2.4, 0, 1) - .1 * t)[:, None]
    g = noise(S, 26, seed + 3, aniso=(12, .7) if vert else (.7, 12)); a *= (.84 + .32 * g)[..., None]
    a = mix(a, a * np.array([1.12, .98, .9]), fbm(S, 300, seed + 5)); an = 90 if vert else 0
    a = paint(a, 4200, 130, 13, an, .06, .012, seed + 1, 3); a = paint(a, 5200, 64, 5, an, .09, .014, seed + 2, 3, .75)
    segs, hi = [], []
    for i, v in enumerate(e[:-1]): segs.append(wob(v, 0, v, S, i + seed) if vert else wob(0, v, S, v, i + seed)); hi.append(segs[-1] + ([5, 0] if vert else [0, 6]))
    a = lines(a, hi, tuple(np.clip(np.array(base) * 1.5 + 18, 0, 255).astype(int)), 3, .5); a = lines(a, segs, tuple((np.array(base) * .26).astype(int)), gap, .92)
    put(name, a)
def roof():
    nx, ny = 8, 8; w, h = S / nx, S / ny; r = rng(40); tone = 1 + r.uniform(-.17, .17, (ny, nx)); hue = r.normal(0, .02, (ny, nx, 3))
    ix = (xx // w).astype(int) % nx; u = (xx % w) / w; sag = 9 * np.cos((u - .5) * np.pi); yb = (yy + sag) % S; iy = (yb // h).astype(int) % ny; v = (yb % h) / h
    prof = .58 + .62 * np.clip(np.cos((u - .42) * np.pi * 1.25), 0, 1) ** 1.4                       # rounded barrel
    a = flat(S, (82, 94, 120)) * tone[iy, ix][..., None] * prof[..., None] + hue[iy, ix]; a *= (.62 + .5 * np.clip(v * 3.2, 0, 1) - .06 * v)[..., None]
    a = mix(a, flat(S, (120, 132, 112)), (fbm(S, 180, 41) ** 4) * .5)
    a = paint(a, 5200, 40, 9, 90, .05, .01, 42, 8, .75)
    lip = np.clip(1 - np.abs(v - .965) / .04, 0, 1); a = mix(a, flat(S, (150, 166, 196)), lip * .42 * prof); a = mix(a, flat(S, (22, 22, 40)), np.clip(1 - v / .075, 0, 1) * .85)
    a = mix(a, flat(S, (24, 24, 44)), np.clip(1 - np.minimum(u, 1 - u) / .055, 0, 1) * .75); put('roof', a)
def paving():
    r = rng(50); a = flat(S, (66, 60, 74)); im = pil(a); d = ImageDraw.Draw(im); y = 0; rows = [150, 118, 176, 130, 162, 140, 148]; hi = []; lo = []
    for j, h in enumerate(rows):
        x = -r.integers(0, 120); x0 = x
        while x < S + x0:
            w = int(r.integers(130, 300)); w = w if S + x0 - (x + w) > 110 else S + x0 - x; k = r.uniform(.82, 1.16); t = r.uniform(-9, 9); c = tuple(int(np.clip(v * k + o, 0, 255)) for v, o in zip((164, 156, 160), (t, 0, -t)))
            for sx in (0, S, -S):
                q = [(x + sx + 6 + r.integers(0, 4), y + 6 + r.integers(0, 4)), (x + sx + w - 6 - r.integers(0, 4), y + 6 + r.integers(0, 4)), (x + sx + w - 6, y + h - 6 - r.integers(0, 4)), (x + sx + 6, y + h - 6)]
                d.polygon(q, fill=c); hi.append([q[3], q[0], q[1]]); lo.append([q[1], q[2], q[3]])
            x += w
        y += h
    a = arr(im); a *= (.86 + .26 * fbm(S, 120, 51))[..., None]; a = paint(a, 3600, 60, 16, 0, .05, .012, 52, 60, .8); a = paint(a, 4200, 24, 7, None, .07, .012, 53, 30, .6)
    a = lines(a, hi, (206, 198, 196), 4, .42); a = lines(a, lo, (58, 50, 70), 5, .6); a = mix(a, flat(S, (92, 104, 74)), (noise(S, 90, 54) > .72) * (blur((arr(im).mean(2) < .3).astype(np.float32), 4)) * .8); put('paving', a)
def stonewall():
    r = rng(60); n = 46; px, py = r.random(n) * S, r.random(n) * S
    for _ in range(3):
        D = np.stack([np.minimum(np.abs(xx - px[i]), S - np.abs(xx - px[i])) ** 2 + 1.7 * np.minimum(np.abs(yy - py[i]), S - np.abs(yy - py[i])) ** 2 for i in range(n)]); o = np.argsort(D, 0)[:2]; I = o[0]
        for i in range(n): m = I == i; dx = (xx[m] - px[i] + S / 2) % S - S / 2; dy = (yy[m] - py[i] + S / 2) % S - S / 2; px[i] = (px[i] + dx.mean()) % S; py[i] = (py[i] + dy.mean()) % S
    d1, d2 = np.sqrt(np.take_along_axis(D, o, 0)); e = d2 - d1; k = 1 + r.uniform(-.2, .2, n); t = r.normal(0, .02, (n, 3)); a = flat(S, (138, 132, 140)) * k[I][..., None] + t[I]
    lx = ((xx - px[I] + S / 2) % S - S / 2) / 90; ly = ((yy - py[I] + S / 2) % S - S / 2) / 90; a *= np.clip(1.02 - .2 * ly - .1 * lx, .6, 1.4)[..., None]
    a = paint(a, 4200, 46, 15, None, .06, .012, 61, 30, .8); a = mix(a, flat(S, (40, 34, 54)), np.clip(1 - e / 15, 0, 1) ** .8 * .95); a = mix(a, flat(S, (84, 100, 72)), (fbm(S, 160, 62) ** 5) * .9); put('stonewall', a)

WARM = [(255, 238, 190), (255, 206, 128), (240, 150, 70)]
def glowpane(y0=0., y1=1., cx=.5, cy=.62, seed=0):
    v = np.hypot((xx / S - cx) * 1.1, yy / S - cy); a = mix(flat(S, WARM[0]), flat(S, WARM[1]), np.clip(v * 1.7, 0, 1)); a = mix(a, flat(S, WARM[2]), np.clip(v * 1.5 - .45, 0, 1)); return a * (.93 + .12 * fbm(S, 200, seed + 70))[..., None]
def rects(segs, soft=.7):
    im = Image.new('L', (S, S), 0); d = ImageDraw.Draw(im)
    for q in segs: d.rectangle(q, fill=255)
    return blur(arr(im), soft)
WOODC = (74, 48, 42)
def wooded(seed, c=WOODC, an=90): a = flat(S, c) * (.85 + .3 * noise(S, 22, seed, aniso=(10, .7) if an else (.7, 10)))[..., None]; return paint(a, 1800, 90, 9, an, .07, .012, seed + 1, 4, .8)
def shoji(name='shoji', sil=None, seed=80):
    a = glowpane(seed=seed); g = np.ones((S, S), np.float32)
    if sil: m = sil(); a = mix(a, flat(S, (120, 60, 40)), m * .78); g = g * (1 - .72 * m)
    a = paint(a, 900, 90, 30, 90, .02, .006, seed, 20, .5)
    bars = [(0, 0, 46, S), (S - 46, 0, S, S), (0, 0, S, 52), (0, S - 250, S, S), (S // 2 - 26, 0, S // 2 + 26, S)] ; k = []
    for p in (46, S // 2 + 26):
        for i in range(1, 3): x = p + (S // 2 - 72) * i / 3; k.append((x - 6, 52, x + 6, S - 250))
    for j in range(1, 6): y = 52 + (S - 302) * j / 6; k.append((46, y - 6, S - 46, y + 6))
    mb, mk = rects(bars), rects(k); W = wooded(seed + 4); a = mix(a, flat(S, (124, 74, 48)), mk * .95); a = mix(a, W, mb); g *= (1 - mb) * (1 - mk * .85)
    low = rects([(70, S - 220, S // 2 - 46, S - 34), (S // 2 + 46, S - 220, S - 70, S - 34)]); a = mix(a, W * .72, low); a = lines(a, [wob(46, 54, S - 46, 54, 1, 1), wob(S // 2 + 30, 52, S // 2 + 30, S, 2, 1)], (30, 18, 24), 5, .8); put(name, a, g)
def sil_person():
    im = Image.new('L', (S, S), 0); d = ImageDraw.Draw(im); d.ellipse((620, 330, 730, 450), fill=255); d.ellipse((650, 292, 712, 350), fill=255); d.polygon([(660, 440), (560, 520), (520, 800), (860, 800), (820, 520), (700, 440)], fill=255); d.rectangle((150, 660, 400, 690), fill=255); d.ellipse((210, 560, 300, 665), fill=255); d.rectangle((244, 520, 266, 570), fill=255); return blur(arr(im), 6)
def lattice():
    a = glowpane(seed=90, cy=.45) * .92; g = np.ones((S, S), np.float32) * .85; W = wooded(91, (62, 40, 38)); n = 15; sl = [(S * (i + .5) / n - 17, 40, S * (i + .5) / n + 17, S - 290) for i in range(n)]; ho = [(0, 0, S, 60), (0, S - 300, S, S), (0, 300, S, 330), (0, 0, 22, S), (S - 22, 0, S, S)]
    m = np.maximum(rects(sl), rects(ho)); sh = rects([(q[0] + 10, q[1], q[2] + 12, q[3]) for q in sl], 2); a = mix(a, a * .5, sh); a = mix(a, W, m); g *= (1 - m) * (1 - .3 * sh); pl = [wob(S * i / 6, S - 285, S * i / 6, S, i, 1) for i in range(7)]; a = lines(a, pl, (26, 16, 24), 5, .85); a = lines(a, [wob(0, S - 298, S, S - 298, 3, 1), wob(0, 62, S, 62, 4, 1)], (26, 16, 24), 6, .8); put('lattice', a, g)
def sudare():
    a = glowpane(seed=100, cy=.5); g = np.ones((S, S), np.float32); b = .5 + .5 * np.sin(yy / S * np.pi * 2 * 64); bl = (yy < S * .58).astype(np.float32); a = mix(a, flat(S, (150, 104, 58)), bl * (.45 + .45 * b)); g *= 1 - bl * (.42 + .4 * b)
    W = wooded(101); fr = [(0, 0, 40, S), (S - 40, 0, S, S), (0, 0, S, 44), (0, S - 70, S, S), (S // 2 - 22, 0, S // 2 + 22, S)]; m = rects(fr); co = rects([(200, 44, 212, S * .58), (S - 212, 44, S - 200, S * .58), (S // 2 - 150, 44, S // 2 - 138, S * .58), (S // 2 + 138, 44, S // 2 + 150, S * .58)]); a = mix(a, flat(S, (90, 50, 40)), co * .8)
    a = mix(a, W, m); g *= 1 - m; a = lines(a, [wob(40, S * .58, S - 40, S * .58, 1, 2)], (80, 44, 34), 10, .9); put('sudare', a, g)
def shopfront():
    r = rng(110); a = glowpane(seed=110, cy=.3); im = pil(a); d = ImageDraw.Draw(im); pal = [(178, 52, 44), (60, 98, 96), (236, 196, 120), (66, 70, 110), (214, 120, 60), (120, 52, 70), (238, 226, 200), (86, 120, 70)]
    for y in (300, 520, 740):
        x = 40
        while x < S - 60:
            c = pal[r.integers(len(pal))]; w = int(r.integers(44, 100)); h = int(r.integers(80, 165)); kd = r.integers(4); q = tuple(int(v * .8 + 20) for v in c)
            if kd == 0: d.rounded_rectangle((x, y - h, x + w, y), 16, fill=q); d.rectangle((x + w * .28, y - h - 18, x + w * .72, y - h + 6), fill=tuple(int(v * .6) for v in q))
            elif kd == 1: d.ellipse((x, y - w, x + w, y), fill=q); d.ellipse((x + w * .2, y - w * 1.5, x + w * .8, y - w * .8), fill=q)
            elif kd == 2: d.rectangle((x, y - h * .7, x + w, y), fill=q); d.rectangle((x + 8, y - h * .5, x + w - 8, y - h * .3), fill=(240, 226, 190))
            else: d.polygon([(x, y), (x + w * .2, y - h), (x + w * .8, y - h), (x + w, y)], fill=q)
            x += w + int(r.integers(4, 22))
        d.rectangle((0, y, S, y + 22), fill=(104, 62, 42))
    a = paint(arr(im), 2600, 34, 11, 90, .05, .014, 111, 40, .75); g = np.clip(.4 + .6 * blur(arr(pil(glowpane(seed=110, cy=.3))).mean(2), 30), 0, 1) * np.clip(a.mean(2) * 1.4, .25, 1)
    W = wooded(112); m = rects([(0, 0, 34, S), (S - 34, 0, S, S), (0, 0, S, 60), (0, S - 190, S, S), (S // 3 - 12, 0, S // 3 + 12, S), (2 * S // 3 - 12, 0, 2 * S // 3 + 12, S)]); a = mix(a, W, m); put('shopfront', a, g * (1 - m))
def rough(name, base, dark, light, seed, big=300, st=None):
    a = flat(S, base); a = mix(a, flat(S, dark), fbm(S, big, seed) ** 1.6 * .8); a = mix(a, flat(S, light), fbm(S, big * .7, seed + 9) ** 2 * .7); L, W_, an, sp = st or (60, 17, None, 30); a = paint(a, 4600, L, W_, an, .06, .014, seed + 1, sp, .85); a = paint(a, 7000, L * .45, W_ * .45, an, .09, .016, seed + 2, sp, .7); return a
def asphalt():
    a = rough('a', (104, 102, 118), (78, 74, 96), (128, 126, 138), 120, 340); r = rng(121); p = [wob(r.integers(0, S), 0, r.integers(0, S), S, i, 22, 26) for i in range(2)]; a = lines(a, p, (56, 52, 72), 5, .6); put('asphalt', a)
def concrete():
    a = rough('c', (190, 184, 190), (150, 142, 156), (212, 206, 206), 130, 400, (70, 20, 90, 20)); a = lines(a, [wob(0, 4, S, 4, 1, 1), wob(4, 0, 4, S, 2, 1), wob(S // 2, 0, S // 2, S, 3, 1)], (110, 102, 122), 5, .7); dr = noise(S, 50, 133, aniso=(10, .5)) ** 4; a = mix(a, flat(S, (112, 100, 112)), dr * .5); put('concrete', a)
def cloth(): f = .5 + .5 * np.sin(xx / S * np.pi * 2 * 5 + 1.2 * np.sin(yy / S * 6.28)); a = flat(S, (246, 240, 230)) * (.78 + .22 * f)[..., None]; a = paint(a, 2600, 90, 12, 90, .03, .006, 140, 6, .7); put('cloth', a)
def grass(): a = rough('g', (104, 150, 78), (62, 112, 72), (164, 190, 88), 150, 300, (44, 9, 80, 34)); put('grass', a)
def dirt(): put('dirt', rough('d', (176, 150, 120), (140, 112, 98), (202, 180, 146), 160, 320))
def facade(name, cols, rows, wall, seed, lit=.5, bal=False):
    r = rng(seed); a = flat(S, wall) * (.85 + .25 * fbm(S, 300, seed))[..., None]; im = pil(a); d = ImageDraw.Draw(im); gm = Image.new('L', (S, S), 0); gd = ImageDraw.Draw(gm); w, h = S / cols, S / rows
    for j in range(rows):
        for i in range(cols):
            x0, y0, x1, y1 = i * w + w * .14, j * h + h * .16, (i + 1) * w - w * .14, (j + 1) * h - h * (.36 if bal else .24); on = r.random() < lit; c = [(255, 220, 150), (255, 196, 110), (220, 240, 255), (170, 236, 230), (255, 160, 150)][r.choice(5, p=[.4, .24, .18, .12, .06])] if on else tuple(int(v) for v in r.uniform(.5, .8) * np.array([54, 62, 92])); k = r.uniform(.55, 1) if on else 1
            d.rectangle((x0, y0, x1, y1), fill=tuple(int(v * k) for v in c)); gd.rectangle((x0, y0, x1, y1), fill=int(255 * k) if on else 0); m = (x0 + x1) / 2; d.line((m, y0, m, y1), fill=(34, 32, 52), width=5); gd.line((m, y0, m, y1), fill=0, width=5)
            if on and r.random() < .5: yb = y0 + (y1 - y0) * r.uniform(.2, .6); d.rectangle((x0, y0, x1, yb), fill=tuple(int(v * k * .72) for v in c)); gd.rectangle((x0, y0, x1, yb), fill=int(150 * k))
            if bal: d.rectangle((i * w + 4, y1 + 4, (i + 1) * w - 4, (j + 1) * h - 8), fill=tuple(int(v * 1.12) for v in wall)); d.rectangle((i * w + 4, (j + 1) * h - 14, (i + 1) * w - 4, (j + 1) * h - 4), fill=(30, 28, 46))
            if bal and r.random() < .35: d.rectangle((x0 + 6, y1 - 34, x0 + 56, y1 + 8), fill=(170, 166, 176)); d.ellipse((x0 + 14, y1 - 30, x0 + 46, y1 + 2), fill=(90, 86, 104))
    a = arr(im); a = paint(a, 5200, 26, 8, 90, .05, .01, seed + 1, 12, .6); put(name, a, blur(arr(gm), 1.2))
def shutter(): v = (yy / S * 22) % 1; a = flat(S, (140, 142, 162)) * (.72 + .42 * np.sin(v * np.pi))[..., None]; a = mix(a, flat(S, (150, 92, 64)), fbm(S, 130, 170) ** 5 * .9); a = paint(a, 4200, 80, 8, 0, .05, .012, 171, 4, .7); put('shutter', a)
def tile(): u, v = (xx / S * 8) % 1, (yy / S * 8) % 1; r = rng(180); t = 1 + r.uniform(-.1, .1, (8, 8)); e = np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v)); a = flat(S, (226, 232, 226)) * t[(yy / S * 8).astype(int) % 8, (xx / S * 8).astype(int) % 8][..., None]; a *= (1.04 - .12 * v)[..., None]; a = paint(a, 3000, 40, 14, None, .03, .008, 181, 20, .7); put('tile', mix(a, flat(S, (120, 122, 136)), np.clip(1 - e / .05, 0, 1)))
def lacquer(): a = flat(S, (172, 50, 42)) * (.86 + .26 * noise(S, 26, 190, aniso=(10, .8)))[..., None]; a = mix(a, flat(S, (92, 26, 40)), fbm(S, 240, 191) ** 2 * .85); a = paint(a, 4200, 110, 12, 90, .05, .014, 192, 4, .85); put('lacquer', a)
def rafters(): u = (xx / S * 6) % 1; a = flat(S, (70, 46, 44)) * np.where(u < .42, 1.35, .5)[..., None]; a = paint(a, 3600, 90, 9, 90, .07, .012, 200, 3, .85); put('rafters', mix(a, flat(S, (20, 12, 24)), np.clip(1 - np.abs(u - .45) / .05, 0, 1) * .9))
def rice(): u = (xx / S * 14) % 1; a = mix(flat(S, (120, 168, 74)), flat(S, (52, 104, 70)), np.clip(np.abs(u - .5) * 2.4 - .25, 0, 1)); a = paint(a, 9000, 44, 8, 90, .1, .02, 210, 24, .85); put('rice', a)
def paper(): a = flat(S, (255, 244, 214)) * (.93 + .1 * fbm(S, 90, 220))[..., None]; put('paper', paint(a, 1600, 70, 16, None, .02, .006, 221, 20, .5), np.ones((S, S)))

# ---------- city ----------
def canvas(c): im = Image.new('RGB', (S, S), c); return im, ImageDraw.Draw(im)
def grad(c0, c1, p=1.): t = (yy / S) ** p; return mix(flat(S, c0), flat(S, c1), t)
def sh(c, k): return tuple(int(np.clip(v * k, 0, 255)) for v in c)
SNACK = [(226, 70, 58), (250, 190, 60), (66, 140, 200), (90, 180, 110), (240, 120, 150), (250, 246, 236), (130, 84, 160), (236, 140, 60), (60, 70, 110)]
def person(d, x, y, h, c, r, back=True, bag=False):
    """Simple standing figure, feet at (x, y)."""
    w = h * .13; d.ellipse((x - w * .62, y - h, x + w * .62, y - h + w * 1.5), fill=c); d.polygon([(x - w * .7, y - h + w * 1.3), (x + w * .7, y - h + w * 1.3), (x + w * 1.35, y - h * .74), (x + w * 1.15, y - h * .40), (x - w * 1.15, y - h * .40), (x - w * 1.35, y - h * .74)], fill=c); d.polygon([(x - w, y - h * .44), (x + w, y - h * .44), (x + w * .8, y), (x + w * .12, y), (x, y - h * .34), (x - w * .12, y), (x - w * .8, y)], fill=c)
def flatwash(): a = flat(S, (250, 248, 246)) * (.955 + .06 * fbm(S, 340, 300))[..., None]; put('flat', paint(a, 900, 150, 46, None, .012, .003, 301, 40, .6))
def brick():
    r = rng(310); nx, ny = 10, 32; u0 = xx / S * nx; iy = (yy / S * ny).astype(int); u = u0 + (iy % 2) * .5; ix = u.astype(int) % nx; fu = u % 1; fv = (yy / S * ny) % 1
    a = flat(S, (170, 158, 164)) * (1 + r.uniform(-.17, .17, (ny, nx)))[iy, ix][..., None] + r.normal(0, .018, (ny, nx, 3))[iy, ix]; a *= (1.04 - .16 * fv)[..., None]; a = paint(a, 5200, 34, 8, 0, .04, .01, 311, 8, .6)
    e = np.minimum(np.minimum(fu, 1 - fu) * 3.2, np.minimum(fv, 1 - fv)); a = mix(a, flat(S, (84, 76, 92)), np.clip(1 - e / .10, 0, 1) * .85); a = mix(a, flat(S, (110, 98, 108)), noise(S, 60, 312, aniso=(9, .5)) ** 3 * .45); put('brick', a)
def frame(a, g, segs, c, seed): m = rects(segs); w = flat(S, c) * (.84 + .3 * noise(S, 30, seed, aniso=(8, .7)))[..., None]; return mix(a, w, m), g * (1 - m)
def konbini():
    r = rng(320); im = pil(grad((250, 255, 250), (216, 240, 238), .8)); d = ImageDraw.Draw(im)
    for i in range(5): y = 70 + i * 17; d.polygon([(90 + i * 34, y), (934 - i * 34, y), (940 - i * 34, y + 7), (84 + i * 34, y + 7)], fill=(255, 255, 255))
    d.rectangle((60, 190, 964, 430), fill=(188, 222, 230))                                                                  # drinks fridge along the back wall
    for q in range(3):
        x = 66
        while x < 950: c = SNACK[r.integers(len(SNACK))]; w = int(r.integers(13, 20)); y1 = 262 + q * 80; d.rounded_rectangle((x, y1 - 56, x + w, y1), 4, fill=c); d.rectangle((x + 3, y1 - 36, x + w - 3, y1 - 22), fill=(250, 250, 250)); x += w + 4
        d.rectangle((60, 264 + q * 80, 964, 271 + q * 80), fill=(150, 176, 190))
    for x in range(60, 965, 151): d.rectangle((x - 4, 190, x + 4, 432), fill=(112, 130, 150))
    for q in range(3):                                                                                                         # shelves of snacks
        y1 = 560 + q * 92; x = 110 - q * 26
        while x < 900 + q * 20: c = SNACK[r.integers(len(SNACK))]; w = int(r.integers(30, 58)); h = int(r.integers(44, 72)); d.rounded_rectangle((x, y1 - h, x + w, y1), 9, fill=c); d.ellipse((x + w * .2, y1 - h * .8, x + w * .8, y1 - h * .35), fill=sh(c, 1.35)); x += w + 5
        d.rectangle((90 - q * 26, y1, 930 + q * 22, y1 + 10), fill=(246, 248, 248)); d.rectangle((90 - q * 26, y1 + 10, 930 + q * 22, y1 + 20), fill=(236, 196, 70))
    person(d, 770, 860, 520, (70, 84, 120), r); d.rectangle((738, 470, 802, 640), fill=(214, 226, 236)); person(d, 250, 880, 470, (92, 70, 96), r)
    for x, y, w, h, c in [(70, 800, 150, 130, (236, 84, 72)), (236, 820, 120, 110, (250, 214, 90)), (560, 806, 170, 124, (70, 150, 120)), (748, 826, 110, 104, (246, 246, 240)), (872, 800, 92, 130, (232, 130, 160))]: d.rectangle((x, y, x + w, y + h), fill=c); d.rectangle((x + 12, y + 14, x + w - 12, y + 40), fill=(255, 255, 250)); d.ellipse((x + w * .3, y + h * .42, x + w * .7, y + h * .88), fill=sh(c, .7))
    a = paint(arr(im), 2600, 30, 9, 90, .03, .008, 321, 30, .62); g = np.clip(.62 + .4 * a.mean(2), 0, 1); a, g = frame(a, g, [(0, 0, 26, S), (S - 26, 0, S, S), (0, 0, S, 56), (0, 936, S, S), (500, 0, 524, S), (0, 452, S, 466)], (196, 206, 216), 322); put('konbini', a, g)
def izakaya():
    r = rng(330); im = pil(grad((255, 196, 108), (206, 92, 48), 1.1)); d = ImageDraw.Draw(im)
    for x in range(20, S, 58): d.rectangle((x, 60, x + 8, 560), fill=(150, 78, 42))
    for q, y in enumerate((300, 440)):                                                                                        # bottles
        x = 50
        while x < 960: c = [(70, 110, 80), (120, 60, 40), (60, 70, 110), (236, 220, 190), (160, 50, 44)][r.integers(5)]; w = int(r.integers(20, 32)); h = int(r.integers(70, 104)); d.rounded_rectangle((x, y - h, x + w, y), 7, fill=c); d.rectangle((x + w * .3, y - h - 22, x + w * .7, y - h + 4), fill=sh(c, .8)); d.rectangle((x + 3, y - h * .6, x + w - 3, y - h * .25), fill=(244, 226, 184)); x += w + int(r.integers(5, 16))
        d.rectangle((20, y, S - 20, y + 14), fill=(104, 52, 34))
    for i in range(11): x = 70 + i * 84; w = 46; h = int(r.integers(120, 160)); d.rectangle((x, 70, x + w, 70 + h), fill=(255, 244, 212)); [d.rectangle((x + 12 + (k % 2) * 4, 84 + k * 19, x + w - 12 - (k % 3) * 3, 92 + k * 19), fill=(96, 34, 34)) for k in range(h // 22)]
    for x in (170, 512, 854): d.ellipse((x - 46, 96, x + 46, 236), fill=(240, 66, 40)); d.ellipse((x - 26, 120, x + 10, 214), fill=(255, 142, 80)); d.rectangle((x - 24, 84, x + 24, 100), fill=(40, 22, 28)); d.rectangle((x - 24, 232, x + 24, 246), fill=(40, 22, 28))
    person(d, 620, 850, 500, (250, 240, 224), r); d.ellipse((586, 350, 654, 440), fill=(224, 160, 120)); d.rectangle((584, 356, 656, 376), fill=(60, 90, 160))                     # cook with a headband
    d.rectangle((0, 640, S, 692), fill=(176, 104, 58)); d.rectangle((0, 692, S, 930), fill=(112, 58, 38)); [d.rectangle((x, 700, x + 5, 930), fill=(84, 42, 32)) for x in range(0, S, 46)]
    for x in range(60, 1000, 88): d.ellipse((x, 618, x + 34, 646), fill=(240, 236, 222))
    for x, h in ((180, 470), (360, 440), (800, 480)): c = sh((76, 48, 66), r.uniform(.85, 1.2)); person(d, x, 1000, h + 130, c, r)
    a = paint(arr(im), 2800, 40, 11, 90, .04, .012, 331, 30, .68); g = np.clip(.30 + .85 * a.mean(2), 0, 1); a, g = frame(a, g, [(0, 0, 40, S), (S - 40, 0, S, S), (0, 0, S, 54), (0, 950, S, S), (S // 2 - 16, 0, S // 2 + 16, S)], (70, 42, 38), 332); put('izakaya', a, g)
def cafe():
    r = rng(340); im = pil(grad((255, 214, 146), (150, 110, 92), .8)); d = ImageDraw.Draw(im); d.rectangle((0, 120, S, 470), fill=(58, 104, 106)); [d.line((x, 120, x, 470), fill=(48, 88, 92), width=4) for x in range(0, S, 40)]
    for x, y, w, h in ((90, 170, 130, 170), (270, 200, 100, 110), (640, 170, 150, 120), (830, 190, 110, 150)): d.rectangle((x, y, x + w, y + h), fill=(196, 150, 90)); d.rectangle((x + 10, y + 10, x + w - 10, y + h - 10), fill=[(236, 214, 170), (180, 92, 70), (92, 134, 150), (230, 190, 120)][r.integers(4)])
    for x in (150, 400, 640, 880): d.line((x, 40, x, 190), fill=(40, 30, 40), width=5); d.pieslice((x - 52, 168, x + 52, 272), 180, 360, fill=(220, 150, 70)); d.ellipse((x - 20, 206, x + 20, 246), fill=(255, 250, 220))
    for x, f in ((240, 1), (760, -1)):
        d.rectangle((x - 120, 700, x + 120, 722), fill=(132, 76, 48)); d.rectangle((x - 10, 722, x + 10, 930), fill=(96, 56, 42)); d.rounded_rectangle((x + 10, 662, x + 46, 700), 8, fill=(250, 246, 236))
        for q in (-1, 1): X = x + q * 170; c = sh([(150, 70, 76), (64, 84, 130), (196, 160, 110), (74, 104, 90)][r.integers(4)], .9); d.ellipse((X - 40, 478, X + 40, 572), fill=sh((70, 44, 50), 1)); d.ellipse((X - 30 + q * -8, 494, X + 28 + q * -8, 574), fill=(232, 178, 142)); d.rounded_rectangle((X - 66, 566, X + 66, 800), 44, fill=c); d.rectangle((X - 74, 780, X + 74, 930), fill=(92, 50, 42))
    for x in (40, 500, 985):
        for k in range(26): q = r.uniform(0, 6.28); R_ = r.uniform(20, 92); d.ellipse((x + np.cos(q) * R_ - 26, 800 + np.sin(q) * R_ * 1.1 - 16, x + np.cos(q) * R_ + 26, 800 + np.sin(q) * R_ * 1.1 + 16), fill=sh((78, 138, 92), r.uniform(.6, 1.3)))
    a = paint(arr(im), 2600, 44, 12, 90, .04, .012, 341, 36, .7); g = np.clip(.28 + .8 * a.mean(2), 0, 1); a, g = frame(a, g, [(0, 0, 44, S), (S - 44, 0, S, S), (0, 0, S, 60), (0, 920, S, S), (S // 2 - 18, 0, S // 2 + 18, S), (0, 300, S, 314)], (54, 70, 76), 342); put('cafe', a, g)
def arcade():
    r = rng(350); im = pil(grad((255, 120, 200), (96, 54, 170), .9)); d = ImageDraw.Draw(im)
    for i in range(7): c = [(255, 240, 250), (120, 240, 255), (255, 220, 110)][i % 3]; d.line((0, 80 + i * 26, S, 60 + i * 26), fill=c, width=7)
    for j in range(4):
        x = 36 + j * 242; c = [(246, 70, 110), (70, 200, 230), (250, 200, 70), (150, 110, 240)][j]; d.rounded_rectangle((x, 270, x + 224, 940), 26, fill=sh(c, .85)); d.rounded_rectangle((x + 10, 282, x + 214, 346), 14, fill=(255, 250, 236)); d.rectangle((x + 26, 300, x + 198, 328), fill=c); d.rectangle((x + 18, 360, x + 206, 720), fill=(255, 236, 250)); d.rectangle((x + 18, 360, x + 206, 378), fill=(255, 255, 255)); d.line((x + 112, 378, x + 112, 470), fill=(120, 110, 140), width=7); d.arc((x + 84, 462, x + 140, 530), 180, 360, fill=(120, 110, 140), width=8)
        for k in range(26): X, Y = x + 34 + r.uniform(0, 150), 590 + r.uniform(0, 112); q = SNACK[r.integers(len(SNACK))]; w = r.uniform(24, 36); d.ellipse((X - w * .4, Y - w, X, Y - w * .4), fill=q); d.ellipse((X + w * .4, Y - w, X + w * .8, Y - w * .4), fill=q); d.ellipse((X - w * .5, Y - w * .8, X + w, Y + w * .6), fill=q); d.ellipse((X, Y - w * .3, X + 5, Y - w * .3 + 6), fill=(40, 30, 50)); d.ellipse((X + w * .5, Y - w * .3, X + w * .5 + 5, Y - w * .3 + 6), fill=(40, 30, 50))
        d.rounded_rectangle((x + 18, 738, x + 206, 800), 10, fill=(250, 246, 255)); d.ellipse((x + 44, 752, x + 78, 786), fill=(236, 60, 70)); d.ellipse((x + 96, 752, x + 130, 786), fill=(250, 210, 70)); d.rectangle((x + 60, 836, x + 164, 916), fill=(50, 36, 70))
    a = paint(arr(im), 2200, 26, 8, 90, .03, .01, 351, 30, .55); g = np.clip(.5 + .6 * a.mean(2), 0, 1); a, g = frame(a, g, [(0, 0, 24, S), (S - 24, 0, S, S), (0, 0, S, 50), (0, 956, S, S)], (90, 70, 130), 352); put('arcade', a, g)
def balcony():
    r = rng(360); wall = (112, 110, 138); im, d = canvas(wall); gm = Image.new('L', (S, S), 0); gd = ImageDraw.Draw(gm); n = 3; w = S / n
    for j in range(n):
        for i in range(n):
            x, y = i * w, j * w; on = r.random() < .62; c = [(255, 214, 138), (255, 190, 104), (214, 238, 236), (250, 226, 170)][r.integers(4)]; k = r.uniform(.82, 1) if on else 0
            d.rectangle((x, y, x + w, y + 16), fill=sh(wall, .5)); d.rectangle((x + 34, y + 60, x + w - 30, y + 318), fill=sh(c, k) if on else (40, 44, 74)); gd.rectangle((x + 34, y + 60, x + w - 30, y + 318), fill=int(235 * k))
            if on:
                for q in range(10): X = x + 34 + q * 8; d.rectangle((X, y + 60, X + 4, y + 318), fill=sh(c, k * .8)); X = x + w - 30 - q * 7; d.rectangle((X - 3, y + 60, X, y + 318), fill=sh(c, k * .78))
                if r.random() < .5: X = x + w * r.uniform(.4, .62); person(d, X, y + 360, 236, sh(c, .34), r); person(gd, X, y + 360, 236, 30, r)
            else: d.polygon([(x + 60, y + 318), (x + 150, y + 60), (x + 196, y + 60), (x + 106, y + 318)], fill=(62, 70, 108))
            d.rectangle((x + w / 2 - 5, y + 60, x + w / 2 + 5, y + 318), fill=(206, 208, 220)); gd.rectangle((x + w / 2 - 5, y + 60, x + w / 2 + 5, y + 318), fill=0); d.rectangle((x + 28, y + 52, x + w - 24, y + 62), fill=(196, 198, 214))
            if r.random() < .55:                                                                                               # laundry
                d.line((x + 20, y + 92, x + w - 16, y + 92), fill=(220, 220, 230), width=4)
                for q in range(int(r.integers(2, 5))): X = x + 44 + q * 62 + r.uniform(0, 14); c2 = SNACK[r.integers(len(SNACK))]; c2 = sh(c2, .8); hh = r.uniform(58, 104); d.polygon([(X, y + 94), (X + 46, y + 94), (X + 43, y + 94 + hh), (X + 3, y + 94 + hh)], fill=c2); gd.rectangle((X, y + 92, X + 46, y + 94 + hh), fill=20)
            py = y + 232; d.rectangle((x + 6, py, x + w - 6, y + w - 4), fill=sh(wall, 1.22)); gd.rectangle((x + 6, py, x + w - 6, y + w), fill=0); d.rectangle((x + 2, py - 9, x + w - 2, py + 4), fill=(210, 212, 226)); [d.line((x + 20 + q * 22, py + 8, x + 20 + q * 22, y + w - 10), fill=sh(wall, 1.02), width=4) for q in range(14)]
            if r.random() < .6: X = x + r.choice([24, w - 104]); d.rounded_rectangle((X, py - 62, X + 82, py + 2), 5, fill=(206, 206, 214)); d.ellipse((X + 8, py - 56, X + 56, py - 6), fill=(112, 112, 134)); gd.rectangle((X, py - 64, X + 82, py), fill=0)
            if r.random() < .4: [d.ellipse((X, py - r.uniform(14, 48), X + r.uniform(26, 44), py + 4), fill=sh((84, 140, 96), r.uniform(.6, 1.2))) for X in x + 110 + r.uniform(-10, 90, 9)]
        for i in range(n): d.rectangle((i * w - 6, j * w, i * w + 6, (j + 1) * w), fill=sh(wall, .78))
    a = arr(im); a = mix(a, a * .72, noise(S, 70, 361, aniso=(8, .5)) ** 2 * .8); put('balcony', paint(a, 4200, 26, 7, 90, .04, .01, 362, 20, .55), blur(arr(gm), 1.2))
def ribbon():
    r = rng(370); wall = (70, 78, 112); im, d = canvas(wall); gm = Image.new('L', (S, S), 0); gd = ImageDraw.Draw(gm); n = 3; w = S / n
    for j in range(n):
        y0, y1 = j * w + 54, j * w + 290; base = [(206, 238, 234), (255, 226, 160), (190, 224, 246)][r.integers(3)]
        for i in range(6):
            x = i * S / 6; on = r.random() < .74; k = r.uniform(.72, 1) if on else .0; d.rectangle((x, y0, x + S / 6, y1), fill=sh(base, k) if on else (34, 42, 74)); gd.rectangle((x, y0, x + S / 6, y1), fill=int(215 * k))
            if on:
                for q in range(3): d.polygon([(x + 12 + q * 8, y0 + 18 + q * 20), (x + S / 6 - 12 - q * 8, y0 + 18 + q * 20), (x + S / 6 - 18 - q * 8, y0 + 26 + q * 20), (x + 18 + q * 8, y0 + 26 + q * 20)], fill=(255, 255, 250))
                if r.random() < .55: hb = r.uniform(.25, .8) * (y1 - y0); [(d.rectangle((x, y0 + q, x + S / 6, y0 + q + 5), fill=sh(base, k * .70)), gd.rectangle((x, y0 + q, x + S / 6, y0 + q + 5), fill=int(130 * k))) for q in range(0, int(hb), 10)]
                d.rectangle((x + 14, y1 - 52, x + S / 6 - 30, y1), fill=sh((74, 78, 104), 1)); d.rectangle((x + 40, y1 - 92, x + 96, y1 - 54), fill=(60, 64, 92)); gd.rectangle((x + 14, y1 - 52, x + S / 6 - 30, y1), fill=40)
                if r.random() < .4: person(d, x + 110, y1 + 50, 210, (60, 60, 92), r); person(gd, x + 110, y1 + 50, 210, 30, r)
            d.rectangle((x - 6, y0, x + 6, y1), fill=(150, 156, 184)); gd.rectangle((x - 6, y0, x + 6, y1), fill=0)
        d.rectangle((0, y0 - 12, S, y0), fill=(168, 174, 200)); d.rectangle((0, y1, S, y1 + 52), fill=wall); d.rectangle((0, y1, S, y1 + 12), fill=(140, 146, 176)); gd.rectangle((0, y1, S, y1 + 52), fill=0)
    a = arr(im); a = mix(a, a * .74, noise(S, 80, 371, aniso=(8, .5)) ** 2 * .7); put('ribbon', paint(a, 3800, 28, 8, 90, .035, .01, 372, 14, .55), blur(arr(gm), 1.2))

def rock():
    """Cliff: tall slabs, each catching the light on its upper left, split by dark cracks."""
    r = rng(380); n = 52; P = r.uniform(0, S, (n, 2)); tone = r.uniform(.70, 1.20, n); hue = r.normal(0, .016, (n, 3)); A = np.full((S, S), 1e9, np.float32); B = A.copy(); I = np.zeros((S, S), int); gx = np.zeros((S, S), np.float32); gy = gx.copy()
    wx = (fbm(S, 170, 381) - .5) * 120; wy = (fbm(S, 170, 386) - .5) * 120
    for i, (px, py) in enumerate(P):
        dx = (xx + wx - px + S / 2) % S - S / 2; dy = (yy + wy - py + S / 2) % S - S / 2; d = np.hypot(dx * 1.45, dy * .72).astype(np.float32); m = d < A; B = np.where(m, A, np.minimum(B, d)); I[m] = i; gx[m] = dx[m]; gy[m] = dy[m]; A = np.minimum(A, d)
    e = B - A; a = flat(S, (134, 126, 146)) * tone[I][..., None] + hue[I]; a *= np.clip(1.02 - gx / 420 - gy / 620, .62, 1.36)[..., None]; a *= (.86 + .26 * noise(S, 34, 388, aniso=(5, .8)))[..., None]
    a = paint(a, 3000, 92, 30, 78, .06, .012, 382, 16, .85); a = paint(a, 4600, 40, 11, 70, .08, .014, 383, 26, .75); ck = np.clip(1 - e / 9, 0, 1) * (.45 + .55 * noise(S, 90, 384)); hi = np.clip(np.roll(np.clip(1 - e / 9, 0, 1), (7, 5), (0, 1)) - ck * 1.6, 0, 1); a = mix(a, flat(S, (204, 198, 214)), hi * .50); a = mix(a, flat(S, (44, 38, 60)), ck * .92)
    moss = np.clip(fbm(S, 190, 385) * 1.9 - .95, 0, 1) * np.clip(.35 - gy / 160, 0, 1); a = mix(a, flat(S, (92, 120, 92)), moss * .62); put('rock', paint(a, 1600, 22, 9, None, .05, .012, 387, 60, .55))
def glass():
    """Curtain wall, three floors high: cold panes that pick up the sky and neon, a few offices still lit."""
    r = rng(390); n = 6; w = S / n; k = np.clip(fbm(S, 620, 391) * .8 + .35 * (1 - yy / S) - .1 + .22 * np.sin((xx + yy * .55) / S * 6.2832 * 2), 0, 1); a = mix(flat(S, (26, 34, 76)), flat(S, (84, 150, 176)), k); a = mix(a, flat(S, (214, 96, 168)), np.clip(fbm(S, 420, 392) * 1.8 - 1.05, 0, 1) * .55); ix = (xx // w).astype(int); iy = (yy // w).astype(int); a *= (1 + r.uniform(-.16, .16, (n, n)))[iy, ix][..., None]; g = np.zeros((S, S), np.float32)
    for j in range(n // 2):
        run = 0
        for i in range(n):
            if run <= 0 and r.random() < .34: run = int(r.integers(1, 4)); c = col(*[(255, 222, 150), (206, 240, 236), (255, 200, 130)][r.integers(3)])
            if run > 0:
                run -= 1; m = (ix == i) & (iy // 2 == j); t = ((yy - j * 2 * w) / (2 * w))[..., None]; lit = c * (1.02 - .42 * t) * r.uniform(.8, 1.02); a = np.where(m[..., None], mix(a, np.broadcast_to(lit, a.shape), .90), a); g[m] = .86
                im = Image.new('L', (S, S), 0); d = ImageDraw.Draw(im); X = (i + r.uniform(.28, .72)) * w; Y = (j * 2 + 2) * w; d.rectangle((i * w + 12, Y - 66, i * w + w * r.uniform(.5, .9), Y), fill=150)
                if r.random() < .62: person(d, X, Y + 40, r.uniform(250, 285), 230, r)
                q = (arr(im) * m)[..., None]; a *= 1 - .62 * q; g *= 1 - .55 * q[..., 0]
    a = paint(a, 2600, 60, 13, 62, .03, .008, 393, 10, .5); fv = (xx % w) / w; fh = (yy % w) / w; big = ((yy % (2 * w)) / (2 * w)); bar = np.maximum(np.clip(1 - np.minimum(fv, 1 - fv) * w / 5, 0, 1), np.clip(1 - np.minimum(fh, 1 - fh) * w / 3, 0, 1) * .55); slab = np.clip(1 - np.minimum(big, 1 - big) * 2 * w / 15, 0, 1); a = mix(a, flat(S, (44, 52, 92)), np.maximum(bar, slab) * .95); a = mix(a, flat(S, (150, 178, 206)), np.roll(slab, 12, 0) * np.clip(1 - slab, 0, 1) * .55); g *= 1 - np.maximum(bar, slab); put('glass', a, g)
def posters():
    """Back-lane wall buried under old flyers. Shapes only, no lettering to read."""
    r = rng(400); im = pil(flat(S, (104, 100, 122)) * (.9 + .2 * fbm(S, 200, 401))[..., None]); d = ImageDraw.Draw(im); C = [(226, 66, 84), (244, 190, 70), (52, 150, 160), (246, 240, 226), (240, 120, 160), (80, 88, 170), (40, 36, 56), (116, 190, 130)]
    for q in range(64):
        w = int(r.integers(120, 236)); h = int(w * r.uniform(1.25, 1.5)); t = Image.new('RGBA', (w, h), C[r.integers(8)] + (255,)); e = ImageDraw.Draw(t); c1 = C[r.integers(8)]; c2 = C[r.integers(8)]; k = r.integers(6)
        if k == 0: e.ellipse((w * .16, h * .14, w * .84, h * .14 + w * .68), fill=c1)
        elif k == 1: [e.arc((w * (.5 - q * .11) - 4, h * .66 - w * q * .11, w * (.5 + q * .11) + 4, h * .66 + w * q * .11), 180, 360, fill=c1 if q % 2 else c2, width=int(w * .07)) for q in range(1, 5)]; [e.ellipse((w * u, h * v, w * u + w * .07, h * v + w * .07), fill=c2) for u, v in ((.2, .14), (.46, .08), (.72, .16))]
        elif k == 2: e.polygon([(0, h * .7), (w * .4, h * .25), (w * .62, h * .52), (w * .76, h * .38), (w, h * .7)], fill=c1); e.ellipse((w * .62, h * .08, w * .84, h * .08 + w * .22), fill=c2)
        elif k == 3: e.pieslice((w * .14, h * .2, w * .86, h * .74), 0, 180, fill=c1); [e.arc((w * (.3 + i * .14), h * .12, w * (.42 + i * .14), h * .34), 90, 270, fill=c2, width=6) for i in range(3)]
        elif k == 4: e.ellipse((w * .26, h * .18, w * .74, h * .52), fill=c1); e.polygon([(w * .26, h * .34), (w * .28, h * .08), (w * .46, h * .2)], fill=c1); e.polygon([(w * .74, h * .34), (w * .72, h * .08), (w * .54, h * .2)], fill=c1); [e.ellipse((w * x, h * .31, w * x + 12, h * .31 + 14), fill=c2) for x in (.38, .57)]
        else: [e.rectangle((0, h * (.1 + i * .12), w, h * (.15 + i * .12)), fill=c1) for i in range(5)]
        for i in range(int(r.integers(2, 5))): e.rectangle((w * .12, h * (.76 + i * .055), w * r.uniform(.5, .88), h * (.785 + i * .055)), fill=c2 if i else c1)
        e.rectangle((0, 0, w - 1, h - 1), outline=(250, 246, 236, 255), width=5); t = t.rotate(r.normal(0, 4), expand=True, resample=Image.BICUBIC); x, y = int(r.integers(0, S)), int(r.integers(0, S))
        for ox in (0, -S):
            for oy in (0, -S): im.paste(t, (x + ox, y + oy), t)
    a = arr(im); a = mix(a, flat(S, (112, 106, 126)), np.clip(noise(S, 70, 402) * 2.6 - 1.75, 0, 1) * .85); a = mix(a, a * .62, noise(S, 60, 403, aniso=(9, .5)) ** 2 * .8); put('posters', paint(a, 3000, 34, 11, 90, .05, .014, 404, 40, .6))

LAYERS = [('plaster', plaster), ('woodv', lambda: planks('woodv', True, 8, (96, 64, 54), 10)), ('woodh', lambda: planks('woodh', False, 7, (104, 74, 62), 20, 5, True)), ('beam', lambda: planks('beam', True, 1, (84, 54, 46), 30, 1)), ('roof', roof), ('paving', paving), ('stonewall', stonewall),
  ('shoji', shoji), ('lattice', lattice), ('sudare', sudare), ('shopfront', shopfront), ('asphalt', asphalt), ('concrete', concrete), ('cloth', cloth), ('grass', grass), ('dirt', dirt), ('officeA', lambda: facade('officeA', 8, 10, (52, 54, 84), 230, .55)), ('officeB', lambda: facade('officeB', 5, 7, (92, 84, 104), 240, .5, True)),
  ('shutter', shutter), ('tile', tile), ('lacquer', lacquer), ('rafters', rafters), ('rice', rice), ('paper', paper), ('shojiman', lambda: shoji('shojiman', sil_person, 250)), ('flat', flatwash), ('brick', brick), ('konbini', konbini), ('izakaya', izakaya), ('cafe', cafe), ('arcade', arcade), ('balcony', balcony), ('ribbon', ribbon), ('rock', rock), ('glass', glass), ('posters', posters)]
C = BUILD + 'tiles/'
def one(i):
    import os, time; n, f = LAYERS[i]; p = C + n + '.npz'
    if os.path.exists(p) and n not in sys.argv[1:]: z = np.load(p); return z['c'], z['g']
    f(); c, g = OUT[n]; np.savez(p, c=c.astype(np.float32), g=g.astype(np.float32)); return c, g
if __name__ == '__main__':
    import multiprocessing as mp, time, os
    os.makedirs(C, exist_ok=True); t = time.time()
    with mp.get_context('fork').Pool(8) as p: res = p.map(one, range(len(LAYERS)), 1)
    N = S // 2; K = 6; strip = np.zeros((N * -(-len(LAYERS) // K), N * K, 4), np.uint8); strip[..., 3] = 255
    for i, (c, g) in enumerate(res): y, x = i // K * N, i % K * N; strip[y:y + N, x:x + N, :3] = (c * 255 + .5).astype(np.uint8); strip[y:y + N, x:x + N, 3] = (255 - g * 127).astype(np.uint8)
    Image.fromarray(strip).save('world/assets/paint/surfaces.webp', quality=86, method=5, exact=True)
    print(len(LAYERS), 'layers', round(time.time() - t), 's')
    sh = Image.new('RGB', (N * 7 // 2, N * 4 // 2))
    for i, (c, g) in enumerate(res): sh.paste(pil(c).resize((N // 2, N // 2), Image.LANCZOS), ((i % 7) * N // 2, (i // 7) * N // 2))
    sh.save(BUILD + 'surfaces.png')
