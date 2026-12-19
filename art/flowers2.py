"""Paints the lower row of flowers.webp: 4 bluebonnets, 5 orange-red paintbrush, 6 marigolds, 7 red rhododendron.
The upper row comes from foliage.py, run that first; it is copied over untouched. All places and sizes are in tile pixels (0..512)."""
import os, numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
from brush import BUILD
HERE = os.path.dirname(os.path.abspath(__file__)); SHEET = os.path.join(HERE, '../world/assets/paint/flowers.webp')
N = 512; F = 4; T = N * F; UP = np.array([-.55, -.83])
def shd(c, k):
    """Darker goes violet, lighter goes warm."""
    c = np.array(c, float); c = c * np.array([k, k * .97, k + (1 - k) * .28]) if k < 1 else c + (255 - c) * (k - 1) * np.array([1, .92, .72]); return tuple(int(v) for v in np.clip(c, 0, 255))
def spine(x, y, an, L, bend, n): t = np.linspace(0, 1, n); q = np.deg2rad(an) + bend * t; d = np.stack([np.cos(q), np.sin(q)], 1); return t, np.array([x, y], float) + np.concatenate([[[0., 0.]], np.cumsum(d[1:] * L / (n - 1), 0)]), np.stack([-d[:, 1], d[:, 0]], 1)
class Ink:
    def __init__(s): s.im = Image.new('RGBA', (T, T), (0, 0, 0, 0)); s.d = ImageDraw.Draw(s.im)
    def poly(s, p, c): s.d.polygon([(float(x) * F, float(y) * F) for x, y in p], fill=(*c, 255))
    def oval(s, x, y, a, b, c, an=0., n=22): t = np.linspace(0, 2 * np.pi, n, endpoint=False); q = np.deg2rad(an); X, Y = a * np.cos(t), b * np.sin(t); s.poly(np.stack([x + X * np.cos(q) - Y * np.sin(q), y + X * np.sin(q) + Y * np.cos(q)], 1), c)
    def tape(s, p, w0, w1, c): p = np.asarray(p, float); d = np.gradient(p, axis=0); d /= np.hypot(d[:, 0], d[:, 1])[:, None] + 1e-6; m = np.stack([-d[:, 1], d[:, 0]], 1) * np.linspace(w0, w1, len(p))[:, None] / 2; s.poly(np.concatenate([p + m, (p - m)[::-1]]), c)
    def leaf(s, x, y, an, L, w, c, bend=0., k=(1.14, .80), pw=.7, n=13):
        """Two halves, the one towards the light is brighter."""
        t, c0, m = spine(x, y, an, L, bend, n); q = m * (w / 2 * np.sin(np.pi * t ** pw))[:, None]; up = m.mean(0) @ UP > 0; s.poly(np.concatenate([c0 + q, c0[::-1]]), shd(c, k[0] if up else k[1])); s.poly(np.concatenate([c0 - q, c0[::-1]]), shd(c, k[1] if up else k[0]))
def stem(p, x0, x1, y1, w, c, bow=1.5, y0=516):
    t = np.linspace(0, 1, 24); q = np.stack([x0 + (x1 - x0) * t ** bow, y0 + (y1 - y0) * t], 1); p.tape(q, w, w * .6, shd(c, .84)); p.tape(q - (w * .16, 0), w * .42, w * .24, shd(c, 1.12)); return q
def on(q, y): i = np.argsort(q[:, 1]); return float(np.interp(y, q[i, 1], q[i, 0]))

def bluebonnet():
    p = Ink(); r = np.random.default_rng(11); G = (92, 144, 82); BLUE = (72, 88, 198)
    def palm(x, y, R, an, k=1., n=7):
        for q in sorted(np.linspace(-112, 112, n), key=lambda q: -abs(q)): p.leaf(x, y, an + q + r.normal(0, 5), R * (1 - .28 * abs(q) / 112) * r.uniform(.92, 1.08), R * .27, shd(G, k * r.uniform(.94, 1.06)), r.normal(0, .25))
    def floret(x, y, z, u, s):
        k = 1.05 - .17 * u + r.normal(0, .05)
        if s < .13: p.oval(x, y, z * .7, z * .95, shd((226, 232, 214), k - .1)); p.oval(x - z * .2, y - z * .25, z * .4, z * .5, (250, 251, 244)); return
        c = np.array(BLUE) * (1 - .0) if s > .30 else np.array(BLUE) * .55 + np.array((196, 206, 244)) * .45
        p.oval(x + u * 2, y + z * .42, z * .66, z * .48, shd(c, k * .66)); p.oval(x + z * .36, y - z * .10, z * .54, z * .64, shd(c, k * .88), 20); p.oval(x - z * .36, y - z * .10, z * .54, z * .64, shd(c, k * 1.02), -20); p.oval(x - z * .42, y - z * .36, z * .30, z * .22, shd(c, k + .30), -20)
        if s > .24: p.oval(x, y - z * .06, z * .19, z * .32, (178, 92, 160) if s > .72 and r.random() < .3 else (250, 250, 255))
    S = [(150, 74, 150, 132, 25), (352, 440, 128, 140, 26), (200, 150, 62, 158, 29), (312, 356, 44, 164, 30), (246, 258, 18, 178, 32), (226, 214, 206, 120, 24), (296, 300, 232, 112, 23)]
    [palm(x, y, R, an, .84) for x, y, R, an in ((96, 420, 62, -110), (420, 410, 64, -70), (180, 380, 58, -95), (340, 372, 58, -85), (258, 400, 60, -90))]
    for x0, x1, y1, L, R in S:
        q = stem(p, x0, x1, y1, 7, (104, 146, 84)); m = int(L / 8.5)
        for s in np.linspace(0, 1, m):                                                               # from the white tip down
            y = y1 + s * L; x = on(q, y); rad = R * s ** .72 * (1 - .22 * max(0, (s - .82) / .18)); z = 4.6 + 7.2 * s ** .6; n = 1 if s < .06 else 3 if s < .3 else 5
            for u in sorted(np.linspace(-1, 1, n) + r.normal(0, .09, n) if n > 1 else [0.], key=lambda u: -abs(u)): floret(x + u * rad, y + abs(u) * 5 + r.normal(0, 1.4), z, u, s)
    for x, y, R, an in ((60, 470, 60, -100), (450, 466, 60, -78), (132, 446, 62, -92), (384, 448, 62, -84), (214, 452, 58, -100), (312, 450, 60, -82), (262, 480, 54, -90), (170, 496, 48, -80), (350, 496, 48, -100)): p.tape([(x, y), (256 + (x - 256) * .66, 516)], 4, 5, shd(G, .78)); palm(x, y, R, an, 1.04)
    return p.im
def paintbrush():
    p = Ink(); r = np.random.default_rng(22); G = (98, 136, 88); RED = (232, 82, 46)
    def bract(x, y, an, L, w, k):
        for q, l in ((-21, .76), (21, .76), (0, 1.)): c = shd(RED, k * r.uniform(.94, 1.06)); p.leaf(x, y, an + q, L * l, w * .52, c, np.deg2rad(q) * .5, (1.10, .84), .95); X = np.array([x, y]) + np.array([np.cos(np.deg2rad(an + q * 1.2)), np.sin(np.deg2rad(an + q * 1.2))]) * L * l * .66; p.leaf(*X, an + q * 1.3, L * l * .33, w * .30, shd((252, 148, 78), min(1.1, k)), 0, (1.12, .92))
    def head(x, y, h, w):
        for s in np.linspace(1, 0, 8):
            n = 3 if s > .9 else 5 if s > .5 else 6; cy = y - h * s * .70; sp = 66 - 46 * s
            for u in sorted(np.linspace(-1, 1, n) + r.normal(0, .07, n), key=lambda u: -abs(u)): bract(x + u * w * .10, cy, -90 + u * sp, h * (.40 - .05 * abs(u)) * r.uniform(.9, 1.1), w * .30, 1.03 - .15 * u - .10 * (1 - s))
            if .2 < s < .9: u = r.uniform(-.8, .8); p.leaf(x + u * 4, cy, -90 + u * sp, h * .40, 5, (208, 210, 128), 0, (1.15, .9))
    S = [(150, 78, 206, 112, 80), (352, 432, 196, 112, 80), (196, 160, 142, 126, 88), (316, 350, 128, 128, 90), (252, 256, 124, 136, 94), (214, 226, 292, 96, 70), (300, 316, 296, 98, 72)]
    for x0, x1, yb, h, w in S:
        q = stem(p, x0, x1, yb - 8, 7, (128, 124, 88))
        for i, y in enumerate(np.arange(yb + 16, 505, 27)): sd = 1 if i % 2 else -1; p.leaf(on(q, y), y + 8, -90 + sd * r.uniform(34, 56), r.uniform(46, 66), 11, shd(G, r.uniform(.9, 1.1)), sd * .35)
        head(x1, yb, h, w)
    for x in np.linspace(96, 420, 24): p.leaf(x + r.normal(0, 6), 516, -90 + (x - 256) * .14 + r.normal(0, 10), r.uniform(60, 130), 11, shd(G, r.uniform(.8, 1.1)), r.normal(0, .3))
    return p.im
def marigold():
    p = Ink(); r = np.random.default_rng(33); G = (78, 128, 74); OR, DO, YE = (242, 138, 38), (228, 100, 34), (250, 200, 62)
    def fern(x, y, an, L, k=1.):
        t, c, m = spine(x, y, an, L, r.normal(0, .35), 8); p.tape(c, 4, 2, shd(G, k * .8))
        for i in range(1, 8):
            for sd in (-1, 1): p.leaf(*c[i], an + sd * 48, L * (.36 - .022 * abs(i - 3)), L * .105, shd(G, k * r.uniform(.92, 1.08)), -sd * .4)
        p.leaf(*c[-1], an, L * .3, L * .11, shd(G, k))
    def pom(x, y, R, c, sq=.9):
        p.oval(x, y + R * .04, R * .96, R * sq * .96, shd(c, .58))
        for j, (rad, n, l) in enumerate(((1., 17, .42), (.82, 16, .42), (.63, 13, .40), (.44, 10, .36), (.26, 7, .30), (.08, 4, .24))):
            for i in r.permutation(n):
                a = 2 * np.pi * (i + .5 * (j % 2) + r.normal(0, .12)) / n; d = np.array([np.cos(a), np.sin(a)]); nr = np.array([-d[1], d[0]]); b = np.array([x, y - R * .05 * j]) + d * R * max(0, rad - l) * (1, sq); w = np.pi * R * max(rad, .22) / n * 1.5; e = R * l * r.uniform(.94, 1.1)
                k = 1.02 + .035 * j + .17 * float(d @ UP) * rad + r.normal(0, .035); f = [(-.42, .0), (-1., .62), (-.86, .90), (-.5, .84), (-.28, 1.04), (.06, .90), (.34, 1.06), (.6, .86), (.92, .92), (1., .60), (.42, .0)]; P = lambda s, o: [b + (nr * u * w * s + d * (v * e * s + o)) * (1, sq) for u, v in f]
                p.poly(P(1., 0), shd(c, k * .76)); p.poly(P(.88, 0), shd(c, k)); p.poly([b + (nr * u * w * .5 + d * v * e * .8) * (1, sq) for u, v in ((-.2, .1), (-.7, .8), (0, .98), (.1, .2))], shd(c, k + .13))
    H = [(116, 214, 52, YE, 98), (398, 206, 54, OR, 410), (256, 96, 58, OR, 256), (176, 134, 50, DO, 190), (340, 122, 50, YE, 324), (206, 262, 60, OR, 214), (318, 258, 62, DO, 306), (92, 330, 46, OR, 120), (420, 330, 48, YE, 392), (262, 366, 52, YE, 262)]
    for x, y, R, c, x0 in H: stem(p, 256 + (x0 - 256) * .62, x, y, 8, (96, 140, 78), 1.2)
    for _ in range(34): x = r.uniform(70, 442); y = r.uniform(250, 480) - 60 * (1 - ((x - 256) / 200) ** 2); fern(x, y + 30, -90 + (x - 256) * .26 + r.normal(0, 34), r.uniform(56, 88), r.uniform(.72, .98))
    for x, y, R, c, x0 in H[:5]: p.oval(x, y + R * .75, R * .42, R * .5, shd(G, .8)); pom(x, y, R, c)
    for _ in range(12): x = r.uniform(90, 430); fern(x, r.uniform(330, 420), -90 + (x - 256) * .3 + r.normal(0, 40), r.uniform(58, 84), r.uniform(.9, 1.12))
    for x, y, R, c, x0 in H[5:]: pom(x, y, R, c)
    for x, y, c in ((60, 250, OR), (456, 262, DO), (150, 408, YE)): stem(p, 256 + (x - 256) * .5, x, y + 10, 6, (96, 140, 78), 1.3); p.oval(x, y - 9, 11, 12, c); p.oval(x - 3, y - 13, 5, 6, shd(c, 1.3)); p.oval(x, y + 5, 14, 15, shd(G, .92)); p.oval(x - 4, y + 2, 6, 9, shd(G, 1.2))
    for x in np.linspace(96, 416, 15): fern(x + r.normal(0, 8), 520, -90 + (x - 256) * .24 + r.normal(0, 16), r.uniform(78, 112), r.uniform(.86, 1.1))
    return p.im
def rhododendron():
    p = Ink(); r = np.random.default_rng(44); G = (62, 108, 74); RED = (212, 40, 52)
    def bell(x, y, s, an, rad):
        c, q = np.cos(an), np.sin(an); sq = 1 - .40 * rad; k = 1.02 + .24 * float(np.array([c, q]) @ UP) * rad + r.normal(0, .03); at = lambda u, v: (x + (u * sq * c - v * q) * s, y + (u * sq * q + v * c) * s)
        p.oval(*at(.10, 0), s * 1.02 * sq, s * 1.02, shd(RED, k * .56), np.degrees(an))
        for i in range(5): w = 2 * np.pi * (i + .5 * (rad > .5)) / 5; X = at(np.cos(w) * .54, np.sin(w) * .54); p.oval(*X, s * .47 * (sq * .5 + .5), s * .45, shd(RED, k * r.uniform(.90, 1.04)), np.degrees(an)); X = at(np.cos(w) * .62 - .10, np.sin(w) * .62 - .10); p.oval(*X, s * .24, s * .16, shd(RED, k + .20), np.degrees(w + an))
        p.oval(*at(0, 0), s * .26 * sq, s * .26, shd(RED, .46), np.degrees(an))
        for w in (-.7, 0, .7, 2.4): a, b = at(0, 0), at(np.cos(w) * .46, np.sin(w) * .46); p.tape([a, ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), b], 1.6, 1.2, (246, 178, 160)); p.oval(*b, 2.0, 2.0, (255, 236, 196))
    def whorl(x, y, R, n, a0, k):
        for a in sorted(np.arange(n) * 360 / n + a0, key=lambda a: np.sin(np.deg2rad(a))): L = R * r.uniform(.92, 1.12); b = r.normal(0, .22); p.leaf(x, y, a, L, R * .30, shd(G, k * r.uniform(.9, 1.1)), b, (1.18, .78), .85); t, c, m = spine(x, y, a, L * .94, b, 8); p.tape(c, 2.6, 1., shd((134, 168, 108), k))
    C = [(150, 150, 76, 5), (352, 132, 80, 20), (252, 262, 88, 0), (102, 322, 64, 12), (404, 314, 70, 30)]
    for x, y in ((256, 120), (60, 230), (456, 220), (190, 400), (330, 406)): whorl(x, y, 92, 8, r.uniform(0, 45), .74)
    for x, y, R, a0 in C:
        whorl(x, y + R * .1, R * 1.62, 10, a0, .98)
        for rad, n in ((1., 10), (.62, 7), (.28, 4)):
            for i in range(n): an = 2 * np.pi * (i + r.normal(0, .07)) / n + rad * 3; bell(x + np.cos(an) * R * rad * .70, y + np.sin(an) * R * rad * .64 - R * .04, R * .33, an, rad)
    return p.im
def small(im):
    """4 x smaller with clean edges; empty pixels take the colour of the nearest painted one."""
    a = np.asarray(im, np.float32) / 255; k = a[..., 3:]; f = lambda q: q.reshape(N, F, N, F, -1).mean((1, 3)); al = f(k); c = f(a[..., :3] * k) / np.maximum(al, 1e-4); i = nd.distance_transform_edt(al[..., 0] < .02, return_distances=False, return_indices=True); return (np.concatenate([c[i[0], i[1]], al], 2) * 255 + .5).astype(np.uint8)
if __name__ == '__main__':
    old = np.asarray(Image.open(SHEET).convert('RGBA'))[:512]; new = np.vstack([old, np.zeros_like(old)]); print('rgb under empty pixels, upper row:', old[:512][old[:512, :, 3] == 0][:, :3].mean(0).round())
    for i, f in enumerate((bluebonnet, paintbrush, marigold, rhododendron)): new[512:, i * 512:(i + 1) * 512] = small(f())
    Image.fromarray(new).save(SHEET + '.tmp', 'WEBP', lossless=True, exact=True, method=5); back = np.asarray(Image.open(SHEET + '.tmp').convert('RGBA')); assert np.array_equal(back[:512], old[:512]), 'upper row changed'
    os.replace(SHEET + '.tmp', SHEET); print('flowers saved', os.path.getsize(SHEET) // 1024, 'KB, upper row identical; bottom edge covered', [(new[-1, i * 512:(i + 1) * 512, 3] > 128).sum() for i in range(4)])
    bg = Image.new('RGBA', (2048, 1024), (196, 210, 216, 255)); bg.alpha_composite(Image.fromarray(new)); bg.convert('RGB').save(BUILD + 'flowers2.png')
