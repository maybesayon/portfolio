"""Paints the second sheet of surfaces, for Nepal, Texas and New York, six across (assets/paint/surfaces2.webp).
Same rules as surfaces.py (alpha = 255 - glow * 127). Give the names of tiles to repaint, the others come from the cache."""
import os, sys
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(_v, '1')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from surfaces import *
CACHE = C + 's2_'
SH = np.array([.46, .36, .52], np.float32)                                         # what shade does to a colour: darker, more violet

class Pen:
    """Draws on a picture that wraps round at its edges."""
    def __init__(s, c=0, mode='RGB', w=S, h=S, wy=True, on=None):
        s.im = pil(on) if on is not None else Image.new(mode, (w, h), c); s.w, s.h = s.im.size; s.d = ImageDraw.Draw(s.im); s.ys = (-s.h, 0, s.h) if wy else (0,)
    def each(s, p, m, f):
        p = np.asarray(p, float).reshape(-1, 2); a, b = p.min(0) - m, p.max(0) + m
        for oy in s.ys:
            if b[1] + oy < 0 or a[1] + oy > s.h: continue
            for ox in (-s.w, 0, s.w):
                if b[0] + ox < 0 or a[0] + ox > s.w: continue
                f([(float(x + ox), float(y + oy)) for x, y in p])
        return s
    def poly(s, p, c): return s.each(p, 1, lambda q: s.d.polygon(q, fill=c))
    def line(s, p, c, w=3): return s.each(p, w, lambda q: s.d.line(q, fill=c, width=max(1, int(round(w))), joint='curve'))
    def oval(s, x, y, a, b, c): return s.each([(x - a, y - b), (x + a, y + b)], 1, lambda q: s.d.ellipse([*q[0], *q[1]], fill=c))
    def box(s, x0, y0, x1, y1, c, r=0): return s.each([(x0, y0), (x1, y1)], 1, lambda q: s.d.rounded_rectangle([*q[0], *q[1]], r, fill=c) if r else s.d.rectangle([*q[0], *q[1]], fill=c))
    @property
    def a(s): return arr(s.im)

def tone(a, c, t): return mix(a, col(*c), np.clip(t, 0, 1))
def warp(seed, k=4., s=130): return xx + k * (noise(S, s, seed) - .5) * 2, yy + k * (noise(S, s, seed + 1) - .5) * 2     # shaky hand
def pick(r, pal, p, n, j=.05, h=.01): c = np.array(pal, np.float32)[r.choice(len(pal), n, p=np.array(p) / sum(p))] / 255; return (c * (1 + r.normal(0, j, (n, 1))) + r.normal(0, h, (n, 3))).astype(np.float32)
def dome(m, r): p = int(r) + 3; d = nd.distance_transform_edt(np.pad(m, p, mode='wrap'))[p:-p, p:-p]; t = np.clip(d / r, 0, 1); return np.sqrt(1 - (1 - t) ** 2).astype(np.float32)
def light(a, h, k=.5, kh=.55, kl=.85, hi=(255, 226, 178), deep=0, s=.8):
    """Lights a height map from the upper left and darkens its hollows."""
    b = blur(h.astype(np.float32), s); g = np.clip(((np.roll(b, -1, 1) - np.roll(b, 1, 1)) * .55 + (np.roll(b, -1, 0) - np.roll(b, 1, 0)) * .83) * k, -1, 1)[..., None]
    if deep: a = mix(a, a * SH * .8, np.clip((blur(h, deep) - h) / deep, 0, 1))
    up = 1 - (1 - a) * (1 - col(*hi) * .6); return a + (up - a) * np.clip(g, 0, 1) * kh + (a * SH - a) * np.clip(-g, 0, 1) * kl
def courses(hs, w, seed, jit=.12, off=.5, X=None, Y=None):
    """Rows of blocks that wrap round: block number, place in the block (u, v), pixels to the joint, block width and height."""
    X = (xx if X is None else X) % S; Y = (yy if Y is None else Y) % S; r = rng(seed); hs = np.asarray(hs, float); y = np.concatenate([[0], np.cumsum(hs)]) / hs.sum() * S; j = np.clip(np.searchsorted(y, Y, 'right') - 1, 0, len(hs) - 1)
    N = np.zeros((S, S), int); U = np.zeros((S, S), np.float32); W = np.ones((S, S), np.float32); c = 0
    for q in range(len(hs)):
        n = max(2, int(round(S / (w[q] if np.ndim(w) else w)))); e = np.sort((np.arange(n) + r.uniform(-jit, jit, n) + (off if q % 2 else 0)) / n % 1) * S; m = j == q; x = X[m]; i = np.searchsorted(e, x, 'right') - 1
        a = np.where(i < 0, e[-1] - S, e[i]); b = np.where(i >= n - 1, e[0] + S, e[(i + 1) % n]); N[m] = c + i % n; U[m] = (x - a) / (b - a); W[m] = b - a; c += n
    H = (y[1:] - y[:-1])[j].astype(np.float32); V = ((Y - y[j]) / H).astype(np.float32); return N, U, V, np.minimum(np.minimum(U, 1 - U) * W, np.minimum(V, 1 - V) * H), W, H, c
def spine(x, y, an, L, bend, n): t = np.linspace(0, 1, n); q = np.deg2rad(an) + bend * t; d = np.stack([np.cos(q), np.sin(q)], 1); return t, np.array([x, y]) + np.concatenate([[[0., 0.]], np.cumsum(d[1:] * L / (n - 1), 0)]), np.stack([-d[:, 1], d[:, 0]], 1)
def leaf(x, y, an, L, w, bend=0., n=10): t, c, m = spine(x, y, an, L, bend, n); m = m * (w / 2 * np.sin(np.pi * np.clip(t, .05, 1) ** .7))[:, None]; return np.concatenate([c + m, (c - m)[::-1]])
def blade(x, y, an, L, w, bend=0., n=6): t, c, m = spine(x, y, an, L, bend, n); m = m * (w / 2 * (1 - t) ** .6)[:, None]; return np.concatenate([c + m, (c - m)[::-1]])
def tape(p, w0, w1): p = np.asarray(p, float); d = np.gradient(p, axis=0); d /= np.hypot(d[:, 0], d[:, 1])[:, None] + 1e-6; m = np.stack([-d[:, 1], d[:, 0]], 1) * np.linspace(w0, w1, len(p))[:, None] / 2; return np.concatenate([p + m, (p - m)[::-1]])
def curl(x, y, r, a0, turns, k=.84, n=44): t = np.linspace(0, 1, n); a = a0 + turns * 2 * np.pi * t; q = r * (1 - k * t); return np.stack([x + q * np.cos(a), y + q * np.sin(a)], 1)
def mid(q): n = len(q) // 2; return ((q[:n] + q[n:][::-1]) / 2)[:-2]

# ---- carving: height maps of strips ----
def carve(w, h, parts):
    """('up', shapes, z, r): rounded shapes r high on level z. ('on', ...): the same without a gap round them. ('cut', lines, width, depth): grooves."""
    H = np.zeros((h, w), np.float32)
    for k, q, z, r in parts:
        p = Pen(0, 'L', w, h, False)
        for s in q:
            if k == 'cut': p.line(s, 255, z)
            else:
                p.poly(s, 255)
                if k == 'up': p.line([*s, s[0]], 0, 2)
        if k == 'cut': H -= blur(p.a, 1.) * r
        else: m = p.a > .5; H = np.where(m, z + r * dome(m, r), H)
    return H
def petal(x, y, w, h, k=1.2, n=14): t = np.linspace(0, 1, n); q = w / 2 * (1 - t ** 2.3) ** k; return np.concatenate([np.stack([x - q, y - h * t], 1), np.stack([x + q, y - h * t], 1)[::-1]])
def ball(x, y, r, n=20): t = np.linspace(0, 2 * np.pi, n, endpoint=False); return np.stack([x + r * np.cos(t), y + r * np.sin(t)], 1)
def petals(w, h, n, up=True):
    d = w / n; X = [(i + .5) * d for i in range(n)]; inn = [petal(x, h, d * .58, h * .64) for x in X]
    H = carve(w, h, [('up', [petal(i * d, h, d * .9, h * .98) for i in range(n)], 1, d * .05), ('up', [petal(x, h, d * .98, h * .92) for x in X], d * .05, d * .09), ('cut', inn, max(2, d * .04), d * .04), ('cut', [[(x, h), (x, h * .5)] for x in X], max(2, d * .035), d * .03)]); return H if up else H[::-1]
def beads(w, h, n): d = w / n; r = min(d * .46, h * .42); return carve(w, h, [('up', [ball((i + .5) * d, h / 2, r) for i in range(n)], 2, r * .8)])
def diamonds(w, h, n): y, x = np.mgrid[0:h, 0:w].astype(np.float32); return np.clip(1 - np.abs(x * n / w % 1 - .5) * 2 - np.abs(y / h - .5) * 2, 0, 1) * h * .36
def laurel(w, h, n): d = w / n; q = [leaf(i * d, h / 2, s * 34, d * 1.35, h * .36) for i in range(n) for s in (-1, 1)]; return carve(w, h, [('up', q, 1, 6), ('cut', [mid(s) for s in q], 2, 2), ('on', [[(-9, h / 2 - 2.5), (w + 9, h / 2 - 2.5), (w + 9, h / 2 + 2.5), (-9, h / 2 + 2.5)]], 5, 3)])
def rose(h): c = h / 2; q = [leaf(c, c, a, h * .47, h * .27) for a in range(0, 360, 45)]; return carve(h, h, [('up', q, 2, 6), ('cut', [mid(s) for s in q], 2, 2), ('up', [ball(c, c, h * .13)], 7, h * .12)])
def vine(w, h, n):
    """Running scroll with a curl and a flower in every bend."""
    t = np.linspace(-.1, 1.1, 90 * n); c = h / 2; A = h * .26; d = w / n / 2; st = tape(np.stack([t * w, c + A * np.sin(t * n * 2 * np.pi)], 1), h * .075, h * .075); lv, cu, fl, ct = [], [], [], []
    for i in range(2 * n):
        s = 1 if i % 2 == 0 else -1; x = (i + .5) * d; R = min(h * .33, d * .42); y = c + s * (A - R); cu.append(tape(curl(x, y, R, s * np.pi / 2, -1.2 * s, .62), h * .07, h * .035)); fl += [leaf(x, y, a + 20, R * .46, R * .24) for a in range(0, 360, 60)]; ct.append(ball(x, y, R * .12))
        lv += [leaf(x + q * .25, c + s * A, s * 90 + q * .85, h * (.25 - abs(q) * .0008), h * .10, -q * s * .008) for q in (-70, -24, 24, 70)]
        lv += [leaf(x + np.cos(q) * R, y + np.sin(q) * R, np.degrees(q) - s * 50, h * .17, h * .085, s * .5) for q in (-s * 2.5, -s * 1.9, -s * 1.3, -s * .7)] + [leaf(x + np.cos(q) * R * .78, y + np.sin(q) * R * .78, np.degrees(q) + 180 + s * 40, h * .10, h * .06) for q in (0, 1.6, 3.2)]
    return carve(w, h, [('up', lv, 1, 7), ('cut', [mid(q) for q in lv], 2, 2.5), ('on', [st], 4, 8), ('up', cu, 5, 8), ('up', fl, 5, 6), ('up', ct, 9, 6)])
def bar(H, x0, y0, x1, y1, z, r, up=False): y, x = np.mgrid[y0:y1, x0:x1]; e = np.minimum(x - x0 + 1, x1 - x) if up else np.minimum(y - y0 + 1, y1 - y); H[y0:y1, x0:x1] = z + r * np.sqrt(1 - (1 - np.clip(e / r, 0, 1)) ** 2)
def ring(H, x0, y0, x1, y1, t, z, fn):
    """Runs a carved strip round a rectangle, with a small flower in each corner."""
    a = z + fn(x1 - x0, t); b = (z + fn(y1 - y0, t)).T; H[y0:y0 + t, x0:x1] = a; H[y1 - t:y1, x0:x1] = a[::-1]; H[y0:y1, x0:x0 + t] = b; H[y0:y1, x1 - t:x1] = b[:, ::-1]
    for y in (y0, y1 - t):
        for x in (x0, x1 - t): H[y:y + t, x:x + t] = z + rose(t)

# ---- Nepal ----
def newari():
    r = rng(400); X, Y = warp(401, 2.2, 140); N, U, V, E, W, H, n = courses(1 + r.uniform(-.07, .07, 36), 118, 403, .18, .5, X, Y)
    a = pick(r, [(178, 86, 58), (163, 72, 52), (192, 102, 66), (146, 62, 50), (124, 54, 52), (202, 120, 84)], [30, 26, 16, 14, 8, 6], n)[N]
    a = tone(a, (206, 128, 92), fbm(S, 330, 405) ** 3 * .35); a = paint(a, 5200, 46, 9, 0, .05, .012, 404, 4, .7)
    a = tone(a, (240, 176, 138), (r.random(n) < .16)[N] * np.clip(1 - np.abs(V - .34) / .26, 0, 1) * np.clip(1 - np.abs(U - .4) / .42, 0, 1) * .5)                    # polished ones
    a = light(a, np.clip(E / 3.5, 0, 1) * 3 + r.uniform(0, 1.6, n)[N], .45, .45, .6); a = tone(a, (84, 42, 54), np.clip(1 - (E + 1.2 * (noise(S, 40, 406) - .5)) / 2.3, 0, 1) * .85)
    a = tone(a, (96, 50, 58), noise(S, 54, 407, aniso=(9, .6)) ** 4 * .5); a = tone(a, (222, 186, 164), fbm(S, 150, 408) ** 6 * .55); put('newari', paint(a, 1500, 26, 5, 0, .08, .012, 409, 6, .4))
def carved():
    H = np.zeros((S, S), np.float32); y = 0
    for h, f in ((30, 0), (176, lambda h: petals(S, h, 8)), (24, 0), (56, lambda h: beads(S, h, 24)), (24, 0), (296, lambda h: vine(S, h, 2)), (24, 0), (60, lambda h: diamonds(S, h, 16)), (24, 0), (176, lambda h: petals(S, h, 10, False)), (24, 0), (40, lambda h: beads(S, h, 32)), (70, 0)):
        if f: H[y:y + h] = f(h)
        else: bar(H, 0, y, S, y + h, 9, 11)
        y += h
    a = wooded(411, (118, 78, 56), 0); a = tone(a, (146, 100, 70), fbm(S, 260, 412) ** 2 * .5); a = light(a, H, .42, .8, .9, (255, 214, 158), 13); put('carved', paint(a, 2600, 24, 6, 0, .06, .012, 413, 20, .36))
def jhya():
    H = np.zeros((S, S), np.float32); W = [leaf(124, 196 + i * 104, -100, 190, 60, -.62, 14) for i in range(6)]; g = carve(130, 740, [('up', W, 2, 11), ('cut', [mid(q) for q in W], 3, 4), ('cut', [mid(q) + (d, 0) for q in W for d in (-9, 9)], 2, 2)]); bar(g, 0, 0, 16, 740, 8, 7, True)
    H[150:890, :130] = g; H[150:890, 894:] = g[:, ::-1]; bar(H, 0, 0, S, 50, 34, 12); H[50:84] = np.where(xx[50:84] * 24 / S % 1 < .62, 20, 2); H[84:150] = 6 + petals(S, 66, 16, False); H[890:956] = 6 + petals(S, 66, 16); bar(H, 0, 956, S, S, 28, 14)
    ring(H, 130, 150, 894, 890, 52, 12, lambda w, h: beads(w, h, round(w / 40))); ring(H, 182, 202, 842, 838, 50, 8, lambda w, h: laurel(w, h, round(w / 36)))
    for q in ((232, 252, 792, 270), (232, 770, 792, 788)): bar(H, *q, 12, 8)
    for q in ((232, 252, 250, 788), (774, 252, 792, 788)): bar(H, *q, 12, 8, True)
    X, Y = xx - 512, yy - 520; T = 46.; b = 6.8; P, Q = X + Y, X - Y; f = lambda q: np.abs((q + T / 2) % T - T / 2) / 2 ** .5; d1, d2 = f(P), f(Q); k = (np.floor((P + T / 2) / T) + np.floor((Q + T / 2) / T)) % 2 * 2 - 1
    pr = lambda d: np.sqrt(np.clip(1 - (d / b) ** 2, 0, 1)); near = lambda d: np.clip(1 - d / (T / 2 ** 1.5), 0, 1); L = np.maximum(np.where(d1 < b, 6 + 6 * pr(d1) + 3 * k * near(d2), -9), np.where(d2 < b, 6 + 6 * pr(d2) - 3 * k * near(d1), -9)); L = np.where(d1 ** 2 + d2 ** 2 < 14, L + 3, L)
    op = (xx >= 250) & (xx < 774) & (yy >= 270) & (yy < 770); H = np.where(op, L, H); hole = op & (d1 >= b) & (d2 >= b)
    a = wooded(421, (116, 75, 53), 90); a = tone(a, (146, 98, 68), fbm(S, 240, 422) ** 2 * .5); a = light(a, H, .42, .85, .9, (255, 214, 158), 12); a = paint(a, 2200, 20, 5, 90, .05, .012, 423, 30, .32)
    wm = np.exp(-((X / 220) ** 2 + ((Y - 90) / 200) ** 2)); a = np.where(hole[..., None], mix(flat(S, (34, 22, 40)), flat(S, (222, 132, 64)), wm * .62), a)
    q = op * np.clip(np.clip(1 - (yy - 270) / 64, 0, 1) * .8 + np.clip(1 - (xx - 250) / 44, 0, 1) * .5, 0, .85); a = mix(a, a * SH, q); a = mix(a, a * SH, (yy >= 84) * np.clip(1 - (yy - 84) / 100, 0, 1) * .65); put('jhya', a, hole * (.10 + .5 * wm) * (1 - .6 * q))
def jhingati():
    r = rng(430); ny, nx = 16, 14; h, w = S / ny, S / nx; sf = r.uniform(0, 1, ny); o = r.uniform(-6, 6, (ny, nx)); sl = r.uniform(-8, 8, (ny, nx)); Y = yy + 8 * (noise(S, 260, 431) - .5)
    def cell(j): f = xx / w + sf[j % ny]; return np.floor(f).astype(int) % nx, f % 1
    def edge(j): i, u = cell(j); return o[j % ny, i] + sl[j % ny, i] * (u - .5) + 6 * np.cos((u - .5) * np.pi)
    j = np.floor(Y / h).astype(int); j = np.where(Y < j * h + edge(j - 1), j - 1, np.where(Y >= (j + 1) * h + edge(j), j + 1, j)); i, u = cell(j); v = (Y - j * h - edge(j - 1)) / h; k = (j % ny) * nx + i
    a = pick(r, [(186, 112, 78), (170, 98, 70), (200, 130, 92), (150, 88, 70), (138, 94, 84), (172, 134, 112), (122, 78, 70)], [28, 24, 16, 12, 8, 7, 5], ny * nx)[k]; a = paint(a, 5200, 30, 8, 90, .06, .014, 432, 8, .65)
    a = light(a, np.exp(-((u - .16) / .09) ** 2) * 11 + ((u - .62) / .38) ** 2 * 4 + v * 7 + np.clip((v - .8) / .2, 0, 1) * 3, .4, .5, .8, deep=10)
    a = mix(a, a * SH, np.clip(1 - v / .30, 0, 1) ** 1.3 * .85); a = tone(a, (236, 180, 136), np.clip(1 - np.abs(v - .92) / .06, 0, 1) * .4); a = tone(a, (62, 38, 48), np.clip(1 - np.minimum(u, 1 - u) * w / 3.4, 0, 1) * .8)
    a = tone(a, (206, 182, 160), fbm(S, 80, 433) ** 5 * .6); a = tone(a, (88, 62, 68), fbm(S, 190, 434) ** 4 * .5); ms = noise(S, 190, 435) ** 2.5 * np.clip(1.15 - v * 1.1, 0, 1) * (.4 + .6 * noise(S, 16, 436)); a = tone(a, (112, 116, 66), ms * 1.1); p = Pen(on=a)
    for x, q in r.integers(0, S, (15, 2)):
        y = (q // h) * h + 8
        for _ in range(int(r.integers(5, 10))): p.poly(blade(x + r.normal(0, 7), y, -90 + r.normal(0, 26), r.uniform(20, 50), 5, r.normal(0, .5)), [(142, 146, 82), (178, 168, 100), (108, 120, 68), (196, 180, 118)][r.integers(4)])
    put('jhingati', paint(p.a, 1600, 20, 5, 90, .06, .012, 437, 30, .35))
def blob(x, y, r, ky=1.): dx, dy = np.abs(xx - x), np.abs(yy - y); return np.hypot(np.minimum(dx, S - dx), np.minimum(dy, S - dy) * ky) / r
def limewash():
    r = rng(440); a = flat(S, (238, 233, 224)); a = tone(a, (219, 210, 203), fbm(S, 420, 441) ** 2 * .7); a = tone(a, (249, 246, 239), fbm(S, 240, 442) ** 2 * .7); a = tone(a, (196, 185, 184), noise(S, 46, 443, aniso=(9, .5)) ** 3 * .38); a = tone(a, (226, 206, 174), fbm(S, 300, 444) ** 4 * .5)
    a = paint(a, 1300, 150, 40, lambda x, y: 70 if (x * 7 + y * 3) % 5 < 3 else 112, .02, .005, 445, 14, .75); a = paint(a, 4600, 56, 12, 88, .024, .006, 446, 34, .6)
    e = np.minimum(blob(250, 770, 58, 1.7), blob(900, 260, 26, 1.4)) + .95 * (fbm(S, 120, 447, 5) - .5); mud = np.clip((1. - e) / .03, 0, 1); br = np.clip((.74 - e) / .03, 0, 1)
    N, U, V, E, W, H, n = courses(np.ones(50), 72, 448, .12); b = pick(r, [(184, 112, 86), (168, 96, 76), (198, 130, 102), (150, 88, 76)], [35, 30, 20, 15], n)[N]; b = tone(b, (120, 88, 88), np.clip(1 - E / 2.4, 0, 1) * .8); b = tone(b, (206, 180, 158), fbm(S, 60, 449) ** 2 * .5); b = paint(b, 2600, 24, 7, 0, .05, .012, 450, 8, .5)
    a = mix(a, flat(S, (214, 194, 172)) * (.9 + .16 * fbm(S, 40, 451))[..., None], mud); a = mix(a, b, br * .62); sp = np.clip((noise(S, 24, 452) - .90) / .03, 0, 1) * np.clip(noise(S, 260, 453) * 2 - .9, 0, 1); a = tone(a, (206, 188, 172), sp * .7); a = light(a, -(mud * 4 + br * 5 + sp * 2), .42, .5, .75, (255, 246, 228))
    p = Pen(0, 'L')
    for x0, y0, x1, y1, w in ((330, 700, 560, 420, 3), (560, 420, 700, 320, 2), (560, 420, 590, 180, 2), (170, 860, 60, 1060, 3), (940, 800, 1090, 640, 2), (780, 320, 830, 560, 2), (830, 560, 790, 700, 2)): p.line(wob(x0, y0, x1, y1, int(x0 + y1), 16, 16), 255, w)
    put('limewash', tone(a, (140, 124, 132), blur(p.a, .7) * .62))
def herring(X, Y, n):
    """Herringbone at 45 degrees that wraps round (n even)."""
    P, Q = (X + Y) / S * n, (X - Y) / S * n; i, j = np.floor(P).astype(int), np.floor(Q).astype(int); d = (i - j) % 4; i0 = np.where(d == 1, i - 1, i); j0 = np.where(d == 2, j - 1, j)
    u = np.where(d < 2, (P - i0) / 2, (Q - j0) / 2); v = np.where(d < 2, Q - j, P - i); return (i0 + j0) % (2 * n) * 2 * n + (i0 - j0) % (2 * n), u, v, np.minimum(np.minimum(u, 1 - u) * 2, np.minimum(v, 1 - v)) * S / n / 2 ** .5
def courtyard():
    r = rng(454); X, Y = warp(455, 2.6, 110); N, U, V, E = herring(X, Y, 16); Ym = Y % S
    u = Ym / S * 11; sx = np.where(X < 500, X - 354, X - 590) / 46; bd = ((X > 354) & (X < 400)) | ((X > 590) & (X < 636)); N = np.where(bd, 1100 + np.floor(u).astype(int) % 11 + 11 * (X > 500), N); E = np.where(bd, np.minimum(np.minimum(u % 1, 1 - u % 1) * S / 11, np.minimum(sx, 1 - sx) * 46), E)
    e = np.array([70., 410., 716.]); i = np.searchsorted(e, Ym, 'right') % 3; dy = np.min([np.minimum(np.abs(Ym - q), S - np.abs(Ym - q)) for q in e], 0); st = (X >= 400) & (X <= 590); N = np.where(st, 1150 + i, N); E = np.where(st, np.minimum(dy, np.minimum(X - 400, 590 - X)), E); E = E + 3 * (noise(S, 34, 456) - .5)
    c = pick(r, [(166, 104, 84), (148, 88, 76), (184, 124, 98), (136, 82, 76), (160, 116, 104), (112, 72, 72)], [30, 25, 17, 12, 10, 6], 1200, .05, .012); c[1150:1153] = col(172, 162, 154), col(182, 170, 157), col(160, 152, 152); a = c[N]
    a = tone(a, (208, 198, 184), st * np.exp(-((X - 495) / 62) ** 2) * (.25 + .4 * fbm(S, 150, 457))); a = paint(a, 5200, 34, 10, None, .05, .012, 458, 60, .65); jt = np.clip(1 - E / np.where(st, 4.6, 3.6), 0, 1)
    a = mix(a, mix(flat(S, (78, 56, 66)), flat(S, (170, 144, 126)), np.clip(fbm(S, 130, 459) * 1.5 - .35, 0, 1)), jt * .9); a = light(a, np.clip(E / 6, 0, 1) * 5 + r.uniform(0, 3, 1200)[N] + 3 * fbm(S, 60, 460) * st, .4, .42, .6, (255, 232, 200))
    a = tone(a, (206, 182, 156), fbm(S, 230, 461) ** 2 * .5 + noise(S, 12, 462) ** 3 * .16); a = tone(a, (104, 112, 70), jt * (noise(S, 120, 463) > .80) * .7); put('courtyard', paint(a, 1800, 26, 8, None, .05, .01, 464, 60, .35))

# ---- Texas ----
def prairie():
    r = rng(465); f = noise(S, 330, 466); g = np.clip(fbm(S, 300, 467) * 1.2 - .05, 0, 1); top = noise(S, 84, 468); wind = lambda x, y: -24 + 60 * (f[int(y) % S, int(x) % S] - .5)
    a = mix(flat(S, (116, 118, 68)), flat(S, (162, 142, 80)), g); a = tone(a, (88, 84, 68), (1 - top) ** 2 * .6); a = paint(a, 2400, 110, 22, wind, .07, .014, 469, 16, .8); p = Pen(on=a)
    for n, k, gold, green, w, L in ((1500, 0, (116, 102, 64), (86, 98, 60), 9, 120), (1800, .2, (168, 146, 80), (122, 130, 70), 8, 125), (2200, .42, (208, 180, 104), (156, 156, 84), 7, 115), (1300, .6, (240, 216, 148), (198, 190, 114), 5, 100)):
        for x, y in r.integers(0, S, (n, 2)):
            if top[y, x] < k: continue
            q = np.clip(g[y, x] + r.normal(0, .22), 0, 1); c = tuple(int(v) for v in (np.array(gold) * q + np.array(green) * (1 - q)) * r.uniform(.92, 1.08)); p.poly(blade(x, y, wind(x, y) + r.normal(0, 13), L * r.uniform(.5, 1.2), w * r.uniform(.7, 1.2), r.normal(0, .35)), tuple(min(255, v) for v in c))
    for c, n in (((104, 118, 196), 12), ((244, 240, 226), 9), ((244, 204, 92), 9), ((214, 104, 76), 6)):
        for x, y in r.integers(0, S, (n, 2)):
            for _ in range(int(r.integers(3, 7))): X, Y, z = x + r.normal(0, 12), y + r.normal(0, 9), r.uniform(3.4, 5.6); p.oval(X + 1.5, Y + 2.5, z, z * .8, sh(c, .62)); p.oval(X, Y, z, z * .8, c)
    put('prairie', paint(p.a, 1500, 46, 7, wind, .05, .01, 470, 12, .3))
def limestone():
    r = rng(471); hs = [118, 74, 146, 92, 128, 66, 138, 88, 112, 62]; X, Y = warp(472, 3.5, 90); N, U, V, E, W, H, n = courses(hs, [250 if h > 100 else 165 for h in hs], 474, .3, .5, X, Y)
    cut = (r.random(n) < .35)[N] & (H > 110); V2 = np.where(cut, V * 2 % 1, V); N = np.where(cut & (V >= .5), N + n, N); E = np.minimum(np.minimum(U, 1 - U) * W, np.minimum(V2, 1 - V2) * np.where(cut, H / 2, H)) + 7 * (noise(S, 46, 475) - .5)
    a = pick(r, [(228, 214, 184), (238, 226, 200), (214, 196, 162), (218, 190, 144), (204, 198, 188), (196, 172, 138)], [30, 26, 18, 12, 8, 6], 2 * n, .03, .007)[N]; a = tone(a, (204, 168, 118), fbm(S, 110, 476) ** 4 * .6); a = paint(a, 3600, 60, 18, None, .035, .01, 477, 60, .75)
    a = tone(a, (186, 172, 158), np.clip(1 - E / 6.5, 0, 1) ** .7 * .95); t = r.normal(0, 8, (2, 2 * n)); a = light(a, np.clip(E / 11, 0, 1) * 9 + fbm(S, 90, 478, 5) * 17 + t[0][N] * (U - .5) + t[1][N] * (V2 - .5), .34, .55, .55, (255, 248, 226))
    a = tone(a, (112, 96, 112), np.clip(1 - np.abs(E - 1.5) / 2.6, 0, 1) * noise(S, 50, 479) * .55); a = tone(a, (168, 150, 142), noise(S, 60, 480, aniso=(7, .7)) ** 4 * .35); put('limestone', paint(a, 1700, 34, 9, None, .035, .008, 481, 60, .4))

# ---- New York ----
def brownstone():
    r = rng(482); X, Y = warp(483, 2, 120); N, U, V, E, W, H, n = courses(np.ones(44), [40 if j % 6 == 5 else 79 for j in range(44)], 485, .06, .5, X, Y)
    a = pick(r, [(150, 88, 74), (134, 76, 66), (166, 102, 84), (118, 68, 64), (94, 60, 64), (180, 124, 104)], [32, 26, 16, 14, 7, 5], n)[N]; a = paint(a, 5000, 36, 8, 0, .05, .012, 486, 5, .65); a = light(a, np.clip(E / 3.5, 0, 1) * 3 + r.uniform(0, 1.4, n)[N], .45, .4, .6)
    a = tone(a, (120, 98, 102), np.clip(1 - (E + 1.6 * (noise(S, 30, 487) - .5)) / 2.7, 0, 1) * .85); a = tone(a, (192, 140, 118), fbm(S, 300, 488) ** 3 * .35); a = tone(a, (74, 56, 70), noise(S, 64, 489, aniso=(8, .6)) ** 3 * .5 + fbm(S, 260, 490) ** 4 * .4); put('brownstone', paint(a, 1500, 22, 5, 0, .07, .012, 491, 6, .4))
STONE = (210, 194, 172); CLOTH = [(240, 228, 204), (216, 160, 146), (162, 176, 148), (224, 186, 118)]
def room(w, h, lit, kind, c, gold, ex, r):
    """What one window shows, as a picture and its glow."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32); y /= h; x /= w; o = np.ones((h, w, 3), np.float32)
    if lit: a = mix(o * col(255, 232, 178), o * col(238, 168, 96), np.clip(y * .95 + .3 * np.abs(x - .5), 0, 1)); g = .95 - .25 * y
    else: k = np.clip(1.05 - y + .5 * (x - .5), 0, 1) ** 1.4; a = mix(o * col(*((136, 100, 124) if gold else (58, 56, 84))), o * col(*((246, 200, 150) if gold else (134, 142, 172))), k); g = y * 0
    im, gi = pil(a), pil(g); d, e = ImageDraw.Draw(im), ImageDraw.Draw(gi); b = np.array(c) * ((1.02, .90, .70) if lit else (.62, .57, .68))
    if lit:
        d.rectangle((w * .30, h * .20, w * .50, h * .33), fill=(196, 128, 84)); d.rectangle((w * .33, h * .22, w * .47, h * .31), fill=(250, 220, 170)); d.rectangle((0, h * .80, w, h), fill=(176, 104, 74)); e.rectangle((0, h * .80, w, h), fill=110)
        if ex == 'lamp': X = w * .62; d.line((X, h * .52, X, h * .82), fill=(120, 74, 60), width=4); d.polygon([(X - 9, h * .38), (X + 9, h * .38), (X + 19, h * .54), (X - 19, h * .54)], fill=(255, 250, 226)); e.polygon([(X - 9, h * .38), (X + 9, h * .38), (X + 19, h * .54), (X - 19, h * .54)], fill=255)
        if ex == 'shelf': [d.rectangle((w * .3 + i * 7, h * (.66 - .03 * (i % 3)), w * .3 + i * 7 + 5, h * .8), fill=[(150, 70, 60), (90, 104, 100), (206, 150, 84), (120, 80, 96)][i % 4]) for i in range(8)]
    elif not gold: d.polygon([(w * .1, h), (w * .52, 0), (w * .74, 0), (w * .32, h)], fill=(112, 114, 146)); d.polygon([(w * .46, h), (w * .86, 0), (w * .93, 0), (w * .53, h)], fill=(104, 104, 138))
    def fold(x0, x1, y0, y1):
        n = max(2, int(abs(x1 - x0) / 8))
        for i in range(n): u0, u1 = sorted((x0 + (x1 - x0) * i / n, x0 + (x1 - x0) * (i + 1) / n)); d.rectangle((u0, y0, u1, y1), fill=tuple(int(min(255, v * (.84, 1., 1.1, .95)[i % 4])) for v in b)); e.rectangle((u0, y0, u1, y1), fill=170 if lit else 0)
    if kind == 'drape': fold(0, w * .27, 0, h); fold(w, w * .75, 0, h); fold(0, w, 0, h * .07)
    if kind == 'sheer': fold(0, w, 0, h)
    if kind == 'cafe': fold(0, w, h * .56, h)
    if kind == 'blind': q = h * r.uniform(.3, .62); d.rectangle((0, 0, w, q), fill=tuple(int(min(255, v)) for v in b)); e.rectangle((0, 0, w, q), fill=165 if lit else 0); d.rectangle((0, q - 5, w, q), fill=tuple(int(v * .8) for v in b)); d.line((w / 2, q, w / 2, q + 12), fill=(90, 70, 76), width=2)
    return im, gi
def nywall():
    r = rng(492); N, U, V, E, W, H, n = courses(np.ones(128), 25, 493, .1); a = pick(r, [(158, 98, 82), (146, 86, 74), (172, 114, 94), (128, 76, 70)], [40, 30, 18, 12], n, .05, .01)[N]; a = tone(a, (190, 134, 112), fbm(S, 400, 494) ** 2 * .4); a = paint(a, 6000, 22, 5, 0, .04, .01, 495, 4, .55); a = tone(a, (88, 62, 74), noise(S, 70, 496, aniso=(8, .6)) ** 3 * .38)
    w, h = 118, 192; cw, ch = S / 4, S / 3; D = (1, 'drape', 0, 0, 'lamp'), (0, 'blind', 0, 0, ''), (0, 'drape', 2, 1, 'plant'), (1, 'blind', 3, 0, 'shelf'), (0, 'sheer', 0, 0, 'ac'), (1, 'drape', 1, 0, 'shelf'), (0, 'cafe', 0, 1, 'cat'), (0, 'drape', 0, 0, ''), (0, 'drape', 3, 1, ''), (0, 'blind', 2, 0, 'plant'), (1, 'cafe', 0, 0, 'lamp'), (0, 'drape', 1, 0, 'box')
    C = [(int(i % 4 * cw + (cw - w) / 2), int(i // 4 * ch + 92), *q) for i, q in enumerate(D)]; s = Pen(0, 'L'); s.box(0, 1016, S, 1032, 235)
    for x, y, *_ in C: s.box(x - 6, y + h + 12, x + w + 30, y + h + 38, 255); s.box(x - 8, y - 4, x + w + 28, y + 10, 220); s.poly([(x - 12, y + h + 18), (x + 8, y + h + 18), (x - 2, y + h + 120)], 120); s.poly([(x + w - 6, y + h + 18), (x + w + 14, y + h + 18), (x + w + 6, y + h + 140)], 120)
    a = mix(a, a * SH, blur(s.a, 7) * .8); p, g, s = Pen(on=a), Pen(0, 'L'), Pen(0, 'L'); hi, lo = (238, 226, 206), (162, 144, 144); p.box(0, 998, S, 1016, STONE); p.box(0, 996, S, 1000, hi); p.box(0, 1012, S, 1016, lo); [p.box(q, 1004, q + 14, 1012, (176, 158, 148)) for q in range(6, S, 32)]
    for x, y, lit, kind, c, gold, ex in C:
        p.poly([(x - 20, y - 34), (x + w + 20, y - 34), (x + w + 12, y), (x - 12, y)], STONE); p.line([(x - 20, y - 34), (x + w + 20, y - 34)], hi, 4); p.line([(x - 12, y - 2), (x + w + 12, y - 2)], lo, 4); p.poly([(x + w / 2 - 18, y - 42), (x + w / 2 + 18, y - 42), (x + w / 2 + 12, y + 3), (x + w / 2 - 12, y + 3)], (222, 208, 186)); p.line([(x + w / 2 - 18, y - 42), (x + w / 2 - 12, y + 3)], hi, 3); p.line([(x + w / 2 + 17, y - 42), (x + w / 2 + 11, y + 3)], lo, 3)
        fr = (226, 216, 200) if c != 2 else (92, 106, 98); p.box(x, y, x + w, y + h, (66, 48, 64)); p.box(x + 6, y + 6, x + w - 5, y + h, sh(fr, .9)); im, gi = room(w - 25, h - 22, lit, kind, CLOTH[c], gold, ex, r); p.im.paste(im, (x + 13, y + 13)); g.im.paste(gi, (x + 13, y + 13)); H2 = y + 13 + (h - 22) // 2
        for q in [(x + 13, H2 - 5, x + w - 12, H2 + 5)] + [(x + 13 + (w - 25) * k / 3 - 2, y + 13, x + 13 + (w - 25) * k / 3 + 2, H2) for k in (1, 2)] + [(x + 13, (y + 13 + H2) / 2 - 2, x + w - 12, (y + 13 + H2) / 2 + 2)]: p.box(*q, fr); g.box(*q, 0)
        p.box(x + 13, H2 + 3, x + w - 12, H2 + 6, lo); s.box(x + 13, y + 13, x + w - 12, y + 27, 255); s.box(x + 13, y + 13, x + 22, y + h - 9, 210); p.box(x - 16, y + h, x + w + 16, y + h + 18, STONE); p.box(x - 16, y + h, x + w + 16, y + h + 4, hi); p.box(x - 16, y + h + 14, x + w + 16, y + h + 18, lo); b = y + h
        if ex == 'ac': p.box(x + 26, b - 46, x + 98, b + 4, (196, 194, 194), 3); p.box(x + 26, b - 46, x + 98, b - 42, (226, 222, 216)); [p.box(x + 32, b - 36 + q * 9, x + 74, b - 33 + q * 9, (140, 136, 146)) for q in range(4)]; p.box(x + 80, b - 34, x + 92, b - 8, (160, 156, 162)); g.box(x + 26, b - 46, x + 98, b, 0)
        if ex == 'plant': [(p.poly([(X - 11, b - 20), (X + 11, b - 20), (X + 8, b + 2), (X - 8, b + 2)], (190, 108, 76)), [p.oval(X + r.normal(0, 10), b - 30 - abs(r.normal(0, 10)), 8, 6, [(96, 128, 84), (124, 152, 96), (74, 104, 78)][q % 3]) for q in range(12)]) for X in (x + 36, x + 80)]
        if ex == 'box': p.box(x + 10, b - 14, x + w - 10, b + 4, (126, 84, 68)); [p.oval(x + 16 + q * 4.4, b - 18 - r.uniform(0, 14), 6, 5, [(98, 130, 86), (76, 106, 78)][q % 2]) for q in range(20)]; [p.oval(x + 16 + r.uniform(0, w - 32), b - 22 - r.uniform(0, 12), 4, 4, [(222, 90, 84), (246, 226, 214)][q % 2]) for q in range(16)]
        if ex == 'cat': X = x + 76; k = (56, 44, 58); p.oval(X, b - 16, 13, 18, k); p.oval(X - 3, b - 38, 10, 9, k); p.poly([(X - 12, b - 42), (X - 10, b - 54), (X - 4, b - 45)], k); p.poly([(X - 1, b - 45), (X + 5, b - 54), (X + 6, b - 42)], k); p.line([(X + 10, b - 4), (X + 24, b - 2), (X + 28, b + 12)], k, 5)
    a = mix(p.a, p.a * SH, blur(s.a, 3) * .6); put('nywall', paint(a, 2600, 18, 5, 90, .04, .01, 497, 30, .32), blur(g.a, 1.) * (1 - .4 * blur(s.a, 3)))
def ramp(k, st): q = [s[0] for s in st]; return np.stack([np.interp(k, q, [s[1][c] / 255 for s in st]) for c in range(3)], -1).astype(np.float32)
def tower():
    r = rng(500); nx, ny = 12, 5; w, h = S / nx, S / ny; ix, iy = (xx // w).astype(int) % nx, (yy // h).astype(int) % ny; u, v = xx % w / w, yy % h / h; D = ny, nx
    sky = np.clip(.62 * fbm(S, 560, 501, 4, aniso=(.55, 1.5)) + .5 * fbm(S, 240, 505, 3, aniso=(.4, 1.6)) - .08, 0, 1); dx, dy = r.integers(-34, 35, (2, ny, nx)); k = sky[(yy.astype(int) + dy[iy, ix]) % S, (xx.astype(int) + dx[iy, ix]) % S] + r.normal(0, .05, D)[iy, ix] + (v - .4) * r.normal(0, .12, D)[iy, ix]
    st = [(.05, (48, 52, 94)), (.32, (88, 82, 134)), (.5, (150, 114, 150)), (.66, (218, 150, 140)), (.82, (246, 200, 140)), (1., (255, 230, 182))]; a = ramp(k, st); a = paint(a, 3000, 54, 12, 58, .03, .008, 503, 12, .5); lit = np.zeros(D, np.float32)
    for j, i, n in ((0, 2, 3), (1, 8, 2), (2, 5, 1), (2, 10, 1), (3, 0, 2), (3, 7, 3), (4, 4, 2)):
        for q in range(n): lit[j, (i + q) % nx] = r.uniform(.8, 1)
    o = lit[iy, ix]; on = (o > 0) & (v < .72); t = np.clip(v / .72, 0, 1); R = mix(flat(S, (255, 234, 186)), flat(S, (222, 152, 94)), t); R = tone(R, (255, 253, 236), np.clip(1 - np.abs(v - .10) / .02, 0, 1) * (np.abs(u - .5) < .32)); ds = (v > .72 - r.uniform(.12, .26, D)[iy, ix]) & (np.abs(u - r.uniform(.3, .7, D)[iy, ix]) < r.uniform(.12, .3, D)[iy, ix]); R = tone(R, (138, 84, 78), ds * .7)
    a = mix(a, R, on * .84); a = np.where((v > .72)[..., None], ramp(k * .8, st) * .56 + .05, a); g = on * o * (.9 - .35 * t) * (1 - .6 * ds); e = np.minimum(u, 1 - u) * w; f = np.minimum(np.minimum(v, 1 - v), np.abs(v - .72)) * h; tr = np.abs(v - .17) * h
    B = np.maximum(np.clip(3.8 - e, 0, 1), np.clip(3.4 - f, 0, 1)); B = np.maximum(B, np.clip(1.8 - tr, 0, 1) * .8); a = tone(a, (84, 80, 116), B * .95); a = tone(a, (222, 190, 180), np.clip(1 - np.abs(1 - u) * w / 3.2, 0, 1) * .6); a = tone(a, (34, 32, 62), np.clip(1 - np.abs(u * w - 4.5) / 2.4, 0, 1) * .55)
    a = tone(a, (36, 34, 66), np.clip(1 - np.abs(v * h - 6) / 3.5, 0, 1) * .6); a = tone(a, (206, 176, 176), np.clip(1 - np.abs((v - .72) * h + 1) / 2.4, 0, 1) * .5); put('tower', paint(a, 1400, 30, 7, 62, .03, .008, 504, 20, .25), g * (1 - B))
def nyshop():
    r = rng(520); a = mix(flat(S, (255, 232, 182)), flat(S, (230, 160, 96)), np.clip(yy / S * 1.25 - .18, 0, 1)); a = paint(a, 600, 130, 44, 90, .03, .01, 521, 30, .6); p = Pen(on=a, wy=False); B = [(206, 136, 74), (224, 160, 94), (186, 112, 60), (238, 188, 124)]; cr = (246, 238, 222)
    def loaf(x, y, w, h, c): p.oval(x, y - h * .48, w / 2, h / 2, sh(c, .74)); p.oval(x - w * .03, y - h * .55, w * .45, h * .42, c); p.oval(x - w * .12, y - h * .7, w * .24, h * .14, sh(c, 1.2)); [p.line([(x + w * (q - .07), y - h * .86), (x + w * (q + .05), y - h * .36)], sh(c, 1.28), 4) for q in (-.2, .02, .24)]
    def horn(x, y, w, c): [(p.oval(x - np.cos(q) * w * .36, y - w * .14 - np.sin(q) * w * .16, w * .16, w * .15, sh(c, .72)), p.oval(x - np.cos(q) * w * .36 - 2, y - w * .16 - np.sin(q) * w * .16, w * .12, w * .11, sh(c, 1.08))) for q in (0, np.pi, .8, np.pi - .8, np.pi / 2)]
    def cake(x, y, w, h, c, ic, b=(200, 50, 52)):
        p.box(x - 5, y - 26, x + 5, y, (226, 214, 196)); p.oval(x, y - 3, w * .28, 6, (238, 228, 210)); p.oval(x, y - 27, w * .62, 8, cr); p.box(x - w / 2, y - 28 - h, x + w / 2, y - 32, c); p.box(x + w * .2, y - 28 - h, x + w / 2, y - 32, sh(c, .84)); [p.oval(x - w / 2 + (i + .5) * w / 6, y - 28 - h * .86, w / 11, h * (.18 + .12 * (i % 3)), ic) for i in range(6)]
        p.oval(x, y - 28 - h, w / 2, 10, ic); p.oval(x - w * .1, y - 31 - h, w * .3, 5, sh(ic, 1.08)); [p.oval(x + q * w, y - 37 - h + 14 * abs(q), 7, 7, b) for q in (-.32, -.11, .11, .32)]
    def basket(x, y, w, h):
        p.poly([(x - w / 2, y - h), (x + w / 2, y - h), (x + w * .42, y), (x - w * .42, y)], (166, 108, 62)); [p.line([(x - w * .46, y - h * q), (x + w * .46, y - h * q)], (206, 148, 92), 5) for q in (.2, .45, .7)]; [p.line([(x + w * q, y - h), (x + w * q * .9, y)], (126, 78, 50), 4) for q in (-.36, -.18, 0, .18, .36)]; p.box(x - w / 2 - 4, y - h - 6, x + w / 2 + 4, y - h + 6, (204, 146, 90), 5)
    for y in (356, 480):                                                                                                                  # shelves at the back
        p.box(56, y, 644, y + 13, (178, 108, 66)); x = 74
        while x < 620:
            k = r.integers(3); w = r.uniform(54, 84)
            if k < 2: loaf(x + w / 2, y, w, r.uniform(36, 50), B[r.integers(4)])
            else: w = 40; p.box(x, y - 62, x + w, y, [(214, 160, 120), (170, 176, 140), (220, 196, 150)][r.integers(3)], 8); p.box(x + 3, y - 72, x + w - 3, y - 58, (150, 92, 66), 3); p.box(x + 7, y - 42, x + w - 7, y - 20, (250, 236, 204))
            x += w + r.uniform(6, 16)
    person(p.d, 560, 800, 420, (176, 112, 84), r); p.oval(560, 404, 24, 28, (222, 160, 122)); p.box(532, 366, 588, 392, cr, 8); p.box(528, 500, 592, 700, (240, 226, 204), 10)                                        # the baker
    p.box(748, 620, 952, 806, (190, 118, 76)); p.oval(850, 610, 74, 13, (146, 84, 58)); p.box(845, 610, 855, 780, (120, 70, 54)); p.box(776, 330, 836, 412, (176, 108, 72)); p.box(784, 338, 828, 404, (244, 214, 164)); p.oval(850, 590, 12, 14, (232, 222, 204)); [p.oval(850 + q * 9, 566 - abs(q) * -5, 9, 9, (216, 96, 84)) for q in (-1, 0, 1)]
    a = tone(blur(p.a, 2.4), (252, 206, 144), np.full((S, S), .28)); hl = sum(np.exp(-(((xx - x) / 120) ** 2 + ((yy - y) / 110) ** 2)) for x, y in ((150, 330), (350, 318), (550, 330), (850, 312))); a = tone(a, (255, 250, 226), hl * .75); p = Pen(on=a, wy=False)
    for x, y in ((150, 316), (350, 304), (550, 316), (850, 298)): p.line([(x, 190), (x, y - 34)], (66, 58, 60), 4); p.poly([(x - 9, y - 38), (x + 9, y - 38), (x + 38, y), (x - 38, y)], (58, 78, 74)); p.line([(x - 9, y - 38), (x - 38, y)], (126, 150, 138), 4); p.oval(x, y + 3, 30, 9, (255, 253, 238)); p.oval(x, y + 9, 13, 11, (255, 253, 238))
    p.box(50, 622, 654, 638, (158, 94, 58)); p.box(50, 622, 654, 627, (214, 150, 98)); cake(122, 622, 92, 52, (238, 190, 176), (252, 232, 226)); cake(240, 622, 84, 44, (126, 76, 58), (96, 54, 48), (244, 220, 190)); cake(362, 622, 98, 60, (248, 226, 178), (255, 248, 232), (96, 92, 160)); [loaf(q, 622, 74, 42, B[i]) for i, q in enumerate((462, 540, 612))]; p.box(46, 772, 654, 792, (138, 80, 54))
    [p.poly(tape([(96 + q * 13, 776), (84 + q * 18, 668 + 8 * (q % 3))], 22, 16), B[q % 4]) for q in range(6)]; basket(130, 776, 126, 62); [horn(q, 774, 74, B[1]) for q in (238, 306, 374)]; [horn(q, 742, 70, B[3]) for q in (272, 340)]; [p.oval(446 + q * 30, 722 - 8 * (q % 2), 21, 18, sh(B[q % 4], .95)) for q in range(6)]; basket(522, 776, 190, 46); p.box(404, 748, 424, 776, cr)
    R = Pen(0, 'L', wy=False); [R.poly([(x, 800), (x + 250, 180), (x + 250 + q, 180), (x + q, 800)], 255) for x, q in ((-60, 74), (60, 26), (330, 96), (690, 60))]; a = tone(p.a, (250, 244, 236), blur(R.a, 5) * .17); a = tone(a, (120, 116, 158), np.clip(1 - (yy - 190) / 210, 0, 1) * .34)
    gl = rects([(46, 64, 654, 790), (746, 244, 954, 806), (722, 64, 978, 186)], 1); bars = [(0, 0, 46, S), (654, 0, 722, S), (978, 0, S, S), (0, 0, S, 66), (0, 186, S, 212), (345, 212, 355, 790), (722, 212, 748, S), (952, 212, 978, S), (748, 212, 952, 246), (748, 806, 952, S)] + [(q, 66, q + 9, 186) for q in (142, 243, 345, 447, 549, 846)]
    m = rects(bars, .6); H = dome(m > .5, 9) * 9; pn = rects([(10, 250, 36, 770), (668, 250, 708, 770), (988, 250, 1014, 770), (776, 838, 924, 968), (668, 830, 708, 975), (10, 830, 36, 975)], .6) > .5; H = H - dome(pn, 6) * 6; W = flat(S, (54, 88, 78)) * (.86 + .28 * noise(S, 30, 522, aniso=(9, .7)))[..., None]; W = paint(W, 1800, 80, 12, 90, .05, .01, 523, 4, .7); W = light(W, H, .45, .7, .8, (226, 238, 206)); a = mix(a, W, m)
    q = np.floor((yy - 812) / 21.6).astype(int); tu = xx / 46 + .5 * (q % 2); tv = (yy - 812) / 21.6 % 1; E = np.minimum(np.minimum(tu % 1, 1 - tu % 1) * 46, np.minimum(tv, 1 - tv) * 21.6); T = flat(S, (228, 216, 192)) * (1 + r.uniform(-.09, .07, 97))[(np.floor(tu).astype(int) * 7 + q * 13) % 97][..., None]; T = light(tone(T, (142, 126, 130), np.clip(1 - E / 2.6, 0, 1) * .9), np.clip(E / 4, 0, 1) * 3, .45, .5, .5); bs = rects([(46, 812, 654, 985)], .6); a = mix(a, T, bs)
    a = tone(a, (192, 176, 160), rects([(40, 788, 660, 812)], .8)); a = tone(a, (238, 226, 206), rects([(40, 788, 660, 793)], .8) * .9); a = mix(a, a * SH, np.clip(1 - np.abs(yy - 822) / 14, 0, 1) * bs * .7); a = tone(a, (126, 114, 124), rects([(0, 985, S, S)], 1)); a = tone(a, (176, 164, 162), rects([(0, 985, S, 990)], 1) * .8); p = Pen(on=a, wy=False)
    p.box(930, 520, 940, 600, (214, 172, 96), 4); p.box(826, 470, 886, 512, (240, 228, 204), 6); p.line([(836, 472), (856, 440), (876, 472)], (90, 70, 66), 3); p.line([(838, 486), (874, 486)], (150, 110, 100), 4); p.line([(844, 498), (868, 498)], (150, 110, 100), 4)
    for x, c in ((92, (244, 236, 226)), (172, (236, 128, 108)), (256, (246, 204, 104)), (610, (186, 156, 212))):                                # buckets with flowers on the pavement
        [p.poly(leaf(x + r.normal(0, 12), 900, -90 + r.normal(0, 34), r.uniform(60, 104), 20, r.normal(0, .4)), [(88, 124, 82), (66, 100, 74), (122, 150, 94)][q % 3]) for q in range(16)]
        for q in range(15): X, Y, z = x + r.normal(0, 24), 836 + r.normal(0, 20), r.uniform(9, 14); p.oval(X + 2, Y + 3, z, z * .9, sh(c, .74)); p.oval(X, Y, z * .92, z * .82, c); p.oval(X - 2, Y - 2, z * .4, z * .36, sh(c, 1.12 if max(c) < 230 else .88))
        p.poly([(x - 36, 896), (x + 36, 896), (x + 28, 1006), (x - 28, 1006)], (150, 158, 168)); p.poly([(x - 34, 898), (x - 18, 898), (x - 14, 1004), (x - 27, 1004)], (198, 204, 208)); p.poly([(x + 16, 898), (x + 36, 898), (x + 28, 1006), (x + 12, 1006)], (112, 114, 136)); p.box(x - 38, 890, x + 38, 900, (186, 192, 198), 3)
    sc = blur((yy < 118 + 16 * np.abs(np.sin(xx / S * np.pi * 14))).astype(np.float32), 5); a = paint(p.a, 2600, 26, 8, 90, .035, .01, 524, 30, .34); a = mix(a, a * SH, sc * .72 + np.clip(1 - yy / 330, 0, 1) * .22); m = np.maximum(m, rects([(340, 60, 350, 64)])); fg = np.clip(np.abs(p.a - arr(pil(p.a))).sum(2), 0, 1); g = gl * (1 - m) * np.clip(.30 + .8 * a.mean(2), 0, 1) * (1 - fg); put('nyshop', a, g)

NAMES = ['newari', 'carved', 'jhya', 'jhingati', 'limewash', 'courtyard', 'prairie', 'limestone', 'brownstone', 'nywall', 'tower', 'nyshop']
def one2(n):
    import time, traceback; p = CACHE + n + '.npz'; t = time.time()
    if not (os.path.exists(p) and n not in sys.argv[1:]):
        try: globals()[n](); c, g = OUT[n]; np.savez(p, c=c.astype(np.float32), g=g.astype(np.float32)); print(n, round(time.time() - t, 1), 's', flush=True)
        except Exception: print('FAILED', n, flush=True); traceback.print_exc()
    if not os.path.exists(p): return np.full((S // 2, S // 2, 3), .6, np.float32), np.zeros((S // 2, S // 2), np.float32)
    z = np.load(p); return z['c'], z['g']
if __name__ == '__main__':
    import multiprocessing as mp
    os.makedirs(C, exist_ok=True)
    with mp.get_context('fork').Pool(4) as P: res = P.map(one2, NAMES, 1)
    N = S // 2; strip = np.full((N * 2, N * 6, 4), 255, np.uint8)
    for i, (c, g) in enumerate(res): y, x = i // 6 * N, i % 6 * N; strip[y:y + N, x:x + N, :3] = (np.clip(c, 0, 1) * 255 + .5).astype(np.uint8); strip[y:y + N, x:x + N, 3] = (255 - np.clip(g, 0, 1) * 127).astype(np.uint8)
    out = os.path.join(HERE, '../world/assets/paint/surfaces2.webp'); Image.fromarray(strip).save(out + '.tmp', 'WEBP', quality=86, method=5, exact=True); os.replace(out + '.tmp', out)
    d = lambda a, b: float(np.abs(a - b).mean()); print('seams (about 1 is good):', *[f'{n} {d(c[:, 0], c[:, -1]) / d(c[:, 1:], c[:, :-1]):.1f}/{d(c[0], c[-1]) / d(c[1:], c[:-1]):.1f}' for n, (c, g) in zip(NAMES, res)], '| mean colour', *[f'{n} {tuple(int(v * 255) for v in c.mean((0, 1)))}' for n, (c, g) in zip(NAMES, res)])
    q = 320; sheet = Image.new('RGB', (q * 6, q * 4))                                                                                                   # each tile alone, then 2 x 2
    for i, (c, g) in enumerate(res): im = pil(c); sheet.paste(im.resize((q, q), Image.LANCZOS), (i % 6 * q, i // 6 * q)); h = im.resize((q // 2, q // 2), Image.LANCZOS); [sheet.paste(h, (i % 6 * q + a * q // 2, (i // 6 + 2) * q + b * q // 2)) for a in (0, 1) for b in (0, 1)]
    sheet.save(BUILD + 'surfaces2.png')
