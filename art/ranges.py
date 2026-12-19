"""Paints the horizons of the first half of the ride: the Himalaya (ridges-nepal.webp), Texas (ridges-usa.webp), New York (skyline-ny.webp).
The mountains are a real height field: ridges that branch from crests set by hand, worn by running water, lit from the right, looked at
from the road and then simplified into a few painted tones. Their colours come from skykeys.js, so they always match the hour.
ridges: two halves (far above, near below), red = light, alpha = shape. skyline: red = haze, green = lit windows, blue = their hue, alpha = shape.
Run from the project folder: python3 art/ranges.py nepal usa ny"""
import os
for _k in ('OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(_k, '2')
import ctypes, subprocess, sys, tempfile, time
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
from brush import rng, paint
W = 4096; OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../world/assets/paint')
def sm(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def mix(a, b, t): return a + (b - a) * t

# ---------- the slow loops, in C ----------
C = r'''
#include <math.h>
#include <stdlib.h>
typedef float F; typedef unsigned long long U; typedef long Z; static U rs;
static inline F rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (F)(rs >> 40) / 16777216.f; }
static int cut(F v, int a, int b) { return v < a ? a : v > b ? b : (int)v; }
/* every piece of ridge lifts a roof: height of its crest minus a fall that is steep at the crest and flatter below. g: ax ay ah bx by bh slope A B round reach */
void roofs(F *H, const F *wx, const F *wy, int w, int h, F dx, F dy, const F *g, int n, F mw) {
  for (int s = 0; s < n; s++, g += 11) {
    F ax = g[0], ay = g[1], ah = g[2], bx = g[3] - ax, by = g[4] - ay, bh = g[5] - ah, sl = g[6], A = g[7], B = g[8], c = g[9], R = g[10], L = 1.f / (bx * bx + by * by + 1e-9f), q = R + mw;
    int x0 = cut((fminf(ax, ax + bx) - q) / dx, 0, w), x1 = cut((fmaxf(ax, ax + bx) + q) / dx, 0, w), y0 = cut((fminf(ay, ay + by) - q) / dy, 0, h), y1 = cut((fmaxf(ay, ay + by) + q) / dy, 0, h);
    for (int i = y0; i < y1; i++) { F *restrict o = H + (Z)i * w; const F *restrict u = wx + (Z)i * w, *restrict v = wy + (Z)i * w;
      for (int j = x0; j < x1; j++) { F px = j * dx + u[j] - ax, py = i * dy + v[j] - ay, t = (px * bx + py * by) * L; t = t < 0 ? 0 : t > 1 ? 1 : t; F ex = px - t * bx, ey = py - t * by, d = sqrtf(ex * ex + ey * ey + c * c) - c, z = ah + t * bh - sl * d - A * d / (d + B); z = d > R ? -9.f : z; o[j] = z > o[j] ? z : o[j]; } } } }
/* every drop runs downhill, takes rock where it is fast and leaves it where it is slow. H in cells */
void rain(F *H, int w, int h, int n, int life, F rad, F cap, F ero, F dep, F iner, F evap, F grav, int seed) {
  F bw[128], sum = 0; int bo[128], m = 0, R = (int)rad + 1; for (int y = -R; y <= R; y++) for (int x = -R; x <= R; x++) { F d = sqrtf(x * x + y * y); if (d < rad && m < 128) { bw[m] = rad - d; sum += bw[m]; bo[m++] = y * w + x; } } for (int i = 0; i < m; i++) bw[i] /= sum;
  rs = 88172645463325252ULL + (U)seed * 2685821657736338717ULL; F E = R + 2;
  for (int k = 0; k < n; k++) { F x = E + rnd() * (w - 2 * E - 1), y = E + rnd() * (h - 2 * E - 1), vx = 0, vy = 0, sp = 1, wa = 1, se = 0;
    for (int l = 0; l < life; l++) { int i = (int)x, j = (int)y; F u = x - i, v = y - j, *p = H + (Z)j * w + i, a = p[0], b = p[1], c = p[w], d = p[w + 1], gx = (b - a) * (1 - v) + (d - c) * v, gy = (c - a) * (1 - u) + (d - b) * u, z = (a * (1 - u) + b * u) * (1 - v) + (c * (1 - u) + d * u) * v;
      vx = vx * iner - gx * (1 - iner); vy = vy * iner - gy * (1 - iner); F q = sqrtf(vx * vx + vy * vy); if (q < 1e-5f) break; vx /= q; vy /= q; F nx = x + vx, ny = y + vy; if (nx < E || ny < E || nx > w - E - 1 || ny > h - E - 1) break;
      int i2 = (int)nx, j2 = (int)ny; F u2 = nx - i2, v2 = ny - j2, *r = H + (Z)j2 * w + i2, z2 = (r[0] * (1 - u2) + r[1] * u2) * (1 - v2) + (r[w] * (1 - u2) + r[w + 1] * u2) * v2, dz = z2 - z, cp = fmaxf(-dz, .02f) * sp * wa * cap;
      if (dz > 0 || se > cp) { F t = dz > 0 ? fminf(dz, se) : (se - cp) * dep; se -= t; p[0] += t * (1 - u) * (1 - v); p[1] += t * u * (1 - v); p[w] += t * (1 - u) * v; p[w + 1] += t * u * v; }
      else { F t = fminf((cp - se) * ero, -dz); for (int o = 0; o < m; o++) p[bo[o]] -= t * bw[o]; se += t; }
      sp = sqrtf(fmaxf(.01f, sp * sp - dz * grav)); if (sp > 3) sp = 3; wa *= 1 - evap; x = nx; y = ny; } } }
/* height of the shade over every cell; the light comes from the right, b = rows towards the eye per column, f = how far a ray sinks per column */
void sun(const F *H, F *S, int w, int h, F b, F f) {
  for (int i = 0; i < h; i++) S[(Z)i * w + w - 1] = H[(Z)i * w + w - 1];
  for (int j = w - 2; j >= 0; j--) for (int i = 0; i < h; i++) { F y = i - b; y = y < 0 ? 0 : y; int a = (int)y; a = a > h - 2 ? h - 2 : a; F k = y - a, s = S[(Z)a * w + j + 1] * (1 - k) + S[(Z)(a + 1) * w + j + 1] * k - f, q = H[(Z)i * w + j]; S[(Z)i * w + j] = s > q ? s : q; } }
/* for every picture point how deep the eye gets, in rows of the height field; -9 = sky */
void look(const F *H, int w, int h, const F *d, const F *T, int rows, F *hit) {
  for (int j = 0; j < w; j++) { int k = 0; F p = -9; for (int i = 0; i < h && k < rows; i++) { F q = H[(Z)i * w + j] / d[i]; while (k < rows && T[k] <= q) { F f = (T[k] - p) / (q - p + 1e-9f); hit[(Z)k * w + j] = i - 1 + (f < 0 ? 0 : f > 1 ? 1 : f); k++; } p = q; } for (; k < rows; k++) hit[(Z)k * w + j] = -9; } }
/* flat dabs with clean edges: every point takes the calmest of the eight wedges around it */
void kuwa(const F *I, const F *M, F *O, int w, int h, int R) {
  int n = 0, ox[300], oy[300], se[300]; F we[300];
  for (int y = -R; y <= R; y++) for (int x = -R; x <= R; x++) { F d = x * x + y * y; if (d > (R + .4f) * (R + .4f)) continue; ox[n] = x; oy[n] = y; we[n] = expf(-d / (.9f * R * R)); se[n] = d > 0 ? ((int)floorf((atan2f(y, x) + 3.14159265f) / .78539816f + .5f)) & 7 : -1; n++; }
  for (int i = 0; i < h; i++) for (int j = 0; j < w; j++) { Z p = (Z)i * w + j; if (M[p] < .5f) { O[p] = I[p]; continue; } F a[8] = {0}, b[8] = {0}, c[8] = {0};
    for (int o = 0; o < n; o++) { int y = i + oy[o], x = j + ox[o]; if (y < 0 || x < 0 || y >= h || x >= w) continue; Z q = (Z)y * w + x; F m = M[q] * we[o], v = I[q]; if (se[o] < 0) { for (int k = 0; k < 8; k++) { a[k] += m * .3f; b[k] += m * .3f * v; c[k] += m * .3f * v * v; } } else { int k = se[o]; a[k] += m; b[k] += m * v; c[k] += m * v * v; } }
    F s = 0, t = 0; for (int k = 0; k < 8; k++) if (a[k] > .4f) { F e = b[k] / a[k], r = c[k] / a[k] - e * e; r = 1.f / ((r > 0 ? r : 0) + 4e-4f); r = r * r * r; s += r; t += r * e; } O[p] = s > 0 ? t / s : I[p]; } }
/* one mountain seen close: ribs laid on its smooth shape M, so they follow it down; ice flutes leave every crest like the barbs of a feather.
   g: ax ay and how far the crest stands out there, the same for b, slope A B round reach, way along the crest, seed, depth of the flutes, how far they lean downhill */
static F h1(F n) { F v = sinf(n * 12.9898f) * 43758.547f; return v - floorf(v); }
static F barb(F q) { q += .38f * sinf(q * .83f) + .21f * sinf(q * 2.17f + 1.3f); F i = floorf(q), f = fabsf(2 * (q - i) - 1); return (1 - f) * (.3f + .7f * h1(i)); }
void horn(F *H, const F *M, const F *wx, const F *wy, int w, int h, F dx, F dy, const F *g, int n, F mw, F lam) {
  for (int s = 0; s < n; s++, g += 15) {
    F ax = g[0], ay = g[1], ah = g[2], bx = g[3] - ax, by = g[4] - ay, bh = g[5] - ah, sl = g[6], A = g[7], B = g[8], c = g[9], R = g[10], sp = g[11], sd = g[12], fl = g[13], sw = g[14], l2 = bx * bx + by * by + 1e-9f, ln = sqrtf(l2), q = R + mw;
    int x0 = cut((fminf(ax, ax + bx) - q) / dx, 0, w), x1 = cut((fmaxf(ax, ax + bx) + q) / dx, 0, w), y0 = cut((fminf(ay, ay + by) - q) / dy, 0, h), y1 = cut((fmaxf(ay, ay + by) + q) / dy, 0, h);
    for (int i = y0; i < y1; i++) { F *o = H + (Z)i * w; const F *m = M + (Z)i * w, *u = wx + (Z)i * w, *v = wy + (Z)i * w;
      for (int j = x0; j < x1; j++) { F px = j * dx + u[j] - ax, py = i * dy + v[j] - ay, tt = (px * bx + py * by) / l2, t = tt < 0 ? 0 : tt > 1 ? 1 : tt, ex = px - t * bx, ey = py - t * by, d0 = sqrtf(ex * ex + ey * ey); if (d0 > R) continue;
        F d = sqrtf(d0 * d0 + c * c) - c, z = m[j] + ah + t * bh - sl * d - A * d / (d + B); if (z <= o[j]) continue;
        if (fl > 0) { F e = d0 / .07f; e = e > 1 ? 1 : e; e = e * e * (3 - 2 * e) / (1 + d0 * d0 * 1.4f); F k = (sp + tt * ln - sw * d0) / lam + sd + (px * by > py * bx ? 0 : 41.3f); z -= fl * e * (barb(k) + 1.5f * barb(k * .37f + 7.f)); }
        if (z > o[j]) o[j] = z; } } } }
'''
_lib = None
def call(name, *a):
    global _lib
    if _lib is None:
        d = tempfile.mkdtemp(); f = open(d + '/r.c', 'w'); f.write(C); f.close(); subprocess.run(['cc', '-O3', '-ffast-math', '-shared', '-o', d + '/r.dylib', d + '/r.c'], check=True); _lib = ctypes.CDLL(d + '/r.dylib')
    for x in a: assert not isinstance(x, np.ndarray) or (x.dtype == np.float32 and x.flags['C_CONTIGUOUS']), name
    getattr(_lib, name)(*[x.ctypes.data_as(ctypes.c_void_p) if isinstance(x, np.ndarray) else ctypes.c_float(x) if isinstance(x, float) else ctypes.c_int(int(x)) for x in a])

def field(h, w, sy, sx, seed, octs=4, gain=.5):
    """Smooth noise around 0 with a spread of 1. sy, sx = size of its largest shapes in pixels."""
    r = rng(seed); out, tot, g = 0, 0, 1.
    def B(n, s):
        s = max(s, 1.6); p = (np.arange(n) + r.uniform(0, s)) / s; i = p.astype(int); f = p - i; k = np.arange(n); M = np.zeros((n, i[-1] + 4), np.float32)
        M[k, i] = (1 - f) ** 3 / 6; M[k, i + 1] = (3 * f ** 3 - 6 * f ** 2 + 4) / 6; M[k, i + 2] = (-3 * f ** 3 + 3 * f ** 2 + 3 * f + 1) / 6; M[k, i + 3] = f ** 3 / 6; return M
    for o in range(octs): y, x = B(h, sy / 2 ** o), B(w, sx / 2 ** o); out = out + g * ((y @ r.standard_normal((y.shape[1], x.shape[1])).astype(np.float32)) @ x.T); tot += g * g; g *= gain
    return np.ascontiguousarray(out * (2.08 / tot ** .5), np.float32)

# ---------- ridges that branch like a tree. km: x along the horizon, y away from the eye, h above it ----------
def pt(T, az, el, d): return ((az + 90) * T['k'], d - T['r0'], d * np.tan(np.deg2rad(el)))
def ridge(T, P, lvl, roof=None):
    sl, A, B, R = roof or T['roof'][lvl]
    for a, b in zip(P[:-1], P[1:]): k = float(sm(*T['hard'], (a[2] + b[2]) / 2)); T['segs'].append((*a, *b, sl, A * (.4 + .6 * k), B, T['round'] * (1 - k), R))
def kids(T, P, lvl, r, p=.8):
    side = 1 if r.random() < .5 else -1
    for a, b in zip(P[:-1], P[1:]):
        if r.random() < p: side = -side; n = np.hypot(b[0] - a[0], b[1] - a[1]) + 1e-6; spur(T, (b[0], b[1], b[2] - .003), np.arctan2(b[0] - a[0], a[1] - b[1]) + side * r.uniform(.65, 1.15), lvl + 1, r.uniform(*T['len'][lvl + 1]), r, (a[2] - b[2]) / n)
def spur(T, p, ang, lvl, L, r, m=0.):
    """A ridge that runs down from p, steep at first, with shoulders; smaller ones leave it left and right. ang 0 = towards the eye."""
    g1, g2, lam = T['run'][lvl]; g2 = max(g2, m - g1); st, P, s, a, (x, y, h) = T['step'][lvl], [p], 0., ang, p
    while s < L and h > T['floor'] and y > .1:
        a += r.normal(0, .16) + (ang - a) * .25; h -= st * (g1 + g2 * np.exp(-s / lam)) * r.choice((.4, 1., 1.3), p=(.2, .5, .3)); x += np.sin(a) * st; y -= np.cos(a) * st; s += st; P.append((x, y, h))
    if len(P) > 1:
        ridge(T, P, lvl)
        if lvl + 1 in T['run']: kids(T, P, lvl, r)
def crest(T, C, r, parts, jag, e=lambda az: 1.35):
    """A skyline through hand-set points (azimuth, degrees high, km away), broken up on the way. Also tells which points are summits."""
    P, top = [], []
    for j in range(len(C) - 1):
        (a0, e0, d0), (a1, e1, d1) = C[j], C[j + 1]
        for i in range(parts):
            u = i / parts; q = (1 - u if e0 >= e1 else u) ** e((a0 + a1) / 2); w = 1 if i else 0; g = jag * (.5 if e(a0) < 1 else 1)
            P.append(pt(T, mix(a0, a1, u) + w * r.normal(0, .12), min(e0, e1) + abs(e0 - e1) * q + w * r.normal(0, g), mix(d0, d1, u) + w * r.normal(0, .3 * T['k']))); top.append(i == 0 and j > 0 and e0 > C[j - 1][1] and e0 > e1)
    P.append(pt(T, *C[-1])); top.append(False); return P, top
def terrain(T, w, warp, rough, bands, rains, seed, still=None):
    dx, dy = 180 * T['k'] / w, T['dy']; h = int((T['r1'] - T['r0']) / dy); x, y = (np.arange(w) * dx)[None].astype(np.float32), (np.arange(h) * dy)[:, None].astype(np.float32); F = lambda km, s, o=4: field(h, w, km / dy, km / dx, seed + s, o)
    wx, wy = [warp[0] * F(warp[1], s, 2) + .3 * warp[0] * F(warp[1] * .22, s + 1, 2) for s in (1, 3)]
    if still: q = 1 - .85 * np.exp(-((x - still[0]) / still[2]) ** 2 - ((y - still[1]) / still[3]) ** 2); wx *= q; wy *= q
    H = T['floor'] * (.55 + .10 * F(warp[1], 5, 3)); G = np.array(T['segs'], np.float32); call('roofs', H, wx, wy, w, h, dx, dy, G, len(G), float(max(abs(wx).max(), abs(wy).max())))
    H += rough[0] * (.8 - np.abs(F(rough[1], 7, 5))) * (.35 + .65 * sm(*T['hard'], H))
    if bands: p, k = bands; ph = (H + .10 * F(4., 12, 2) + .035 * x) / p; f = ph - np.floor(ph); H -= p * k * np.sin(2 * np.pi * f) / (2 * np.pi) * sm(-.3, .9, F(2.4, 14, 3)) * sm(2., 3., H) * sm(6.3, 5.2, H)      # beds of rock: steep walls and ledges
    c = (dx * dy) ** .5; H = np.ascontiguousarray(H / c, np.float32)
    for i, (n, rad, cap, life) in enumerate(rains): call('rain', H, w, h, n, life, float(rad), float(cap), .3, .3, .3, .015, .03, seed + i)
    return np.ascontiguousarray(nd.gaussian_filter(H, .7) * c, np.float32), dx, dy
SUN = [float(v) for v in np.array([.80, .50, .22]) / np.linalg.norm([.80, .50, .22])]       # right, up, towards the eye
def light(H, dx, dy, soft, big=5., fall=None):
    def lam(Z): gy, gx = np.gradient(Z, dy, dx); return (SUN[1] - gx * SUN[0] + gy * SUN[2]) / np.sqrt(1 + gx * gx + gy * gy), gx, gy
    B, bx, by = lam(nd.gaussian_filter(H, big)); f, gx, gy = lam(nd.gaussian_filter(H, 1.)); S = np.empty_like(H); call('sun', H, S, H.shape[1], H.shape[0], SUN[2] / SUN[0] * dx / dy, (fall or SUN[1] / SUN[0]) * dx)
    return dict(H=H, big=B, fine=f, slope=np.hypot(gx, gy), bx=bx, by=by, shade=np.clip((S - H) / soft, 0, 1), fold=np.clip((H - nd.gaussian_filter(H, 4.5)) / (1.8 * (dx * dy) ** .5), -1, 1))
def view(T, M, w, rows=1024, lo=-.55, hi=19.45):
    """What the eye sees of the height field, row 0 = lowest. 'above' = degrees above the next crest in front, 'gap' = km behind it."""
    H = M['H']; h = H.shape[0]; d = (T['r0'] + np.arange(h) * T['dy']).astype(np.float32); el = lo + (np.arange(rows) + .5) / rows * (hi - lo); hit = np.empty((rows, w), np.float32)
    call('look', H, w, h, d, np.tan(np.deg2rad(el)).astype(np.float32), rows, hit); i = np.clip(hit, 0, h - 1.01); j = i.astype(np.int32); f = i - j; c = np.arange(w)[None]
    V = {k: A[j, c] * (1 - f) + A[j + 1, c] * f for k, A in M.items()}; V.update(on=(hit > -2).astype(np.float32), far=T['r0'] + i * T['dy'], el=el[:, None].astype(np.float32))
    k = np.arange(rows)[:, None]; gap = np.diff(V['far'], axis=0, prepend=V['far'][:1]); e = np.maximum.accumulate(np.where(gap > T['gap'], k, -9999), axis=0); V['above'] = (k - e).astype(np.float32) * ((hi - lo) / rows); V['gap'] = np.take_along_axis(gap, np.maximum(e, 0), 0) * (e >= 0); return V
def fall(T, V):
    """Direction in which water would run, on the picture, in degrees: the brush follows it."""
    g = np.hypot(V['bx'], V['by']) + 1e-4; return np.rad2deg(np.arctan2((g - V['H'] / V['far'] * V['by'] / g) / V['far'] * 57.3 * 25.6, -V['bx'] / g / T['k'] * W / 180))
def strokes(t, a, ang, n, L, wd, alpha, seed): return paint(np.repeat(t[..., None], 3, 2).astype(np.float32), n, L, wd, lambda x, y: ang[y, x], .03, 0, seed, 9, alpha, a)[..., 0]
def spread(t, a):
    """Carry the tone a little way out under the transparent part, else the edges get a dark line."""
    d, i = nd.distance_transform_edt(a < .03, return_indices=True); return mix(t[i[0], i[1]], .8, sm(8, 40, d))
def save(name, t, a, q=88, g=None, b=None):
    o = np.stack([t, t if g is None else g, t if b is None else b, a], -1); p = os.path.join(OUT, name); Image.fromarray((np.clip(o, 0, 1) * 255 + .5).astype(np.uint8)).save(p + '.tmp', 'WEBP', quality=q, method=5, exact=True); os.replace(p + '.tmp', p); print(name, o.shape, os.path.getsize(p) // 1024, 'KB')

# ---------- Nepal ----------
FAR = dict(k=.4363, r0=15., r1=36., dy=.012, run={1: (.42, .75, .9), 2: (.55, .55, .4), 3: (.70, .50, .2)}, roof={0: (.42, 1.25, .60, 5.), 1: (.55, .50, .30, 3.2), 2: (.72, .20, .12, 1.5), 3: (.90, .08, .06, .7)}, step={1: .38, 2: .24, 3: .15}, len={2: (1., 2.2), 3: (.4, .8)}, floor=.7, hard=(1., 3.2), round=.05, gap=.8)
CREST = [(-92, 5.2, 29), (-86, 5.8, 28.5), (-80, 7, 28), (-75, 5.9, 28.6), (-70, 7.6, 27.5), (-65, 6.3, 28.5), (-58, 8.8, 28), (-53, 6.9, 29), (-47, 7.3, 28.6), (-42, 8.3, 28), (-37, 6.8, 29), (-31, 7.8, 28.6), (-27, 7.2, 29), (-22, 8.9, 28.6), (-17.5, 9.5, 28.4), (-12, 10.4, 28), (-7.5, 9.3, 28.4), (-3, 8.4, 28.8), (1, 7, 29.2), (5, 7.9, 29), (9, 7.2, 29.4), (13, 7.6, 28.8), (17, 7.7, 28),
         (31, 7.5, 28), (35, 9, 28.6), (39, 8, 29), (44, 8.9, 28.6), (48.5, 10.2, 28), (53, 8, 28.6), (59, 8.9, 28), (64, 7.2, 28.6), (70, 8.3, 28), (76, 6.6, 28.6), (82, 7.4, 28), (88, 5.8, 28.6), (93, 5.4, 29)]
def plume(t, a, az0, az1, L, rise, th, k, seed):
    """Snow blown off the highest point between two azimuths, to the right."""
    px, py = W / 180, 25.6; c0 = int((az0 + 90) * px); tops = np.argmax(a[:, c0:int((az1 + 90) * px)] > .5, 0); i = int(np.argmin(tops)); x0, y0 = c0 + i, float(tops[i]) + 1; n = int(L * px); u = np.arange(n) / n; v = (np.arange(512)[:, None] - y0 + rise * py * (1 - np.exp(-2.2 * u))[None]) / ((.10 + th * u ** .8) * py)[None]
    d = np.clip(np.exp(-np.where(v < 0, 1.1, 2.2) * v * v) * (1 - u) ** 1.2 * np.clip(.62 + .42 * field(512, n, 7, 60, seed, 4), 0, 1.3) * k, 0, .85); xs = x0 + np.arange(n); A = a[:, xs]; t[:, xs] = (t[:, xs] * A + .97 * d * (1 - A)) / np.maximum(A + d * (1 - A), 1e-3); a[:, xs] = A + d * (1 - A)
def far_range(seed=4):
    T = dict(FAR, segs=[]); r = rng(seed); calm = lambda az: .85 if -24 < az < -2 else 1.35; P, top = crest(T, CREST, r, 6, .15, calm); ridge(T, P, 0)
    for p, t in zip(P, top):
        az = p[0] / T['k'] - 90
        if 15.5 < az < 32.5: continue
        if t:
            for a in ((-.55, .5) if r.random() < .6 else (-.7, 0., .65)): spur(T, p, a + r.normal(0, .1), 1, 12., r)
        elif r.random() < (.12 if calm(az) < 1 else .22): spur(T, p, r.normal(0, .35), 1, 12., r)
    r = rng(99)                                             # quiet ridges behind the fishtail
    for p in P[::2]:
        if 15.5 < p[0] / T['k'] - 90 < 32.5: spur(T, p, r.normal(0, .3), 1, 12., r)
    w = 2 * W; t0 = time.time(); H, dx, dy = terrain(T, w, (.15, 2.6), (.07, .5), (.42, .75), [(2400000, 3.4, 3., 70), (1400000, 2., 2., 40)], 30, (114 * T['k'], 9., 1.9, 2.6)); V = view(T, light(H, dx, dy, .03), w); print('far range:', len(T['segs']), 'pieces,', round(time.time() - t0), 's')
    n1, n2 = field(1024, w, 14, 14, 71, 3), field(1024, w, 150, 150, 72, 3); el, h = V['el'], V['H']
    v = (.5 * V['big'] + .5 * V['fine']) * (1 - V['shade']) + .03 * n1; half, lit = sm(.35, .43, v), sm(.57, .65, v)
    snow = mix(.42 + .07 * sm(-.3, .4, V['big']) + .035 * V['fold'] + .012 * n2, .75 + .23 * lit, half); rock = .11 + .04 * V['fold'] + .02 * n1 + .15 * half + .13 * lit
    hold = .3 + 2.1 * sm(1.9, 4.2, h + .25 * n2 + .08 * n1) + 1.6 * sm(4.2, 5.8, h); t = mix(rock, snow, sm(.14, -.14, V['slope'] - hold + .12 * n1))         # snow slides off what is too steep
    air = .06 + .26 * sm(22, 31, V['far']); t = np.where(t < .62, mix(t, .54, air), t - .04 * air); t = mix(t, .62, .55 * np.exp(-V['above'] / .45) * np.clip(V['gap'] / 3, 0, 1) * sm(5.2, 2.5, h))
    foot = sm(6.6, 2., el + .4 * n2); t = mix(t, .62, .5 * foot); a = (1 - .8 * foot ** 1.4) * sm(-.4, 1.4, el)
    return [np.ascontiguousarray(x, np.float32) for x in (t, V['on'], a, fall(T, V), n2)]

# the fishtail stands in front of the range: two steep horns with a notch, a long ridge to each side, ribs and ice flutes that fan out towards the eye (azimuth, degrees high, km away)
HORNS = [(22.95, 14.7, 24.3, -14), (25, 15.3, 23.9, 5)]                     # last number: where its middle ridge points, 0 = at us
LEFT = [(22.95, 14.7, 24.3), (22.6, 13.75, 24.35), (22.15, 13.05, 24.4), (21.75, 12.15, 24.5), (21.2, 11.35, 24.55), (20.75, 10.45, 24.6), (20.2, 9.55, 24.7), (19.5, 9, 24.8), (18.9, 9.3, 24.8), (18.35, 9.9, 24.8), (17.8, 9, 24.8), (17, 8, 24.7), (16.1, 7.5, 24.6), (15.2, 7.7, 24.5), (14.2, 6.6, 24.4), (12.9, 5.9, 24.2), (11.4, 5.2, 24), (9.5, 4.3, 23.6), (7.5, 3.4, 23.2)]
RIGHT = [(25, 15.3, 23.9), (25.3, 14.3, 23.92), (25.75, 13.5, 23.95), (26.2, 12.5, 24), (26.75, 11.7, 24.1), (27.2, 10.8, 24.2), (27.8, 9.9, 24.3), (28.5, 9.25, 24.4), (29.3, 9.1, 24.5), (29.95, 9.6, 24.5), (30.45, 10.1, 24.5), (31, 9.1, 24.55), (31.8, 8, 24.6), (32.8, 7.4, 24.6), (33.8, 7.6, 24.6), (34.6, 8, 24.6), (35.6, 6.9, 24.5), (37.2, 6, 24.3), (39.2, 5.1, 24), (41.5, 4.2, 23.7), (44, 3.3, 23.3)]
def steep(D): a, b = 6.4 - 1.72 * D, 4.6 * np.exp(-D / 5); return .5 * (a + b + np.sqrt((a - b) ** 2 + .25))       # how it falls: a straight steep pyramid on long feet
def barbs(q): q = q + .38 * np.sin(q * .83) + .21 * np.sin(q * 2.17 + 1.3); i = np.floor(q); h = np.sin(i * 12.9898) * 43758.547; return (1 - np.abs(2 * (q - i) - 1)) * (.3 + .7 * (h - np.floor(h)))
def fishtail(w, n2, seed=11, flute=.04, lam=.15, sweep=.9, drops=0, ribs=1., keel=.17):
    """The highest peak on its own: tone, shape, brush direction and first column in a picture w wide."""
    T = dict(k=.4363, r0=14.5, dy=.010, gap=.6); dx, dy = 180 * T['k'] / w, T['dy']; c0, n, h = int(88 / 180 * w), int(54 / 180 * w), 1250; r = rng(seed); S = []
    def P(q): x, y, z = pt(T, *q[:3]); return x - c0 * dx, y, float(z)
    tops = [(*P(q), float(np.deg2rad(q[3]))) for q in HORNS]; mx, my = (tops[0][0] + tops[1][0]) / 2, (tops[0][1] + tops[1][1]) / 2; bend = lambda k, D: tops[k][3] + .16 * np.sin(1.4 * D + 2 * k) * sm(.2, 1.5, D)
    def shape(X, Y, fl=0.):
        """The mountain without its ribs: two four-sided horns grown together, with flutes that fan out and split on the way down."""
        Q = []
        for k, (cx, cy, cz, _) in enumerate(tops):
            ex, ey = X - cx, cy - Y; D = np.hypot(ex, ey) + 1e-4; th = np.arctan2(ex, ey); a = bend(k, D); u = np.where(th > a, (th - a) / (np.pi / 2 - a), (a - th) / (np.pi / 2 + a)); z = steep(D * (1 + keel * np.abs(np.sin(np.pi * u)))) + cz - 6.43
            if fl: v = np.log2(np.maximum(D, .22) / .22); i = np.floor(v); m = 2.6 * 2. ** i; z = z - fl * sm(.06, .45, D) * (1 - .8 * sm(1.5, 3.8, D)) * mix(barbs(th * m + 17 * i + 40 * k), barbs(th * 2 * m + 17 * (i + 1) + 40 * k), sm(.3, .8, v - i))
            Q.append(z)
        return .5 * (Q[0] + Q[1] + np.sqrt((Q[0] - Q[1]) ** 2 + .004))
    def add(Q, sl, A, B, fl):
        s, sd = 0., float(r.uniform(0, 90))
        for a, b in zip(Q[:-1], Q[1:]): S.append((*a, *b, sl, A, B, 0., max(a[2], b[2]) / sl + .03, s, sd, fl, sweep)); s += np.hypot(b[0] - a[0], b[1] - a[1])
    def rib(x, y, th, L, lvl, p0, pr=0., way=None):
        """A rib that runs down the face and stands out by p0 km (pr where it leaves its parent); smaller ones leave it left and right."""
        st, wob = (.18, .13, .09)[lvl], (.09, .13, .17)[lvl]; a, s, Q, K, side = th, 0., [(x, y, pr)], [], 1 if r.random() < .5 else -1
        while s < L and y > .3:
            s += st
            if way: u, v = way(s); a = np.arctan2(u - x, y - v); x, y = u, v
            else: a += r.normal(0, wob) + (th - a) * .3; x += np.sin(a) * st; y -= np.cos(a) * st
            D = np.hypot(x - mx, y - my); q = p0 * (.7 + .6 * sm(1, 4, D) if lvl == 0 else 1) * sm(0, .5 if lvl == 0 else .15, s); q = float((pr * np.exp(-s / (.75 if lvl == 0 else .25)) + q) * (1 - sm(.55 * L, L, s)) * r.uniform(.8, 1.2)); Q.append((x, y, q))
            if lvl < 2 and s > (.2, .12)[lvl] and r.random() < (.9, .8)[lvl]: side = -side; K.append((x, y, a + side * r.uniform(.5, 1.), (min(1.5, .3 + .35 * D) if lvl == 0 else .35) * r.uniform(.7, 1.3), lvl + 1, (.16, .075)[lvl] * ribs * r.uniform(.8, 1.2), .9 * q))
        add(Q, *((.75, .14, .08), (.85, .08, .05), (.95, .04, .03))[lvl], flute * .4)
        for k in K: rib(*k)
    for k in (0, 1): c = tops[k]; rib(c[0], c[1], c[3], 10., 0, .2 * ribs, 0., lambda s, c=c, k=k: (c[0] + s * np.sin(bend(k, s)), c[1] - s * np.cos(bend(k, s))))
    for k, th, d0, L in ((1, 34, 0, 10), (1, 63, 0, 9), (0, -42, 0, 10), (0, -67, 0, 9), (1, 19, 1.5, 8), (1, 49, 1.3, 8), (1, 77, 1.7, 7), (0, -28, 1.4, 8), (0, -55, 1.6, 8), (0, -80, 1.8, 7), (0, 1, 1.9, 8)): t = np.deg2rad(th); c = tops[k]; rib(c[0] + d0 * np.sin(t), c[1] - d0 * np.cos(t), t, float(L), 0, .26 * ribs)
    for L, lean in ((LEFT, -8), (RIGHT, 8)):                 # the skyline: broken up, with shoulders and lower peaks, and ribs that come forward from them
        Q = []
        for a, b in zip(L[:-1], L[1:]):
            for u in (0, .34, .67): e = 1 if u else 0; q = P((mix(a[0], b[0], u) + e * r.normal(0, .035), mix(a[1], b[1], u) + e * r.normal(0, .09), mix(a[2], b[2], u))); Q.append((q[0], q[1], max(.02, q[2] - float(shape(q[0], q[1])))))
        add(Q, 1., .25, .12, flute)
        for q in Q[20:-4]:
            if r.random() < .4: rib(q[0], q[1], np.deg2rad(r.uniform(-30, 30) + lean), r.uniform(2.5, 6), 0, .2 * ribs, q[2])
    x, y = (np.arange(n) * dx)[None].astype(np.float32), (np.arange(h) * dy)[:, None].astype(np.float32); F = lambda km, s, o=3: field(h, n, km / dy, km / dx, seed * 10 + s, o); D = np.hypot(x - mx, y - my); k = .25 + .75 * sm(.4, 2.6, D); f32 = lambda A: np.ascontiguousarray(A, np.float32)
    wx, wy = [f32((.10 * F(1.7, s, 2) + .026 * F(.34, s + 1, 2)) * k) for s in (1, 3)]; soft = .05 * F(1.1, 8) * sm(.5, 2.5, D); M, H, G = f32(shape(x + wx, y + wy) + soft), f32(shape(x + wx, y + wy, flute * 1.5) + soft), np.array(S, np.float32)
    call('horn', H, M, wx, wy, n, h, dx, dy, G, len(G), float(max(abs(wx).max(), abs(wy).max())), float(lam)); c = (dx * dy) ** .5; H = f32((H + .010 * F(.25, 7, 4)) * sm(0, 3.2, y) / c)
    if drops: call('rain', H, n, h, drops, 55, 2.2, 1.6, .3, .3, .3, .015, .03, seed)
    H = f32(nd.gaussian_filter(H, .8) * c); M = light(H, dx, dy, .03, 4., .95); gy, gx = np.gradient(nd.gaussian_filter(H, 2.), dy, dx); M['fill'] = (.80 + .45 * gx + .40 * gy) / np.sqrt(1 + gx * gx + gy * gy); V = view(T, M, n); n2 = n2[:, c0:c0 + n]       # fill = the soft sky light from the left
    n1, n3, z, el = field(1024, n, 12, 12, 91, 3), field(1024, n, 60, 30, 92, 3), V['H'], V['el']; v = (.5 * V['big'] + .5 * V['fine']) * (1 - V['shade']) + .025 * n1; half, lit = sm(.36, .43, v), sm(.56, .63, v)
    snow = mix(.22 + .24 * sm(.2, .95, V['fill']) + .03 * V['fold'], .76 + .22 * lit, half); rock = .06 + .05 * V['fold'] + .08 * V['fill'] + .02 * n1 + .16 * half + .13 * lit; t = mix(rock, snow, sm(.16, -.16, V['slope'] - (.9 + 1.9 * sm(1.6, 4.6, z) + .22 * n3 + .10 * n1)))
    t = mix(t, .60, .04 + .60 * sm(8.5, 3.6, el + .3 * n2)); print('fishtail:', len(S), 'pieces'); return t, V['on'], fall(T, V), c0
def himalaya(base=None, **k):
    t, on, a, ang, n2 = [x.copy() for x in (base or far_range())]; w = 2 * W; ht, hon, hang, c0 = fishtail(w, n2, **k); s = np.s_[:, c0:c0 + hon.shape[1]]
    t[s] = np.where(hon > .5, ht, mix(t[s], .62, .5 * nd.gaussian_filter(hon, 18))); ang[s] = np.where(hon > .5, hang, ang[s]); on[s] = np.maximum(on[s], hon)
    o = np.empty((1024, w), np.float32); call('kuwa', t, on, o, w, 1024, 4); hf = lambda A: A.reshape(512, 2, W, 2).mean((1, 3))[::-1]; t = hf(o * on) / np.maximum(hf(on), 1e-3); a = hf(on * a).copy(); ang = ang[::2, ::2][::-1]
    t = strokes(t, a, ang, 26000, 12, 3.2, .5, 5).copy(); tops = [(z, round(19.45 - np.argmax(a[:, int((z + 90) * W / 180)] > .4) / 25.6, 1)) for z in (-58, -12, 5, 17, 22.9, 23.8, 25, 31, 35, 48.5)]; print('height of the skyline by azimuth:', tops)
    plume(t, a, 24, 26.5, 5., 1., 1.1, 1.1, 81); plume(t, a, 47, 50, 3.2, .5, .7, .8, 82); plume(t, a, -59.5, -56.5, 3., .5, .6, .7, 83); return t, a
NEAR = dict(k=.105, r0=2., r1=11., dy=.0045, run={1: (.28, .15, .3), 2: (.38, .10, .15)}, roof={0: (.36, .15, .10, 2.5), 1: (.45, .08, .06, 1.2), 2: (.55, .04, .04, .5)}, step={1: .14, 2: .08}, len={2: (.25, .6)}, floor=.03, hard=(5., 9.), round=.03, gap=.45)
HILLS = [[(-92, 4.4, 9.6), (-84, 5, 9.4), (-76, 4.2, 9.8), (-66, 5.1, 9.4), (-57, 4.3, 9.8), (-49, 4.9, 9.2), (-40, 3.9, 9.6), (-31, 4.4, 9.4), (-22, 3.4, 9.8), (-13, 3.7, 9.5), (-5, 3, 9.8), (3, 3.4, 9.6), (10, 2.9, 9.9), (17, 3.7, 9.6), (25, 3.5, 9.4), (33, 4.5, 9.6), (41, 4, 9.8), (50, 5.1, 9.3), (60, 4.3, 9.6), (70, 5, 9.4), (80, 4.2, 9.7), (92, 4.8, 9.4)],
         [(-92, 3.4, 5.8), (-82, 2.7, 6), (-72, 3.7, 5.6), (-62, 2.9, 5.9), (-53, 3.5, 5.5), (-43, 2.5, 5.9), (-34, 3, 5.6), (-25, 2, 5.9), (-16, 2.3, 5.7), (-8, 1.5, 6), (1, 1.7, 5.8), (9, 1.3, 6.1), (17, 2.1, 5.8), (26, 2.7, 5.5), (34, 2.3, 5.9), (43, 3.3, 5.5), (53, 2.6, 5.9), (64, 3.6, 5.5), (75, 2.8, 5.9), (85, 3.5, 5.6), (93, 3, 5.8)],
         [(-92, 1.9, 3.3), (-80, 2.5, 3.1), (-69, 1.7, 3.4), (-58, 2.2, 3.1), (-47, 1.4, 3.4), (-36, 1.6, 3.2), (-25, .9, 3.5), (-14, .9, 3.4), (-3, .5, 3.6), (9, .45, 3.6), (20, 1, 3.4), (31, 1.6, 3.2), (42, 1.2, 3.4), (54, 2.1, 3.1), (66, 1.5, 3.4), (78, 2.3, 3.1), (92, 1.8, 3.3)]]
def foothills(seed=21):
    T = dict(NEAR, segs=[]); r = rng(seed)
    for C_ in HILLS:
        P, top = crest(T, C_, r, 5, .05, lambda az: 1.); ridge(T, P, 0)
        for p, t in zip(P, top):
            if t: spur(T, p, -.5 + r.normal(0, .15), 1, 3., r); spur(T, p, .5 + r.normal(0, .15), 1, 3., r)
            elif r.random() < .4: spur(T, p, r.normal(0, .5), 1, 3., r)
    t0 = time.time(); H, dx, dy = terrain(T, W, (.05, .8), (.012, .25), None, [(1400000, 3., 2.2, 60)], 60); F = lambda km, s, o=3: field(H.shape[0], W, km / dy, km / dx, seed + s, o)
    wood = sm(-.1, .45, F(.55, 1) + .4 * F(.12, 2) - .1); leaf = F(.016, 3, 2); M = light(H, dx, dy, .006, 4.); M.update(H=np.ascontiguousarray(H + wood * .0035 * np.clip(leaf + .6, 0, 2), np.float32), wood=wood, leaf=leaf); V = view(T, M, W); print('foothills:', len(T['segs']), 'pieces,', round(time.time() - t0), 's')
    n1, n2, d = field(1024, W, 20, 10, 61, 3), field(1024, W, 160, 80, 62, 3), V['far']; v = (.5 * V['big'] + .5 * V['fine']) * (1 - .75 * V['shade']) + .025 * n1; half, lit = sm(.40, .50, v), sm(.64, .74, v); t = .20 + .19 * half + .20 * lit + .05 * V['fold']
    ph = V['H'] / np.where(d < 4.4, .013, np.where(d < 7.6, .021, .034)) + .3 * n2; f = ph - np.floor(ph); acre = (1 - V['wood']) * sm(.85, .5, V['slope'])
    t = t + acre * (.07 - .13 * sm(.30, .10, f) + .07 * (np.sin(np.floor(ph) * 12.9898) * 43758.5453 % 1 - .5)) + V['wood'] * (-.06 + .035 * np.clip(V['leaf'], -1.5, 1.5))           # terraces, woods
    t = mix(t, .58, .42 * sm(3.2, 10, d)); a = (1 - .30 * sm(3.5, 10, d)) * (1 - .78 * np.exp(-V['above'] / .45) * np.clip(V['gap'] / 1.2, 0, 1)) * sm(-.5, .9, V['el'] + .25 * n2)
    o = np.empty((1024, W), np.float32); call('kuwa', np.ascontiguousarray(t, np.float32), V['on'], o, W, 1024, 2); hf = lambda A: A.reshape(512, 2, W).mean(1)[::-1]; m = V['on']; t = hf(o * m) / np.maximum(hf(m), 1e-3); a = hf(m * a).copy(); t = strokes(t, a, fall(T, V)[::2][::-1], 9000, 11, 3, .4, 6).copy()
    ac, dd = hf(acre * m), hf(d); n = 0
    while n < 260:
        x, y = r.integers(4, W - 6), r.integers(380, 500)
        if ac[y, x] > .55 and a[y, x] > .5 and dd[y, x] < 8: t[y - 1:y + 1, x:x + 2 + (dd[y, x] < 5)] = .95; t[y + 1, x:x + 3] = .12
        n += 1
    return t, a
def nepal(): (ft, fa), (nt, na) = himalaya(), foothills(); save('ridges-nepal.webp', np.vstack([spread(ft, fa), spread(nt, na)]), np.vstack([fa, na]), 86)

# ---------- Texas ----------
def texas():
    w, h = 2 * W, 512; az = np.arange(w) / w * 180 - 90; el = (11.2 - (np.arange(h) + .5) / h * 11.75)[:, None]; n = lambda sc, s, o=3: field(1, w, 9, sc * w / 180, s, o)[0]; low = mix(9., 1.12, sm(-63, -59, az) * sm(34, 29, az)); hf = lambda A: A.reshape(256, 2, W, 2).mean((1, 3)); t, a = np.full((h, w), .55), np.zeros((h, w))
    for k, (L, al, s) in enumerate([([(-80, 8, 2.7, .9), (-66, 5, 1.9, .7), (-38, 7, .8, .6), (-6, 6, .72, .6), (22, 6, .85, .6), (44, 6, 1.7, .7), (60, 7, 2.5, .9), (80, 8, 2.9, .9)], .55, 1), ([(-88, 5, 2.0, .6), (-72.5, 3.4, 1.6, .5), (-56, 4, 1.05, .5), (-27, 3.4, .95, .4), (-15, 2, .7, .4), (6, 3, .9, .4), (35, 3.4, 1.15, .5), (52, 3.6, 1.9, .5), (70, 4.4, 2.2, .6), (87, 4, 1.7, .5)], .8, 11)]):
        p = .30 + .10 * n(14, s) + .02 * n(1, s + 5); d0 = .3 * n(1.6, s + 3)
        for c, q, H, e in L: d = q - abs(az - c) + d0; p = np.maximum(p, H * (.52 * sm(0, e * 2.6, d) + .48 * sm(e * 1.1, e * 1.5, d)))
        p = np.minimum(p, low + .03 * n(3, s + 7)); y = el / np.maximum(p, .05); fl = field(h, w, 60, 9, s + 8, 3); z = .50 + .16 * sm(.84, .92, y) - .13 * sm(.46, .58, y) * sm(.90, .82, y) * (1 + .5 * fl) + .02 * fl + .05 * k; m = np.clip((p - el) * h / 11.75 + .5, 0, 1); t = mix(t, z, m); a = mix(a, al * sm(-.5, .45, el), m)
    far = hf(t), hf(a); r = rng(8); ti, ai = Image.new('L', (w, h), 120), Image.new('L', (w, h)); dt, da = ImageDraw.Draw(ti), ImageDraw.Draw(ai); Y = lambda e: (11.2 - e) / 11.75 * h
    for cnt, r0, r1, b, up, tone, al, s in [(3600, .05, .12, .16, .22, .56, 150, 21), (2000, .09, .25, .06, .40, .34, 240, 31)]:
        g = n(11, s) + .5 * n(3, s + 1); line = b + .05 * n(8, s + 2); pts = [(i, line[i]) for i in range(0, w, 16)] + [(w, line[-1]), (w, h), (0, h)]; P = [(x, Y(e) if e < 9 else e) for x, e in pts]; dt.polygon(P, fill=int(255 * (tone + .06))); da.polygon(P, fill=al)
        for x in np.sort(r.uniform(0, w - 1, cnt)):
            k = g[int(x)]
            if k < -.35: continue
            k = min(1., .45 + .5 * k); q = r.uniform(r0, r1) * (.6 + .6 * k); e = line[int(x)] + r.uniform(.1, 1) * up * k; rx, ry = q * w / 180 * 1.35, q * h / 11.75 * 1.05; y = Y(e); v = tone + r.normal(0, .03); box = (x - rx, y - ry, x + rx, y + ry); dt.ellipse(box, fill=int(255 * v)); da.ellipse(box, fill=al); dt.ellipse((x - rx * .85, y - ry, x + rx * .55, y + ry * .1), fill=int(255 * (v + .11)))
            if y + ry < Y(line[int(x)]): dt.rectangle((x - rx * .7, y, x + rx * .7, Y(line[int(x)]) + 1), fill=int(255 * (v - .05))); da.rectangle((x - rx * .7, y, x + rx * .7, Y(line[int(x)]) + 1), fill=al)
    nt, na = hf(np.asarray(ti, np.float32) / 255), hf(np.asarray(ai, np.float32) / 255 * sm(-.5, .1, el)); e2 = 11.2 - (np.arange(256) + .5) / 256 * 11.75; c0, c1 = int(30 / 180 * W), int(120 / 180 * W)
    print('Texas, highest point between -60 and +30:', [round(float(e2[np.argmax((x[:, c0:c1] > .1).any(1))]), 2) for x in (far[1], na)]); save('ridges-usa.webp', np.vstack([spread(*far), spread(nt, na)]), np.vstack([far[1], na]), 88)

# ---------- New York ----------
GAP = (-40.5, -28.3)                                     # the avenue: here the sun goes down
class City:
    """Draws towers twice as large as needed. Tone = haze, g = light, b = hue of that light."""
    def __init__(s, seed): s.w, s.h, s.r, s.u = 2 * W, 1024, rng(seed), 2 * W / 180; s.i, s.m = Image.new('RGB', (s.w, s.h)), Image.new('L', (s.w, s.h)); s.d, s.k = ImageDraw.Draw(s.i), ImageDraw.Draw(s.m)
    def X(s, az): return (az + 90) * s.u
    def c(s, *v): return tuple(int(255 * min(max(float(x), 0.), 1.)) for x in (*v, 0., 0.)[:3])
    def poly(s, P, *v): P = [(float(x), float(y)) for x, y in P]; s.d.polygon(P, fill=s.c(*v)); s.k.polygon(P, fill=255)
    def line(s, P, w, *v): P = [(float(x), float(y)) for x, y in P]; s.d.line(P, fill=s.c(*v), width=w); s.k.line(P, fill=255, width=w)
    def box(s, x0, y0, x1, y1, *v):
        if x1 >= x0 and y1 >= y0: s.d.rectangle((x0, y0, x1, y1), fill=s.c(*v)); s.k.rectangle((x0, y0, x1, y1), fill=255)
    def gold(s, x): return .60 * float(np.exp(-abs(x / s.u - 55.6) / 14))
    def rim(s, x0, x1, y0, y1, hz):
        g = s.gold((x0 + x1) / 2)                           # the low sun draws a gold edge on the side that faces it
        if g > .05: a = x1 - 2 if (x0 + x1) / 2 < 55.6 * s.u else x0; s.box(a, y0, a + 2, y1, hz + .1, g); s.box(x0, y0, x1, y0 + 1, hz + .1, g * .5)
    def lamp(s, hz): return s.c(hz, s.r.uniform(.25, .85), s.r.normal(.02, .03))
    def front(s, x0, x1, y0, y1, hz, kind, lit):
        s.box(x0, y0, x1, y1, hz); d, r, w = s.d, s.r, x1 - x0
        if w > 14 and y1 - y0 > 12:
            n = max(2, round(w / (9 if kind == 'pier' else 10))); q = w / n
            if kind == 'glass':
                for _ in range(2): a = r.uniform(x0, x1 - w * .25); d.rectangle((a, y0, a + w * r.uniform(.08, .2), y1), fill=s.c(hz + .07))
                for y in np.arange(y0 + 4, y1 - 8, 10):
                    d.line((x0, y, x1, y), fill=s.c(hz - .06))
                    if r.random() < lit * 2.2: a = r.uniform(x0 + 2, x1 - w * .3); d.rectangle((a, y + 3, min(x1 - 3, a + w * r.uniform(.12, .7)), y + 7), fill=s.lamp(hz))
            else:
                for i in range(n):
                    a = x0 + i * q
                    if kind == 'pier': d.rectangle((a, y0, a + 1, y1), fill=s.c(hz + .08))
                    for y in np.arange(y0 + 5, y1 - 8, 12): d.rectangle((a + 3, y, a + q - 2, y + 6), fill=s.lamp(hz) if r.random() < lit else s.c(hz - .07))
        s.rim(x0, x1, y0, y1, hz)
    def tower(s, az, wd, f, hz, tiers, kind, lit=.1):
        cx, a, H, y1 = s.X(az), wd * s.u / 2, f * s.h, s.h
        for h, q in tiers: y0 = s.h - H * h; s.front(cx - a * q, cx + a * q, y0, y1, hz, kind, lit); y1 = y0 + 2
        return cx, a * tiers[-1][1], y0
    def roof(s, cx, a, y, hz):
        r = s.r; x = cx + r.uniform(-.7, 0) * a; s.box(x, y - r.uniform(7, 20), x + a * r.uniform(.4, .8), y, hz - .03)
        for _ in range(r.integers(0, 4)): x = cx + r.uniform(-.8, .8) * a; s.line([(x, y), (x, y - r.uniform(12, 46))], 2 if r.random() < .4 else 1, hz)
    def tank(s, x, y, u, hz):
        for q in (-.7, 0, .7): s.line([(x + q * u, y), (x + q * u * .85, y - 1.5 * u)], 2, hz)
        s.line([(x - .7 * u, y), (x + .6 * u, y - 1.4 * u)], 1, hz); s.box(x - .85 * u, y - 3.7 * u, x + .85 * u, y - 1.4 * u, hz); s.poly([(x - u, y - 3.6 * u), (x + u, y - 3.6 * u), (x, y - 4.7 * u)], hz - .03)
        for q in (1.9, 2.6, 3.2): s.d.line((x - .85 * u, y - q * u, x + .85 * u, y - q * u), fill=s.c(hz + .09))
        s.rim(x - .85 * u, x + .85 * u, y - 3.7 * u, y - 1.4 * u, hz)
    def crane(s, x, y, u, k, hz):
        for q in (-2, 2): s.line([(x + q, y), (x + q, y - 8 * u)], 1, hz)
        for i in range(8): s.line([(x - 2, y - i * u), (x + 2, y - (i + 1) * u)], 1, hz)
        t = y - 8 * u; s.line([(x - 3.2 * k * u, t), (x + 8 * k * u, t)], 3, hz); s.line([(x, t), (x, t - 2 * u)], 2, hz); s.line([(x - 3 * k * u, t), (x, t - 2 * u), (x + 6.5 * k * u, t)], 1, hz); a, b = sorted((x - 3.2 * k * u, x - 2.2 * k * u)); s.box(a, t, b, t + 1.2 * u, hz); s.line([(x + 5 * k * u, t), (x + 5 * k * u, t + 3.4 * u)], 1, hz)
    def deco(s, az, wd, f, hz, lit=.1):
        cx, _, _ = s.tower(az, wd, f, hz, [(.12, 1), (.33, .8), (.62, .6), (.70, .48), (.765, .37)], 'pier', lit); a, Y = wd * s.u / 2, lambda q: s.h - q * f * s.h
        for p, q, k in ((.765, .79, .30), (.79, .815, .24)): s.front(cx - a * k, cx + a * k, Y(q), Y(p), hz - .02, 'pier', .9)
        s.poly([(cx + a * .2 * np.cos(v), Y(.815) - .022 * f * s.h * np.sin(v)) for v in np.linspace(0, np.pi, 16)], hz); s.poly([(cx - a * .06, Y(.83)), (cx + a * .06, Y(.83)), (cx + 1.2, Y(.985)), (cx - 1.2, Y(.985))], hz); s.line([(cx, Y(.98)), (cx, Y(1))], 2, hz, .4)
    def crown(s, az, wd, f, hz):
        cx, b, y = s.tower(az, wd, f, hz, [(.16, 1), (.30, .84), (.60, .66), (.66, .58)], 'pier', .1); H = f * s.h
        for i in range(7):
            q, y0 = b * (1 - i * .135), y - i * .024 * H; A = [(cx + q * np.cos(v), y0 - .05 * H * np.sin(v) ** .8) for v in np.linspace(0, np.pi, 22)]; s.poly(A, hz + (.08 if i % 2 else -.02))
            for v in np.linspace(.5, np.pi - .5, 5 if i < 4 else 3): x, yy = cx + q * .8 * np.cos(v), y0 - .036 * H * np.sin(v); s.d.polygon([(x - 2.2, yy + 3), (x + 2.2, yy + 3), (x, yy - 4)], fill=s.c(hz, .55, 0))
        t = y - .17 * H; s.poly([(cx - b * .16, t), (cx + b * .16, t), (cx + 1, s.h - H), (cx - 1, s.h - H)], hz)
    def taper(s, az, wd, f, hz, lit=.06):
        cx, a, H = s.X(az), wd * s.u / 2, f * s.h; y0, b = s.h - .86 * H, wd * s.u / 2 * .55; half = lambda y: a + (b - a) * (s.h - y) / (.86 * H); s.poly([(cx - a, s.h), (cx + a, s.h), (cx + b, y0), (cx - b, y0)], hz - .04); s.d.polygon([(cx - a * .95, s.h), (cx + a * .95, s.h), (cx, y0)], fill=s.c(hz + .08))
        for y in np.arange(y0 + 6, s.h - 8, 10):
            q = half(y) - 2; s.d.line((cx - q, y, cx + q, y), fill=s.c(hz - .05))
            if s.r.random() < lit * 2: x = s.r.uniform(cx - q, cx + q * .4); s.d.rectangle((x, y + 3, min(cx + q, x + q * s.r.uniform(.2, .8)), y + 7), fill=s.lamp(hz))
        g = s.gold(cx); k = 1 if cx < 55.6 * s.u else -1; s.line([(cx + k * (a - 1), s.h), (cx + k * (b - 1), y0)], 3, hz + .1, g); s.box(cx - b, y0 - 9, cx + b, y0, hz + .03, g * .3); s.poly([(cx - 2.6, y0 - 9), (cx + 2.6, y0 - 9), (cx + .8, s.h - H), (cx - .8, s.h - H)], hz)
    def slab(s, az, wd, f, hz, kind='glass', lit=.09): cx, a, y = s.tower(az, wd, f, hz, [(1, 1)], kind, lit); s.d.rectangle((cx - a, y + 4, cx + a, y + 15), fill=s.c(hz + .08)); s.rim(cx - a, cx + a, y, y + 16, hz); s.roof(cx, a, y, hz)
    def slant(s, az, wd, f, hz): cx, a, y = s.tower(az, wd, f, hz, [(.84, 1)], 'glass', .08); t = y - .16 * f * s.h; s.poly([(cx - a, y + 2), (cx + a, y + 2), (cx + a, t), (cx + a * .7, t)], hz + .05); s.line([(cx - a, y), (cx + a * .7, t)], 2, hz + .15, s.gold(cx) * .6)
    def pencil(s, az, wd, f, hz):
        cx, a, y = s.tower(az, wd, f, hz, [(1, 1)], 'grid', .1)
        for q in np.arange(y + 96, s.h, 118): s.d.rectangle((cx - a, q, cx + a, q + 9), fill=s.c(hz + .16))
    def pyramid(s, az, wd, f, hz, lit=.1): cx, a, y = s.tower(az, wd, f, hz, [(.22, 1), (.55, .82), (.76, .64)], 'pier', lit); H = f * s.h; s.poly([(cx - a, y), (cx + a, y), (cx + a * .14, y - .15 * H), (cx - a * .14, y - .15 * H)], hz + .10); s.box(cx - a * .14, y - .18 * H, cx + a * .14, y - .15 * H, hz, .3); s.line([(cx, y - .18 * H), (cx, s.h - H)], 2, hz); s.rim(cx - a, cx + a, y, y + 3, hz)
    def site(s, az, wd, f, hz):
        cx, a, y = s.tower(az, wd, f, hz, [(.80, 1)], 'grid', .05); t = s.h - f * s.h
        for q in np.linspace(-1, 1, 6): s.line([(cx + q * a, y), (cx + q * a, t + (8 if abs(q) > .7 else 0))], 2, hz)
        for q in np.arange(t + 10, y, 14): s.line([(cx - a, q), (cx + a, q)], 2, hz)
        s.crane(cx + a * .5, t + 20, 11, -1, hz)
    def row(s, env, k, hz, wd, lit, lo=.5, tank=0.):
        x, r = env[0][0], s.r
        while x < env[0][-1]:
            w = r.uniform(*wd); c = x + w / 2; f = k * np.interp(c, *env) * r.uniform(lo, 1.08); x += w * r.uniform(.74, 1.1); z = hz + r.normal(0, .03); j = r.integers(7)
            if c + w / 2 > GAP[0] and c - w / 2 < GAP[1]: continue
            cx, a, y = s.tower(c, w, f, z, [[(.5, 1), (.78, .78), (1, .52)], [(.72, 1), (1, .7)], [(1, 1)]][min(j, 2)], r.choice(('pier', 'glass', 'grid', 'grid')), lit)
            if j == 3: s.poly([(cx - a, y), (cx + a, y), (cx, y - a * 1.5)], z + .06)
            else: s.roof(cx, a, y, z)
            if r.random() < tank: s.tank(cx + r.uniform(-.4, .4) * a, y, r.uniform(7, 10), z - .04)
    def span(s, a0, t0, t1, a1, top, deck, hz):
        """A suspension bridge far off: two stone towers with pointed arches."""
        X, Y = s.X, lambda f: s.h * (1 - f); s.box(X(a0), Y(deck), X(a1), Y(deck - .008), hz)
        for p, q, yp, yq, sag in ((t0, t1, top, top, .92), (a0, t0, deck, top, .10), (t1, a1, top, deck, .10)):
            u = np.linspace(0, 1, 60); y = yp + (yq - yp) * u - (top - deck) * sag * 4 * u * (1 - u); x = X(p) + (X(q) - X(p)) * u; s.line(list(zip(x, Y(y))), 3, hz)
            for i in range(1, 59): s.line([(x[i], Y(y[i])), (x[i], Y(deck))], 1, hz + .06)
        for t in (t0, t1):
            x, b = X(t), .42 * s.u; s.poly([(x - b * 1.1, s.h), (x + b * 1.1, s.h), (x + b, Y(top)), (x - b, Y(top))], hz - .04); s.box(x - b * 1.2, Y(top + .008), x + b * 1.2, Y(top - .004), hz - .04)
            for k in (-.48, .48):
                for q0, q1 in ((deck + .02, top - .07), (.02, deck - .02)): c = x + k * b; A = [(c - b * .24, Y(q0)), (c - b * .24, Y(q1)), (c, Y(q1 + .035)), (c + b * .24, Y(q1)), (c + b * .24, Y(q0))]; s.k.polygon(A, fill=0)
    def lady(s, az, u, hz):
        """The statue on its island, small and far."""
        x, b = s.X(az), s.h * .965; P = lambda L, dy: [(x + p * u, b - dy - q * 1.35 * u) for p, q in L]; s.box(x - 34 * u, b - 8 * u, x + 34 * u, s.h, hz); s.poly(P([(-17, 0), (17, 0), (12, 34), (-12, 34)], 8 * u), hz - .02); s.poly(P([(-14, 33), (14, 33), (14, 37), (-14, 37)], 8 * u), hz + .05); d = 8 * u + 37 * 1.35 * u
        s.poly(P([(-11, 0), (-9, 26), (-8, 44), (-4, 53), (4, 53), (7, 46), (9, 28), (11, 0)], d), hz - .04); s.poly(P([(5, 40), (12, 43), (14, 33), (8, 30)], d), hz - .04); s.line(P([(-5, 49), (-11, 72)], d), max(3, round(4.5 * u)), hz - .04); s.poly(P([(4.4 * np.cos(v), 58 + 4.6 * np.sin(v)) for v in np.linspace(0, 6.28, 14)], d), hz - .04)
        for v in np.linspace(.35, 2.8, 6): s.line(P([(0, 59), (8.5 * np.cos(v), 59 + 8.5 * np.sin(v))], d), 1, hz - .04)
        s.poly(P([(-13.5, 72), (-8.5, 72), (-9.5, 76), (-12.5, 76)], d), hz); s.poly(P([(-13, 76), (-9, 76), (-11, 84)], d), hz, .9, .02)
def newyork(seed=77):
    s = City(seed); r = s.r; az = [-80, -70, -60, -50, -44, -41, -28, -22, -12, -4, 4, 12, 20, 28, 36, 48]; env = (az, [.05, .15, .29, .42, .50, .46, .46, .48, .40, .27, .23, .33, .43, .37, .22, .07])
    s.box(0, s.h * .962, s.w, s.h, .84); s.row(env, 1., .82, (1., 2.4), .03); s.span(55, 60, 70.5, 76, .25, .085, .72); s.row(([-92, -78], [.07, .06]), 1., .76, (.8, 2.), .05); s.row(([77, 93], [.06, .08]), 1., .76, (.8, 2.), .05); s.row(env, .9, .64, (1.1, 2.6), .06)
    s.taper(21, 2.6, .80, .58); s.pencil(-52.3, 1.1, .86, .56); s.slant(-48.9, 2.3, .70, .50); s.slab(-12.8, 2.1, .66, .50); s.pyramid(15.6, 1.9, .56, .50); s.slab(25.6, 2.5, .50, .50); s.lady(50.3, 1.15, .58)
    for k in (-1, 1): cx, a, y = s.tower(-57.6 + k * 1.1, 1.6, .56, .44, [(1, 1)], 'glass', .1); s.poly([(cx - a, y + 1), (cx + a, y + 1), (cx + a * (.3 if k > 0 else 1), y - 22), (cx - a * (1 if k > 0 else .3), y - 22)], .49)
    s.row(env, .62, .42, (1.2, 2.8), .10); s.crown(-20.4, 2.2, .85, .38); s.pyramid(29.3, 1.9, .58, .40); s.slab(-16.4, 2.7, .54, .34, 'grid'); s.taper(-25.3, 3., .98, .32); s.deco(-45.1, 4.3, .95, .31); s.slab(-41.8, 1.8, .60, .25); s.slab(-27.5, 1.35, .45, .24, 'grid'); s.site(-8.9, 2., .46, .28); s.pyramid(-62.4, 2., .50, .30); s.slab(11.4, 2.3, .41, .30); s.slab(33.4, 2., .35, .32, 'grid')
    s.row(env, .42, .27, (1.4, 3.), .14, .55, .25); s.row(([-72, -60, -20, 0, 20, 40], [.05, .13, .16, .12, .15, .06]), 1., .14, (1.2, 2.8), .16, .6, .55); s.crane(s.X(82), s.h * .95, 9, 1, .6); s.crane(s.X(86), s.h * .95, 8, -1, .62); x = GAP[0] - .4
    while x < GAP[1]: w = r.uniform(.9, 2.); f = r.uniform(.05, .082); cx, a, y = s.tower(x + w / 2, w, f, .2, [(1, 1)], 'grid', .2); (s.tank(cx, y, 4.5, .18) if r.random() < .4 else None); x += w * .95
    for x in np.sort(r.uniform(-70, 44, 900)): q = r.uniform(4, 11); X, Y = s.X(x), s.h * .965 + r.uniform(-8, 6); s.d.ellipse((X - q, Y - q, X + q, Y + q), fill=s.c(.17 + r.uniform(0, .07))); s.k.ellipse((X - q, Y - q, X + q, Y + q), fill=255)
    o, m = np.asarray(s.i, np.float32) / 255, np.asarray(s.m, np.float32) / 255; hf = lambda A: A.reshape(512, 2, W, 2).mean((1, 3)); a = hf(m); tr, g, b = [hf(o[..., i] * m) / np.maximum(a, 1e-3) for i in range(3)]; g, b = g * a, b * a; x, v = np.arange(W) / W * 180 - 90, ((511.5 - np.arange(512)) / 512)[:, None]
    tr = tr + (1 - tr) * (.34 * sm(.22, 0, v) + .10 * np.exp(-((x + 34.4) / 11) ** 2)) + .012 * field(512, W, 60, 60, 5, 3); g = np.clip(g + nd.gaussian_filter(g, 2.) * .5, 0, 1); c0, c1 = int((-40.4 + 90) / 180 * W), int((-28.4 + 90) / 180 * W)
    print('New York, highest point inside the gap (share of the picture):', round(1 - np.argmax((a[:, c0:c1] > .3).any(1)) / 512, 3)); save('skyline-ny.webp', spread(tr, a), a, 90, g, b)
if __name__ == '__main__':
    for n in sys.argv[1:] or ['nepal', 'usa', 'ny']: t = time.time(); {'nepal': nepal, 'usa': texas, 'ny': newyork}[n](); print(n, 'painted in', round(time.time() - t), 's')
