"""Paints the far city across the bay as one strip, 180 degrees wide (assets/paint/skyline.webp).
r = haze (0 near, 1 far), g = how much light a pixel gives, b = colour of that light (0 amber, .5 teal, 1 pink), a = coverage.
The sky shader mixes the real colours in, so the skyline always matches the hour."""
import numpy as np
from PIL import Image
from brush import BUILD, rng, noise
from scipy import ndimage as nd
W, H = 4096, 256; D = W / 180; Y0 = .6                       # pixels per degree; the waterline sits .6 degrees up from the bottom edge
R = np.zeros((H, W), np.float32); G = R.copy(); B = R.copy(); A = R.copy(); yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); base = H - 1 - Y0 * D
def rows(az0, az1, hmax, seed, haze, lit, win, gap=.0, pw=(.5, 1.9)):
    r = rng(seed); x = az0
    while x < az1:
        w = r.uniform(*pw); k = np.interp(x, [p[0] for p in hmax], [p[1] for p in hmax]); h = k * r.uniform(.38, 1.0) ** 1.1; a, b = int((x + 90) * D), int((x + w + 90) * D); t = int(base - h * D); kind = r.integers(5); tone = haze + r.normal(0, .035)
        m = np.zeros((H, W), bool); m[max(0, t):, max(0, a):b] = True
        if kind == 1 and b - a > 10: c = (b - a) // 4; q = int(r.uniform(.12, .3) * h * D); m[max(0, t - q):t, a + c:b - c] = True
        elif kind == 2: m[max(0, t - int(r.uniform(.5, 1.3) * D)):t, (a + b) // 2:(a + b) // 2 + 1] = True
        elif kind == 3: q = np.clip((b - a) * .5, 2, 30); m |= (((xx - (a + b) / 2) / q) ** 2 + ((yy - t) / (q * .55)) ** 2 < 1)
        elif kind == 4: m[max(0, t):, :] &= ~((yy[max(0, t):] < t + (xx[max(0, t):] - a) * .35) & (xx[max(0, t):] >= a) & (xx[max(0, t):] < b))
        R[m] = tone; G[m] = 0; A[m] = 1; hue = r.choice([0, 0, 0, .5, .5, 1], p=[.3, .2, .15, .15, .1, .1]); dens = lit * r.uniform(.4, 1.5); sy = r.choice([4, 5, 6]); sx = r.choice([3, 4, 5]); strip = r.random() < .3
        for y in range(t + 4, int(base) - 1, sy):
            on = r.random() < .5
            for q in range(a + 2, b - 2, sx):
                if 0 <= q < W and m[y, q] and (on and r.random() < .85 if strip else r.random() < dens): L = r.uniform(.35, 1) * win; G[y:y + 2, q:q + (sx - 1 if strip else 2)] = L; B[y:y + 2, q:q + (sx - 1 if strip else 2)] = np.clip(hue + r.normal(0, .08), 0, 1)
        if h > 3.4 and r.random() < .7: X = (a + b) // 2; G[max(0, t - 2):t + 1, max(0, X - 1):X + 2] = 1; B[max(0, t - 2):t + 1, max(0, X - 1):X + 2] = .86
        if r.random() < .22 and b - a > 14: q = int(a + r.uniform(.2, .6) * (b - a)); G[t + 6:t + 6 + int(r.uniform(.3, .9) * D), q:q + int(r.uniform(5, 12))] = .95; B[t + 6:t + 6 + int(.9 * D), q:q + 12] = r.choice([.5, 1, 1, 0])
        x += w * r.uniform(.78, 1.06) + gap * r.random()
def line(p, w, v, hue):
    for (x0, y0), (x1, y1) in zip(p[:-1], p[1:]):
        n = int(max(abs(x1 - x0), abs(y1 - y0))) * 2 + 2; X = np.linspace(x0, x1, n).round().astype(int); Y = np.linspace(y0, y1, n).round().astype(int)
        for i in range(w): k = (Y >= 0) & (Y < H) & (X + i >= 0) & (X + i < W); A[Y[k], X[k] + i] = 1; R[Y[k], X[k] + i] = .25; G[Y[k], X[k] + i] = v; B[Y[k], X[k] + i] = hue
rows(-92, 92, [(-92, 2.6), (-60, 3.4), (-34, 5.6), (-8, 4.6), (10, 4.2), (34, 5.8), (60, 3.4), (92, 2.4)], 501, .86, .10, .34)
rows(-92, 92, [(-92, 1.8), (-58, 2.8), (-40, 4.4), (-26, 6.6), (-12, 3.4), (6, 3.6), (24, 5.2), (40, 6.2), (62, 2.8), (92, 2.0)], 502, .58, .20, .58)
def tower(az, h, lean=.42):                                       # broadcast tower: four curved legs, lit from inside
    cx = (az + 90) * D; n = 44; f = lambda s: (.10 + lean * (1 - s) ** 2.4) * D; ys = [base - h * D * i / n for i in range(n + 1)]
    for i in range(n):
        a, b = f(i / n), f((i + 1) / n); v = .95 if i % 2 else .7
        for sx in (-1, 1): line([(cx + sx * a, ys[i]), (cx + sx * b, ys[i + 1])], 2, v, .02)
        if i < 36: line([(cx - a, ys[i]), (cx + b, ys[i + 1])], 1, .55, .02); line([(cx + a, ys[i]), (cx - b, ys[i + 1])], 1, .55, .02)
    for s, w in ((.46, .34), (.74, .22)): y = int(base - h * D * s); A[y - 4:y + 4, int(cx - w * D):int(cx + w * D)] = 1; G[y - 3:y + 3, int(cx - w * D):int(cx + w * D)] = 1; B[y - 3:y + 3, int(cx - w * D):int(cx + w * D)] = .0
    line([(cx, ys[-1]), (cx, ys[-1] - 1.0 * D)], 2, .9, .86)
tower(-19.5, 8.6)
rows(-92, 92, [(-92, 1.0), (-62, 1.7), (-44, 2.6), (-30, 3.4), (-14, 1.8), (4, 2.2), (28, 2.9), (46, 3.2), (66, 1.5), (92, 1.0)], 503, .28, .30, .86, .5)
for az, s in ((53, 1), (57.5, 1), (61, -1), (71, 1), (76, -1)):        # harbour cranes
    x = (az + 90) * D; y = base; u = D * .9; line([(x, y), (x + 4 * s, y - 2.0 * u)], 3, .0, 0); line([(x + u * s, y), (x + u * s - 4 * s, y - 2.0 * u)], 3, .0, 0); line([(x - .9 * u * s, y - 1.9 * u), (x + 2.6 * u * s, y - 2.3 * u)], 3, .0, 0); line([(x + .5 * u * s, y - 2.0 * u), (x + .5 * u * s, y - 3.0 * u)], 2, .0, 0); line([(x + .5 * u * s, y - 3.0 * u), (x + 2.6 * u * s, y - 2.3 * u)], 1, .0, 0); G[int(y - 3.0 * u):int(y - 3.0 * u) + 3, int(x + .5 * u * s) - 1:int(x + .5 * u * s) + 2] = 1; B[int(y - 3.0 * u):int(y - 3.0 * u) + 3, int(x + .5 * u * s) - 1:int(x + .5 * u * s) + 2] = .86
r = rng(510); b0 = int(base)                                       # lights along the far shore
A[b0 - 3:, :] = 1; R[b0 - 3:, :] = .22
for x in range(0, W, 5):
    if r.random() < .62: h = int(r.integers(1, 4)); G[b0 - 2 - h:b0 + 1, x:x + 2] = r.uniform(.5, 1); B[b0 - 2 - h:b0 + 1, x:x + 2] = r.choice([0, 0, .08, .5, 1], p=[.4, .25, .15, .12, .08])
R = np.clip(R + (noise(H, 70, 9, W) - .5) * .10 + np.clip((yy - base + 2.4 * D) / (2.4 * D), 0, 1) * .16, 0, 1); gl = np.clip(G + nd.gaussian_filter(G, 1.4) * .55, 0, 1); Bb = np.where(G > .01, B, nd.gaussian_filter(B * G, 2.) / (nd.gaussian_filter(G, 2.) + 1e-4))
o = (np.clip(np.dstack([R, gl, Bb, nd.gaussian_filter(A, .45)]), 0, 1) * 255).astype(np.uint8); Image.fromarray(o).save('world/assets/paint/skyline.webp', quality=90, method=5, exact=True)
def show(hor, rn, sky): a = o.astype(np.float32) / 255; c = np.broadcast_to(np.array(sky), (H, W, 3)) * 1.; s = np.array(rn) * (1 - a[..., :1]) + np.array(hor) * .92 * a[..., :1]; c = c * (1 - a[..., 3:]) + s * a[..., 3:]; b = a[..., 2:3]; L = np.where(b < .5, np.array([1, .74, .40]) * (1 - b * 2) + np.array([.50, .96, .94]) * b * 2, np.array([.50, .96, .94]) * (2 - 2 * b) + np.array([1, .40, .62]) * (b * 2 - 1)); return np.clip(c + L * a[..., 1:2], 0, 1)
v = show((.455, .275, .557), (.133, .118, .275), (.30, .18, .44)); n = 1365; Image.fromarray((np.vstack([v[:, i * n:(i + 1) * n] for i in range(3)]) * 255).astype(np.uint8)).save(BUILD + 'skyline.png')
