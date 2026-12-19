"""Paints the cloud panorama (front half of the sky, mirrored behind) and the far mountains.
clouds.webp: R = lit from high left, G = lit by a low sun on the left, B = thin bright rim, A = cover.
ridges.webp: two strips, R = painted light, A = shape."""
import numpy as np, sys, time
from PIL import Image
from brush import *
W, H = 4096, 1024; PX = H / 47.; HOR = H - 2 * PX          # pixels per degree, horizon row
def sm(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def puffs(w, h, seed, n0, prof, rk=1.):
    r = rng(seed); L = []
    for _ in range(n0):
        x = r.uniform(-.94, .94); top = prof(x) * h; R = rk * h * r.uniform(.10, .19) * (.6 + .5 * prof(x)); y = r.uniform(.0, 1) ** .55 * max(top - R, 0) + R * .35; L.append((x * w / 2, y, r.uniform(-.25, .25) * h, R))
    out = list(L)
    for (x, y, z, R) in L:
        for _ in range(26):
            d = r.normal(size=3); d /= np.linalg.norm(d); d[2] = abs(d[2]) * .9 - .1; R1 = R * r.uniform(.26, .5); c = (x + d[0] * R * .84, y + d[1] * R * .84, z + d[2] * R * .84, R1); out.append(c)
            for _ in range(9): e = r.normal(size=3); e /= np.linalg.norm(e); e[2] = abs(e[2]); out.append((c[0] + e[0] * R1 * .86, c[1] + e[1] * R1 * .86, c[2] + e[2] * R1 * .86, R1 * r.uniform(.28, .5)))
    return out
def cloud(w, h, seed, n0, prof, rk=1., pad=40):
    cw, ch = int(w * 1.35) + 2 * pad, int(h * 1.25) + 2 * pad; Z = np.full((ch, cw), -1e6, np.float32); N = np.zeros((ch, cw, 3), np.float32); base = ch - pad
    for x, y, z, R in puffs(w, h, seed, n0, prof, rk):
        cx, cy = cw / 2 + x, base - y; x0, x1, y0, y1 = int(max(0, cx - R)), int(min(cw, cx + R + 2)), int(max(0, cy - R)), int(min(ch, cy + R + 2))
        if x1 <= x0 or y1 <= y0: continue
        yy, xx = np.mgrid[y0:y1, x0:x1]; dx, dy = (xx - cx) / R, (yy - cy) / R; q = 1 - dx * dx - dy * dy; m = q > 0; nz = np.sqrt(np.where(m, q, 0)); zz = z + nz * R; u = m & (zz > Z[y0:y1, x0:x1]); Z[y0:y1, x0:x1][u] = zz[u]; N[y0:y1, x0:x1][u] = np.stack([dx, -dy, nz], -1)[u]
    M = (Z > -1e5).astype(np.float32); Zf = np.where(M > 0, Z, -h * .3); yr = np.clip((base - np.arange(ch)) / h, 0, 1.2)[:, None]
    bN = nd.gaussian_filter(N, (h * .045, h * .045, 0)); bN /= np.linalg.norm(bN, axis=2, keepdims=True) + 1e-4; sN = nd.gaussian_filter(N, (1.6, 1.6, 0)); sN /= np.linalg.norm(sN, axis=2, keepdims=True) + 1e-4
    ao = np.clip((nd.gaussian_filter(Zf, h * .028) - Zf) / (h * .05), 0, 1); wash = fbm(1024, 90, seed)[:ch % 1024 or 1024, :1]; big = fbm(2048, 160, seed + 3)[:ch, :cw] if cw <= 2048 else np.tile(fbm(2048, 160, seed + 3), (1, 3))[:ch, :cw]; fine = np.tile(fbm(1024, 22, seed + 5), (3, 5))[:ch, :cw]
    def light(L, kb, up):
        L = np.array(L, float); L /= np.linalg.norm(L); v = .46 + .34 * (sN @ L) + kb * (bN @ L) - .42 * ao + up * (yr - .45) + (fine - .5) * .13 + (big - .5) * .16; return .20 * np.clip(v, 0, 1) + .34 * sm(.30, .37, v) + .46 * sm(.56, .63, v)
    A = light((-.45, .80, .42), .36, .34); B = light((-.95, .16, .30), .40, -.06); ins = nd.distance_transform_edt(M); rim = np.exp(-ins / 7.) * M
    al = np.clip(nd.gaussian_filter(M, 1.1), 0, 1); foot = sm(0, .16, yr + (big - .5) * .10); al = al * foot
    img = np.stack([A, B, rim], -1).astype(np.float32); gy, gx = np.gradient(nd.gaussian_filter(Zf, h * .02)); an = np.rad2deg(np.arctan2(gy, gx)) + 90; n = int((M > 0).sum() / 130)
    img = paint(img, n, max(12, h * .05), max(5, h * .017), lambda x, y: an[y, x], .05, 0, seed + 1, 18, .8, M); img = paint(img, int(n * 1.6), max(8, h * .024), max(3, h * .008), lambda x, y: an[y, x], .06, 0, seed + 2, 24, .6, M)
    return img, al, base
def over(dst, dA, src, cx, rowbase):
    img, al, base = src; h, w = al.shape; x0, y0 = int(cx - w / 2), int(rowbase - base); xs = np.clip(np.arange(w) + x0, -1, W); ok = (np.arange(w) + x0 >= 0) & (np.arange(w) + x0 < W); ys = (np.arange(h) + y0 >= 0) & (np.arange(h) + y0 < H)
    I = np.ix_(np.arange(h)[ys] + y0, np.arange(w)[ok] + x0); a = al[np.ix_(ys, ok)]; c = img[np.ix_(ys, ok)]; dst[I] = dst[I] * (1 - a[..., None]) + c * a[..., None]; dA[I] = dA[I] * (1 - a) + a
deg = lambda a: W * (a + 90) / 180
def clouds():
    C = np.zeros((H, W, 3), np.float32); A = np.zeros((H, W), np.float32); r = rng(3)
    el = np.deg2rad(np.clip((HOR - np.arange(H)) / PX, .5, 89))[:, None]; az = np.deg2rad((np.arange(W) / W * 180 - 90))[None]; rr = 1 / np.tan(el); X, Z = rr * np.sin(az), rr * np.cos(az); N_ = 2048
    samp = lambda f, u, v: nd.map_coordinates(f, [np.mod(v, N_), np.mod(u, N_)], order=1, mode='wrap'); c_, s_ = np.cos(.5), np.sin(.5); U, V = X * c_ - Z * s_, X * s_ + Z * c_
    f1 = fbm(N_, 210, 11, 6, None, (2.6, .34)); f2 = fbm(N_, 520, 12, 3); cells = fbm(N_, 46, 13, 3, None, (.8, 1.25)); e = (HOR - np.arange(H))[:, None] / PX
    wi = sm(.50, .86, samp(f1, U * 300, V * 300)) * sm(.42, .68, samp(f2, U * 210 + 300, V * 210)) * sm(9, 20, e) * .72                                        # brushed streaks
    mk = sm(.50, .62, samp(cells, U * 330, V * 330)) * sm(.50, .70, samp(f2, U * 160 + 1200, V * 160 + 500)) * sm(11, 19, e) * .82                                    # rows of little puffs
    ml = np.clip(.5 + 5.5 * (samp(cells, U * 330, V * 330) - samp(cells, U * 330 + 9, V * 330 - 7)), 0, 1)
    wi = blur(wi, 1.); C += wi[..., None] * np.array([.96, .86, .25]); A = wi.copy(); cc = np.stack([.62 + .38 * ml, .45 + .55 * ml, .35 * (1 - mk)], -1); C = C * (1 - mk[..., None]) + cc * mk[..., None]; A = A * (1 - mk) + mk
    st = sm(.56, .72, fbm(H, 150, 19, 5, W, (.10, 2.6))) * sm(.5, 2.5, e) * sm(11, 6, e) * .75; C = C * (1 - st[..., None]) + np.array([.80, .62, .5]) * st[..., None]; A = A * (1 - st) + st         # long flat bands low down
    tower = lambda x: np.clip(1.02 - abs(x + .08) ** 1.5 * 1.15 + .10 * np.sin(x * 9 + 1), .12, 1); heap = lambda x: np.clip(.86 - abs(x - .1) ** 1.7 * .8 + .14 * np.sin(x * 7), .14, 1); low = lambda x: np.clip(.7 - abs(x) ** 2 * .5 + .22 * np.sin(x * 11 + 2), .15, 1)
    J = []
    for i in range(22): J.append((r.uniform(-88, 88), r.uniform(6, 17) * PX, r.uniform(1.6, 3.4) * PX, 100 + i, 14, low, HOR + 10))                                # far row on the horizon
    J += [(-72, 44 * PX, 17 * PX, 31, 30, heap, HOR + 30), (66, 46 * PX, 15 * PX, 32, 30, heap, HOR + 30), (33, 26 * PX, 10 * PX, 33, 24, heap, HOR + 22), (-30, 46 * PX, 31 * PX, 34, 46, tower, HOR + 44), (4, 22 * PX, 7 * PX, 35, 20, low, HOR + 22), (-52, 16 * PX, 8 * PX, 36, 18, low, HOR + 20)]
    J += [(50, 17 * PX, 5.2 * PX, 41, 34, low, HOR - 20 * PX, 1.9), (13, 11 * PX, 3.6 * PX, 42, 26, low, HOR - 14 * PX, 1.9), (-74, 12 * PX, 4.2 * PX, 43, 26, low, HOR - 23 * PX, 1.9)]
    import multiprocessing as mp
    global _j; _j = J
    with mp.get_context('fork').Pool(8) as p: R = p.map(_one, range(len(J)), 1)
    for j, s in zip(J, R): over(C, A, s, deg(j[0]), j[6])
    o = np.zeros((H, W, 4), np.uint8); o[..., :3] = np.clip(C / np.maximum(A, .02)[..., None], 0, 1) * 255; o[..., 3] = np.clip(A, 0, 1) * 255
    o[..., :3][A < .004] = 0; Image.fromarray(o).save('world/assets/paint/clouds.webp', quality=84, method=5); return o
def _one(i): a, w, h, s, n, f, b = _j[i][:7]; return cloud(w, h, s, n, f, *_j[i][7:])
def ridges():
    n = 256; out = []; az = np.arange(W) / W * 180 - 90; sea = sm(-12, 6, az) + sm(-66, -84, az)
    for k, (amp, sc, seed, peak) in enumerate([(70, 800, 5, True), (104, 420, 8, False)]):
        x = np.arange(W); h = np.zeros(W)
        for o in range(7): h += .55 ** o * (noise(8, sc / 2 ** o, seed + o, W)[0] - .5) * (1.5 if o else 1)
        h = (h - h.min()) / np.ptp(h) * amp; isl = sum(a * np.clip(1 - ((az - c) / w) ** 2, 0, 1) ** p for c, w, a, p in [(-61, 5.5, 30, .8), (-56, 3, 44, .7), (-47.5, 1.6, 20, .7), (-25, 3.4, 26, .7), (-21.5, 5, 46, .9), (-15.5, 2.2, 22, .7)]) * (.75 + .5 * noise(8, 46, 33, W)[0]); h = np.maximum((h + 20) * np.clip(sea, 0, 1) ** .7, isl) if peak else h * np.clip(sea, 0, 1) ** .8 + 13 * np.clip(sea, 0, 1)
        yy = (n - np.arange(n))[:, None].astype(np.float32); fac = fbm(n, 80, seed + 20, 5, W, (1.5, .7)); slope = np.gradient(nd.gaussian_filter1d(h, 5)); v = .50 + .34 * np.clip(slope * .6, -1, 1) + (fac - .5) * 1.0
        al = np.clip((h - yy) + .5, 0, 1); t = .30 + .22 * sm(.40, .52, v) + .20 * sm(.60, .72, v); img = np.repeat(t[..., None], 3, 2).astype(np.float32)
        if peak:
            px = deg(30); d = (x - px) / PX; H0 = 236 * np.exp(-np.abs(d) / 11.5) + 10 * np.exp(-np.abs(d + 4.6) / 1.6); H0 = np.minimum(H0, 222 + 3 * np.sin(x * .25)) + 6 * (noise(8, 60, 77, W)[0] - .5) * np.exp(-np.abs(d) / 14)
            rib = fbm(n, 34, 91, 4, W, (3.2, .5)); fan = np.clip((d * .16)[None] + (rib - .5) * 2.2, -1, 1); tp = .46 - .16 * sm(-.15, .15, fan) + .10 * sm(-.75, -.45, fan)
            snow = sm(-10, 10, yy - 150 - 62 * (rib - .35)); tp = tp * (1 - snow) + (.98 - .30 * sm(-.05, .2, fan)) * snow; ap = np.clip(H0 - yy + .5, 0, 1); keep = ap * (1 - al); img = img * (1 - keep[..., None]) + tp[..., None] * keep[..., None]; al = np.maximum(al, ap)
        img = paint(img, 12000, 22, 6, lambda x, y: 62 if (x // 40) % 2 else 112, .05, 0, seed, 26, .7); out.append(np.dstack([img, al]))
    o = (np.clip(np.vstack(out), 0, 1) * 255).astype(np.uint8); Image.fromarray(o).save('world/assets/paint/ridges.webp', quality=86, method=5); return o
if __name__ == '__main__':
    t = time.time(); c = clouds(); m = ridges(); print('painted in', round(time.time() - t), 's'); c = c.astype(np.float32) / 255; m = m.astype(np.float32) / 255
    def scene(ch, sky0, sky1, lit, mid, sh, rimc, mt):
        e = np.clip((HOR - np.arange(H)) / PX / 45, 0, 1)[:, None, None] ** .6; s = col(*sky1) * (1 - e) + col(*sky0) * e; s = np.broadcast_to(s, (H, W, 3)).copy(); t = c[..., ch:ch + 1]; cc = np.where(t < .5, col(*sh) + (col(*mid) - col(*sh)) * t * 2, col(*mid) + (col(*lit) - col(*mid)) * (t * 2 - 1)); cc = cc + c[..., 2:3] * (col(*rimc) - cc) * .7; s = s * (1 - c[..., 3:]) + cc * c[..., 3:]
        for k in (0, 1):
            q = m[k * 256:(k + 1) * 256]; y0 = int(HOR) + 12 - 256; y1 = min(H, y0 + 256); q = q[:y1 - y0]; a = q[..., 3:]; mc = np.clip(col(*mt[k]) * (.55 + 1.0 * q[..., :1]), 0, 1) * (1 - sm(.7, 1., q[..., :1])) + col(*rimc) * sm(.7, 1., q[..., :1]); s[y0:y1] = s[y0:y1] * (1 - a) + mc * a
        return s
    a = scene(0, (38, 112, 208), (176, 222, 246), (255, 253, 246), (206, 222, 244), (136, 162, 212), (255, 255, 255), [(140, 172, 214), (92, 136, 168)]); b = scene(1, (64, 52, 122), (255, 170, 120), (255, 206, 150), (232, 122, 128), (112, 84, 150), (255, 236, 190), [(150, 104, 150), (92, 66, 120)])
    v = np.vstack([a, b]); Image.fromarray((np.clip(v, 0, 1) * 255).astype(np.uint8)).resize((2048, 1024), Image.LANCZOS).save(BUILD + 'sky.png')
