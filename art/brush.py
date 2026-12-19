"""A small stroke-based painter. Everything in the world is painted with this: tileable, no source photos."""
import os
import numpy as np
from scipy import ndimage as nd
BUILD = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'build', ''); os.makedirs(BUILD, exist_ok=True)  # preview pictures and finished tiles, safe to delete

def rng(s): return np.random.default_rng(s)

def noise(n, scale, seed, m=None, aniso=(1, 1)):
    """Tileable smooth noise in 0..1. scale = feature size in pixels, aniso stretches it (y, x)."""
    m = m or n; r = rng(seed); f = np.fft.rfft2(r.standard_normal((n, m)))
    ky = np.fft.fftfreq(n)[:, None] * scale * aniso[0]; kx = np.fft.rfftfreq(m)[None] * scale * aniso[1]
    f *= np.exp(-(kx ** 2 + ky ** 2) * 2.2); g = np.fft.irfft2(f, (n, m))
    lo, hi = np.percentile(g, [1, 99]); return np.clip((g - lo) / (hi - lo + 1e-9), 0, 1)

def fbm(n, scale, seed, octaves=4, m=None, aniso=(1, 1)):
    a, t, w = 0, 0, 1
    for o in range(octaves): a = a + w * noise(n, scale / 2 ** o, seed + o * 17, m, aniso); t += w; w *= .55
    return a / t

_st = {}
def stamp(L, W, ang, var):
    """One bristle stroke as an alpha mask."""
    k = (int(L), int(W), int(round(ang / 7.5)) % 24, var)
    if k in _st: return _st[k]
    a = np.deg2rad(k[2] * 7.5); R = int(np.ceil(np.hypot(L, W) / 2 + 2)); y, x = np.mgrid[-R:R + 1, -R:R + 1].astype(np.float32)
    u = x * np.cos(a) + y * np.sin(a); v = -x * np.sin(a) + y * np.cos(a)
    r = rng(900 + var); br = nd.gaussian_filter1d(r.random(64), 1.1); br = (br - br.min()) / (np.ptp(br) + 1e-6)
    bv = np.interp((v / W + .5) * 63, np.arange(64), br); ends = 1 - np.clip((np.abs(u) - L / 2 + 3 + bv * L * .22) / 3, 0, 1)
    body = 1 - np.clip((np.abs(v) - W / 2 + 1.4) / 1.4, 0, 1)
    m = np.clip(ends * body, 0, 1) * (.62 + .38 * bv); _st[k] = m.astype(np.float32); return _st[k]

def paint(src, n, L, W, ang=None, jit=.05, hue=.02, seed=0, spread=12, alpha=.9, mask=None, out=None, sizej=.35):
    """Re-paint src (H,W,3 float 0..1) with n strokes that pick up its colour. ang: degrees, or a function (x, y) -> degrees."""
    H, Wd = src.shape[:2]; out = src.copy() if out is None else out; r = rng(seed)
    xs = r.integers(0, Wd, n); ys = r.integers(0, H, n); vj = r.normal(0, jit, n); hj = r.normal(0, hue, (n, 3)); sj = 1 + r.uniform(-sizej, sizej, n); aj = r.normal(0, spread, n); vr = r.integers(0, 6, n)
    for i in range(n):
        x, y = xs[i], ys[i]
        if mask is not None and mask[y, x] < .5: continue
        a = (r.uniform(0, 180) if ang is None else ang(x, y) if callable(ang) else ang) + aj[i]
        s = stamp(max(3, L * sj[i]), max(2, W * sj[i]), a, vr[i]); h, w = s.shape
        iy = (np.arange(h) + y - h // 2) % H; ix = (np.arange(w) + x - w // 2) % Wd
        c = np.clip(src[y, x] * (1 + vj[i]) + hj[i], 0, 1); A = (s * alpha)[..., None]; I = np.ix_(iy, ix)
        out[I] = out[I] * (1 - A) + c * A
    return out

def col(*c): return np.array(c, np.float32) / 255
def flat(n, c, m=None): return np.ones((n, m or n, 3), np.float32) * col(*c)
def mix(a, b, t): t = t[..., None] if np.ndim(t) == 2 else t; return a * (1 - t) + b * t
def half(a): h, w = a.shape[:2]; return a.reshape(h // 2, 2, w // 2, 2, *a.shape[2:]).mean((1, 3))
def blur(a, s): return nd.gaussian_filter(a, (s, s, 0) if a.ndim == 3 else s, mode='wrap')
